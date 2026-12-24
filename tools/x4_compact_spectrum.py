"""Low-rank QK and value factors for MEDA, calibrated only on DIV2K training crops.
The PE filter still receives all 30 channels. Image positions are never skipped.
"""
import argparse
import copy
from pathlib import Path
import math
import json
import time
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

from x4_compact import OUT,setup,count
from x4_compact_fast import load_deploy,DEPLOY_SIZE
from train_x4 import atomic_json,digest,read_csv,write_rows,get_rows,MAN


from x4_compact_fast import FactorAttention,attach_factors,size


def root(x,eps=1e-7):
    val,v=torch.linalg.eigh((x+x.T)/2)
    val=val.clamp_min(val.max()*eps).sqrt()
    assert val.min()>0
    return (v*val)@v.T,(v/val)@v.T


def factors(base,stat):
    c=stat['n']
    q,k,v=base.qkv.weight.detach().cpu().double().chunk(3)
    # Metrics for query and key vectors. Rowwise constants disappear in the softmax.
    left,linv=root(stat['query']/c)
    right,rinv=root(stat['key']/c)
    u,s,vt=torch.linalg.svd(left@(q.T@k)@right)
    a=s[:,None].sqrt()*(u.T@linv)
    b=s[:,None].sqrt()*(vt@rinv)
    # Metric for the vector of attended values. The mean is carried in the PE bias.
    mean=stat['mean']/c
    cov=(stat['value']/c-mean[:,None]*mean[None,:])
    g,inv=root((stat['gate']/c)*(base.proj.weight.detach().cpu().double().T@base.proj.weight.detach().cpu().double()))
    z=g@cov@g.T
    t,h=torch.linalg.eigh((z+z.T)/2)
    h=h.flip(1)
    t=t.flip(0).clamp_min(0)
    va=h.T@g
    vb=inv@h
    assert torch.allclose(a.T@b,q.T@k,atol=1e-7,rtol=1e-7)
    assert torch.allclose(vb@va,torch.eye(30,dtype=v.dtype),atol=1e-7,rtol=1e-7)
    return dict(q=a,k=b,enc=va,dec=vb,mean=mean,energy_q=s.square(),energy_v=t)


@torch.no_grad()
def compress(core,allstats,ranks):
    sets=[factors(b.meda.attn,st) for b,st in zip(core.feats,allstats)]
    for layer,f,(rq,rv) in zip(core.feats,sets,ranks):
        att=layer.meda.attn
        new=FactorAttention(att,rq,rv)
        q,k,v=att.qkv.weight.detach().cpu().double().chunk(3)
        va=f['enc'][:rv]
        vb=f['dec'][:,:rv]
        new.qkv.weight.copy_(torch.cat([q,f['q'][:rq],f['k'][:rq],va@v]))
        new.expand.weight.copy_(vb)
        diff=f['mean']-vb@(va@f['mean'])
        new.pe.bias.copy_(new.pe.bias.detach().cpu().double()+diff)
        layer.meda.attn=new
    assert count(core)==size(ranks)
    return core


def capture(acc,mod,args):
    x,=args
    q,k,v=mod.qkv(x).chunk(3,-1)
    a=((q@k.transpose(-1,-2))*mod.scale).softmax(-1)
    value=(a@v).flatten(0,1).double()
    gate=mod.act(mod.gate(x)).flatten(0,1).double()
    local=(x-x.mean(1,keepdim=True)).flatten(0,1).double()
    query=x.flatten(0,1).double()
    for k,z in [('query',query),('key',local),('gate',gate),('value',value)]:
        acc[k]+=z.T@z
    acc['mean']+=value.sum(0)
    acc['n']+=value.shape[0]


def calibrate_inputs(a):
    folder=OUT/a.cache
    metadata=json.loads((folder/'cache.json').read_text(encoding='utf8'))
    assert metadata['finished'] and metadata['sha']==digest(folder/'pack.npy')
    assert metadata['config']['manifest']==digest(MAN/'train_x4.csv')
    assert metadata['config']['channels']==51
    ids={r['id'] for r in get_rows(False)[0]}
    positions=metadata['positions']
    assert all(z[0]=='DIV2K' and z[1] in ids for z in positions)
    rng=np.random.default_rng(2304)
    idx=rng.permutation(len(positions))[:a.n]
    tiles=np.load(folder/'pack.npy',mmap_mode='r',allow_pickle=False)
    pairs=torch.from_numpy(tiles[idx,8:88,8:88,:3].copy()).permute(0,3,1,2).float()/255
    return pairs,[positions[i] for i in idx],metadata['sha']


@torch.inference_mode()
def collect(a):
    setup()
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    w=OUT/a.weight
    m=load_deploy(w,a.device)
    m.eval()
    start=time.monotonic()
    pairs,coords,cache_sha=calibrate_inputs(a)
    stats=[{k:0 for k in ['query','key','gate','value','mean','n']} for layer in m.feats]
    hooks=[layer.meda.attn.register_forward_pre_hook(lambda mod,args,st=st:capture(st,mod,args)) for layer,st in zip(m.feats,stats)]
    for i,x in enumerate(pairs.split(a.batch)):
        m(x.to(a.device))
        if (i+1)%8==0:print('Calibration',(i+1)*a.batch,round(time.monotonic()-start,1),flush=True)
    for hook in hooks:hook.remove()
    stats=[{k:v.cpu() if torch.is_tensor(v) else v for k,v in st.items()} for st in stats]
    torch.save(stats,folder/'statistics.pt')
    spectrum=[]
    for i,(layer,st) in enumerate(zip(m.feats,stats)):
        f=factors(layer.meda.attn,st)
        record={'block':i+1,'n':st['n']}
        for k in ['energy_q','energy_v']:
            z=f[k]/f[k].sum()
            for r,n in enumerate(z.cumsum(0),1):record[k+str(r)]=float(n)
        spectrum.append(record)
        print(i+1,*[round(record[k+str(r)],6) for k in ['energy_q','energy_v'] for r in [12,16,20]],flush=True)
    write_rows(folder/'spectrum.csv',spectrum)
    meta=dict(args=vars(a),sha=digest(w),cache_sha=cache_sha,positions=coords,stats_sha=digest(folder/'statistics.pt'),
              sizes=[b.patch_size for b in m.feats])
    atomic_json(folder/'metadata.json',meta)
    # Check both the algebraic decomposition and preservation of all 30 dimensions.
    m=m.cpu().double()
    full=compress(copy.deepcopy(m),stats,[[30,30]]*8).eval()
    delta=(m(pairs[:1].double())-full(pairs[:1].double())).abs().max().item()
    print('FP64 full-rank recovery',delta,flush=True)
    assert delta<1e-8
    meta['full_rank_max_abs_error']=delta
    atomic_json(folder/'metadata.json',meta)


def read(folder,weight=None):
    d=OUT/folder
    meta=json.loads((d/'metadata.json').read_text(encoding='utf8'))
    ckpt=OUT/(weight or meta['args']['weight'])
    assert digest(d/'statistics.pt')==meta['stats_sha']
    if not weight:assert digest(ckpt)==meta['sha']
    assert meta.get('full_rank_max_abs_error',1)<1e-8
    return load_deploy(ckpt),torch.load(d/'statistics.pt',map_location='cpu',weights_only=True),meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--weight',default='yctrl01/ema_002200.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--cache',default='div96')
    p.add_argument('--n',type=int,default=96)
    p.add_argument('--batch',type=int,default=2)
    collect(p.parse_args())
