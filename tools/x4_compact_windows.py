"""Budgeted per-layer MEDA window search. Uses 25 fixed DIV2K validation images."""
import argparse
import itertools
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F

from x4_compact import OUT,setup, PATCHES,count
from x4_compact_fast import load_deploy
from x4_compact_ablate import get_pairs
from x4_compact_probe import read_model,projection
from train_x4_compact import PUB,stamp
from train_x4 import get_rows,read_csv,write_rows,metrics,atomic_json,digest

CHOICES=(10,12,14,16,18,20,22,24)
BUDGETS=[(64,64),(192,320),(240,320),(320,480),(360,640)]


def meda_flops(h,w,p):
    windows=math.ceil((h-2)/(p-2))*math.ceil((w-2)/(p-2))
    # QKV, gate and output projections plus 3x3 depthwise PE, QK and softmax times V.
    return windows*(2*(5*30*30+9*30)*p**2+4*30*p**4)


def saved_flops(h,w):
    # Two projections of duplicated K and one of V disappear in every CANA.
    # One column is eliminated from the 30 to 60 FFN input in all sixteen FFNs.
    return 8*3*2*30*30*6400*math.ceil(h/80)*math.ceil(w/80)+16*2*60*h*w


def inverse_temperature(p,original):
    return math.sqrt(math.log(p)/math.log(original))


def context(model,sizes,cust=1.10):
    assert len(sizes)==8
    for block,p,orig in zip(model.feats,sizes,PATCHES):
        block.cust.attn.scale=30**(-.5)*cust
        block.patch_size=p
        block.meda.attn.scale=30**(-.5)*inverse_temperature(p,orig)


def score(x,gt):
    q=x.clamp(0,1).mul(255).round()
    diff=q[...,4:-4,4:-4]-gt[...,4:-4,4:-4]
    y=65.481*diff[:,0]+128.553*diff[:,1]+24.966*diff[:,2]
    return -10*torch.log10((y/(255.*255.)).square().mean())


def tail(m,x,feat,skip):
    z=m.lrelu(m.pixel_shuffle(m.upconv1(feat+x)))
    z=m.lrelu(m.pixel_shuffle(m.upconv2(z)))
    return m.last_conv(z)+skip


def progress(folder,stage,step,total,params,elapsed):
    state=dict(stage=stage,step=step,steps=total,updated=stamp(),elapsed=elapsed,valid=[],loss=[],
               config=dict(name=folder.name,params=params,kind='probe'),
               description='逐层改变 MEDA 窗口，测量 DIV2K 验证集上的重建差值。按五种输入尺寸的计算量预算共同筛选窗口。')
    atomic_json(folder/'status.json',state)
    atomic_json(PUB,state)


@torch.no_grad()
def search(a):
    setup()
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    rows=get_rows(False)[1][::4]
    m=read_model(a.weight).cuda().eval()
    context(m,PATCHES,a.cust)
    start=time.monotonic()
    settings=dict(sha=digest(OUT/a.weight),weight=a.weight,ids=[r['id'] for r in rows],choices=list(CHOICES),
                  base=PATCHES,cust=a.cust,budgets=[list(b) for b in BUDGETS])
    if (folder/'config.json').exists():
        assert settings==json.loads((folder/'config.json').read_text())
    atomic_json(folder/'config.json',settings)
    results=read_csv(folder/'sensitivity.csv')
    assert [q['id'] for q in results]==settings['ids'][:len(results)]
    progress(folder,'validating',len(results),len(rows),count(m),0.)
    for item,(x,y) in zip(rows[len(results):],get_pairs(rows[len(results):])):
        root=m.to_feat(x)
        feat=root
        skip=F.interpolate(x,scale_factor=4,mode='bilinear',align_corners=False)
        vals={}
        for j,block in enumerate(m.feats):
            residual=feat
            hidden=block.cust(feat)
            for size in CHOICES:
                block.meda.attn.scale=30**(-.5)*inverse_temperature(size,PATCHES[j])
                z=block.mid_conv(block.meda(hidden,size))+residual
                if size==PATCHES[j]:
                    feat=z
                    continue
                for layer in list(m.feats)[j+1:]:
                    z=layer(z)
                pred=tail(m,root,z,skip)
                vals[f'b{j}p{size}']=score(pred,y)
            block.meda.attn.scale=30**(-.5)
        baseline=tail(m,root,feat,skip)
        if not results:assert torch.equal(baseline,m(x))
        vals['base']=score(baseline,y)
        values=torch.stack(list(vals.values())).tolist()
        assert np.isfinite(values).all()
        results.append(dict(id=item['id'],**dict(zip(vals,values))))
        write_rows(folder/'sensitivity.csv',results)
        elapsed=time.monotonic()-start
        print(stamp(),len(results),item['id'],round(elapsed,1),round(values[-1],5),flush=True)
        progress(folder,'validating',len(results),len(rows),count(m),elapsed)
    solve(folder)
    progress(folder,'complete',len(results),len(rows),count(m),time.monotonic()-start)


def solve(folder):
    rows=read_csv(folder/'sensitivity.csv')
    assert len(rows)==25
    scores=np.array([[[float(r.get(f'b{j}p{p}',r['base']))-float(r['base']) for r in rows] for p in CHOICES]
                     for j in range(8)])
    # Enumerate exact left and right half combinations in bounded memory.
    half=np.asarray(list(itertools.product(range(len(CHOICES)),repeat=4)))
    indices=np.arange(4)
    price=np.array([[meda_flops(h,w,p) for p in CHOICES] for h,w in BUDGETS])
    cost=price[:,half].sum(-1)
    original=np.array([sum(meda_flops(h,w,p) for p in PATCHES) for h,w in BUDGETS])
    saved=np.array([saved_flops(h,w) for h,w in BUDGETS])
    candidates=[]
    for criterion,weight,budget in [
        ('mean',scores.mean(-1),1.),
        ('stable',scores.mean(-1)-scores.std(-1,ddof=1)/5,1.),
        ('fast',scores.mean(-1),.35),
        ('clipped',np.clip(scores,-.02,.02).mean(-1),1.),
    ]:
        left=weight[indices,half].sum(-1)
        right=weight[indices+4,half].sum(-1)
        best=-np.inf
        allowed=original+saved*budget
        for start in range(0,len(left),128):
            value=left[start:start+128,None]+right[None,:]
            for j in range(len(BUDGETS)):
                value[cost[j,start:start+128,None]+cost[j,None,:]>allowed[j]]=-np.inf
            i,k=np.unravel_index(value.argmax(),value.shape)
            if value[i,k]>best:
                best=value[i,k]
                idx=np.r_[half[start+i],half[k]]
        sizes=[CHOICES[i] for i in idx]
        reduction=saved+original-price[:,idx].sum(-1)
        assert min(reduction)>=0
        candidates.append(dict(name=criterion,sizes=sizes,delta_est=float(scores[np.arange(8),idx].sum(0).mean()),
                               gain_flops=dict(zip((f'{h}x{w}' for h,w in BUDGETS),reduction.tolist()))))
    atomic_json(folder/'schedules.json',dict(baseline=PATCHES,sizes=BUDGETS,rows=candidates))
    print('Candidates',candidates,flush=True)


@torch.no_grad()
def verify(a):
    setup()
    folder=OUT/a.name
    schedules=json.loads((folder/'schedules.json').read_text())['rows']
    m=read_model(a.weight).cuda().eval()
    start=time.monotonic()
    rows=get_rows(False)[1]
    values=[]
    cfg={'full':[p+8 for p in PATCHES],'original':PATCHES}
    for s in schedules:
        if s['sizes'] not in cfg.values():cfg[s['name']]=s['sizes']
    atomic_json(folder/'compared.json',cfg)
    for item,(x,y) in zip(rows,get_pairs(rows)):
        entry=dict(id=item['id'])
        for name,sizes in cfg.items():
            context(m,sizes,a.cust)
            sr=projection(m(x),x,limit=.5)
            entry[name+'_psnr'],entry[name+'_ssim']=metrics(y,sr.clamp(0,1).mul(255).round()).tolist()
        values.append(entry)
        if len(values)%10==0:
            write_rows(folder/'comparison.csv',values)
            avg={k:float(np.mean([v[k] for v in values])) for k in entry if k!='id'}
            print(len(values),round(time.monotonic()-start,1),{k:round(v,6) for k,v in avg.items() if k.endswith('psnr')},flush=True)
            progress(folder,'complete' if len(values)==100 else 'validating',len(values),len(rows),count(m),time.monotonic()-start)
    atomic_json(folder/'averages.json',avg)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--weight',default='v2_init.pt')
    p.add_argument('--cust',default=1.1,type=float)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--solve',action='store_true')
    a=p.parse_args()
    if a.verify:verify(a)
    elif a.solve:solve(OUT/a.name)
    else:search(a)
