"""Fit a six-stage RGB lite head on disjoint DIV2K training crops, CPU only.

Given 3x3 unfolded LR features X and teacher RGB subpixels Y, solve the
rank-constrained ridge problem for W=D@P, after centering the samples.
Whiten X with the regularized covariance, retain the leading singular modes
of the output-weighted cross-covariance, then unwhiten both sides and
rebalance the factors. Compare skips and Y priority on separate train crops.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from train_x4 import digest,MAN,write_rows,atomic_json
from x4_depth_model import load_depth,DEPTH_ROOT
from x4_litehead import (PARAMS,RANK,TRUNK,LITE_ROOT,LiteCore,load_lite,export_lite,
                         Consistency,count,setup,skip_rgb)
from x4_compact import OUT


SEED=92673
B=4
MODES=('bilinear','bicubic')
PENALTIES=(1.e-6,1.e-4,1.e-3)
PRIORITIES=(1.,4.)
MIX=(0.,.2)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sample_info(nfit,ncheck):
    info=read(OUT/'div96/cache.json')
    assert info['sha']==digest(OUT/'div96/pack.npy')
    assert info['config']['manifest']==digest(MAN/'train_x4.csv')
    assert info['config']['dataset']=='DIV2K' and info['config']['channels']==51
    old=read(DEPTH_ROOT/'calibration.json')
    assert old['source']==info['sha']
    forbidden={p[1] for p in old['positions']}
    forbidden.update(info['positions'][j][1] for j in read(OUT.parent/'four/prune/train_indices.json'))
    rng=np.random.default_rng(SEED)
    selected=[]
    for j in rng.permutation(len(info['positions'])):
        dataset,i,_,_=info['positions'][j]
        assert dataset=='DIV2K' and 1<=int(i)<=800
        if i in forbidden:continue
        selected.append(int(j))
        forbidden.add(i)
        if len(selected)==nfit+ncheck:break
    assert len(selected)==nfit+ncheck
    positions=[info['positions'][k] for k in selected]
    assert len(set(p[1] for p in positions))==nfit+ncheck
    return dict(fit=selected[:nfit],check=selected[nfit:],positions=positions,
                pack_sha=info['sha'],manifest=info['config']['manifest'],seed=SEED)


def batches(raw,indices):
    for i in range(0,len(indices),B):
        tiles=torch.from_numpy(np.array(raw[indices[i:i+B],16:80,16:80],copy=True)).float()/255.
        x=tiles[...,:3].permute(0,3,1,2).contiguous()
        y=tiles[...,3:].reshape(len(tiles),64,64,4,4,3).permute(0,5,1,3,2,4).reshape(len(tiles),3,256,256)
        yield x,y


def decode_original(core,z,x):
    t=core.lrelu(core.pixel_shuffle(core.upconv1(z)))
    t=core.lrelu(core.pixel_shuffle(core.upconv2(t)))
    return core.last_conv(t)+skip_rgb(x,'bilinear')


def project(x,sr):
    back=F.interpolate(sr.clamp(0,1),scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
    residual=(x-back).clamp(-.5/255.,.5/255.)
    return sr+F.interpolate(residual,scale_factor=4.,mode='bicubic',align_corners=False)


def score(x,y,pred):
    high=project(x,pred).clamp(0,1).mul(255).round().div(255)
    err=((high-y)*high.new_tensor([65.481,128.553,24.966])[None,:,None,None]).sum(1)/255.
    return -10*err[:,8:-8,8:-8].square().mean((1,2)).log10()


def fit_stats(model,source,raw,indices):
    # Three output blocks store the original residual, the difference in
    # interpolation baselines and the high-resolution correction target.
    size=270+3*48+1
    sums=torch.zeros(size,size,dtype=torch.float64)
    for i,(x,y) in enumerate(batches(raw,indices)):
        z=model.core.encode(x)
        ref=decode_original(source.core,z,x)
        bilinear=skip_rgb(x,'bilinear')
        bicubic=skip_rgb(x,'bicubic')
        # One point per 2x2 cell, excluding two LR border pixels.
        inputs=[F.unfold(z,3,padding=1).reshape(len(x),270,64,64)]
        inputs.extend(F.pixel_unshuffle(v,4) for v in (ref-bilinear,bilinear-bicubic,y-ref))
        small=[v[:,:,2+i%2:62:2,2+(i//2)%2:62:2] for v in inputs]
        matrix=torch.cat(small,1).permute(0,2,3,1).reshape(-1,size-1).double()
        data=F.pad(matrix,(0,1),value=1.)
        sums.addmm_(data.t(),data)
        if i%8==7:print('features',min((i+1)*B,len(indices)),len(indices),flush=True)
    n=sums[-1,-1].item()
    assert n==len(indices)*900
    means=sums[-1,:-1]/n
    centered=sums[:-1,:-1]/n-torch.outer(means,means)
    return centered[:270,:270],centered[:270,270:],means[:270],means[270:]


def solve(stats,mode,penalty,priority,mix):
    cov,cross,mx,my=stats
    def select(columns):
        r,extra,delta=columns.split(48,-1)
        return r+(extra if mode=='bicubic' else 0.)+mix*delta
    means=select(my)
    rhs=select(cross)
    # Weight the luma direction and retain both independent chroma directions.
    unit=torch.tensor([.299,.587,.114],dtype=torch.float64)
    unit=unit/unit.norm()
    eye=torch.eye(3,dtype=torch.float64)
    weight=torch.kron(eye+(priority-1)*torch.outer(unit,unit),torch.eye(16,dtype=torch.float64))
    lam=penalty*cov.diag().mean()
    L=torch.linalg.cholesky(cov+lam*torch.eye(len(cov),dtype=cov.dtype))
    A=torch.linalg.solve_triangular(L,rhs@weight,upper=False)
    u,s,v=torch.linalg.svd(A,full_matrices=False)
    P=torch.linalg.solve_triangular(L.t(),u[:,:RANK]*s[:RANK],upper=True)
    Q=torch.linalg.solve(weight,v[:RANK].t()).t()
    w=P@Q
    # Balanced factors, centered hidden responses for PReLU fine-tuning.
    a,b,c=torch.linalg.svd(w,full_matrices=False)
    p=a[:,:RANK]*b[:RANK].sqrt()
    q=b[:RANK,None].sqrt()*c[:RANK]
    assert (w-p@q).abs().max()<1.e-8
    bias1=-mx@p
    return p.t().reshape(RANK,30,3,3),bias1,q.t().reshape(48,RANK,1,1),means


def install(net,mode,weights):
    net.core.mode=mode
    head=net.core.head
    for slot,weight in zip((head[0].weight,head[0].bias,head[2].weight,head[2].bias),weights):
        slot.copy_(weight)
    head[1].weight.fill_(1.)


def check_gradients(net):
    x=torch.rand(1,3,64,64)
    pred=net.core(x)
    target=F.interpolate(x,scale_factor=4.,mode='bicubic',align_corners=False)
    diff=(pred-target).abs().mean()
    diff.backward()
    params=list(net.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
    norm=float(torch.cat([p.grad.flatten() for p in net.core.head.parameters()]).norm())
    assert norm>0.
    net.zero_grad(set_to_none=True)
    return dict(head_grad_norm=norm,grad_tensors=len(params),shape=list(pred.shape))


@torch.no_grad()
def fit(a):
    setup()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t0=time.monotonic()
    selection=read(DEPTH_ROOT/'screen.json')
    rec=selection['selection']['6']
    if a.source:
        rec=next(r for r in selection['trials'] if r['name']==a.source)
    assert rec['depth']==6 and rec['sha']==digest(DEPTH_ROOT/rec['file'])
    assert a.fit%4==a.check%4==0 and a.fit>0 and a.check>0
    print('source',rec['name'],rec['keep'],'depth search complete',selection['complete'],flush=True)
    folder=LITE_ROOT/(rec['name']+f"_n{a.fit}_{a.check}")
    folder.mkdir(exist_ok=True,parents=True)
    data=sample_info(a.fit,a.check)
    atomic_json(folder/'training.json',data)
    raw=np.load(OUT/'div96/pack.npy',mmap_mode='r',allow_pickle=False)
    source=load_depth(DEPTH_ROOT/rec['file'])
    model=Consistency(LiteCore(source.core,rec['keep'],'bilinear')).eval()
    assert count(source)==238683 and count(model)==PARAMS
    assert all(p.device.type=='cpu' for p in model.parameters())
    stats=fit_stats(model,source,raw,data['fit'])
    development=[]
    for x,y in batches(raw,data['check']):
        z=model.core.encode(x)
        ref=decode_original(source.core,z,x)
        development.append((x,y,z,score(x,y,ref)))
    baseline=torch.cat([r[3] for r in development])
    print('full head',float(baseline.mean()),'seconds',round(time.monotonic()-t0,1),flush=True)
    records=[]
    winning={}
    for mode in MODES:
        for lam in PENALTIES:
            for p in PRIORITIES:
                for mix in MIX:
                    install(model,mode,solve(stats,mode,lam,p,mix))
                    vals=torch.cat([score(x,y,model.core.decode(z,x)) for x,y,z,_ in development])
                    assert vals.isfinite().all()
                    entry=dict(mode=mode,reg=lam,luma_weight=p,mix=mix,psnr=float(vals.double().mean()),
                               delta=float((vals-baseline).double().mean()),wins=int((vals>baseline).sum()))
                    records.append(entry)
                    if not winning or entry['psnr']>winning['psnr']:
                        winning=entry
                        print('best',winning,flush=True)
    install(model,winning['mode'],solve(stats,winning['mode'],winning['reg'],winning['luma_weight'],winning['mix']))
    out=folder/'initial.pt'
    export_lite(model,out,source_sha=rec['sha'],source=rec['name'],calibration=digest(folder/'training.json'),
                fit=winning,train='DIV2K train tiles only')
    check=load_lite(out)
    assert not list(check.buffers())
    assert len(check.core.feats)==6 and count(check)==PARAMS
    assert len({p.untyped_storage().data_ptr() for p in check.parameters()})==len(list(check.parameters()))
    assert sum(t.untyped_storage().nbytes() for t in check.parameters())==PARAMS*4
    assert all(torch.equal(check.core.state_dict()[k],tensor)
               for k,tensor in source.core.state_dict().items() if k.startswith(('to_feat.','feats.')))
    images=[]
    for x,y,z,_ in development:
        assert torch.equal(check(x),model(x))
        assert torch.equal(check(x),project(x,check.core(x)))
        images.extend(score(x,y,check.core(x)).tolist())
    assert abs(float(np.mean(images))-winning['psnr'])<1.e-7
    with torch.enable_grad():
        grads=check_gradients(check)
    for shape in [(1,3,45,73),(1,3,65,64)]:
        x=torch.rand(shape)
        sr=check(x)
        assert tuple(sr.shape)==(1,3,shape[2]*4,shape[3]*4) and torch.equal(sr,model(x))
    write_rows(folder/'trials.csv',records)
    write_rows(folder/'crops.csv',[dict(id=data['positions'][a.fit+j][1],full=float(baseline[j]),
                                       lite=v,delta=v-float(baseline[j])) for j,v in enumerate(images)])
    report=dict(source=rec['name'],source_sha=rec['sha'],source_selected=rec['name']==selection['selection']['6']['name'],
                search_complete=selection['complete'],nfit=a.fit,ndevelopment=a.check,
                device='cpu',threads=torch.get_num_threads(),trunk=TRUNK,head=PARAMS-TRUNK,params=PARAMS,
                rgb=True,changed_trunk_params=0,reference=float(baseline.double().mean()),winning=winning,
                candidate_count=len(records),sha=digest(out),weights_bytes=out.stat().st_size,
                reload_exact=True,gradient_check=grads,elapsed=time.monotonic()-t0,
                data='DIV2K train 0001–0800. One 64x64 LR crop per image. Separate calibration and development images, both disjoint from the upstream trunk calibration and selection sets. Y-PSNR on quantized RGB, 8 HR pixel crop.',
                code_sha=digest(Path(__file__)),model_code_sha=digest(Path(__file__).with_name('x4_litehead.py')))
    atomic_json(folder/'report.json',report)
    if a.publish:
        import shutil
        result=LITE_ROOT/'initial.pt'
        if result.exists() and digest(result)!=report['sha']:
            raise FileExistsError('Existing initial.pt is immutable. Use the named subfolder for this alternative.')
        shutil.copyfile(out,result)
        assert digest(result)==report['sha']
        atomic_json(LITE_ROOT/'report.json',report)
    print('verified',out,report['sha'],report['params'],report['winning'],'seconds',round(report['elapsed'],1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',type=int,default=128)
    p.add_argument('--check',type=int,default=32)
    p.add_argument('--publish',action='store_true')
    p.add_argument('--source')
    fit(p.parse_args())
