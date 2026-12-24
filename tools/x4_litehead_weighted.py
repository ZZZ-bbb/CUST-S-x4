"""Second lite-head initializer with optional localized weighting and PReLU fit.

The six original blocks stay frozen. The head is first solved analytically and
then fitted on a CPU as an equivalent 270 -> 26 -> 48 MLP. Whitening and target
normalization are folded back into the standard head before scoring or export.
All crops belong to training images. No benchmark or DIV2K valid access.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from x4_litehead import LITE_ROOT,TRUNK,PARAMS,RANK,load_lite,export_lite,LiteCore,setup,count,Consistency,skip_rgb
from x4_depth_model import DEPTH_ROOT,load_depth
from x4_litehead_fit import (read,OUT,sample_info,batches,decode_original,score,solve,install,
                              check_gradients,digest,atomic_json,write_rows)


def splits(nfit):
    assert nfit>=128 and nfit%4==0
    # Keep the development images identical to the first pilot.
    data=sample_info(nfit,32)
    ids=data['fit']+data['check']
    order=list(range(128))+list(range(160,nfit+32))+list(range(128,160))
    assert sorted(order)==list(range(nfit+32))
    data['fit']=[ids[i] for i in order[:nfit]]
    data['check']=[ids[i] for i in order[nfit:]]
    data['positions']=[data['positions'][i] for i in order]
    return data


@torch.no_grad()
def extract(net,orig,raw,data):
    nfit=len(data['fit'])
    features=torch.empty((nfit*900,270))
    target=torch.empty((nfit*900,48))
    energy=torch.empty(nfit*900)
    for i,(x,y) in enumerate(batches(raw,data['fit'])):
        z=net.core.encode(x)
        rgb=decode_original(orig.core,z,x)
        lr=skip_rgb(x,'bilinear')
        # Target weights are functions only of the training GT and frozen
        # source. Use the SD of the luminance error averaged within a cell.
        lum=((rgb-y)*y.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
        err=F.avg_pool2d(lum.square(),4)
        indices=slice(i*4*900,(i+1)*4*900)
        def compact(t):
            return t[:,:,2+i%2:62:2,2+(i//2)%2:62:2].permute(0,2,3,1).reshape(-1,t.shape[1])
        features[indices]=compact(F.unfold(z,3,padding=1).reshape(len(z),270,64,64))
        target[indices]=compact(F.pixel_unshuffle(rgb-lr,4))
        energy[indices]=compact(err).flatten()
        if i%8==7:print('training features',(i+1)*4,nfit,flush=True)
    val=[]
    for x,y in batches(raw,data['check']):
        z=net.core.encode(x)
        rgb=decode_original(orig.core,z,x)
        val.append((x,y,z,score(x,y,rgb)))
    return features,target,energy,val


def stats(x,t,w):
    all_sums=torch.zeros(319,319,dtype=torch.float64)
    for i in range(0,len(w),4096):
        z=F.pad(torch.cat((x[i:i+4096],t[i:i+4096]),dim=1).double(),(0,1),value=1.)
        all_sums.addmm_(z.t(),z*w[i:i+4096,None])
    means=all_sums[:-1,-1]/all_sums[-1,-1]
    cov=all_sums[:-1,:-1]/all_sums[-1,-1]-torch.outer(means,means)
    return (cov[:270,:270],F.pad(cov[:270,270:],(0,96)),means[:270],F.pad(means[270:],(0,96)))


def weights(err):
    # Favor accuracy in locally predictable areas without allowing flat
    # images to dominate. The floor is two 8-bit intensity levels.
    patch=err.reshape(-1,900).mean(1,keepdim=True)
    local=err.reshape(-1,900)
    e=(.2*local+.8*patch)+(2/255.)**2
    ratio=e.rsqrt().flatten()
    return (ratio/ratio.mean()).clamp(.12,5.)


def transformed(x,t,cov,mx,my,rank,linear):
    # Use double precision when forming the invertible preconditioner.
    L=torch.linalg.cholesky(cov+torch.eye(270,dtype=cov.dtype)*cov.diag().mean()*.001)
    T=torch.linalg.solve_triangular(L,torch.eye(270,dtype=L.dtype),upper=False).t()
    p,b,q,center=linear
    w=p.flatten(1).t()@q.flatten(1).t()
    scale=.025
    assert (center-my).abs().max()<1.e-7
    u,s,v=torch.linalg.svd(L.t()@w/scale,full_matrices=False)
    layer=nn.Sequential(nn.Linear(270,rank),nn.PReLU(rank,init=1.),nn.Linear(rank,48))
    with torch.no_grad():
        layer[0].weight.copy_((u[:,:rank]*s[:rank].sqrt()).t())
        layer[0].bias.zero_()
        layer[2].weight.copy_((s[:rank,None].sqrt()*v[:rank]).t())
        layer[2].bias.zero_()
    xx=torch.empty_like(x)
    for i in range(0,len(x),4096):
        xx[i:i+4096]=(x[i:i+4096].double()-mx)@T
    yy=(t-my.float())/scale
    def fold(net):
        # Sweep hidden-channel rescalings into PReLU's neighboring
        # projections, retaining the same function and balancing the norms.
        a=T@layer[0].weight.detach().double().t()
        b=layer[0].bias.detach().double()-mx@a
        c=layer[2].weight.detach().double().t()*scale
        d=layer[2].bias.detach().double()*scale+my
        ratio=torch.sqrt(c.norm(dim=1).clamp_min(1.e-8)/a.norm(dim=0).clamp_min(1.e-8))
        first=(a*ratio).t().reshape(rank,30,3,3)
        final=(c/ratio[:,None]).t().reshape(48,rank,1,1)
        install(net,'bilinear',(first,b*ratio,final,d))
        net.core.head[1].weight.copy_(layer[1].weight.detach())
        a0=net.core.head[0]
        a2=net.core.head[2]
        test=F.linear(x[:256],a0.weight.flatten(1),a0.bias)
        pred=F.linear(net.core.head[1](test),a2.weight.flatten(1),a2.bias)
        expected=layer(xx[:256])*scale+my.float()
        error=float((expected-pred).abs().max())
        assert error<1e-5,error
        return error
    return layer,xx,yy,fold


def run(a):
    setup()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t0=time.monotonic()
    pool=read(DEPTH_ROOT/'screen.json')
    rec=pool['selection']['6']
    if a.source:rec=next(q for q in pool['trials'] if q['name']==a.source)
    assert rec['depth']==6 and digest(DEPTH_ROOT/rec['file'])==rec['sha']
    print('source',rec['name'],rec['keep'],pool['complete'],flush=True)
    folder=LITE_ROOT/('weighted_'+rec['name']+'_'+str(a.fit)+'_'+str(a.steps))
    folder.mkdir(parents=True,exist_ok=True)
    data=splits(a.fit)
    atomic_json(folder/'training.json',data)
    base=load_depth(DEPTH_ROOT/rec['file']).requires_grad_(False)
    lite=Consistency(LiteCore(base.core,rec['keep'],'bilinear')).eval().requires_grad_(False)
    assert not any(p.is_cuda for p in lite.parameters())
    previous=[p.detach().clone() for p in base.parameters()]
    raw=np.load(OUT/'div96/pack.npy',mmap_mode='r')
    x,y,e,dev=extract(lite,base,raw,data)
    ref=torch.cat([q[3] for q in dev])
    records=[]
    best={}
    best_values=[]
    @torch.no_grad()
    def compare(method,**settings):
        nonlocal best,best_values
        vals=torch.cat([score(lr,hr,lite.core.decode(z,lr)) for lr,hr,z,_ in dev])
        row=dict(method=method,**settings,psnr=float(vals.double().mean()),
                 delta=float((vals-ref).double().mean()),wins=int((vals>ref).sum()))
        records.append(row)
        print('scored',row,flush=True)
        if not best or best['psnr']<row['psnr']:
            best=row
            best_values=vals.tolist()
            export_lite(lite,folder/'candidate.pt',source=rec['name'],source_sha=rec['sha'],fit=row,
                        train='DIV2K 0001-0800 only',calibration=digest(folder/'training.json'))
    w=weights(e)
    uniform=stats(x,y,torch.ones_like(w))
    install(lite,'bilinear',solve(uniform,'bilinear',.001,4.,0.))
    compare('uniform',reg=.001)
    weighted=stats(x,y,w)
    for lam in (1.e-5,.001):
        linear=solve(weighted,'bilinear',lam,4.,0.)
        install(lite,'bilinear',linear)
        compare('weighted',reg=lam)
    mlp,z,t,fold=transformed(x,y,weighted[0],weighted[2],weighted[3][:48],RANK,linear)
    assert count(mlp)==PARAMS-TRUNK
    g=torch.Generator().manual_seed(225137)
    lum=torch.tensor([.299,.587,.114])[None,:,None]
    opt=torch.optim.Adam(mlp.parameters(),lr=.003)
    points={j for j in (500,2000,a.steps) if j<=a.steps}
    logs=[]
    for j in range(a.steps):
        idx=torch.randint(len(z),(1024,),generator=g)
        inp=z.index_select(0,idx)
        target=t.index_select(0,idx)
        coeff=w.index_select(0,idx)
        lr=.003*(.05+.95*.5*(1+math.cos(math.pi*j/a.steps)))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        err=(mlp(inp)-target).reshape(-1,3,16)
        loss=(coeff*(.35*err.square().mean((1,2))+.65*(err*lum).sum(1).square().mean(1))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(),1.)
        opt.step()
        if j==0 or (j+1)%100==0:
            assert torch.isfinite(loss)
            logs.append(dict(step=j+1,lr=lr,loss=float(loss.detach())))
        if j+1 in points:
            with torch.no_grad():
                err=fold(lite)
                compare('prelu',step=j+1,fold_error=err)
    assert all(torch.equal(before,after) for before,after in zip(previous,base.parameters()))
    loaded=load_lite(folder/'candidate.pt')
    assert len(loaded.core.feats)==6 and count(loaded)==PARAMS
    assert all(torch.equal(loaded.core.state_dict()[k],v) for k,v in base.core.state_dict().items()
               if k.startswith(('feats.','to_feat.')))
    assert not list(loaded.buffers()) and sum(v.numel() for v in loaded.state_dict().values())==PARAMS
    with torch.no_grad():
        check=torch.cat([score(lr,hr,loaded.core(lr)) for lr,hr,_,_ in dev])
        assert check.tolist()==best_values
        for h,ww in ((64,64),(61,73)):
            inp=torch.rand(1,3,h,ww)
            out=loaded(inp)
            assert out.shape==(1,3,h*4,ww*4) and out.isfinite().all()
    gradients=check_gradients(loaded)
    dest=folder/'initial.pt'
    if not dest.exists():(folder/'candidate.pt').replace(dest)
    else:
        old=load_lite(dest)
        assert all(torch.equal(tensor,old.state_dict()[k]) for k,tensor in loaded.state_dict().items())
    if logs:write_rows(folder/'fit.csv',logs)
    write_rows(folder/'crops.csv',[dict(id=data['positions'][a.fit+j][1],full=float(ref[j]),
               lite=v,delta=v-float(ref[j])) for j,v in enumerate(best_values)])
    report=dict(source=rec['name'],source_sha=rec['sha'],search_complete=pool['complete'],nfit=a.fit,
                ndevelopment=len(dev)*4,train_tensors=int(len(x)),head_steps=a.steps,
                device='cpu',threads=torch.get_num_threads(),trunk=TRUNK,params=PARAMS,head=PARAMS-TRUNK,
                reference=float(ref.double().mean()),trials=records,winning=best,head_only=True,
                sha=digest(dest),weights_bytes=dest.stat().st_size,gradient_check=gradients,
                data='DIV2K train only. Same disjoint 32 development samples as the initial lite head. Quantized RGB, Y-PSNR, crop 8 HR px. No test or validation samples.',
                code_sha=digest(Path(__file__)),fit_code_sha=digest(Path(__file__).with_name('x4_litehead_fit.py')),
                elapsed=time.monotonic()-t0)
    atomic_json(folder/'report.json',report)
    print('verified',dest,report['sha'],report['winning'],'seconds',round(report['elapsed'],1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source')
    p.add_argument('--fit',type=int,default=192)
    p.add_argument('--steps',type=int,default=4500)
    run(p.parse_args())
