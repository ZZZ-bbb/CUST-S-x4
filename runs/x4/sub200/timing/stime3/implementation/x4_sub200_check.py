"""Check fused FP32 operators, boundaries and odd shapes against eager reference."""
import argparse
import math
import torch
from torch.nn import functional as F
import numpy as np
from x4_sub200 import ROOT,setup,check
from x4_sub200_fast import plain,shape,kernels
from x4_sub200_hybrid import load,Fast,Pass,BranchFast
from x4_four_eval import tr,stamp
from x4_sub200_head import bank,sample

@torch.no_grad()
def run(a):
    setup()
    path=ROOT/a.model
    base=load(path,'cuda')
    fast=Fast(base,exact_assign=a.exact)
    cu=kernels(next(base.parameters()).device)
    samples=[]
    stats={}
    def compare(name,actual,expected):
        error=(actual-expected).abs()
        assert torch.isfinite(error).all()
        obs=dict(mean=float(error.mean()),peak=float(error.max()),rms=float(error.square().mean().sqrt()),
                 baseline=float(expected.square().mean().sqrt()))
        if name not in stats or stats[name]['rms']<obs['rms']:stats[name]=obs
        return obs
    for h,w in [(64,64),(75,83),(37,41),(119,138),(180,320),(270,480)]:
        source=torch.rand(1,3,h,w,device='cuda')
        if h==75:source=source.transpose(2,3).contiguous().transpose(2,3)
        x=base.core.to_feat(source)
        blocks=base.core.feats
        for num,b in enumerate(blocks):
            if h>=180 and num>0:break
            if isinstance(fast,BranchFast):
                y=fast.global_branch(cu,plain(x),b.cust,h,w)
            else:
                skip,f=fast.cluster(cu,plain(x),b.cust,h,w)
                y=fast.ffn(cu,skip,f,b.cust.ffn,h,w)
            u=b.cust(x)
            compare('cluster_and_ffn',y,plain(u))
            if not isinstance(b.meda,Pass):
                c,d=fast.refine(cu,plain(u),b.meda,h,w)
                z=b.meda.lth(u)
                compare('lth',c,plain(z))
                compare('normalization',d,F.layer_norm(plain(z),(30,),eps=1e-6)[:,:29])
            if isinstance(fast,BranchFast):
                yy=fast.local_branch(cu,plain(u),b.meda,h,w,b.patch_size)
            else:
                s,f=fast.windows(cu,plain(z),b.meda.norm1(plain(z)).contiguous(),b.meda,h,w,b.patch_size)
                yy=fast.ffn(cu,s,f,b.meda.ffn,h,w)
            expected=b.meda(u,b.patch_size)
            compare('meda',yy,plain(expected))
            compare('middle',fast.middle(plain(expected),b.mid_conv,h,w),plain(b.mid_conv(expected)))
            x=x+b.mid_conv(expected)
        check1=fast(source)
        check2=fast(source)
        assert torch.equal(check1,check2)
        r=compare('total',check1,base(source))
        print(h,w,'RGB',r,flush=True)
        samples.append(dict(h=h,w=w,**r))
    print('component maxima',stats,flush=True)
    raw,info=bank()
    input_ids=list(range(0,3200,100))
    low,high=sample(raw,input_ids)
    deltas=[]
    for x,y in zip(low.split(1),high.split(1)):
        def metric(net):
            sr=net(x).clamp(0,1).mul(255.).round()
            return tr.metrics(y*255,sr)[0]
        deltas.append(float(metric(fast)-metric(base)))
    result=dict(source=a.model,sha=tr.digest(path),params=check(fast),exact_assign=a.exact,
        samples=samples,stats=stats,train_delta=float(np.mean(deltas)),max_train_delta=max(map(abs,deltas)),
        train_cache=info['sha'],index=input_ids,deltas=deltas)
    print('DIV2K train-only differences',result['train_delta'],result['max_train_delta'],flush=True)
    assert stats['lth']['rms']<2.e-5 and stats['meda']['rms']<1.e-4 and stats['middle']['rms']<1.e-5
    assert abs(result['train_delta'])<.01
    tr.atomic_json(ROOT/(a.name+'.json'),result)
    print(stamp(),'Checked',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--exact',action='store_true')
    run(p.parse_args())
