"""Measure the two projections of the FFN in the compact and full networks."""
import argparse,types
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from x4_sub200_fast import project,tiled,kernels
from x4_sub200_tune import reference_fast
import x4_sub200_cuda as module
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import load,Fast
from x4_four_eval import stamp,tr
from x4_compact_speed import bench,latency

SOURCE=Path(__file__).with_name('x4_sub200_ffn.cu')
@lru_cache(maxsize=1)
def compile_test(device):
    saved=module.SOURCE
    module.SOURCE=SOURCE
    try:return module.Kernels(device)
    finally:module.SOURCE=saved

def lift(cu,z,b,h):
    if not h:return F.gelu(project(z,b))
    n=z.size(0)
    c=b.out_features
    assert z.shape[1]==29 and c in (48,60) and h in (64,128,192)
    assert b.weight.shape==(c,29) and b.bias.shape==(c,)
    y=z.new_empty((n,c))
    cu('lift_'+str(c)+'_'+str(h),256*((n+h-1)//h),z,b.weight,b.bias,y,n)
    return y

def reduce(cu,z,b,base,h):
    if not h:return base+project(z,b)
    n,c=z.shape
    assert base.shape==(n,30) and c in (48,60) and h in (32,64,96)
    assert b.weight.shape==(30,c) and b.bias.shape==(30,)
    y=torch.empty_like(base)
    cu('reduce_'+str(c)+'_'+str(h),256*((n+h-1)//h),z,b.weight,b.bias,base,y,n)
    return y

def accelerated(choices):
    def run(self,cu,skip,z,layer,h,w):
        first,second=choices.get(layer.fc1.out_features,(0,0))
        code=compile_test(z.device)
        v=lift(code,z,layer.fc1,first)
        t=tiled(cu,v,layer.dwconv.depthwise_conv,h,w,5)
        return reduce(code,t,layer.fc2,skip,second)
    return run

@torch.inference_mode()
def run(a):
    setup()
    torch.manual_seed(27341)
    device=torch.device('cuda',0)
    code=compile_test(device)
    full=reference_fast()
    net=load(ROOT/a.model,'cuda')
    small=Fast(net)
    records=[]
    choices={}
    rng=np.random.default_rng(436163)
    for runner in (full,small):
        f=runner.net.core.feats[0].cust.ffn
        c=f.fc1.out_features
        if c in choices:continue
        assert c in (48,60)
        best=[]
        for idx,steps in enumerate(((0,64,128,192),(0,32,64,96))):
            label='lift' if not idx else 'reduce'
            for n in (23,59*137,320*180,480*270):
                z=torch.randn(n,29 if not idx else c,device=device)
                base=torch.randn(n,30,device=device)
                def operation(h):
                    return lift(code,z,f.fc1,h) if not idx else reduce(code,z,f.fc2,base,h)
                ref=operation(0)
                stats={}
                for h in steps:
                    act=operation(h)
                    assert torch.equal(act,operation(h))
                    err=(ref-act).abs()
                    rms=float(err.square().mean().sqrt())
                    peak=float(err.max())
                    assert rms<1.e-5 and peak<.0001,(c,n,h,label,rms,peak)
                    stats[h]=dict(n=n,channels=c,block=h,op=label,rms=rms,peak=peak,times=[])
                if n>=320*180:
                    for j in range(a.rounds):
                        for t in rng.permutation(steps):
                            h=int(t)
                            stats[h]['times'].append(bench(lambda:operation(h),22,1)['ms'])
                    for h in steps:stats[h]['ms']=float(np.median(stats[h]['times']))
                    print(stamp(),label,c,n,[(h,round(q['ms'],5)) for h,q in stats.items()],flush=True)
                records.extend(stats.values())
            costs={h:np.mean([q['ms']/q['n'] for q in records if q['channels']==c and q['op']==label and q['block']==h and 'ms' in q]) for h in steps}
            best.append(min(costs,key=costs.get))
        choices[c]=tuple(best)
    print('chosen',choices,flush=True)
    test_full=reference_fast()
    test_small=Fast(net)
    for test in (test_full,test_small):
        test.ffn=types.MethodType(accelerated(choices),test)
    outputs=[]
    for height,width in [(42,43),(64,64),(73,85),(180,320),(270,480)]:
        x=torch.rand(1,height,width,3,device=device).movedim(-1,1)
        for base,fast in [(full,test_full),(small,test_small)]:
            assert check(base)==check(fast)
            expected=base(x)
            result=fast(x)
            assert torch.equal(result,fast(x))
            rms=float((expected-result).square().mean().sqrt())
            assert rms<.01
            outputs.append(dict(n=check(base),height=height,width=width,rms=rms))
    stats=latency(dict(parent=full,student=small,parent_new=test_full,student_new=test_small),
        [(180,320),(270,480)],a.rounds)
    for shape,items in stats.items():
        print(shape,'matched gains',[(name,round(100*(items['parent'+name]['ms']/items['student'+name]['ms']-1),3)) for name in ['','_new']],flush=True)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(source=tr.digest(SOURCE),model=a.model,sha=tr.digest(ROOT/a.model),
        choices=choices,timings=stats,outputs=outputs,runs=records))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--rounds',type=int,default=13)
    a=p.parse_args()
    assert a.name.isidentifier()
    run(a)
