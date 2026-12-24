"""Standalone CUDA tests of fixed-length FP32 attention. No held-out test access."""
import argparse
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn import functional as F
import x4_sub200_cuda as module
from x4_sub200_hybrid import Fast,load
from x4_sub200 import ROOT,setup,check
from x4_sub200_tune import reference_fast
from x4_four_eval import tr,stamp
from x4_compact_speed import bench,latency

SOURCE=Path(__file__).with_name('x4_sub200_dense16.cu')

@contextmanager
def source():
    previous=module.SOURCE
    module.SOURCE=SOURCE
    try:yield
    finally:module.SOURCE=previous

class ShapeAttention:
    def __init__(self,base,opt,config):
        self.base=base
        self.opt=opt
        self.config=config
    def __call__(self,key,threads,*args,**kw):
        if key=='win64' and args[-1] in self.config:
            x,y,length,n=args
            assert length%n==0 and x.numel()==3*length*24 and y.numel()==length*24
            assert threads==length//64*256 and not kw
            assert x.dtype==y.dtype==torch.float32 and n in (128,256)
            return self.opt('special_'+str(n)+'_'+self.config[n],threads,x,y,length)
        return self.base(key,threads,*args,**kw)

@torch.inference_mode()
def run(a):
    setup()
    torch.manual_seed(56809)
    dev=torch.device('cuda',0)
    base=module.kernels(dev)
    with source():opt=module.Kernels(dev)
    rows=[]
    configs={}
    labels=['8_64','16_64','8_128','16_128']
    rng=np.random.default_rng(714247)
    for n in [128,256]:
        choices={'base':base,**{key:ShapeAttention(base,opt,{n:key}) for key in labels}}
        for count,scale in [(1,6.),(7,1.),(61440//n,1.5),(139264//n,1.)]:
            x=torch.randn(3,count,1,n,24,device=dev)*scale
            q,k,v=x.unbind()
            correct=F.scaled_dot_product_attention(q,k,v,scale=30.**(-.5))
            def test(cu):
                y=torch.empty_like(q)
                cu('win64',count*(n//64)*256,x,y,n*count,n)
                return y
            measures={}
            for key,cu in choices.items():
                y=test(cu)
                diff=y-correct
                rms=float(diff.square().mean().sqrt())
                peak=float(diff.abs().max())
                assert rms<.0001 and peak<.002,(n,key,rms,peak)
                assert torch.equal(y,test(cu))
                measures[key]=dict(n=n,count=count,mode=key,rms=rms,peak=peak,ms=[],speed=0.)
            if count>=20:
                for i in range(a.rounds):
                    for key in rng.permutation(list(choices.keys())):
                        ms=bench(lambda:test(choices[key]),inner=12,rounds=1)['ms']
                        measures[key]['ms'].append(ms)
                for key,value in measures.items():
                    value['speed']=100.*(np.median(measures['base']['ms'])/np.median(value['ms'])-1.)
                    value['ms']=float(np.median(value['ms']))
                print(stamp(),n,count,[(q,round(v['speed'],2)) for q,v in measures.items()],flush=True)
            else:
                for row in measures.values():row['ms']=None
            rows.extend(measures.values())
        scores={mode:np.mean([q['speed'] for q in rows if q['n']==n and q['ms'] and q['mode']==mode]) for mode in labels}
        configs[n]=max(scores,key=scores.get)
    tr.write_rows(ROOT/(a.name+'.csv'),rows)
    fast=ShapeAttention(base,opt,configs)
    from x4_sub200_routes_fast import RoutedFast
    class Trial(RoutedFast):
        def local_branch(self,cu,*params):return super().local_branch(fast,*params)
    results=[]
    for model in a.models:
        net=load(ROOT/model,'cuda')
        assert 'routes' in net.spec and check(net)<200000
        original=Fast(net)
        candidate=Trial(net)
        outputs=[]
        for h,w in [(65,83),(180,320),(270,480)]:
            x=torch.rand(1,h,w,3,device=dev).movedim(-1,1)
            old=original(x)
            new=candidate(x)
            delta=float((old-new).square().mean().sqrt())
            assert torch.equal(new,candidate(x)) and delta<.01
            outputs.append(dict(h=h,w=w,rms=delta))
        data=latency(dict(parent=reference_fast(),base=original,special=candidate),[(180,320),(270,480)],a.rounds)
        results.append(dict(weight=model,sha=tr.digest(ROOT/model),timings=data,changes=outputs))
        for dims,metrics in data.items():
            print(model,dims,'vs CUDA parent %',[(k,round(100*(metrics['parent']['ms']/v['ms']-1),3)) for k,v in metrics.items()],flush=True)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(source=tr.digest(SOURCE),modes=configs,checks=rows,results=results))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('models',nargs='+')
    ap.add_argument('--rounds',type=int,default=11)
    ap.add_argument('--compile-only',action='store_true')
    a=ap.parse_args()
    assert a.name.isidentifier()
    if a.compile_only:
        with source():print('compiled bytes',len(module.compile_ptx('86')))
    else:run(a)
