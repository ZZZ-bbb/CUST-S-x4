"""Check sorted projection, cluster attention and inverse scatter, then time whole models."""
import argparse
from pathlib import Path
import numpy as np
import torch
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import load
from x4_sub200_fast import kernels,project
from x4_sub200_routes_fast import RoutedFast,gather_channels,group_offsets
from x4_sub200_fused_route import FusedRoutes,extension,apply,SOURCE
from x4_sub200_tune import reference_fast
from x4_four_eval import tr,stamp
from x4_compact_speed import bench,latency

def unfused(cu,norm,res,attn,path):
    ids,rows,where=path
    length=rows.numel()
    offsets=rows.view(-1,4096)-group_offsets(length,rows.device)
    packed=gather_channels(cu,norm,rows,offsets.flatten())
    qvg=project(packed,attn.qvg)
    y=norm.new_empty((length,30))
    cu('cana0',256*(length//64),packed,qvg,ids,y,length)
    z=project(y,attn.proj)
    skip=torch.empty_like(norm)
    f=norm.new_empty((norm.shape[0],29))
    cu('cluster_res',32*length,res,z,where,skip,f,length)
    return skip,f

def delta(a,b):
    d=a-b
    return dict(rms=float(d.square().mean().sqrt()),peak=float(d.abs().max()),
        relative=float((d.square().mean()/(a.square().mean()+1.e-10)).sqrt()))

@torch.no_grad()
def run(a):
    setup()
    torch.manual_seed(387369)
    dev=torch.device('cuda',0)
    code=extension(dev)
    cu=kernels(dev)
    tests=[]
    examples=[]
    speeds=[]
    for path in a.models:
        net=load(ROOT/path,'cuda')
        base=RoutedFast(net)
        modes=['attn','all']
        student={k:FusedRoutes(net,kind=k) for k in modes}
        assert all(check(b)==check(net) for b in student.values())
        assert base.repeated
        for i,(h,w) in enumerate([(34,35),(64,64),(92,105),(180,320),(270,480)]):
            n=h*w
            b=net.core.feats[sorted(base.repeated)[i%len(base.repeated)]-1].cust
            norm=torch.randn(n,30,device=dev)
            res=torch.randn_like(norm)
            route=base.regroup(cu,norm,h,w)
            ids,rows,where=route
            assert torch.equal(where[where>=0].sort().values,torch.arange(n,device=dev,dtype=torch.int32))
            assert 0<=int(rows.min())<=int(rows.max())<n
            for case,key in [('natural',ids),('one',torch.zeros_like(ids)),('identity',torch.arange(ids.numel(),device=dev,dtype=torch.int32))]:
                r=key,rows,where
                def raw():return unfused(cu,norm,res,b.attn,r)
                expected=raw()
                for kind in modes:
                    def fast():return apply(code,cu,kind,norm,res,b.attn,r)
                    out=fast()
                    assert all(torch.equal(q,p) for q,p in zip(out,fast()))
                    for tag,ref,val in zip(('projected','norm'),expected,out):
                        d=delta(ref,val)
                        tests.append(dict(model=path,h=h,w=w,case=case,kind=kind,tag=tag,**d))
                        assert d['relative']<2.e-5 and d['rms']<3.e-5 and d['peak']<.002,(path,h,w,kind,d)
                    if case=='natural' and h>=180:
                        t0=bench(raw,14,a.rounds)['ms']
                        t1=bench(fast,14,a.rounds)['ms']
                        print(stamp(),kind,h,w,'original',round(t0,5),'fused',round(t1,5),'reduction %',round(100*(1-t1/t0),2),flush=True)
            x=torch.rand(1,h,w,3,device=dev).movedim(-1,1)
            goal=base(x)
            for kind,model in student.items():
                result=model(x)
                assert torch.equal(result,model(x))
                d=delta(goal,result)
                assert d['rms']<.01,(path,h,w,kind,d)
                examples.append(dict(model=path,h=h,w=w,kind=kind,**d))
        metrics=latency(dict(parent=reference_fast(),base=base,**student),[(180,320),(270,480)],a.rounds)
        for size,items in metrics.items():
            print(path,size,'vs matched %',[(k,round(100*(items['parent']['ms']/q['ms']-1),3)) for k,q in items.items()],flush=True)
        speeds.append(dict(model=path,sha=tr.digest(ROOT/path),metrics=metrics))
    print('checks',len(tests),'peak',max(t['peak'] for t in tests),'rms',max(t['rms'] for t in tests),flush=True)
    tr.write_rows(ROOT/(a.name+'.csv'),tests)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(source=tr.digest(SOURCE),wrapper=tr.digest(SOURCE.with_name('x4_sub200_fused_route.py')),
        records=examples,checks=tests,speeds=speeds))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--rounds',type=int,default=11)
    a=p.parse_args()
    assert a.name.isidentifier()
    run(a)
