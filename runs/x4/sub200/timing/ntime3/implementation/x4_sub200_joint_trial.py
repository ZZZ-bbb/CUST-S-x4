"""Check fused 0/16-halo projection on both networks. No test images are read."""
import argparse,types
from pathlib import Path
import numpy as np
import torch
import x4_sub200_joint as j
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import load,Fast
from x4_sub200_routes_fast import RoutedFast
from x4_sub200_fast import kernels,project
from x4_sub200_tune import reference_fast
from x4_four_eval import tr,stamp
from x4_compact_speed import latency

def cluster(self,cu,x,b,h,w):
    z,f,_=j.block(cu,x,b,h,w,None,self.exact)
    return z,f

def routed(self,cu,x,b,h,w,path):
    skip,f,path=j.block(cu,x,b,h,w,path,self.exact)
    return self.ffn(cu,skip,f,b.ffn,h,w),path

def local(self,cu,*rest):
    def wrapped(name,num,*args,**kw):
        if name=='win64':return j.windows(cu,*args)
        return cu(name,num,*args,**kw)
    return self.old_local(wrapped,*rest)

def optimized(raw,spatial=False):
    raw.cluster=types.MethodType(cluster,raw)
    if isinstance(raw,RoutedFast):
        raw.routed=types.MethodType(routed,raw)
        if spatial:
            raw.old_local=raw.local_branch
            raw.local_branch=types.MethodType(local,raw)
    return raw

def same(a,b):
    return all(torch.equal(q,t) for q,t in zip(a,b))

def original(cu,norm,res,attn,path):
    ids,rows,where=path
    n=rows.numel()
    packed=norm.index_select(0,rows)[:,:29].contiguous()
    qvg=project(packed,attn.qvg)
    y=norm.new_empty((n,30))
    cu('cana'+str(attn.flank),256*(n//64),packed,qvg,ids,y,n)
    z=project(y,attn.proj)
    skip=torch.empty_like(norm)
    values=norm.new_empty((len(norm),29))
    cu('cluster_res',32*n,res,z,where,skip,values,n)
    return skip,values

@torch.inference_mode()
def run(a):
    setup()
    torch.manual_seed(42567)
    device=torch.device('cuda',0)
    cu=kernels(device)
    checks=[]
    examples=[]
    models=dict(parent=reference_fast(),parent_opt=optimized(reference_fast()))
    parent_net=models['parent'].net
    q=load(ROOT/a.quality,'cuda')
    models.update(quality=Fast(q),quality_opt=optimized(Fast(q)))
    for path in a.models:
        tag=path.split('/')[0]
        net=load(ROOT/path,'cuda')
        models.update({tag:Fast(net),tag+'_opt':optimized(Fast(net)),tag+'_both':optimized(Fast(net),True)})
    for tag,model in models.items():
        if tag.endswith(('_opt','_both')):continue
        second=models[tag+'_opt']
        assert check(model)==check(second)
        for i,(h,w) in enumerate([(33,33),(63,64),(64,64),(65,65),(127,144),(180,320),(270,480)]):
            norm=torch.randn(h*w,30,device=device)
            res=torch.randn_like(norm)
            ids,rows,where=j.regroup(cu,norm,h,w,False)
            assert torch.equal(where[where>=0].sort().values,torch.arange(h*w,device=device,dtype=torch.int32))
            assert 0<=int(rows.min()) and int(rows.max())<h*w
            b=model.net.core.feats[i%len(model.net.core.feats)].cust
            if not hasattr(b,'attn'):b=model.net.core.feats[0].cust
            for case,key in [('input',ids),('single',torch.zeros_like(ids)),('one_per_pixel',torch.arange(ids.numel(),device=device,dtype=torch.int32))]:
                path=key,rows,where
                goal=original(cu,norm,res,b.attn,path)
                result=j.apply(norm,res,b.attn,path)
                peak=max(float((v-u).abs().max()) for u,v in zip(goal,result))
                checks.append(dict(model=tag,h=h,w=w,halo=b.attn.flank,case=case,peak=peak))
                assert same(result,goal),checks[-1]
            rgb=torch.rand(1,h,w,3,device=device).movedim(-1,1)
            goal=model(rgb)
            other=second(rgb)
            assert torch.equal(goal,other),(tag,h,w,float((goal-other).abs().max()))
            row=dict(tag=tag,h=h,w=w,projection_peak=0.)
            if tag+'_both' in models:
                runner=models[tag+'_both']
                changed=runner(rgb)
                assert torch.equal(changed,runner(rgb))
                d=float((goal-changed).square().mean().sqrt())
                assert d<.01,(tag,h,w,d)
                row.update(special_window_rms=d)
            examples.append(row)
        print(stamp(),tag,'passed',flush=True)
    stats=latency(models,[(180,320),(270,480)],a.rounds)
    for size,table in stats.items():
        print(size,'gain vs opt parent %',[(k,round(100*(table['parent_opt']['ms']/v['ms']-1),2)) for k,v in table.items()],flush=True)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(checks=checks,examples=examples,times=stats,rounds=a.rounds,models={f:tr.digest(ROOT/f) for f in [a.quality,*a.models]},
        source=tr.digest(j.SOURCE),wrapper=tr.digest(j.SOURCE.with_suffix('.py')),script=tr.digest(Path(__file__))))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--quality',default='b2/ema_041000.pt')
    p.add_argument('--rounds',type=int,default=9)
    a=p.parse_args()
    assert a.name.isidentifier()
    run(a)
