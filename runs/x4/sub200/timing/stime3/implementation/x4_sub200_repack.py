"""Compare equivalent inference-only layouts without reading any test images."""
import argparse,copy,types
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
from x4_sub200 import setup,ROOT,CenterConv,check
from x4_sub200_hybrid import load,Fast
from x4_sub200_fast import kernels,plain
from x4_compact_affine import PositionAndFeatures
from x4_four_eval import tr,teacher,stamp
from x4_compact_speed import bench,latency

def separate_bias(self,z):
    if self.in_features==29 and z.shape[-1]==30:z=z[...,:29]
    assert self.in_features==z.shape[-1]
    out=F.linear(z,self.weight)
    if self.bias is not None:out.add_(self.bias)
    return out

def partial(self,z):
    out=F.linear(z,self.weight)
    out[...,:30].add_(self.bias)
    return out

def full(self,z):
    v=self.reduce.weight.flatten(1)[:,:,None]*self.space.weight.flatten(1)[:,None,:]
    weight=(self.mix.weight.flatten(1)@v.flatten(1)).reshape(30,30,3,3)
    weight[:,:,1,1].add_(self.center.weight.flatten(1))
    return F.conv2d(z,weight,self.center.bias,padding=1)

def native(net,mode):
    m=copy.deepcopy(net)
    for layer in m.modules():
        if 'b' in mode:
            if isinstance(layer,nn.Linear) and layer.bias is not None:
                layer.forward=types.MethodType(separate_bias,layer)
            elif isinstance(layer,PositionAndFeatures):
                layer.forward=types.MethodType(partial,layer)
        if 't' in mode and isinstance(layer,CenterConv):
            layer.forward=types.MethodType(full,layer)
    assert check(m)==check(net)
    return m

@lru_cache(maxsize=8)
def start(length,device):
    return torch.arange(length//4096,dtype=torch.long,device=device)[:,None]*4096

def packed_method(mode):
    def regroup(self,cu,norm,h,w):
        ids,rows,where=self.original(cu,norm,h,w)
        if mode=='packed':
            # The standard pack_sorted operation uses offsets relative to
            # the current group. Compose the two maps just once per anchor.
            offsets=(rows.view(-1,4096)-start(rows.numel(),rows.device)).flatten()
            rows=rows,offsets
        return ids,rows,where
    def block(self,cu,x,b,h,w,path):
        from x4_sub200_fast import project
        n=h*w
        res=x.new_empty((n,30))
        norm=x.new_empty((n,30))
        pe=b.pe
        cu('pos_norm',32*n,x,pe.weight,pe.bias,b.norm1.norm.weight,b.norm1.norm.bias,res,norm,h,w)
        if path is None:path=self.regroup(cu,norm,h,w)
        ids,rows,where=path
        length=where.numel()
        if mode=='packed':
            src,index=rows
            packed=norm.new_empty((length,29))
            spare=torch.empty_like(where)
            cu('pack_sorted',32*length,norm,index,src,packed,spare,length)
        elif mode=='slice':packed=norm[:,:29].index_select(0,rows)
        elif mode=='select':packed=norm[:,:29].contiguous().index_select(0,rows)
        else:raise NotImplementedError(mode)
        qvg=project(packed,b.attn.qvg)
        y=x.new_empty((length,30))
        cu('cana0',256*(length//64),packed,qvg,ids,y,length)
        z=project(y,b.attn.proj)
        skip=x.new_empty((n,30))
        f=x.new_empty((n,29))
        cu('cluster_res',32*length,res,z,where,skip,f,length)
        return self.ffn(cu,skip,f,b.ffn,h,w),path
    return regroup,block

def alternative(base,mode):
    trial=Fast(base)
    trial.original=trial.regroup
    regroup,block=packed_method(mode)
    trial.regroup=types.MethodType(regroup,trial)
    trial.routed=types.MethodType(block,trial)
    return trial

@torch.no_grad()
def run(a):
    setup()
    torch.manual_seed(765104)
    shape=[(180,320),(270,480)]
    rows=[]
    for key in a.models:
        src=load(ROOT/key,'cuda')
        assert 'routes' in src.spec
        for task in ('packed','torch') if not a.only else [a.only]:
            if task=='packed':
                baseline=Fast(src)
                table={'standard':baseline,**{mode:alternative(src,mode) for mode in ('slice','select','packed')}}
            else:
                baseline=src
                parent=teacher('cuda')
                table={'standard':baseline,'parent':parent,'parent_opt':native(parent,'b'),
                       **{mode:native(src,mode) for mode in ('b','t','bt')}}
            for h,w in [(65,81),*shape]:
                x=torch.rand(1,h,w,3,device='cuda').permute(0,3,1,2)
                expected=baseline(x)
                if task=='torch':original=parent(x)
                for label,m in table.items():
                    target=original if label.startswith('parent') else expected
                    result=m(x)
                    delta=float((target-result).square().mean().sqrt())
                    assert delta<.01 if task=='torch' else delta==0.,(task,label,h,w,delta)
            timed=latency(table,shape,a.rounds)
            for size,d in timed.items():
                for label,r in d.items():
                    ms=r['ms']
                    row=dict(file=key,task=task,size=size,label=label,ms=ms,fps=1000./ms,gain=100*(d['standard']['ms']/ms-1),
                        parent=None if task=='packed' else 100*(d['parent']['ms']/ms-1),
                        parent_opt=None if task=='packed' else 100*(d['parent_opt']['ms']/ms-1))
                    rows.append(row)
                print(stamp(),key,task,size,[(q['label'],round(q['gain'],2)) for q in rows[-len(d):]],flush=True)
                tr.write_rows(ROOT/(a.name+'.csv'),rows)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(sha={k:tr.digest(ROOT/k) for k in a.models},rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--only',choices=['packed','torch'])
    p.add_argument('--rounds',type=int,default=7)
    args=p.parse_args()
    assert args.name.isidentifier()
    run(args)
