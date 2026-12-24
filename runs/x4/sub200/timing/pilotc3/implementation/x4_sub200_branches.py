"""Measure removable sublayers after refitting the block's linear residual on training activations."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import argparse,copy,time
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from x4_four_eval import tr,teacher,stamp,SHA
from x4_sub200 import ROOT,load,setup,count,CenterConv
from x4_sub200_fit import apply,average_gram
from x4_sub200_variants import training_only

def expanded(layer):
    if isinstance(layer,nn.Conv2d):return layer.weight.flatten(1)
    assert isinstance(layer,CenterConv)
    v=layer.reduce.weight.flatten(1)
    k=layer.mix.weight.flatten(1)@((v[:,:,None]*layer.space.weight.flatten(1)[:,None,:]).flatten(1))
    k.view(30,30,9)[:,:,4].add_(layer.center.weight.flatten(1))
    return k

def full_refit(acts,target,prior,penalty=.002):
    gram,mean=average_gram(acts,target)
    x,c=gram[:270,:270],gram[270:,:270]
    magnitude=x.trace()/270
    d=magnitude*penalty
    w=expanded(prior).double()
    y=torch.linalg.solve(x+d*torch.eye(270,dtype=torch.float64), (c+w*d).T).T
    conv=nn.Conv2d(30,30,3,padding=1)
    conv.weight.copy_(y.view_as(conv.weight))
    conv.bias.copy_(mean[270:]-y@mean[:270])
    return conv.eval().requires_grad_(False)

def ffn(z,m):
    b,c,h,w=z.shape
    t=z.flatten(2).transpose(1,2)
    return (t+m.ffn(m.norm2(t),(h,w))).transpose(1,2).reshape_as(z)

def global_ffn(t,b):
    z=t+b.pe(t)
    h,w=z.shape[-2:]
    v=b.ffn(b.norm2(z).flatten(2).transpose(1,2),(h,w))
    return z+v.transpose(1,2).reshape_as(z)

def location(t,b,mode):
    z=b.lth(t)
    h,w=z.shape[-2:]
    u=z.flatten(2).transpose(1,2)
    f=b.norm1(u)
    a=b.attn
    q,k,v=a.qkv(f).split([30,24,24],-1)
    pos=a.pe(q.transpose(1,2).reshape_as(z))
    if mode=='pe':y=pos
    else:
        local=a.restore_values(v).transpose(1,2).reshape_as(z)
        if mode=='self':y=pos+local
        if mode=='pool':y=pos+F.avg_pool2d(local,5,1,2,count_include_pad=False)
    v=u+a.proj(y.flatten(2).transpose(1,2)*a.act(a.gate(f)))
    return (v+b.ffn(b.norm2(v),(h,w))).transpose(1,2).reshape_as(z)

def options(old,x,extended=False):
    m=old.meda
    mid=count(old.mid_conv)
    dense=8130
    c=apply(old.cust,x)
    if extended:
        g=old.cust
        saving=dense-mid-count(g.attn)-count(g.norm1)
        yield 'global_ffn',apply(lambda v:m(global_ffn(v,g),old.patch_size),x),saving
        yield 'positional',apply(lambda v:location(v,m,'pe'),c),dense-mid-48*29-288
        yield 'local_only',apply(lambda v:location(v,m,'self'),c),dense-mid-24*29-144
        yield 'local_pool',apply(lambda v:location(v,m,'pool'),c),dense-mid-24*29-144
        return
    yield 'no_meda',c,dense-mid-count(m)
    yield 'only_cust_ffn2',apply(lambda v:ffn(v,m),c),dense-mid-count(m)+count(m.ffn)
    yield 'no_local_attn',apply(lambda v:ffn(m.lth(v),m),c),dense-mid-count(m)+count(m.ffn)+count(m.lth)
    yield 'no_cust',apply(lambda v:m(v,old.patch_size),x),dense-mid-count(old.cust)
    yield 'linear',x,dense-count(old)

@torch.no_grad()
def run(a):
    setup()
    torch.set_num_threads(a.threads)
    start=time.monotonic()
    base=load(ROOT/a.model).requires_grad_(False)
    fit,n=a.fit,a.n
    low,gt,indices=training_only(n+fit,64,'cpu')
    def metric(sr):
        e=(sr.clamp(0,1)-gt[fit:])[...,12:-12,12:-12]
        return -10*torch.log10((.299*e[:,0]+.587*e[:,1]+.114*e[:,2]).square().mean((1,2)))
    def finish(z,i):
        t=apply(base.core.feats[i+1:],z)
        y=apply(base.core.head,t+first[fit:])
        return y+F.interpolate(low[fit:],scale_factor=4,mode='bilinear',align_corners=False)
    first=apply(base.core.to_feat,low)
    target_score=metric(apply(base.core,low[fit:]))
    x=first
    rows=[]
    tr.atomic_json(ROOT/(a.name+'_sites.json'),dict(model=a.model,sha=tr.digest(ROOT/a.model),train=indices[:fit],check=indices[fit:]))
    for i,old in enumerate(base.core.feats):
        goal=apply(old,x)
        for key,activations,saving in options(old,x,a.extended):
            layer=full_refit(activations[:fit],goal[:fit]-x[:fit],old.mid_conv,a.penalty)
            pred=x[fit:]+apply(layer,activations[fit:])
            residual=(pred-goal[fit:]).square().mean()/goal[fit:].square().mean()
            final=finish(pred,i)
            d=target_score-metric(final)
            r=dict(layer=i+1,action=key,params=count(base)+saving,relative=float(residual.sqrt()),cost=float(d.mean()),
                median=float(d.median()),p90=float(d.quantile(.9)),seconds=round(time.monotonic()-start,1))
            rows.append(r)
            tr.write_rows(ROOT/(a.name+'.csv'),rows)
            print(stamp(),i+1,key,'error',round(r['relative'],5),'dB cost',round(r['cost'],5),'s',r['seconds'],flush=True)
        x=goal

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--fit',type=int,default=88)
    p.add_argument('--n',type=int,default=36)
    p.add_argument('--penalty',type=float,default=.002)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--extended',action='store_true')
    run(p.parse_args())
