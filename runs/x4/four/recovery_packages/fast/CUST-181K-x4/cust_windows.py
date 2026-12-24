"""Vectorized patch gather and ordered overlap-add for the local CUST implementation.
Retain the reference border arithmetic including repeated halving on odd sizes.
"""
from functools import lru_cache
import numpy as np
import torch
import x4_cust_ref as ref

def axis(length,step,ps):
    raw=np.arange(0,length+step-ps,step)
    starts=np.minimum(raw,length-ps)
    scale=np.ones(length,np.float32)
    for offset,beg in zip(raw[1:],starts[1:]):
        scale[beg:offset+ps-step]*=.5
    return starts[:,None]+np.arange(ps),scale

@lru_cache(maxsize=12)
@torch.inference_mode(False)
def indices(h,w,step,ps,device):
    a,u=axis(h,step,ps)
    b,v=axis(w,step,ps)
    # Flat patch layout is (row of windows, col of windows, local y, local x).
    src=(a[:,None,:,None]*w+b[None,:,None,:]).ravel()
    order=src.argsort(kind='stable')
    counts=np.bincount(src,minlength=h*w)
    starts=counts.cumsum()-counts
    assert counts.min()>0
    def gpu(x):return torch.as_tensor(x,device=device)
    first=order[starts]
    more=[]
    for depth in range(1,counts.max()):
        where=np.nonzero(counts>depth)[0]
        more.append((gpu(where),gpu(order[starts[where]+depth])))
    return gpu(src),len(a),len(b),gpu(first),more,gpu(u[:,None]*v[None,:])

def divide(x,step,ps):
    b,c,h,w=x.shape
    src,nh,nw,*_=indices(h,w,step,ps,x.device)
    z=x.flatten(2).index_select(2,src).reshape(b,c,nh*nw,ps,ps)
    return z.transpose(1,2).contiguous(),nh,nw

def reverse(z,x,step,ps):
    b,c,h,w=x.shape
    _,_,_,first,more,scale=indices(h,w,step,ps,x.device)
    pieces=z.transpose(1,2).reshape(b,c,-1)
    y=pieces.index_select(2,first)
    for where,take in more:
        y.index_add_(2,where,pieces.index_select(2,take))
    y=y.reshape_as(x)*scale.to(y.dtype)
    if x.is_contiguous(memory_format=torch.channels_last):
        return y.contiguous(memory_format=torch.channels_last)
    return y.contiguous()

def install():
    ref.patch_divide=divide
    ref.patch_reverse=reverse
