"""Inference-only reuse of MEDA linear projections on pixels that lie in multiple windows."""
import types
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from cust_windows import axis,indices


@lru_cache(maxsize=12)
@torch.inference_mode(False)
def residual_gain(h,w,p,device):
    # The original on-grid and final shifted patches can sometimes cover a pixel
    # three times. Preserve its exact sum of weights, even if that is not one.
    def one(n):
        idx,scale=axis(n,p-2,p)
        return np.bincount(idx.ravel(),minlength=n)*scale
    a,b=one(h),one(w)
    if (a==1.).all() and (b==1.).all():return None
    return torch.as_tensor(a[:,None]*b[None,:],device=device,dtype=torch.float32).reshape(1,h*w,1)


def take_row(x,which):
    if x.shape[0]==1:return x[0].index_select(0,which)[None]
    return x.index_select(1,which)


def window_forward(self,x,ps):
    b,c,h,w=x.shape
    step=ps-2
    src,nh,nw,first,more,scale=indices(h,w,step,ps,x.device)
    a=self.attn
    seq=self.lth(x).flatten(2).transpose(1,2)
    norm=self.norm1(seq)
    # Feature transforms commute with gathering identical pixels into overlapping patches.
    qkv=take_row(a.qkv(norm),src).reshape(b*nh*nw,ps*ps,-1)
    thin=hasattr(a,'rank_q')
    if hasattr(a,'split_features'):channel,q,k,v=a.split_features(qkv)
    elif thin:channel,q,k,v=qkv.split([c,a.rank_q,a.rank_q,a.rank_v],dim=-1)
    else:
        q,k,v=qkv.chunk(3,-1)
        channel=q
    pos=a.pe(channel.transpose(1,2).reshape(-1,c,ps,ps)).flatten(2).transpose(1,2)
    if self.stream_attn:
        # CUDA memory-efficient attention requires an aligned row stride.
        # Splitting a projection with 70 or 78 output channels breaks this.
        def aligned(t):
            pad=(-t.shape[-1])%4
            return (F.pad(t,(0,pad)) if pad else t.contiguous())[:,None]
        y=F.scaled_dot_product_attention(aligned(q),aligned(k),aligned(v),scale=a.scale)[:,0,:,:v.shape[-1]]
    else:
        y=((q@k.transpose(-1,-2))*a.scale).softmax(-1)@v
    if hasattr(a,'restore_values'):y=a.restore_values(y)
    elif thin:y=a.expand(y)
    win=(y+pos).reshape(b,-1,c)
    merged=take_row(win,first)
    for where,idx in more:
        if b==1:merged[0].index_add_(0,where,win[0].index_select(0,idx))
        else:merged.index_add_(1,where,win.index_select(1,idx))
    # The pointwise sigmoid/GELU gate depends only on norm. The final affine
    # projection is bias free. Both may follow the weighted sum over windows.
    weight=residual_gain(h,w,ps,x.device)
    skip=seq if weight is None else seq*weight.to(seq.dtype)
    gate=a.act(a.gate(norm))*scale.reshape(1,h*w,1).to(seq.dtype)
    x=skip+a.proj(merged*gate)
    x=self.ffn(self.norm2(x),(h,w))+x
    return x.transpose(1,2).reshape(b,c,h,w)


def sharing(core,method):
    assert method in ('regular','reuse','stream')
    for block in core.feats:
        m=block.meda
        assert m.attn.proj.bias is None
        if method=='regular':
            if 'forward' in vars(m):del m.forward
            continue
        m.stream_attn=method=='stream'
        m.forward=types.MethodType(window_forward,m)
    return core
