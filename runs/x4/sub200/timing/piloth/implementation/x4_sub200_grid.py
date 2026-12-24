"""Interleaved local attention. The positional branch still sees the entire dense window."""
from functools import lru_cache
import math,types
import torch
from torch.nn import functional as F
from cust_windows import indices
from x4_compact_share import take_row,residual_gain

@lru_cache(maxsize=48)
@torch.inference_mode(False)
def grid_order(side,k,device):
    assert side%2==0 and k in (2,4,5,6)
    raw=torch.arange(side*side)
    y,x=raw//side,raw%side
    if k==2:group=(x+y)%2
    if k==4:group=2*(y%2)+(x%2)
    if k==5:group=2*(y%2)+((x+y//2)%2)
    if k==6:group=2*((y+x//2)%2)+((x+y//2)%2)
    order=group.argsort(stable=True)
    inv=order.argsort()
    m=2 if k==2 else 4
    assert torch.equal(group[order],torch.arange(m).repeat_interleave(side*side//m))
    return order.to(device),inv.to(device),m

def forward(self,x,p):
    n,c,h,w=x.shape
    overlap=getattr(self,'overlap',2)
    src,nh,nw,first,more,scale=indices(h,w,p-overlap,p,x.device)
    seq=self.lth(x).flatten(2).transpose(1,2)
    att=self.attn
    norm=self.norm1(seq)
    qkv=take_row(att.qkv(norm),src).reshape(n*nh*nw,p*p,-1)
    channel,q,k,v=att.split_features(qkv)
    pos=att.pe(channel.transpose(1,2).reshape(-1,c,p,p)).flatten(2).transpose(1,2)
    take,undo,m=grid_order(p,self.grid,x.device)
    def grouped(z):return z.index_select(1,take).view(-1,1,p*p//m,24)
    y=F.scaled_dot_product_attention(grouped(q),grouped(k),grouped(v),scale=att.scale)
    y=y.reshape(-1,p*p,24).index_select(1,undo)
    win=(att.restore_values(y)+pos).reshape(n,-1,c)
    merged=take_row(win,first)
    for where,idx in more:
        if n==1:merged[0].index_add_(0,where,win[0].index_select(0,idx))
        else:merged.index_add_(1,where,win.index_select(1,idx))
    r=residual_gain(h,w,p,x.device) if overlap==2 else None
    skip=seq if r is None else seq*r.to(seq.dtype)
    z=skip+att.proj(merged*(att.act(att.gate(norm))*scale.reshape(1,h*w,1)))
    return (self.ffn(self.norm2(z),(h,w))+z).transpose(1,2).reshape(n,c,h,w)

def install(net,grids):
    assert len(grids)==len(net.core.feats)
    for layer,k in zip(net.core.feats,grids):
        if k==1:continue
        assert layer.patch_size%2==0 and k in (2,4,5,6)
        m=layer.meda
        m.grid=int(k)
        m.forward=types.MethodType(forward,m)
    return net
