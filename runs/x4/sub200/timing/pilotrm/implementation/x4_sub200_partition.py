"""Partition only the dot-product attention inside a local window.

The convolutional position encoding still crosses the partition boundaries,
and every input pixel is a query, a key and a value exactly once per window.
The single-image CUDA implementation reuses the FP32 attention kernel with
a shorter token sequence. The layout depends only on shape, never on images.
"""
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from cust_windows import indices
from x4_compact_share import take_row
from x4_sub200_fast import geometry,project

PARTS=('full','row2','col2','row4','col4','check2','pair2','cell2','line2','lane2','grid4','quad4','pair4','band4')

def offset(p,part):
    if not part.startswith('shift_'):return None
    _,y,x=part.split('_')
    y,x=int(y),int(x)
    assert 0<=y<p and 0<=x<p
    return y,x

def stride(length,p,overlap,off):
    assert length>=p and overlap in (0,1) and 0<=off<p
    end=length-p
    # Use two real border windows instead of mixing unrelated opposite edges.
    starts=[0,end]
    if length>2*p:starts.extend(range(off,end,p-overlap))
    coord=np.array(sorted(set(starts)))[:,None]+np.arange(p)
    counts=np.bincount(coord.ravel(),minlength=length)
    assert counts.min()==1 and counts.max()<=2
    return coord,(1./counts).astype(np.float32)

@lru_cache(maxsize=32)
@torch.inference_mode(False)
def shifted(h,w,p,overlap,part,device):
    y,x=offset(p,part)
    iy,sy=stride(h,p,overlap,y)
    ix,sx=stride(w,p,overlap,x)
    src=(iy[:,None,:,None]*w+ix[None,:,None,:]).ravel()
    order=np.argsort(src,kind='stable')
    counts=np.bincount(src,minlength=h*w)
    first=counts.cumsum()-counts
    take=np.full((h*w,counts.max()),-1,dtype=np.int32)
    def to(q):return torch.as_tensor(q,device=device)
    more=[]
    for j in range(counts.max()):
        pos=np.flatnonzero(counts>j)
        values=order[first[pos]+j]
        take[pos,j]=values
        if j:more.append((to(pos),to(values)))
    scale=to(sy[:,None]*sx[None,:])
    native=(to(src),len(iy),len(ix),to(order[first]),more,scale)
    fused=(to(src.astype(np.int32)),to(take),scale.flatten())
    return native,fused

@lru_cache(maxsize=128)
def ordering(p,part):
    if offset(p,part) is not None:part='full'
    assert part in PARTS and p>=8
    count=1 if part=='full' else int(part[-1])
    assert p%count==0
    y,x=np.indices((p,p))
    span=p//count
    if part in ('row2','row4','full'):label=y//span
    elif part in ('col2','col4'):label=x//span
    elif part=='check2':label=(x+y)%2
    elif part=='pair2':label=((x//2)+(y//2))%2
    elif part=='cell2':label=((x//4)+(y//4))%2
    elif part=='line2':label=y%2
    elif part=='lane2':label=x%2
    elif part=='grid4':label=(x%2)+2*(y%2)
    elif part=='quad4':label=2*(y//(p//2))+(x//(p//2))
    elif part=='pair4':label=(x//2)%2+2*((y//2)%2)
    elif part=='band4':label=(x//4)%2+2*((y//4)%2)
    else:raise ValueError(part)
    assert np.all(np.bincount(label.ravel())==p*p//count)
    order=np.argsort(label.ravel(),kind='stable')
    return count,order,np.argsort(order)

@lru_cache(maxsize=128)
@torch.inference_mode(False)
def permutation(p,part,device):
    n,idx,inv=ordering(p,part)
    if part.startswith('row') or n==1:return n,None,None
    return n,torch.tensor(idx,dtype=torch.long,device=device),torch.tensor(inv,dtype=torch.long,device=device)

def local(self,x,p):
    b,c,h,w=x.shape
    n,idx,inv=permutation(p,self.partition,x.device)
    if offset(p,self.partition) is not None:
        src,nh,nw,first,more,scale=shifted(h,w,p,self.overlap,self.partition,x.device)[0]
    else:src,nh,nw,first,more,scale=indices(h,w,p-self.overlap,p,x.device)
    seq=self.lth(x).flatten(2).transpose(1,2)
    a=self.attn
    norm=self.norm1(seq)
    qkv=take_row(a.qkv(norm),src).reshape(b*nh*nw,p*p,-1)
    channel,q,k,v=a.split_features(qkv)
    pos=a.pe(channel.transpose(1,2).reshape(-1,c,p,p)).flatten(2).transpose(1,2)
    def group(t):
        if idx is not None:t=t.index_select(1,idx)
        return t.contiguous().view(-1,1,p*p//n,24)
    y=F.scaled_dot_product_attention(group(q),group(k),group(v),scale=a.scale).reshape(-1,p*p,24)
    if inv is not None:y=y.index_select(1,inv)
    win=(a.restore_values(y)+pos).reshape(b,-1,c)
    merged=take_row(win,first)
    for where,other in more:
        if b==1:merged[0].index_add_(0,where,win[0].index_select(0,other))
        else:merged.index_add_(1,where,win.index_select(1,other))
    z=seq+a.proj(merged*(a.act(a.gate(norm))*scale.reshape(1,h*w,1)))
    return (self.ffn(self.norm2(z),(h,w))+z).transpose(1,2).reshape(b,c,h,w)

@lru_cache(maxsize=20)
@torch.inference_mode(False)
def column_layout(h,w,p,device,overlap):
    src,take,scale=geometry(h,w,p,device,overlap)
    # Group consecutive columns by transposing each window and the depthwise
    # positional kernel together. Precompute inverse positions for overlap-add.
    rev=torch.arange(len(src),device=device,dtype=torch.int32).view(-1,p,p).transpose(1,2).reshape(-1)
    order=rev.long()
    return src.index_select(0,order),torch.where(take<0,-1,rev[take.long()]),scale

def windows(cu,res,z,b,h,w,p):
    a=b.attn
    weights=torch.cat((a.qkv.weight,a.gate.weight))
    bias=torch.cat((a.qkv.bias,a.qkv.bias.new_zeros(48),a.gate.bias))
    u=F.linear(z,weights).add_(bias)
    count,idx,inv=permutation(p,b.partition,z.device)
    pe=a.pe.weight
    if offset(p,b.partition) is not None:
        src,take,scale=shifted(h,w,p,b.overlap,b.partition,z.device)[1]
    elif b.partition.startswith('col'):
        src,take,scale=column_layout(h,w,p,z.device,b.overlap)
        pe=pe.transpose(-2,-1).contiguous()
        idx=inv=None
    else:src,take,scale=geometry(h,w,p,z.device,b.overlap)
    length=src.numel()
    qkv=z.new_empty((3,length//(p*p),p*p,24))
    position=z.new_empty((length,30))
    cu('patch_pack',32*length,u,src,a.extra.weight,pe,a.pe.bias,qkv,position,length,p)
    if idx is not None:qkv=qkv.index_select(2,idx)
    y=torch.empty_like(qkv[0])
    size=p*p//count
    rows=64
    groups=length//size
    cu('win64',groups*((size+rows-1)//rows)*256,qkv,y,length,size)
    if inv is not None:y=y.index_select(1,inv)
    out=torch.empty_like(res)
    skip=torch.empty_like(res)
    cu('patch_merge',32*h*w,y,position,a.expand.weight,take,scale,u,res,out,skip,h*w,take.shape[1])
    shortcut=torch.empty_like(res)
    norm=torch.empty_like(z)
    cu('add_norm',32*h*w,skip,project(out,a.proj),shortcut,norm,h*w)
    return shortcut,norm
