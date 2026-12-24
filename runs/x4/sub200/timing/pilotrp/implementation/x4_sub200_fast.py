"""Single-image FP32 inference, with fused CUST and MEDA execution on CUDA.

This is an alternative evaluation of the same structured, dense checkpoint.
No override of PyTorch operators and no trained values in the layout caches.
"""
from functools import lru_cache
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from x4_sub200_cuda import kernels
from x4_sub200 import CenterConv,check
from cust_windows import axis

@lru_cache(maxsize=6)
def layout(h,w,device):
    # Reflection padding is performed by index only. Only interior pixels
    # have an inverse, so reflected copies never write real output positions.
    n=h*w
    assert 32<h and 32<w and n<10_000_000
    a=np.arange(n,dtype=np.int32).reshape(h,w)
    pad=((0,(-h)%64),(0,(-w)%64))
    def sort(t):
        u,v=t.shape
        return t.reshape(u//64,8,8,v//64,8,8).transpose(0,3,1,4,2,5).ravel()
    extend=sort(np.pad(a,pad,mode='reflect'))
    undo=sort(np.pad(a,pad,constant_values=-1))
    assert np.array_equal(np.sort(undo[undo>=0]),np.arange(n))
    return torch.from_numpy(extend).to(device),torch.from_numpy(undo).to(device)

@lru_cache(maxsize=24)
def geometry(h,w,p,device,overlap=2):
    i,a=axis(h,p-overlap,p)
    j,b=axis(w,p-overlap,p)
    src=(i[:,None,:,None]*w+j[None,:,None,:]).ravel()
    order=src.argsort(kind='stable')
    counts=np.bincount(src,minlength=h*w)
    assert counts.min()>0
    starts=counts.cumsum()-counts
    take=np.full((h*w,counts.max()),-1,dtype=np.int32)
    for k in range(counts.max()):
        pick=counts>k
        take[pick,k]=order[starts[pick]+k]
    scale=(a[:,None]*b[None,:]).ravel()
    return tuple(torch.from_numpy(v).to(device) for v in (src.astype(np.int32),take,scale))

def project(x,layer):
    # On these thin FP32 matrices a plain GEMM followed by broadcast bias
    # is substantially faster than CUDA addmm on the same values.
    y=F.linear(x,layer.weight.flatten(1))
    if layer.bias is not None:y.add_(layer.bias)
    return y

def shape(x,h,w):
    return x.view(1,h,w,-1).permute(0,3,1,2)

def plain(x):
    return x.movedim(1,-1).reshape(-1,x.shape[1]).contiguous()

def tiled(cu,z,layer,h,w,side):
    c=z.shape[1]
    assert layer.weight.shape==(c,1,side,side) and layer.bias is None
    threads=((h+7)//8)*((w+7)//8)*((c+15)//16)*256
    out=torch.empty_like(z)
    cu('tiled'+str(side),threads,z,layer.weight,out,h,w,c)
    return out

class Fast(nn.Module):
    def __init__(self,net,exact_assign=False):
        super().__init__()
        self.net=net
        self.exact=exact_assign
        assert net.spec['group']==8 and net.spec['flank'] in [0,8,16]
        assert net.spec['windows']==[b.patch_size for b in net.core.feats]
        assert check(net)==check(self)
        for b in net.core.feats:
            assert b.cust.attn.window_size==8 and b.cust.attn.group_size==8
            assert b.cust.attn.qvg.weight.shape==(89,29)
            assert b.meda.attn.extra.weight.shape==(24,6)
            assert b.meda.attn.expand.weight.shape==(6,24)
            assert b.meda.attn.qkv.weight.shape==(78,29)
            assert isinstance(b.meda.lth,nn.Identity) or b.meda.lth.gate_gen[0].weight.shape==(7,60,1,1)
            assert all(branch.norm2.norm.eps==1.e-6 and branch.norm1.norm.eps==1.e-6 for branch in (b.meda,b.cust))
            assert b.cust.attn.scale==b.meda.attn.scale==30**(-.5)
        self.eval()

    def cluster(self,cu,x,b,h,w):
        if b.attn.flank in (0,16):
            from x4_sub200_joint import block
            skip,features,_=block(cu,x,b,h,w,None,self.exact)
            return skip,features
        return self.separate_cluster(cu,x,b,h,w)

    def separate_cluster(self,cu,x,b,h,w):
        n=h*w
        pe=b.pe
        res=x.new_empty((n,30))
        norm=x.new_empty((n,30))
        cu('pos_norm',32*n,x,pe.weight,pe.bias,b.norm1.norm.weight,b.norm1.norm.bias,res,norm,h,w)
        loc,inv=layout(h,w,x.device)
        length=loc.numel()
        if self.exact:
            grouped=norm.index_select(0,loc).view(-1,4096,30)
            means=grouped.view(-1,64,64,30).mean(2)
        else:
            grouped=x.new_empty((length//4096,4096,30))
            means=x.new_empty((length//4096,64,30))
            cu('regroup',256*(length//64),norm,loc,grouped,means,length)
        sim=torch.bmm(grouped,means.transpose(1,2))
        if self.exact:
            labels=sim.argmax(-1)
            ids,index=labels.sort(1)
            ids=ids.int()
        else:
            labels=sim.new_empty(sim.shape[:2],dtype=torch.int32)
            cu('argmax64',32*length,sim,labels,length)
            ids,index=labels.sort(1)
        del sim
        packed=x.new_empty((length,29))
        where=ids.new_empty((length,))
        cu('pack_sorted',32*length,grouped,index,inv,packed,where,length)
        qvg=project(packed,b.attn.qvg)
        y=x.new_empty((length,30))
        cu('cana'+str(b.attn.flank),256*(length//64),packed,qvg,ids,y,length)
        z=project(y,b.attn.proj)
        skip=x.new_empty((n,30))
        f=x.new_empty((n,29))
        cu('cluster_res',32*length,res,z,where,skip,f,length)
        return skip,f

    def ffn(self,cu,skip,z,layer,h,w):
        if layer.fc1.out_features in (48,60):
            from x4_sub200_joint import feed_forward
            return feed_forward(cu,skip,z,layer,h,w)
        v=F.gelu(project(z,layer.fc1))
        t=tiled(cu,v,layer.dwconv.depthwise_conv,h,w,5)
        return skip+project(t,layer.fc2)

    def refine(self,cu,x,b,h,w):
        m=b.lth
        n=h*w
        if isinstance(m,nn.Identity):
            norm=x.new_empty((n,29))
            cu('norm_only',32*n,x,norm,n)
            return x,norm
        d2=x.new_empty(((h//2)*(w//2),30))
        d4=x.new_empty(((h//4)*(w//4),30))
        cu('pool2',d2.numel(),x,d2,h,w)
        cu('pool2',d4.numel(),d2,d4,h//2,w//2)
        err=torch.empty_like(x)
        gate=x.new_empty((n,))
        a,t=m.gate_gen[0],m.gate_gen[2]
        cu('errors',32*n,x,d2,d4,a.weight,a.bias,t.weight,t.bias,err,gate,h,w)
        f=torch.empty_like(err)
        cu('refine',err.numel(),err,m.error_refiner[0].weight,f,h,w)
        z=project(f,m.error_refiner[2])
        res=torch.empty_like(z)
        norm=x.new_empty((n,29))
        cu('gate_norm',32*n,x,z,gate,res,norm,n)
        return res,norm

    def windows(self,cu,res,z,b,h,w,p):
        a=b.attn
        # K/V biases are structurally zero. Pack only activation parameters,
        # constructing the 108-row affine operation from the trained weights.
        weight=torch.cat((a.qkv.weight,a.gate.weight))
        bias=torch.cat((a.qkv.bias,a.qkv.bias.new_zeros(48),a.gate.bias))
        u=F.linear(z,weight).add_(bias)
        src,take,scale=geometry(h,w,p,z.device,getattr(b,'overlap',2))
        length=src.numel()
        qkv=z.new_empty((3,length//(p*p),1,p*p,24))
        position=z.new_empty((length,30))
        cu('patch_pack',32*length,u,src,a.extra.weight,a.pe.weight,a.pe.bias,qkv,position,length,p)
        rows=48 if p in (14,15,18) else 64
        y=torch.empty_like(qkv[0])
        groups=length//(p*p)
        if p*p==256:
            from x4_sub200_joint import windows
            windows(cu,qkv,y,length,p*p)
        else:cu('win'+str(rows),groups*((p*p+rows-1)//rows)*256,qkv,y,length,p*p)
        out=torch.empty_like(res)
        skip=torch.empty_like(res)
        cu('patch_merge',32*h*w,y,position,a.expand.weight,take,scale,u,res,out,skip,h*w,take.shape[1])
        att=project(out,a.proj)
        shortcut=torch.empty_like(res)
        u=torch.empty_like(z)
        cu('add_norm',32*h*w,skip,att,shortcut,u,h*w)
        return shortcut,u

    def middle(self,x,layer,h,w):
        if isinstance(layer,CenterConv):
            v=project(x,layer.reduce)
            z=tiled(kernels(x.device),v,layer.space,h,w,3)
            return project(x,layer.center)+project(z,layer.mix)
        if isinstance(layer,nn.Conv2d):return plain(layer(shape(x,h,w)))
        v=project(x,layer[0])
        z=layer[1](shape(v,h,w))
        return project(plain(z),layer[2])

    def block(self,cu,x,b,h,w):
        skip,f=self.cluster(cu,x,b.cust,h,w)
        y=self.ffn(cu,skip,f,b.cust.ffn,h,w)
        res,norm=self.refine(cu,y,b.meda,h,w)
        skip,f=self.windows(cu,res,norm,b.meda,h,w,b.patch_size)
        y=self.ffn(cu,skip,f,b.meda.ffn,h,w)
        return x+self.middle(y,b.mid_conv,h,w)

    def decode(self,core,features):
        return core.head(features)

    @torch.no_grad()
    def forward(self,x):
        assert x.ndim==4 and x.shape[:2]==(1,3) and x.dtype==torch.float32
        assert x.is_cuda and x.device.index==torch.cuda.current_device()
        assert not torch.is_autocast_enabled()
        h,w=x.shape[-2:]
        assert 32<h and 32<w and h*w<10_000_000
        cu=kernels(x.device)
        core=self.net.core
        first=plain(core.to_feat(x))
        y=first
        for b in core.feats:
            y=self.block(cu,y,b,h,w)
        sr=self.decode(core,shape(first+y,h,w).contiguous())+F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)
        back=F.interpolate(sr.clamp(0,1),scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
        return sr+F.interpolate((x-back).clamp(-.5/255.,.5/255.),scale_factor=4.,mode='bicubic',align_corners=False)
