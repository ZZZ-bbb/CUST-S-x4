"""Deployable bilinear reparameterization of CUST-Small x4.

Use load_deploy(path,device). The model does
not use either teacher, a second checkpoint, or a reconstruction ensemble.
"""
import argparse
import copy
import math
import types
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from x4_compact import base_net, compact, count, load, OUT, PATCHES, setup, restore
from x4_cust_ref import CUSTAttention
from x4_compact_basis import BasisAttention,basis_size,attach_basis

DEPLOY_SIZE=298893
VERSION='cust-bilinear-x4-v2'
THIN_VERSION='cust-bilinear-x4-v3'
BASIS_VERSION='cust-bilinear-x4-v4'


class FactorAttention(nn.Module):
    """Full-resolution queries with learned, thin dot products and thin value mixing."""
    def __init__(self,base,rank_q,rank_v):
        super().__init__()
        self.rank_q=rank_q
        self.rank_v=rank_v
        self.scale=base.scale
        self.gate=base.gate
        self.act=base.act
        self.pe=base.pe
        self.proj=base.proj
        self.qkv=nn.Linear(30,30+2*rank_q+rank_v,bias=False).to(base.qkv.weight)
        self.expand=nn.Linear(rank_v,30,bias=False).to(base.qkv.weight)
    def forward(self,x):
        b,n,c=x.shape
        side=math.isqrt(n)
        h,q,k,v=self.qkv(x).split([30,self.rank_q,self.rank_q,self.rank_v],-1)
        pe=self.pe(h.transpose(1,2).reshape(b,c,side,side)).flatten(2).transpose(1,2)
        z=((q@k.transpose(-1,-2))*self.scale).softmax(-1)@v
        return self.proj((self.expand(z)+pe)*self.act(self.gate(x)))


def attach_factors(core,ranks):
    assert len(ranks)==len(core.feats)
    for b,(rq,rv) in zip(core.feats,ranks):
        assert 1<=rq<=30 and 1<=rv<=30
        b.meda.attn=FactorAttention(b.meda.attn,rq,rv)
    assert count(core)==size(ranks)
    return core


def size(ranks):
    return DEPLOY_SIZE+sum(60*(rq+rv-30) for rq,rv in ranks)


def ranks_of(net):
    if not isinstance(net.feats[0].meda.attn,(FactorAttention,BasisAttention)):return None
    return [[b.meda.attn.rank_q,b.meda.attn.rank_v] for b in net.feats]


class Centered(nn.Linear):
    def __init__(self):
        super().__init__(29,60)
    def forward(self,x):
        return F.linear(x[..., :29],self.weight,self.bias)


def local_attention(self,x):
    b,n,c=x.shape
    w=math.isqrt(n)
    q,k,v=self.qkv(x).chunk(3,-1)
    gate=self.act(self.gate(x))
    pos=self.pe(q.transpose(1,2).reshape(b,c,w,w)).flatten(2).transpose(1,2)
    # Inference uses one head. Avoid a 3-D call which may dispatch to a math fallback.
    out=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],scale=self.scale).squeeze(1)
    return self.proj((out+pos)*gate)


class JointAttention(CUSTAttention):
    """Single-head bilinear affinity plus packed value and gate."""
    def __init__(self,old,packed=True):
        nn.Module.__init__(self)
        self.window_size=old.window_size
        self.group_size=old.group_size
        self.scale=old.scale
        self.proj=old.proj
        self.act=old.act
        self.qvg=nn.Linear(30,90).to(old.to_q.weight)
        if packed:
            self.qvg.weight.copy_(torch.cat([t.weight for t in (old.to_q,old.to_v,old.gate_proj)]))
            self.qvg.bias.copy_(torch.cat([t.bias for t in (old.to_q,old.to_v,old.gate_proj)]))
        self.use_sdpa=False

    def cana(self,x_grouped,sim):
        b,ng,gs,ws,c=x_grouped.shape
        n=b*ng
        assign=sim.argmax(dim=-1).reshape(n,gs*ws)
        index=torch.argsort(assign,dim=1)
        take=index.unsqueeze(-1).expand(-1,-1,c)
        sorted_x=torch.gather(x_grouped.reshape(n,gs*ws,c),1,take)
        ids=torch.gather(assign,1,index)
        cs=self.window_size**2
        nc=gs*ws//cs
        flank=getattr(self,'flank',cs//2)
        span=cs+2*flank
        dim=self.qvg.in_features
        features=sorted_x if dim==c else sorted_x[...,:dim]
        q,v,g=self.qvg(features).split((dim,c,c),-1)
        q=q.reshape(n,nc,cs,dim)
        # Each token contributes to two overlapping neighborhoods. Project V once.
        k=F.pad(features,(0,0,flank,flank)).unfold(1,span,cs).transpose(-1,-2)
        v=F.pad(v,(0,0,flank,flank)).unfold(1,span,cs).transpose(-1,-2)
        kv_id=F.pad(ids,(flank,flank),value=-1).unfold(1,span,cs)
        keep=ids.reshape(n,nc,cs,1)==kv_id.unsqueeze(-2)
        if self.use_sdpa:
            z=F.scaled_dot_product_attention(q,k,v,attn_mask=keep,scale=self.scale)
        else:
            a=(q @ k.transpose(-2,-1))*self.scale
            z=a.masked_fill_(~keep,-10000.).softmax(dim=-1) @ v
        z=self.proj(z.reshape(n,gs*ws,c)*self.act(g))
        # Permutation inverse via scatter. Each output index occurs exactly once.
        return torch.empty_like(z).scatter_(1,take,z).reshape(b,ng,gs,ws,c)


def mode(net,style):
    assert style in ['packed','local','sdpa']
    for b in net.feats:
        b.cust.attn.use_sdpa=(style=='sdpa')
        layer=b.meda.attn
        if style in ['sdpa','local']:
            layer.forward=types.MethodType(local_attention,layer)
        elif 'forward' in vars(layer):
            del layer.forward
    return net


@torch.no_grad()
def deploy(net,style='packed',offset=0,group=10,convert=True):
    for b,ps in zip(net.feats,PATCHES):
        b.patch_size=ps+offset
        b.cust.attn=JointAttention(b.cust.attn,convert)
        b.cust.attn.group_size=group
        for mod in (b.cust.ffn,b.meda.ffn):
            # Each DW bias is added just before the affine output projection.
            dw=mod.dwconv.depthwise_conv
            if convert:
                mod.fc2.bias.copy_(mod.fc2.bias.double()+mod.fc2.weight.double() @ dw.bias.double())
            dw.register_parameter('bias',None)
            lin=Centered().to(mod.fc1.weight)
            if convert:
                lin.load_state_dict(mod.fc1.state_dict())
            mod.fc1=lin
    assert count(net)==sum(v.numel() for v in net.state_dict().values())==DEPLOY_SIZE
    return mode(net,style).eval()


class Consistency(nn.Module):
    """One bounded back-projection step for 8-bit, bicubic downsampling."""
    def __init__(self,core):
        super().__init__()
        self.core=core

    def forward(self,x):
        sr=self.core(x)
        back=F.interpolate(sr.clamp(0,1),scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
        residual=(x-back).clamp(-.5/255.,.5/255.)
        return sr+F.interpolate(residual,scale_factor=4.,mode='bicubic',align_corners=False)


def load_deploy(path,device='cpu'):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert obj['format'] in (VERSION,THIN_VERSION,BASIS_VERSION)
    assert (obj['format']!=VERSION)==('ranks' in obj)
    assert sum(t.numel() for t in obj['params'].values())==obj['count']<300000
    net=deploy(compact(base_net(),False),obj['style'],obj['offset'],obj['group'],False)
    if 'ranks' in obj:
        assert obj['style']=='packed'
        if obj['format']==BASIS_VERSION:attach_basis(net,obj['ranks'])
        else:attach_factors(net,obj['ranks'])
    if obj.get('reduction'):
        from x4_compact_affine import affine
        affine(net,obj['reduction'],False)
    assert count(net)==obj['count']
    if 'sizes' in obj:
        assert len(obj['sizes'])==8 and all(type(n) is int and 3<=n<=40 for n in obj['sizes'])
        for block,n in zip(net.feats,obj['sizes']):block.patch_size=n
    if 'flank' in obj:
        assert type(obj['flank']) is int and 0<=obj['flank']<=64
        for block in net.feats:block.cust.attn.flank=obj['flank']
    net.load_state_dict(obj['params'],strict=True)
    if obj.get('reuse'):
        from x4_compact_share import sharing
        sharing(net,obj['reuse'])
    if obj.get('half_code_correction',False):net=Consistency(net)
    return net.to(device).eval()
