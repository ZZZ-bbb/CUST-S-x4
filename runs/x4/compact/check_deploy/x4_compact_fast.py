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

DEPLOY_SIZE=298893
VERSION='cust-bilinear-x4-v2'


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
        q,v,g=self.qvg(sorted_x).chunk(3,-1)
        q=q.reshape(n,nc,cs,c)
        # Each token contributes to two overlapping neighborhoods. Project V once.
        k=F.pad(sorted_x,(0,0,cs//2,cs//2)).unfold(1,cs*2,cs).transpose(-1,-2)
        v=F.pad(v,(0,0,cs//2,cs//2)).unfold(1,cs*2,cs).transpose(-1,-2)
        kv_id=F.pad(ids,(cs//2,cs//2),value=-1).unfold(1,cs*2,cs)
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


def load_deploy(path,device='cpu'):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert obj['format']==VERSION and obj['count']==DEPLOY_SIZE
    net=deploy(compact(base_net(),False),obj['style'],obj['offset'],obj['group'],False)
    net.load_state_dict(obj['params'],strict=True)
    return net.to(device).eval()
