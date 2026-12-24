"""Remove dimension and scale redundancies at deployment. There are no fitted lookup tables."""
import torch
from torch import nn
from torch.nn import functional as F


class ReducedLayerNorm(nn.LayerNorm):
    def forward(self,x):
        return super().forward(x)[...,:29]


class PositionAndFeatures(nn.Module):
    """Only position channels need a bias. K and V constants were eliminated."""
    def __init__(self,rows):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(rows,29))
        self.bias=nn.Parameter(torch.zeros(30))
    def forward(self,x):
        return F.linear(x,self.weight,F.pad(self.bias,(0,self.weight.shape[0]-30)))


@torch.no_grad()
def reduce_cluster(block,convert):
    a=block.attn
    cur=a.qvg
    assert cur.in_features==30
    out=nn.Linear(29,89).to(cur.weight)
    if convert:
        norm=block.norm1.norm
        g=norm.weight.double()
        beta=norm.bias.double()
        assert g.abs().min()>1e-6
        ratio=g[-1]/g[:-1]
        c=beta[-1]+ratio@beta[:-1]
        # x30 = c - ratio^T x[:29] on this LayerNorm's affine image.
        w=cur.weight.double()
        b=cur.bias.double()+w[:,-1]*c
        w=w[:,:-1]-w[:,-1:]*ratio
        # Dot products need only the first 29 key components. The final term
        # in q^T k is constant across keys and cancels in a rowwise softmax.
        u=w[:29]-ratio[:,None]*w[29:30]
        v=b[:29]-ratio*b[29]
        out.weight.copy_(torch.cat([u,w[30:]]))
        out.bias.copy_(torch.cat([v,b[30:]]))
    a.qvg=out


@torch.no_grad()
def reduce_local(block,convert):
    a=block.attn
    assert hasattr(a,'extra')
    r=a.rank_q
    qkv=a.qkv
    gate=a.gate
    norm=block.norm1.norm
    fused=PositionAndFeatures(30+r*2).to(qkv.weight)
    masked=nn.Linear(29,30).to(gate.weight)
    if convert:
        g=norm.weight.double()
        beta=norm.bias.double()
        w=qkv.weight.double()
        b=w@beta
        coef=w*g
        fused.weight.copy_(coef[:,:-1]-coef[:,-1:])
        fused.bias.copy_(b[:30])
        v=b[30+r:]
        # Attention rows sum to 1. Carry any constant value shift in PE.
        pos_bias=torch.cat((v,a.expand.weight.double()@v))
        a.pe.bias.copy_(a.pe.bias.double()+pos_bias)
        b=gate.bias.double()+gate.weight.double()@beta
        w=gate.weight.double()*g
        masked.weight.copy_(w[:,:-1]-w[:,-1:])
        masked.bias.copy_(b)
        linear=block.lth.error_refiner[-1]
        scale=block.lth.scale.detach().double().reshape(-1)
        linear.weight.copy_(linear.weight.double()*scale[:,None,None,None])
        linear.bias.copy_(linear.bias.double()*scale)
    del block.lth.scale
    block.lth.scale=1.
    block.norm1.norm=ReducedLayerNorm(30,eps=norm.eps,elementwise_affine=False)
    a.qkv=fused
    a.gate=masked


def saved(ranks,method):
    assert method in ['none','all','cluster','local']
    delta=8*120 if method in ('all','cluster') else 0
    if method in ('all','local'):delta+=sum(120+q+v for q,v in ranks)
    return delta


@torch.no_grad()
def affine(net,method,convert=True):
    if method=='none':return net
    assert method in ['all','cluster','local']
    initial=sum(t.numel() for t in net.parameters())
    ranks=[]
    for b in net.feats:
        if method in ('all','cluster'):reduce_cluster(b.cust,convert)
        if method in ('all','local'):
            ranks.append((b.meda.attn.rank_q,b.meda.attn.rank_v))
            reduce_local(b.meda,convert)
    assert sum(t.numel() for t in net.parameters())==initial-saved(ranks,method)
    return net.eval()
