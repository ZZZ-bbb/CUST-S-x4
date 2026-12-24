import torch
from torch import nn
from torch.nn import functional as F

import math

class BasisAttention(nn.Module):
    """The first r components are identity maps in the chosen channel order."""
    def __init__(self,att,rank):
        super().__init__()
        assert 1<=rank<30
        self.rank_q=self.rank_v=rank
        self.scale=att.scale
        self.gate=att.gate
        self.act=att.act
        self.pe=att.pe
        self.proj=att.proj
        self.qkv=nn.Linear(30,30+2*rank,bias=False).to(att.qkv.weight)
        self.extra=nn.Linear(30-rank,rank,bias=False).to(att.qkv.weight)
        self.expand=nn.Linear(rank,30-rank,bias=False).to(att.qkv.weight)

    def split_features(self,features):
        r=self.rank_q
        h,k,v=features.split((30,r,r),-1)
        q=h[...,:r]+self.extra(h[...,r:])
        return h,q,k,v

    def restore_values(self,z):
        return torch.cat([z,self.expand(z)],-1)

    def forward(self,x):
        b,n,c=x.shape
        side=math.isqrt(n)
        h,q,k,v=self.split_features(self.qkv(x))
        pos=self.pe(h.transpose(1,2).reshape(b,30,side,side)).flatten(2).transpose(1,2)
        scores=(q@k.transpose(-1,-2))*self.scale
        z=self.restore_values(scores.softmax(-1)@v)
        return self.proj((z+pos)*self.act(self.gate(x)))
