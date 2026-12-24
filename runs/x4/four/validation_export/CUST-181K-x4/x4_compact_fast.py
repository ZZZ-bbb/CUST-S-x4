import torch
from torch import nn
from torch.nn import functional as F

from x4_cust_ref import CUSTAttention

class Centered(nn.Linear):
    def __init__(self):
        super().__init__(29,60)
    def forward(self,x):
        return F.linear(x[..., :29],self.weight,self.bias)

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
