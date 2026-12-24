"""Structured compact CUST, RGB x4. The serialized state contains dense factors only."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from x4_compact import setup,count,base_net,compact
from x4_compact_fast import Consistency,deploy
from x4_compact_basis import attach_basis
from x4_compact_affine import affine
from x4_compact_share import sharing

ROOT=Path(__file__).resolve().parents[1]/'runs/x4/sub200'
VERSION='cust-sub200-1'
BASE_WINDOWS=[20,22,24,26]*2

def head(spec):
    """Two explicit pixel shuffles with a low-rank convolution at LR."""
    rank,c1,c2=spec
    return nn.Sequential(nn.Conv2d(30,rank,3,padding=1,bias=False),
        nn.Conv2d(rank,4*c1,1),nn.PixelShuffle(2),nn.LeakyReLU(.1),
        nn.Conv2d(c1,4*c2,3,padding=1),nn.PixelShuffle(2),nn.LeakyReLU(.1),
        nn.Conv2d(c2,3,3,padding=1))

class RGB(nn.Module):
    def __init__(self,stem,blocks,tail):
        super().__init__()
        self.to_feat,self.feats,self.head=stem,blocks,tail
    def encode(self,x):
        z=self.to_feat(x)
        return self.feats(z)+z
    def forward(self,x):
        return self.head(self.encode(x))+F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)

def store(data,path):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(data,tmp)
    tmp.replace(path)

def ffn_resize(branch,width):
    f=branch.ffn
    if width==60:return
    f.fc1.weight=nn.Parameter(f.fc1.weight[:width].detach().clone())
    f.fc1.bias=nn.Parameter(f.fc1.bias[:width].detach().clone())
    f.fc1.out_features=width
    f.dwconv.depthwise_conv=nn.Conv2d(width,width,5,padding=2,groups=width,bias=False)
    f.fc2=nn.Linear(width,30)

class CenterConv(nn.Module):
    """Full-rank center plus a spatial CP branch, evaluated without expanding the kernel."""
    def __init__(self,r):
        super().__init__()
        self.center=nn.Conv2d(30,30,1)
        self.reduce=nn.Conv2d(30,r,1,bias=False)
        self.space=nn.Conv2d(r,r,3,padding=1,groups=r,bias=False)
        self.mix=nn.Conv2d(r,30,1,bias=False)
    def forward(self,x):
        return self.center(x)+self.mix(self.space(self.reduce(x)))

def middle(r1,r2):
    """Tucker factorization evaluated as three small dense convolutions."""
    if (r1,r2)==(30,30):return nn.Conv2d(30,30,3,padding=1)
    return nn.Sequential(nn.Conv2d(30,r1,1,bias=False),nn.Conv2d(r1,r2,3,padding=1,bias=False),nn.Conv2d(r2,30,1))

def settings(depth=8,rank=20,width=42,tail=(36,18,12)):
    return dict(head=list(tail),layers=[[width,width,rank,rank] for _ in range(depth)],
                windows=BASE_WINDOWS[:depth],flank=16,group=8)

def build(spec):
    n=len(spec['layers'])
    assert 1<=n<=8 and n==len(spec['windows'])
    core=deploy(compact(base_net(),False),'packed',0,spec['group'],False)
    attach_basis(core,[(24,24)]*8)
    affine(core,'all',False)
    sharing(core,'stream')
    blocks=core.feats[:n]
    for b,s,p in zip(blocks,spec['layers'],spec['windows']):
        a,c,r,l=s
        ffn_resize(b.cust,a)
        ffn_resize(b.meda,c)
        if spec.get('middle')=='center' and r>30:b.mid_conv=CenterConv(r)
        else:b.mid_conv=middle(r,l)
        b.cust.attn.flank=spec['flank']
        b.patch_size=p
    net=Consistency(RGB(core.to_feat,blocks,head(spec['head']))).eval()
    net.spec=spec
    check(net)
    return net

def check(net):
    n=count(net)
    assert not list(net.buffers())
    assert n==sum(t.numel() for t in net.state_dict().values())
    return n

def export(net,path,**info):
    n=check(net)
    params={k:t.detach().to(dtype=torch.float32,device='cpu',copy=True).contiguous() for k,t in net.state_dict().items()}
    assert all(v.isfinite().all() for v in params.values())
    store(dict(format=VERSION,params=params,count=n,spec=net.spec,info=info),path)

def load(path,device='cpu'):
    h=torch.load(path,map_location='cpu',weights_only=True)
    assert h['format']==VERSION
    net=build(h['spec'])
    assert check(net)==h['count']==sum(t.numel() for t in h['params'].values())
    assert all(t.dtype==torch.float32 and t.isfinite().all() for t in h['params'].values())
    net.load_state_dict(h['params'],strict=True)
    return net.to(device).eval()
