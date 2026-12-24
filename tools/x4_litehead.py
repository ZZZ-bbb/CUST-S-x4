"""Six CUST stages with an independently trained compact RGB subpixel head.

The inference graph is a native six-block trunk followed by one LR 3x3
projection, channelwise PReLU, a 1x1 RGB subpixel projection, PixelShuffle(4)
and the original bounded consistency correction. Only the first two layers
of the depth source core are retained. There are no original upsampling
weights, hidden tensors, or teacher parameters in the exported model.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from x4_compact import count,setup
from x4_compact_fast import Consistency
from x4_depth_model import build as depth_build, windows_for


LITE_ROOT=Path(__file__).resolve().parents[1]/'runs/x4/litehead'
FORMAT='cust-six-litehead-v1'
TRUNK=28665*6+840
RANK=26
PARAMS=TRUNK+(9*30+1+1+48)*RANK+48
assert PARAMS==181198 and PARAMS<181353


def skip_rgb(x,mode):
    assert mode in ('bilinear','bicubic')
    return F.interpolate(x,scale_factor=4.,mode=mode,align_corners=False)


class LiteCore(nn.Module):
    def __init__(self,trunk,keep,mode):
        super().__init__()
        assert len(keep)==6 and tuple(b.patch_size for b in trunk.feats)==windows_for(keep)
        assert mode in ('bilinear','bicubic')
        self.keep=tuple(keep)
        self.mode=mode
        self.to_feat=trunk.to_feat
        self.feats=trunk.feats
        assert count(self)==TRUNK
        self.head=nn.Sequential(nn.Conv2d(30,RANK,3,padding=1),
                                nn.PReLU(RANK,init=1.),
                                nn.Conv2d(RANK,48,1),nn.PixelShuffle(4))
        assert count(self)==PARAMS

    def encode(self,x):
        z=self.to_feat(x)
        return self.feats(z)+z

    def decode(self,z,x):
        return self.head(z)+skip_rgb(x,self.mode)

    def forward(self,x):
        return self.decode(self.encode(x),x)


def build_lite(keep,mode='bilinear'):
    """Construct the retained trunk and a fresh rank-26 subpixel head."""
    net=Consistency(LiteCore(depth_build(keep).core,keep,mode)).eval()
    assert not list(net.buffers())
    assert count(net)==sum(v.numel() for v in net.state_dict().values())==PARAMS
    return net


def export_lite(net,path,**info):
    """Serialize only independent, densely stored FP32 parameters."""
    path=Path(path)
    assert isinstance(net,Consistency) and isinstance(net.core,LiteCore)
    assert not list(net.buffers()) and count(net)==PARAMS
    keep=list(net.core.keep)
    sizes=[b.patch_size for b in net.core.feats]
    assert tuple(sizes)==windows_for(keep) and len(sizes)==6
    w={k:v.detach().to('cpu',dtype=torch.float32,copy=True).contiguous()
       for k,v in net.core.state_dict().items()}
    assert sum(t.numel() for t in w.values())==PARAMS
    assert all(t.isfinite().all() for t in w.values())
    data=dict(format=FORMAT,keep=keep,windows=sizes,mode=net.core.mode,rank=RANK,
              params=w,count=PARAMS,info=info)
    tmp=path.with_suffix('.partial')
    torch.save(data,tmp)
    tmp.replace(path)


def load_lite(path,device='cpu'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    assert data['format']==FORMAT and data['count']==PARAMS and data['rank']==RANK
    assert tuple(data['windows'])==windows_for(data['keep'])
    w=data['params']
    assert sum(t.numel() for t in w.values())==PARAMS
    assert all(t.dtype==torch.float32 and t.isfinite().all() for t in w.values())
    model=build_lite(data['keep'],data['mode'])
    model.core.load_state_dict(w,strict=True)
    return model.to(device).eval()


if __name__=='__main__':
    import argparse
    from x4_compact import restore
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('destination')
    p.add_argument('--model',default=LITE_ROOT/'initial.pt')
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    a=p.parse_args()
    restore(a.model,a.source,a.destination,a.device,loader=load_lite)
