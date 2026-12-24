"""Independent six/seven-block CUST ×4 networks with original per-layer windows."""
from pathlib import Path
import torch
from torch import nn
from x4_compact import count, setup
from x4_cust_ref import CUSTNet
from x4_compact_fast import JointAttention, Centered, Consistency
from x4_compact_basis import BasisAttention
from x4_compact_affine import reduce_local
from x4_compact_share import sharing

DEPTH_ROOT=Path(__file__).resolve().parents[1]/'runs/x4/depth_alt'
FORMAT='cust-depth-alt-x4-v1'
SOURCE_WINDOWS=(20,22,24,26,20,22,24,26)


def param_count(depth):
    assert depth in (6,7)
    return 66693+28665*depth


def windows_for(keep):
    assert len(keep) in (6,7) and list(keep)==sorted(set(keep))
    assert all(type(i) is int and 1<=i<=8 for i in keep)
    return tuple(SOURCE_WINDOWS[i-1] for i in keep)


def build(keep):
    """Build only the independent stages needed at inference."""
    sizes=windows_for(keep)
    core=CUSTNet(dim=30,upscaling_factor=4,patch_size=sizes,window_size=8,group_size=8)
    for b in core.feats:
        b.cust.attn=JointAttention(b.cust.attn,packed=False)
        b.cust.attn.qvg=nn.Linear(29,89)
        b.cust.attn.flank=16
        for part in (b.cust,b.meda):
            part.norm2.norm=nn.LayerNorm(30,eps=part.norm2.norm.eps,elementwise_affine=False)
            part.ffn.fc1=Centered()
            part.ffn.dwconv.depthwise_conv.register_parameter('bias',None)
        b.meda.attn=BasisAttention(b.meda.attn,24)
        reduce_local(b.meda,False)
    assert count(core)==sum(t.numel() for t in core.state_dict().values())==param_count(len(keep))
    assert len(core.feats)==len(keep) and all(count(b)==28665 for b in core.feats)
    return Consistency(sharing(core,'stream')).eval()


def from_eight(parent,keep):
    assert count(parent)==296013
    assert tuple(b.patch_size for b in parent.core.feats)==SOURCE_WINDOWS
    net=build(keep)
    src=parent.core.state_dict()
    state={}
    for key in net.core.state_dict():
        src_key=key
        if key.startswith('feats.'):
            _,idx,suffix=key.split('.',2)
            src_key=f'feats.{keep[int(idx)]-1}.{suffix}'
        state[key]=src[src_key]
    net.core.load_state_dict(state,strict=True)
    return net


def export(net,path,keep,**info):
    sizes=windows_for(keep)
    assert isinstance(net,Consistency) and not list(net.buffers())
    assert sizes==tuple(b.patch_size for b in net.core.feats)
    state={k:t.detach().to('cpu',dtype=torch.float32,copy=True) for k,t in net.core.state_dict().items()}
    n=param_count(len(keep))
    assert count(net)==sum(t.numel() for t in state.values())==n
    assert all(torch.isfinite(t).all() for t in state.values())
    obj=dict(format=FORMAT,keep=list(keep),windows=list(sizes),params=state,count=n,info=info)
    path=Path(path)
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)


def load_depth(path,device='cpu'):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert obj['format']==FORMAT and obj['count']==param_count(len(obj['keep']))
    assert tuple(obj['windows'])==windows_for(obj['keep'])
    assert sum(t.numel() for t in obj['params'].values())==obj['count']
    assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in obj['params'].values())
    net=build(obj['keep'])
    net.core.load_state_dict(obj['params'],strict=True)
    return net.to(device).eval()


if __name__=='__main__':
    import argparse
    from x4_compact import restore
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('source')
    p.add_argument('dest')
    p.add_argument('--device',default='cpu',choices=['cuda','cpu'])
    a=p.parse_args()
    restore(a.model,a.source,a.dest,a.device,loader=load_depth)
