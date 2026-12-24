"""Exactly four 30-channel CUST-MEDA residual blocks for x4 inference.

The inference constructor instantiates only the four retained blocks. No teacher
parameters, predictor, positional target codes or lookup arrays are serialized.
"""
from pathlib import Path

import torch
from torch import nn

from x4_cust_ref import CUSTNet
from x4_compact import count, setup
from x4_compact_fast import JointAttention, Centered, Consistency
from x4_compact_basis import BasisAttention
from x4_compact_affine import reduce_local
from x4_compact_share import sharing

PARAMS = 181353
WINDOWS = (20, 22, 24, 26)
VERSION = 'cust-four-181353-x4-v1'


def build(windows=WINDOWS):
    assert len(windows) == 4 and all(type(p) == int and 4 <= p <= 32 for p in windows)
    core = CUSTNet(dim=30, upscaling_factor=4, patch_size=windows, window_size=8, group_size=8)
    for b in core.feats:
        b.cust.attn = JointAttention(b.cust.attn, packed=False)
        b.cust.attn.qvg = nn.Linear(29, 89)
        b.cust.attn.flank = 16
        for part in (b.cust, b.meda):
            part.norm2.norm = nn.LayerNorm(30, eps=part.norm2.norm.eps, elementwise_affine=False)
            part.ffn.fc1 = Centered()
            part.ffn.dwconv.depthwise_conv.register_parameter('bias', None)
        b.meda.attn = BasisAttention(b.meda.attn, 24)
        reduce_local(b.meda, False)
    assert count(core) == sum(t.numel() for t in core.state_dict().values()) == PARAMS
    assert len(core.feats) == 4 and all(count(b) == 28665 for b in core.feats)
    return Consistency(sharing(core, 'stream')).eval()


def from_eight(teacher, keep, windows=WINDOWS):
    """Inherit the stem, four blocks by one-based indices, and both upsamplers."""
    assert len(keep) == 4 and list(keep) == sorted(set(keep)) and 1 <= keep[0] <= keep[-1] <= 8
    assert count(teacher) == 296013
    m = build(windows)
    src = teacher.core.state_dict()
    state = {}
    for k in m.core.state_dict():
        key = k
        if k.startswith('feats.'):
            _, i, name = k.split('.', 2)
            key = f'feats.{keep[int(i)] - 1}.{name}'
        state[k] = src[key]
    m.core.load_state_dict(state, strict=True)
    return m


def export(net, path, **info):
    path = Path(path)
    assert isinstance(net, Consistency) and count(net) == PARAMS and not list(net.buffers())
    sizes = [b.patch_size for b in net.core.feats]
    assert len(sizes) == 4
    weights = {k:t.detach().to(device='cpu',dtype=torch.float32,copy=True) for k,t in net.core.state_dict().items()}
    assert sum(t.numel() for t in weights.values()) == PARAMS
    assert all(t.isfinite().all() for t in weights.values())
    obj = dict(format=VERSION, count=PARAMS, windows=sizes, params=weights, info=info)
    tmp = path.with_suffix('.partial')
    torch.save(obj, tmp)
    tmp.replace(path)


def load_four(path, device='cpu'):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    assert obj['format'] == VERSION and obj['count'] == PARAMS
    m = build(obj['windows'])
    m.core.load_state_dict(obj['params'], strict=True)
    return m.to(device).eval()


if __name__ == '__main__':
    import argparse
    from x4_compact import restore
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('destination')
    p.add_argument('--model',default=Path(__file__).with_name('four_x4.pt'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu',choices=['cuda','cpu'])
    a = p.parse_args()
    with torch.inference_mode():
        restore(a.model, a.source, a.destination, a.device, loader=load_four)
    print('Wrote',a.destination)
