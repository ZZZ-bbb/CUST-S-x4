"""Compact x4 CUST. No teacher or source checkpoint required for load and inference."""
import argparse
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import x4_cust_ref as ref
import cust_windows

BASE = Path(__file__).resolve().parent
OUT = BASE / 'runs/x4/compact'
LIMIT = 300000
SIZE = 299853
PATCHES = [12,14,16,18]*2


def count(net):
    return sum(p.numel() for p in net.parameters())


def base_net():
    return ref.CUSTNet(dim=30, upscaling_factor=4, patch_size=PATCHES, window_size=8, group_size=10)


class ZeroMeanLinear(nn.Linear):
    """Input is the output of a 30-D affine-free LayerNorm."""
    def __init__(self):
        super().__init__(29, 60)
    def forward(self, x):
        # A zero final column is a fixed, non-learned choice of gauge.
        return F.linear(x, F.pad(self.weight, (0,1)), self.bias)


@torch.no_grad()
def compact(model, convert=True):
    """Rewrite a CUST-Small in place. Convert on CPU in double precision, store FP32."""
    assert count(model) == 309213
    for block in model.feats:
        att = block.cust.attn
        if convert:
            # K bias contributes a per-query constant on all unmasked entries.
            kt = att.to_k.weight.double().T
            att.to_q.weight.copy_(kt @ att.to_q.weight.double())
            att.to_q.bias.copy_(kt @ att.to_q.bias.double())
        att.to_k = nn.Identity()
        for branch in (block.cust, block.meda):
            norm = branch.norm2.norm
            before = branch.ffn.fc1
            layer = ZeroMeanLinear().to(before.weight)
            if convert:
                w = before.weight.double()
                a = w * norm.weight.double()
                layer.weight.copy_(a[:, :-1] - a[:, -1:])
                layer.bias.copy_(before.bias.double() + w @ norm.bias.double())
            branch.norm2.norm = nn.LayerNorm(30, eps=norm.eps, elementwise_affine=False)
            branch.ffn.fc1 = layer
    assert count(model) == SIZE
    assert sum(t.numel() for t in model.state_dict().values()) == SIZE
    return model


def load(path, device='cpu'):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    assert obj['format']=='cust-bilinear-x4-v1' and obj['count']==SIZE
    model=compact(base_net(), convert=False)
    model.load_state_dict(obj['params'],strict=True)
    return model.to(device).eval()


def setup():
    torch.manual_seed(2304)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    cust_windows.install()


@torch.inference_mode()
def restore(path, source, dest, device, loader=load):
    setup()
    model=loader(path,device)
    low=cv2.imdecode(np.fromfile(source,dtype=np.uint8),cv2.IMREAD_COLOR)
    if low is None: raise ValueError(source)
    x=torch.from_numpy(low[:,:,::-1].copy()).permute(2,0,1)[None].to(device).float()/255.
    h,w=x.shape[-2:]
    # Original CUST reflect padding requires at least 41 pixels on both axes.
    if min(h,w)<41:
        x=F.pad(x,(0,max(0,41-w),0,max(0,41-h)),mode='replicate')
    y=model(x)[0,:,:4*h,:4*w].float()
    assert torch.isfinite(y).all()
    result=y.clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()[:,:,::-1]
    if Path(dest).suffix.lower()!='.png' or Path(dest).exists():
        raise ValueError('Choose a new .png output path')
    Path(dest).parent.mkdir(parents=True,exist_ok=True)
    cv2.imencode('.png',result)[1].tofile(dest)
