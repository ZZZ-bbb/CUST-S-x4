"""Parameter and shape checks only. Random initialization, no training or latency claims."""
import sys
from pathlib import Path

import torch
from torch import nn

SRC = Path(__file__).resolve().parents[2] / 'benchmark_x4/graphene'
sys.path.insert(0, str(SRC))
from models import build


class MixedProjection(nn.Module):
    """Learn a separate coefficient vector for every layer, keeping its own bias."""
    def __init__(self, bias, basis):
        super().__init__()
        self.bias = bias
        self.basis = basis
        self.coef = nn.Parameter(torch.randn(len(basis)) / len(basis)**0.5)

    def forward(self, x):
        weight = (self.coef @ self.basis).reshape(40, 40)
        return nn.functional.linear(x, weight, self.bias)


def factor(r):
    return nn.Sequential(nn.Linear(40, r, bias=False), nn.Linear(r, 40))


def tucker(r=28):
    return nn.Sequential(nn.Conv2d(40, r, 1, bias=False),
                         nn.Conv2d(r, r, 3, padding=1, bias=False),
                         nn.Conv2d(r, 40, 1))


def candidate(name, q=13, proj=14):
    cfg = build.read_config(SRC / 'configs/graphene-lightweight_x4.json')
    cfg['model'].update(embed_dim=40, num_heads=[4]*4)
    model = build.build_model(cfg)
    blocks = [b for stage in model.layers for b in stage.residual_group.blocks]
    assert len(blocks) == 24 and all(b.mlp.fc1.out_features == 40 for b in blocks)
    if name == 'factor':
        for b in blocks:
            b.attn.q, b.attn.proj = factor(q), factor(proj)
    elif name == 'dictionary':
        for key in ['q', 'proj']:
            basis = nn.Parameter(torch.randn(16, 40*40)*0.02)
            for b in blocks:
                old = getattr(b.attn, key)
                setattr(b.attn, key, MixedProjection(old.bias, basis))
    elif name == 'tucker':
        for stage in model.layers:
            stage.conv = tucker()
        model.conv_after_body = tucker()
    elif name != 'dense':
        raise ValueError(name)
    return model


if __name__ == '__main__':
    torch.manual_seed(23)
    torch.set_num_threads(2)
    x = torch.rand(1, 3, 48, 48)
    with torch.no_grad():
        for kind, expected in [('dense', 332303), ('factor', 307343),
                               ('dictionary', 307471), ('tucker', 306783)]:
            m = candidate(kind).eval()
            params = sum(p.numel() for p in m.parameters())
            y = m(x)
            assert params == expected and tuple(y.shape) == (1, 3, 192, 192)
            assert torch.isfinite(y).all()
            print(kind, params, tuple(y.shape))
