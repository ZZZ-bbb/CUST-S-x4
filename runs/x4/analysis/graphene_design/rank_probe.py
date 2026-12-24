"""CPU diagnostic on Graphene-light x4. No training, downloads or benchmark inputs."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
SRC = ROOT / 'runs/x4/benchmark_x4/graphene'
WEIGHTS = SRC / 'graphene-lightweight_x4.pth'
DATA = ROOT / 'datasets'
sys.path[:0] = [str(SRC), str(ROOT / 'tools')]
from models import build
from audit_bicubic import scores

PATCH = 48
torch.set_num_threads(3)
cv2.setNumThreads(1)
torch.manual_seed(23)


def samples(split, step, holdout=False):
    with (DATA / f'manifests/{split}_x4.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['dataset'] == 'DIV2K']
    rows = [r for i, r in enumerate(rows) if (i % step != 0) == holdout]
    patches, targets = [], []
    for r in rows:
        lr = cv2.imread(str(DATA / r['lr']))
        h, w = lr.shape[:2]
        y, x = (h-PATCH)//2, (w-PATCH)//2
        patches.append(lr[y:y+PATCH, x:x+PATCH, ::-1].copy())
        if split == 'valid':
            hr = cv2.imread(str(DATA / r['hr']))
            targets.append(hr[y*4:(y+PATCH)*4, x*4:(x+PATCH)*4, ::-1].copy())
    inputs = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).float().contiguous()/255
    return [r['id'] for r in rows], inputs, targets


def targets_for(model):
    selected = {}
    for name, layer in model.named_modules():
        if name.endswith(('attn.q', 'attn.proj', 'mlp.fc1', 'mlp.fc2')):
            assert tuple(layer.weight.shape) == (60, 60)
            selected[name] = layer
        if name in ['conv_after_body'] + [f'layers.{i}.conv' for i in range(4)]:
            assert tuple(layer.weight.shape) == (60, 60, 3, 3)
            selected[name] = layer
    assert len(selected) == 101
    return selected


def calibrate(model, selected, data):
    # For an affine layer, fit the top r directions of the centered output,
    # then shift the bias to exactly reproduce the teacher's sample mean.
    moments = {}
    def collect(layer, args, y):
        if y.ndim == 4:
            y = y.movedim(1, -1)
        z = y.reshape(-1, 60).double()
        n, s, g = moments.get(layer, (0, 0, 0))
        moments[layer] = n + len(z), s + z.sum(0), g + z.T @ z

    hooks = [m.register_forward_hook(collect) for m in selected.values()]
    for batch in data.split(2):
        model(batch)
    for hook in hooks:
        hook.remove()
    stats = {}
    for name, m in selected.items():
        n, s, g = moments[m]
        mu = s/n
        vals, vecs = torch.linalg.eigh(g/n - torch.outer(mu, mu))
        tail = torch.cat((vals.clamp_min(0).cumsum(0).flip(0), torch.zeros(1)))
        stats[name] = (mu, vecs.flip(1), (tail/tail[0]).numpy())
    return stats


def allocation(selected, stats, budget, fixed, conv_floor=1):
    # Each rank costs 120 scalars (linear) or 600 (3x3 + 1x1).
    # A dense layer is a distinct choice, represented by rank 60.
    limit = (budget-fixed)//120
    cost = np.full(limit+1, np.inf)
    cost[0] = 0.
    choices = []
    for name, layer in selected.items():
        step = 1 if isinstance(layer, nn.Linear) else 5
        full = layer.weight.numel()//120
        best = np.full_like(cost, np.inf)
        take = np.zeros(len(cost), dtype=np.int16)
        start = conv_floor if step == 5 else 1
        options = [(r, r*step) for r in range(start, full//step)] + [(60, full)]
        for r, k in options:
            trial = cost[:len(cost)-k] + stats[name][2][r]
            better = trial < best[k:]
            best[k:][better] = trial[better]
            take[k:][better] = r
        choices.append((take, step, full))
        cost = best
    assert np.isfinite(cost).any()
    j = int(cost.argmin())
    result = {}
    for name, (take, step, full) in zip(reversed(selected), reversed(choices)):
        r = result[name] = int(take[j])
        assert r > 0
        j -= full if r == 60 else step*r
    assert j == 0
    return result


def factor(m, r, stat, mode):
    if r == 60:
        return m
    w = m.weight.flatten(1).double()
    mu, basis, _ = stat
    if mode == 'weight':
        basis = torch.linalg.svd(w, full_matrices=False).U
    u = basis[:, :r]
    if isinstance(m, nn.Linear):
        a, b = nn.Linear(60, r, bias=False), nn.Linear(r, 60)
    else:
        a, b = nn.Conv2d(60, r, 3, padding=1, bias=False), nn.Conv2d(r, 60, 1)
    a.weight.copy_((u.T @ w).reshape_as(a.weight))
    b.weight.copy_(u.reshape_as(b.weight))
    # Match means in both arms. Only the choice of subspace changes.
    b.bias.copy_(mu + u @ (u.T @ (m.bias.double()-mu)))
    return nn.Sequential(a, b).eval()


def count(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def main(holdout=False):
    model = build.build_model(build.read_config(SRC/'configs/graphene-lightweight_x4.json'), WEIGHTS).eval()
    build.prepare_masks(model, PATCH, PATCH)
    selected = targets_for(model)
    fixed = count(model) - sum(m.weight.numel() for m in selected.values())
    assert (count(model), fixed) == (691623, 184023)
    train_ids, calib, _ = samples('train', 25)
    ids, data, hr = samples('valid', 5, holdout)
    assert len(train_ids) == 32 and len(ids) == (80 if holdout else 20) and set(train_ids).isdisjoint(ids)
    stats = calibrate(model, selected, calib)
    report = dict(checkpoint_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                  train=train_ids, valid=ids, center_lr=PATCH, fixed=fixed,
                  note='No training. Rank 60 denotes a dense layer. Same mean adjustment in both SVD arms.',
                  runs={})

    def uniform(linear, conv):
        return {k: (linear if isinstance(m, nn.Linear) else conv) for k, m in selected.items()}

    def run(tag, ranks, mode='activation'):
        for name, layer in selected.items():
            prefix, _, key = name.rpartition('.')
            setattr(model.get_submodule(prefix), key, factor(layer, ranks[name], stats[name], mode))
        expected = fixed + sum(m.weight.numel() if ranks[k] == 60 else
                               (120 if isinstance(m, nn.Linear) else 600)*ranks[k]
                               for k, m in selected.items())
        assert count(model) == expected
        pred = torch.cat([model(batch) for batch in data.split(2)])
        assert torch.isfinite(pred).all()
        rgb = (pred.clamp(0, 1)*255).round().byte().permute(0, 2, 3, 1).numpy()
        values = np.array([scores(a, b, 4) for a, b in zip(hr, rgb)])
        p, s = values.mean(0)
        report['runs'][tag] = dict(parameters=expected, y_psnr=p, y_ssim=s,
                                    by_image=dict(zip(ids, values.tolist())), ranks=ranks)
        print(tag, expected, round(p, 5), round(s, 6), flush=True)

    run('original', uniform(60, 60))
    for family in ['attn', 'mlp']:
        run(f'{family}_only', {k: 16 if f'.{family}.' in k else 60 for k in selected})
    if holdout:
        run('attn_weight', {k: 16 if '.attn.' in k else 60 for k in selected}, 'weight')
        for q in (12, 20):
            run(f'q{q}_proj{32-q}', {k: q if k.endswith('attn.q') else
                                    32-q if k.endswith('attn.proj') else 60 for k in selected})
        path = OUT / 'rank_holdout.json'
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8')
        return
    run('conv_only', uniform(60, 27))
    run('linear_only', uniform(23, 60))
    run('linear_only_weight', uniform(23, 60), 'weight')
    for budget in [610623, 500000, 309213]:
        ranks = allocation(selected, stats, budget, fixed)
        run(f'adaptive_{budget}', ranks)
        run(f'weight_{budget}', ranks, 'weight')
        run(f'floor24_{budget}', allocation(selected, stats, budget, fixed, conv_floor=24))
    ranks = allocation(selected, stats, 610623, fixed)
    ranks['layers.0.conv'] = 60
    run('restore_first_stage_conv', ranks)
    path = OUT / 'rank_probe.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--holdout', action='store_true', help='Use the remaining 80 validation crops')
    main(parser.parse_args().holdout)
