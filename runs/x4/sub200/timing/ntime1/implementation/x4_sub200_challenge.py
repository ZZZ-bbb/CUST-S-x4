"""Select hard but predictable patches from several paired training images.

The only features used for ranking are full-frame training error maps, the
teacher's improvement over bicubic and local gradients of the LR training
image. Crops remain aligned to true HR. No changes to inference.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import cv2
from x4_sub200_focus import checked, integral, lookup, priority, STEP
from x4_sub200_teacher import TeacherStream
from x4_sub200_structure import priority as structural_score
from x4_sub200 import ROOT
from x4_four_eval import tr

POOL = 6
PER_IMAGE = 4
CHOICES = POOL * PER_IMAGE
RANDOM_SEED = 385743


def score(missing, support):
    """Bound both terms so an outlier in one image cannot dominate sampling."""
    return .7 * np.clip(missing, -.2, .8) + .055 * np.clip(support, 0., 9.)


class ChallengeStream(TeacherStream):
    def __init__(self, focus, source, seed, bias, steps, offset=0, capacity=256, every=3, device='cuda'):
        self.cells = checked(focus, source)
        super().__init__(source, seed, bias, steps, offset, capacity, every, device)
        assert self.capacity >= POOL and self.p == 128 and 0. < self.bias < 1.

    def pair(self, idx):
        return (*super().pair(idx), integral(self.cells[idx]))

    def draw(self, start, rng, ranked):
        count = PER_IMAGE if ranked else 1
        pick = rng.choice(self.capacity, POOL if ranked else 1, replace=False) + start
        p = self.p
        options = []
        for ix in pick:
            x, _, grad, _, bic, teacher, cells = self.images[ix % self.capacity]
            h, w = x.shape[:2]
            u, v = rng.integers([0, 0], [h-p+1, w-p+1], size=(count, 2)).T

            def mean(a):
                return (a[u+p, v+p] + a[u, v] - a[u+p, v] - a[u, v+p]) / (p * p)

            # Only the pilot comparison is on an 8-pixel grid. The candidate
            # positions, HR supervision and teacher supervision are unrounded.
            energy = lookup(cells, u, v, p)
            gap = 10 * np.log10((energy[0]+4.) / (energy[1]+4.))
            detail = structural_score(mean(bic), mean(teacher), mean(grad))
            merit = score(priority(energy), detail)
            options.append(np.column_stack((np.full(count, ix), u, v, gap, detail, merit)))
        candidates = np.concatenate(options)
        noise = rng.gumbel(size=len(candidates))
        j = int(np.argmax(candidates[:, 5] + .085 * noise))
        # Keep same-pool controls for the CPU preflight only.
        if self.device == 'cpu' and ranked:
            structural = int(np.argmax(candidates[:, 4] + .42 * noise))
            self.controls.append(candidates[[0, structural, j], 3:5].copy())
        return tuple(map(int, candidates[j, :3]))

    def get(self, i):
        start = i // self.every
        assert self.i == i and self.start <= start <= self.top - self.capacity + 2
        if start + self.capacity - 1 > self.top:
            self.top += 1
            self.update(self.top)
        rng = np.random.default_rng([self.seed, RANDOM_SEED, i])
        p = self.p
        low, high, mentor, history = [], [], [], []
        self.controls = []
        for _ in range(self.n):
            ranked = rng.random() < self.bias
            ix, u, v = self.draw(start, rng, ranked)
            x, y, _, t, *_ = self.images[ix % self.capacity]
            low.append(x[u:u+p, v:v+p])
            high.append(y[4*u:4*(u+p), 4*v:4*(v+p)])
            mentor.append(t[4*u:4*(u+p), 4*v:4*(v+p), None])
            history.append([int(self.order[ix]), u, v, CHOICES if ranked else 1])
        return low, high, mentor, history


def proof(name, focus, source, batch, patch):
    assert name.isidentifier() and focus.isidentifier() and source.isidentifier()
    path = ROOT / 'probe' / name / 'checked.json'
    import json
    req = json.loads(path.read_text(encoding='utf8'))
    assert req['sampler'] == tr.digest(Path(__file__))
    assert req['focus'] == tr.digest(ROOT / focus / 'finished.json')
    assert req['mentor'] == tr.digest(ROOT / source / 'finished.json')
    assert req['structure'] == tr.digest(Path(__file__).with_name('x4_sub200_structure.py'))
    assert req['patch'] == patch and req['batch'] == batch and req['choices'] == CHOICES
    assert req['triples'] >= 20 and req['steps_replayed'] >= 10
    assert req['groups'][2]['gap'] > req['groups'][1]['gap']
    assert req['groups'][2]['detail'] > req['groups'][0]['detail']
    return tr.digest(path)


def verify(a):
    assert all(k.isidentifier() for k in (a.focus, a.mentor, a.name))
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    tr.PATCH = p = 128
    tr.BATCH = 2
    args = dict(focus=a.focus, source=a.mentor, seed=534211, bias=.55, steps=415,
                capacity=19, device='cpu')
    start = 384
    stream = ChallengeStream(**args)
    saved, controls, counts = [], [], {1: 0, CHOICES: 0}
    try:
        identities = set()
        for i in range(start+10):
            actual = stream.sample(None)
            controls.extend(stream.controls)
            meta = stream.history[-1]
            for j, (idx, u, v, candidates) in enumerate(meta):
                row = stream.train[idx]
                counts[candidates] += 1
                identities.add(idx)
                assert 0 <= u <= int(row['lr_height']) - p
                assert 0 <= v <= int(row['lr_width']) - p
                if i < start:
                    continue
                low, high = tr.get_pair(row, False)
                record = stream.records[idx]
                assert row['lr_sha256'] == record['lr_sha'] and row['hr_sha256'] == record['hr_sha']
                t = stream.pix[int(record['offset']):int(record['end'])].reshape(high.shape[:2])
                expected = (low[u:u+p, v:v+p], high[4*u:4*(u+p), 4*v:4*(v+p)],
                            t[4*u:4*(u+p), 4*v:4*(v+p), None])
                for src, dst in zip(expected, actual):
                    pixels = dst[j].permute(1, 2, 0).mul(255.).round().byte().numpy()
                    assert np.array_equal(src, pixels)
            if i >= start:
                saved.append((actual, meta))
        assert len(controls) == counts[CHOICES] and min(counts.values()) > 260
        assert len(identities) >= 105
    finally:
        stream.close()
    del stream
    other = ChallengeStream(**args, offset=start)
    try:
        for old, coords in saved:
            now = other.sample(None)
            assert other.history[-1] == coords
            assert all(torch.equal(x, y) for x, y in zip(old, now))
    finally:
        other.close()
    data = np.array(controls)
    assert np.isfinite(data).all() and data.shape == (counts[CHOICES], 3, 2)
    groups = []
    for j, method in enumerate(('uniform', 'structure', 'combined')):
        gap, detail = data[:, j, :].T
        groups.append(dict(method=method, gap=float(gap.mean()), detail=float(detail.mean()),
                           above=int((gap > .15).sum())))
    assert groups[2]['gap'] > groups[1]['gap'] and groups[2]['detail'] > groups[0]['detail'], groups
    result = dict(sampler=tr.digest(Path(__file__)), structure=tr.digest(Path(__file__).with_name('x4_sub200_structure.py')),
                  focus=tr.digest(ROOT / a.focus / 'finished.json'), mentor=tr.digest(ROOT / a.mentor / 'finished.json'),
                  patch=p, batch=tr.BATCH, choices=CHOICES, triples=tr.BATCH*len(saved),
                  steps_replayed=len(saved), counts=counts, images=len(identities), groups=groups)
    dest = ROOT / 'probe' / a.name
    dest.mkdir(exist_ok=False)
    tr.atomic_json(dest/'checked.json', result)
    print(result, proof(a.name, a.focus, a.mentor, tr.BATCH, p), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('focus')
    parser.add_argument('--mentor', default='mentor')
    verify(parser.parse_args())
