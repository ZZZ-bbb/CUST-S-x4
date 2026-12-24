"""Check 160-pixel training crops against all DF2K source sizes and replay them.

Use the unchanged structure sampler. No validation or benchmark pixels are
required. The score definition and the actual exported model stay unchanged.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import cv2
from x4_sub200_structure import StructureStream, ROOT, tr
from x4_four_data import descriptions


def verify(a):
    assert a.name.isidentifier() and a.source.isidentifier()
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    training, _ = descriptions()
    patch = tr.PATCH = 160
    tr.BATCH = a.batch
    sides = [min(int(r['lr_height']), int(r['lr_width'])) for r in training]
    assert len(sides) == 3391 and min(sides) >= patch
    args = dict(source=a.source, seed=275401, bias=.42, steps=203,
                capacity=14, device='cpu')
    start = 139
    size = 12
    examples = []
    scores = {1: [], 12: []}
    stream = StructureStream(**args)
    try:
        for step in range(start + size):
            batch = stream.sample(None)
            meta = stream.history[-1]
            assert len(meta) == len(stream.last_scores) == a.batch
            for j, ((idx, u, v, count), merit) in enumerate(zip(meta, stream.last_scores)):
                scores[count].append(merit)
                row = training[idx]
                assert 0 <= u <= int(row['lr_height']) - patch
                assert 0 <= v <= int(row['lr_width']) - patch
                if step < start:
                    continue
                lr, hr = tr.get_pair(row, False)
                r = stream.records[idx]
                assert r['lr_sha'] == row['lr_sha256'] and r['hr_sha'] == row['hr_sha256']
                y = stream.pix[int(r['offset']):int(r['end'])].reshape(hr.shape[:2])
                ref = (lr[u:u+patch, v:v+patch],
                       hr[4*u:4*(u+patch), 4*v:4*(v+patch)],
                       y[4*u:4*(u+patch), 4*v:4*(v+patch), None])
                for source, actual in zip(ref, batch):
                    pixels = actual[j].permute(1, 2, 0).mul(255.).round().byte().numpy()
                    assert np.array_equal(pixels, source)
            if step >= start:
                examples.append((batch, meta))
        covered = len({row[0] for group in stream.history for row in group})
    finally:
        stream.close()
    del stream
    resumed = StructureStream(**args, offset=start)
    try:
        for expected, coords in examples:
            actual = resumed.sample(None)
            assert resumed.history[-1] == coords
            assert all(torch.equal(x, y) for x, y in zip(expected, actual))
    finally:
        resumed.close()
    assert len(examples) == size and covered >= 32 and all(scores.values())
    record = dict(patch=patch, samples=sum(map(len, scores.values())),
                  random=len(scores[1]), ranked=len(scores[12]),
                  score_random=float(np.mean(scores[1])),
                  score_ranked=float(np.mean(scores[12])), distinct=covered,
                  aligned=len(examples) * a.batch, resumed=len(examples))
    assert record['score_ranked'] > record['score_random']
    out = ROOT / 'probe' / a.name
    out.mkdir(exist_ok=False)
    result = dict(sampler=tr.digest(Path(__file__).with_name('x4_sub200_structure.py')),
                  audit_code=tr.digest(Path(__file__)), records=[record],
                  mentor=tr.digest(ROOT / a.source / 'finished.json'),
                  batch=a.batch, minimum_side=min(sides), images=len(training))
    tr.atomic_json(out / 'checked.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', default='mentor')
    parser.add_argument('--batch', type=int, choices=(1, 2), default=2)
    verify(parser.parse_args())
