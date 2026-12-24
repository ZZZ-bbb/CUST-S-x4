"""Score a fixed CUST-S replica against the frozen CUDA parent, or pool replicas.

py -3.11 -B tools/x4_sub200_seed_eval.py --root runs/x4/sub200/seeds --seed 42
py -3.11 -B tools/x4_sub200_seed_eval.py --root runs/x4/sub200/seeds --summary

--summary uses only the standard library and recomputes every statistic from CSV.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BASE = TOOLS.parent / 'runs/x4/sub200'
RELEASE = BASE / 'release/srelease'
MANIFEST = TOOLS.parent / 'datasets/manifests/test.csv'
SEEDS = (42, 123, 2024, 3407, 8888)
DATA = dict(Set5=5, Set14=14, BSD100=100, Urban100=100, Manga109=109)
LABELS = {**{k: k for k in DATA}, 'macro': '五集等权', 'pooled': '逐图等权'}
METRICS = ('psnr', 'ssim', 'loss', 'ssim_loss', 'parent_fast', 'parent_fast_ssim')
SCHEMA = 'cust-s-x4-replicas-v1'
REFERENCE_SHA = 'eee134f4933d7625ee57d243ca4234010fdff429d16e2c3444c924d14314452d'
RELEASE_FILES = {
    'test.json': 'a07a657911a29c8e90cd355e0f477ca153cd79bd56075627938d2b678f18008e',
    'selection.json': '3ad75f5a6f166577cc8fec8ca87d866adc401beaa6b91b5504a9abdd79d9fdb7',
    'training.csv': '10edce5aa91dd640f7e22b96d38f4b0a2f2ad43120f440f04cbaa3b0735ca5c2',
}


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(value.encode('utf-8'))
    tmp.replace(path)


def key(r):
    return r['dataset'], r['id']


def scored(ref, p, s):
    a, b = float(ref['parent_fast']), float(ref['parent_fast_ssim'])
    require(all(math.isfinite(v) for v in (a, b, p, s)) and min(p, a) > 0 and
            -1 <= min(b, s) <= max(b, s) <= 1, f'Bad score for {key(ref)}')
    return dict(dataset=ref['dataset'], id=ref['id'], psnr=p, ssim=s, parent_fast=a,
                parent_fast_ssim=b, loss=a-p, ssim_loss=b-s, delta_matched=p-a, ds_matched=s-b)


def validate_rows(records, ref):
    require(len(records) <= len(ref), 'Too many rows')
    for r, original in zip(records, ref):
        require(key(r) == key(original), f'Unexpected image {key(r)}')
        row = scored(original, float(r['psnr']), float(r['ssim']))
        for k in (*METRICS, 'delta_matched', 'ds_matched'):
            require(float(r[k]) == row[k], f'Inconsistent {k} for {key(r)}')


def quality(records):
    require(Counter(r['dataset'] for r in records) == DATA, 'Expected five complete datasets')
    def means(items):
        return {k: statistics.fmean(float(r[k]) for r in items) for k in METRICS}
    groups = {k: means([r for r in records if r['dataset'] == k]) for k in DATA}
    return dict(groups=groups, macro=means(groups.values()), pooled=means(records),
                n=len(records), under=sum(float(r['loss']) < .15 for r in records),
                all_sets_under=all(r['loss'] < .15 for r in groups.values()))


def baseline():
    for name, expected in RELEASE_FILES.items():
        require(digest(RELEASE / name) == expected, f'S release changed: {name}')
    meta, selection = read(RELEASE / 'test.json'), read(RELEASE / 'selection.json')
    require(meta['mode'] == 'fast' and meta['matched'] and meta['dtype'] == 'FP32' and
            not meta['tf32'] and meta['parent'] == selection['ref'] == REFERENCE_SHA and
            meta['sha'] == selection['sha'] and meta['params'] == selection['parameters'] == 198873 and
            meta['model_code'] == selection['implementation'], 'Wrong release or reference mode')
    require(meta['csv_sha'] == digest(RELEASE / 'per_image.csv') and
            meta['manifest'] == digest(MANIFEST), 'Reference scores or manifest changed')
    data = rows(RELEASE / 'per_image.csv')
    ids = [key(r) for r in rows(MANIFEST) if r['scale'] == '4']
    require(ids == [key(r) for r in data] and len(set(ids)) == len(ids) == 328, 'Image order mismatch')
    original = [scored(r, float(r['psnr']), float(r['ssim'])) for r in data]
    for r, v in zip(data, original):
        require(all(float(r[k]) == v[k] for k in ('delta_matched', 'ds_matched')), key(r))
    q = quality(original)
    for k, item in {**q['groups'], 'pooled': q['pooled']}.items():
        group = meta['matched_pooled'] if k == 'pooled' else meta['matched_groups'][k]
        for field in ('loss', 'psnr', 'ssim'):
            require(abs(group[field]-item[field]) < 1e-10, f'Reference mismatch in {k}')
    return meta, selection, original


def fingerprint(params):
    """Identify duplicate weights even when checkpoint metadata differs."""
    h = hashlib.sha256()
    for name in sorted(params):
        tensor = params[name]
        h.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)};'.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def frozen(folder, seed, meta):
    """Link the scored checkpoint to the supervisor's pre-test record."""
    protocol_path = folder.parent / 'protocol.json'
    freeze = folder / 'freeze.json'
    protocol = read(protocol_path)['protocol']
    steps = {r['run']: int(r['steps']) for r in rows(RELEASE / 'training.csv')}
    require(protocol['seeds'] == list(SEEDS) and protocol['updates'] == steps and
            protocol['parent'] == meta['parent'] and
            protocol['fixed']['release/srelease/per_image.csv'] == meta['csv_sha'],
            'Unexpected study protocol')
    expected = dict(protocol_sha=digest(protocol_path), seed=seed, params=meta['params'],
                    weights_sha=digest(folder / meta['path']), selected_steps=steps,
                    config={k: digest(folder / k / 'config.json') for k in protocol['stages'][:-1]})
    require(read(freeze)['record'] == expected, f'Seed {seed} changed after the pre-test freeze')
    for k, spec in protocol['settings'][str(seed)].items():
        cfg = read(folder / k / 'config.json')
        require(all(cfg[field] == spec[field] for field in cfg.keys() & spec.keys()),
                f'Stage {k} differs from planned seed {seed}')
    return dict(protocol_sha=expected['protocol_sha'], freeze_sha=digest(freeze))


def lineage(folder, seed, selection):
    import numpy as np
    import torch

    def load(path):
        return torch.load(path, weights_only=True, map_location='cpu')

    stages = {}
    for i, row in enumerate(rows(RELEASE / 'training.csv')):
        stage, step = row['run'], int(row['steps'])
        here = folder / stage
        cfg = read(here / 'config.json')
        a, b = map(int, np.random.SeedSequence([seed, i, 0x535234]).generate_state(2))
        require((cfg['seed'], cfg['bank_seed']) == (a if i else seed, b), f'{stage} RNG mismatch')
        source = (folder if i else BASE) / row['init']
        require((BASE / cfg['init']).resolve() == source.resolve() and cfg['source'] == digest(source),
                f'{stage} initialization mismatch')
        rec = read(here / 'valid.json')[-1]
        file = folder / row['checkpoint']
        require(rec['step'] == step and rec['n'] == 100 and rec['sha'] == digest(file) and
                cfg['steps'] == int(row['planned']), f'{stage} fixed EMA missing')
        require(rec['sha'] != row['sha'], f'Original training checkpoint reused in {stage}')
        stages[stage] = dict(seed=cfg['seed'], bank_seed=b, step=step, sha=rec['sha'],
                             config_sha=digest(here / 'config.json'))
    path = folder / selection['path']
    cfgfile = path.parent / 'config.json'
    geom, audit = read(cfgfile), read(path.parent / 'check.json')
    final = folder / 'r4t/ema_018000.pt'
    require(geom['operation'] == 'geometry' and (BASE / geom['init']).resolve() == final.resolve()
            and audit['same_weights'] and audit['sha'] == digest(path) != selection['sha']
            and geom['source'] == audit['source'] == stages['r4t']['sha'], 'Wrong geometry or weights')
    raw, deployed = load(final), load(path)
    require(raw['info']['seed'] == stages['r4t']['seed'] and raw['info']['step'] == 18000 and
            raw['info']['run'] == 'r4t' and deployed['info']['source'] == geom['source'] and
            deployed['info']['calibration'] == digest(cfgfile) and
            deployed['spec'] == geom['spec'] == selection['spec'] and deployed['count'] == 198873,
            'Missing provenance or wrong S configuration')
    require(raw['params'].keys() == deployed['params'].keys() and
            all(torch.equal(t, raw['params'][k]) for k, t in deployed['params'].items()),
            'Deployed tensors differ from the fixed EMA')
    fp = fingerprint(deployed['params'])
    orig = RELEASE / 'CUST-Sub200-x4/model.pt'
    require(digest(orig) == selection['sha'] and fp != fingerprint(load(orig)['params']),
            'Wrong original model or duplicate of original S')
    return dict(seed=seed, weights_sha=audit['sha'], tensor_sha=fp, stages=stages)


def verify_result(folder, seed, meta, ref):
    result = read(folder / 'result.json')
    lock = folder / 'eval/selection.json'
    cfg = read(lock)
    path = folder / 'test.csv'
    require(all(cfg[k] == v for k, v in frozen(folder, seed, meta).items()), 'Freeze mismatch')
    require(cfg['schema'] == SCHEMA and cfg['seed'] == seed and cfg['weights_sha'] != meta['sha']
            and cfg['weights_sha'] == digest(folder / meta['path']) and cfg['parent'] == meta['parent']
            and cfg['manifest'] == meta['manifest'] and cfg['baseline_sha'] == meta['csv_sha']
            and cfg['model_code'] == meta['model_code'] and cfg['mode'] == 'fast'
            and cfg['dtype'] == 'FP32' and not cfg['tf32'], f'Seed {seed} metadata mismatch')
    records = rows(path)
    validate_rows(records, ref)
    expected = dict(**cfg, lock_sha=digest(lock), csv_sha=digest(path), **quality(records))
    require(result == expected, f'Seed {seed} result differs from locked scores')
    return result


def evaluate(folder, seed, meta, selection, ref):
    import torch
    from audit_bicubic import scores
    from x4_benchmark import check_manifest, load_images
    from x4_recovery_holdout import disjoint
    from x4_sub200 import check, setup
    from x4_sub200_speed import choose, sources

    path = folder / meta['path']
    frozen_hashes = frozen(folder, seed, meta)
    details = lineage(folder, seed, selection)
    require(sources(path) == meta['model_code'], 'CUDA implementation changed')
    setup()
    require(not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32,
            'TF32 must be disabled')
    images = check_manifest()
    require([key(r) for r in images] == [key(r) for r in ref], 'Wrong test order')
    code = {k: digest(TOOLS / k) for k in ('x4_benchmark.py', 'audit_bicubic.py', 'sr_data.py')}
    cfg = dict(schema=SCHEMA, **details, **frozen_hashes, parent=REFERENCE_SHA, baseline_sha=meta['csv_sha'],
               manifest=meta['manifest'], model_code=meta['model_code'], metric_code=code,
               mode='fast', dtype='FP32', tf32=False, device=torch.cuda.get_device_name(),
               torch=str(torch.__version__), params=198873, train_counts=disjoint(images))
    require((cfg['device'], cfg['torch']) == (meta['device'], meta['torch']), 'Reference environment changed')
    lock, checkpoint = folder / 'eval/selection.json', folder / 'eval/checkpoint.json'
    output, result = folder / 'test.csv', folder / 'result.json'
    if not lock.exists():
        require(not any(p.exists() for p in (checkpoint, output, result)), 'Untracked seed files')
        save(lock, cfg)
    require(read(lock) == cfg, f'Locked seed {seed} differs from current inputs')
    if result.exists():
        return verify_result(folder, seed, meta, ref)
    lock_sha = digest(lock)
    state = read(checkpoint) if checkpoint.exists() else dict(lock_sha=lock_sha, records=[])
    require(state['lock_sha'] == lock_sha, 'Stale partial scores')
    records = state['records']
    validate_rows(records, ref)
    model = choose(path, 'fast')
    require(check(model) == cfg['params'], 'Wrong parameter count')
    print('Testing', seed, 'starting at', len(records), 'of', len(ref), flush=True)
    with torch.no_grad(), ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        def consume():
            p, s = map(float, pending.pop(0).result())
            records.append(scored(ref[len(records)], p, s))
            if len(records) % 16 == 0 or len(records) == len(ref):
                save(checkpoint, state)
                print('Scored', seed, len(records), 'of', len(ref), flush=True)
        for r in images[len(records):]:
            low, high = load_images(r)
            x = torch.from_numpy(low.copy()).to('cuda').permute(2, 0, 1)[None].float().div_(255.)
            sr = model(x)
            require(sr.shape == (1, 3, *high.shape[:2]) and torch.isfinite(sr).all(), key(r))
            out = sr[0].clamp(0, 1).mul(255.).round().byte().permute(1, 2, 0).cpu().numpy()
            pending.append(pool.submit(scores, high, out, 4))
            if len(pending) >= 2:
                consume()
        while pending:
            consume()
    require(len(records) == len(ref) and digest(lock) == lock_sha and sources(path) == cfg['model_code']
            and digest(path) == cfg['weights_sha'] and all(digest(TOOLS / k) == v for k, v in code.items()),
            'Model, evaluator or scoring inputs changed')
    validate_rows(records, ref)
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    if output.exists():
        require(output.read_bytes() == buf.getvalue().encode('utf-8'), 'Unexpected prior test.csv')
    else:
        save(output, buf.getvalue())
    save(result, dict(**cfg, lock_sha=lock_sha, csv_sha=digest(output), **quality(records)))
    return verify_result(folder, seed, meta, ref)


def item(q, label):
    return q['groups'][label] if label in DATA else q[label]


def aggregate(runs):
    def moments(values):
        return dict(mean=statistics.fmean(values), std=statistics.stdev(values) if len(values) > 1 else None)
    return {label: {m: moments([item(r, label)[m] for r in runs]) for m in METRICS}
            for label in LABELS} if runs else {}


def markdown(summary):
    runs, stats = summary['runs'], summary['stats']
    out = ['# CUST-S ×4 随机种子复现', '',
           f'已完成 {len(runs)} / {len(SEEDS)} 个预定种子。'
           + ('全部种子均纳入统计。' if summary['complete'] else '当前为阶段性结果。'),
           '', '各次训练共用同一个初始模型，改变各阶段的训练与采样随机种子。'
           '固定 296,013 参数八块版为对照。原 S 版单次结果单独列出，不计入重复实验。',
           '', '双方均为 CUDA FP32。按标准双三次 ×4 测试 328 张图像，RGB 取整至 8 位后去除 4 像素边界，在 BT.601 亮度通道上评分。'
           '损失为八块版减去复现实验的对应指标。五集等权给每个数据集相同权重，逐图等权给每张图相同权重。']
    if not runs:
        return '\n'.join(out) + '\n'
    def show(m, digits=5):
        return f"{m['mean']:.{digits}f}" + (f" ± {m['std']:.{digits}f}" if m['std'] is not None else '')
    out += ['', '## 跨种子统计', '', '先在每个种子内汇总，再计算种子间的平均值与样本标准差（分母为种子数减一）。'
            '只有一个种子时仅报告该次观测值。', '',
            '| 范围 | 八块 PSNR | S 版 PSNR | PSNR 损失 dB | S 版 SSIM | SSIM 损失 |',
            '|---|---:|---:|---:|---:|---:|']
    for label, title in LABELS.items():
        q = stats[label]
        out.append(f"| {title} | {q['parent_fast']['mean']:.5f} | {show(q['psnr'])} | "
                   f"{show(q['loss'])} | {show(q['ssim'], 6)} | {show(q['ssim_loss'], 6)} |")
    out += ['', '## 各种子的 PSNR 损失（dB）', '', '| 种子 | ' + ' | '.join(LABELS.values()) + ' |',
            '|---|' + '---:|' * len(LABELS)]
    for r in [*runs, summary['original']]:
        label = f"[{r['seed']}](s{r['seed']}/test.csv)" if 'seed' in r else '原 S 单次'
        out.append(f'| {label} | ' + ' | '.join(f"{item(r, k)['loss']:.5f}" for k in LABELS) + ' |')
    out += ['', '## 各种子的 PSNR（dB）与 SSIM', '', '| 种子 | ' + ' | '.join(LABELS.values()) + ' |',
            '|---|' + '---:|' * len(LABELS)]
    for r in runs:
        values = [f"{item(r,k)['psnr']:.5f} / {item(r,k)['ssim']:.6f}" for k in LABELS]
        out.append(f"| {r['seed']} | " + ' | '.join(values) + ' |')
    return '\n'.join(out) + '\n'


def summarize(root, meta, ref):
    runs = []
    for seed in SEEDS:
        folder = root / f's{seed}'
        if (folder / 'result.json').exists():
            r = verify_result(folder, seed, meta, ref)
            for prior in runs:
                require(prior['tensor_sha'] != r['tensor_sha'], 'Duplicate trained tensors')
                require(prior['metric_code'] == r['metric_code'], 'Scoring code changed across seeds')
            runs.append(r)
    completed = [r['seed'] for r in runs]
    summary = dict(schema=SCHEMA, planned=list(SEEDS), completed=completed, complete=len(runs) == len(SEEDS),
                   n=len(runs), counts=DATA, stats=aggregate(runs), runs=runs, original=quality(ref),
                   ddof=1, original_included=False)
    path = root / 'summary.json'
    if path.exists():
        old = read(path)
        require(old.get('schema') == SCHEMA and all(r in runs for r in old['runs']),
                'Refusing to overwrite unrelated or previously verified results')
    else:
        require(not (root / 'summary.md').exists(), 'Unrelated summary.md already exists')
    save(path, summary)
    save(root / 'summary.md', markdown(summary))
    print('Completed', completed, 'macro loss', summary['stats'].get('macro', {}).get('loss'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE / 'seeds')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seed', type=int, choices=SEEDS)
    mode.add_argument('--summary', action='store_true')
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    meta, selection, ref = baseline()
    if args.summary:
        summarize(root, meta, ref)
        return
    from x4_recovery_holdout import exclusive
    folder = root / f's{args.seed}'
    require(folder.resolve().parent == root and (folder / meta['path']).is_file(), 'Missing S replica')
    with exclusive(folder / 'eval'):
        q = evaluate(folder, args.seed, meta, selection, ref)
    print('Verified', args.seed, 'macro loss', q['macro']['loss'], 'pooled loss', q['pooled']['loss'])


if __name__ == '__main__':
    main()
