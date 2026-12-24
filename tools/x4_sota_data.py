"""Build the two x4 comparison tables from aligned image IDs and attributed paper values."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'runs/x4/benchmark_x4'
SEEDS = ROOT / 'runs/x4/sub200/seeds'
REF = SEEDS.parent / 'release/srelease'
SIZES = dict(Set5=5, Set14=14, BSD100=100, Urban100=100, Manga109=109)
METRICS = ['psnr', 'ssim']
PLAN = [42, 123, 2024, 3407, 8888]
# Published numbers are transcribed, not inferred from local benchmark rows.
# Each consecutive pair is PSNR/SSIM. Dataset order follows SIZES.
EXTRA = [
    ('MAN-tiny', 150000, 'https://arxiv.org/pdf/2209.14145v3#page=8', 'Table 7',
     [32.07,.8930, 28.53,.7801, 27.51,.7345, 25.84,.7786, 30.18,.9047]),
    ('SCAN-tiny', 165000, 'https://www.mdpi.com/1424-8220/23/19/8213', 'Table 1',
     [32.18,.8946, 28.59,.7816, 27.55,.7358, 25.97,.7829, 30.34,.9068]),
    ('HGLN', 203000, 'https://www.mdpi.com/2076-3417/16/3/1382', 'Table 3',
     [32.29,.8963, 28.73,.7842, 27.64,.7384, 26.22,.7879, 30.85,.9112]),
    ('IST-tiny', 258000, 'https://arxiv.org/pdf/2612.18129v1#page=9', 'Table 2',
     [32.39,.8977, 28.82,.7867, 27.70,.7410, 26.51,.7986, 31.00,.9130]),
    ('SP-MoMamba-T', 271000, 'https://arxiv.org/pdf/2605.25892v1#page=8', 'Table 1',
     [32.35,.8970, 28.77,.7850, 27.69,.7398, 26.40,.7939, 31.01,.9160]),
    ('Graphene', 13000000, 'https://arxiv.org/html/2611.11139v2#A5.T13', 'Table 13',
     [33.27,.9070, 29.43,.8001, 28.12,.7542, 28.67,.8483, 32.89,.9316]),
]

def verify(ok, reason):
    if not ok:
        raise ValueError(reason)

def read(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))

def rows(f):
    with f.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def indexed(f):
    raw = rows(f)
    result = {(r['dataset'], r['id']): r for r in raw}
    verify(len(result)==len(raw)==sum(SIZES.values()), f'Invalid row count or duplicates in {f}')
    verify(all(sum(a==ds for a,b in result)==n for ds,n in SIZES.items()), f'Counts in {f}')
    return result

def values(data, keys, p='psnr', s='ssim'):
    verify(data.keys()==set(keys), 'Unpaired image IDs')
    x = np.array([[float(data[k][p]), float(data[k][s])] for k in keys])
    verify(np.isfinite(x).all() and (x>0).all() and (x[:,1]<=1).all(), 'Invalid scores')
    return x

def group(x, keys):
    # Run x image x metric -> run x (dataset + macro) x metric.
    datasets = np.stack([x[:, [k[0]==ds for k in keys]].mean(axis=1) for ds in SIZES], axis=1)
    return np.concatenate([datasets, datasets.mean(axis=1,keepdims=True)], axis=1)

def record(name, params, train, source, scores, kind='local', note=''):
    a = np.asarray(scores).reshape(-1, 5, 2)
    a = np.concatenate([a, a.mean(axis=1,keepdims=True)], axis=1)
    out = dict(name=name, kind=kind, params=int(params), train=train, source=source, note=note)
    for i,ds in enumerate([*SIZES, 'macro']):
        for j,m in enumerate(METRICS):
            out[f'{ds}_{m}'] = float(a[:,i,j].mean())
            out[f'{ds}_{m}_sd'] = float(a[:,i,j].std(ddof=1)) if len(a)>1 else ''
    return out

def table_values(row):
    return [[float(row[f'{ds}_{m}']) for m in METRICS] for ds in SIZES]

def compare(draft=False):
    summary = read(SEEDS/'summary.json')
    seeds = summary['completed']
    verify(len(seeds)>=2 and seeds==PLAN[:len(seeds)], 'Unexpected seed list')
    verify(summary['ddof']==1 and not summary['original_included'], 'Seed design')
    verify(draft or (summary['complete'] and seeds==PLAN), 'Complete all runs first')
    if not draft:
        audit = read(SEEDS/'audit.json')
        verify(audit['summary_sha']==sha(SEEDS/'summary.json') and audit['paired_rows']==328, 'Rerun audit')
        verify(audit['persistent_sha']==sha(SEEDS/'persistent_losses.csv'), 'Check persistent losses')
    release = read(REF/'test.json')
    manifest = read(BENCH/'config.json')['split']['test_sha']
    verify(manifest==release['manifest'], 'Reference split')
    base = indexed(REF/'per_image.csv')
    keys = sorted(base)
    parent = values(base, keys, 'parent_fast','parent_fast_ssim')
    trials = []
    for seed in seeds:
        home = SEEDS/f's{seed}'
        path = home/'test.csv'
        verify(sha(path)==read(home/'result.json')['csv_sha'], f'Changed scores for seed {seed}')
        trial = indexed(path)
        verify(np.array_equal(parent, values(trial, keys,'parent_fast','parent_fast_ssim')), 'Parent mismatch')
        trials.append(values(trial, keys))
    runs = group(np.stack(trials), keys)
    paired = group(parent[None], keys)
    diffs = paired - runs
    for i,ds in enumerate([*SIZES, 'macro']):
        for j,m in enumerate(METRICS):
            for a,field in [(runs,m), (diffs, 'loss' if j==0 else 'ssim_loss')]:
                x = a[:,i,j]
                check = summary['stats'][ds][field]
                verify(np.allclose([x.mean(), x.std(ddof=1)],[check['mean'],check['std']],atol=1e-11,rtol=0), ds+field)
    proto = read(SEEDS/'protocol.json')['protocol']
    fps = {(r['output'],r['model']): r for r in rows(REF/'fps.csv')}
    for res in ['720p','1080p']:
        for name,n in [('parent_fast',296013),('fast',198873)]:
            verify(int(fps[res,name]['params'])==n, 'Speed model')
        gain = 100*(float(fps[res,'fast']['fps'])/float(fps[res,'parent_fast']['fps'])-1)
        verify(abs(float(fps[res,'fast']['matched_gain'])-gain)<1e-6, 'FPS ratio')
    verify(proto['parameters']==198873 and proto['seeds']==PLAN, 'Deployment plan')
    local = {
        'ours': record('CUST-S',proto['parameters'],'DIV2K + Flickr2K (deduplicated), distillation',
                       '../../runs/x4/sub200/seeds/README.md',runs[:,:5],note=f'{len(seeds)} training seeds'),
        'parent': record('CUST-296K',296013,'DIV2K','../../runs/x4/sub200/release/srelease/per_image.csv',
                         paired[:,:5],note='8 blocks, CUDA'),
    }
    papers = {}
    old = indexed(BENCH/'all_per_image.csv')
    for r in rows(BENCH/'comparison.csv'):
        k = r['model']
        if r['kind']=='paper':
            papers[k] = record(r['name'],r['params'],r['train'],r['source'],table_values(r),'paper')
        elif k in ('RLFN','EMA','CUST','IMDN','PLKSR-tiny','Graphene','Bicubic'):
            x = values(old, keys, k+'_psnr', k+'_ssim')
            a = group(x[None],keys)[0,:5]
            verify(np.allclose(a, table_values(r),atol=1e-9,rtol=0),f'Reference means for {k}')
            local[k] = record(r['name'],r['params'],r['train'],r['source'],a)
    for k,sub,name,train,url in [
        ('MAN','man_tiny','MAN-tiny','DF2K','https://github.com/icandle/MAN'),
        ('SST','sst_xl_plus','SST-XL+','DFLIP','https://huggingface.co/dslisleedh/SSTXLarge_Plus_DFLIP_X4')]:
        f = BENCH/sub/'per_image.csv'
        meta = read(f.parent/'results.json')
        verify(meta['manifest']==manifest and sha(f)==meta['per_image_sha'], f'Split or hash for {name}')
        verify(not meta['ensemble'] and meta['scale']==4 and len(meta['checks'])==10, 'Protocol')
        a = group(values(indexed(f),keys)[None],keys)[0,:5]
        b = [[meta['scores'][ds][m] for m in METRICS] for ds in SIZES]
        verify(np.allclose(a,b,atol=1e-11,rtol=0), name)
        local[k] = record(name,meta['params'],train,url,a,note=meta['dtype'])
    for name,n,url,table,scores in EXTRA:
        papers[name] = record(name,n,'DF2K',url,scores,'paper',table)
    return local, papers, diffs[:,:,0], fps, summary

def write_csv(f, data):
    with f.open('w',encoding='utf-8-sig',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
