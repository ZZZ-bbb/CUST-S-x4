"""Publish verified G/H pair intervals, fixed-region results and the gradient probe."""
import csv
import hashlib
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent
RUN=BASE.parent/'runs'/'x4'/'jepa_gh'
AN=RUN/'analysis'

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def table(p):
    with p.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    status=read(RUN/'status.json')
    check=read(RUN/'check.json')
    replay=read(AN/'replay_000500.json')
    audit=read(AN/'audit.json')
    grad=read(AN/'grad.json')
    regions=read(AN/'regions.json')
    assert audit['passed'] and audit['sampling_state_matches_jepa'] and check['same_sampling_as_A']
    assert status['stage']=='complete' and status['step']==check['steps']==regions['step']==audit['step']==500
    assert replay['passed'] and replay['checks']==10 and replay['step']==500
    assert replay['source_sha256']==sha(RUN/'valid_000500.csv')
    for k in 'GH':
        assert replay['checkpoints'][k]==sha(RUN/f'{k}_000500.pt')
    assert grad['fixed_ema'] and grad['sampler_state_verified'] and grad['batches']==20
    assert grad['base_sha']==audit['base_sha256']
    assert regions['n']==100 and regions['max_full_psnr_error']<1e-4
    assert status==read(BASE/'dist'/'samples'/'jepa_gh.json')
    summary={r['arm']:float(r['psnr']) for r in table(AN/'summary_000500.csv')}
    pairs={}
    for r in table(AN/'paired_000500.csv'):
        if r['comparison'] not in ('G-A','H-G','G-EMA','H-EMA'):continue
        assert int(r['step'])==500 and int(r['n'])==100
        d=summary[r['method']]-summary[r['reference']]
        assert math.isclose(d,float(r['psnr_delta']),abs_tol=1e-8)
        pairs[r['comparison']]=dict(mean=d,low=float(r['psnr_ci_low']),high=float(r['psnr_ci_high']),wins=int(r['psnr_wins']))
    assert len(pairs)==4
    for k in 'GH':
        assert math.isclose(summary[k],status['valid'][-1][k]['psnr'],abs_tol=1e-8)
    pub=dict(updated=status['updated'],step=status['step'],n=regions['n'],pairs=pairs,
             timing=check['median_cuda_ms'],regions=regions,gradient=grad['median'],batches=grad['batches'])
    path=BASE/'dist'/'samples'/'gh_analysis.json'
    path.with_suffix('.tmp').write_text(json.dumps(pub,allow_nan=False,indent=2),encoding='utf8')
    path.with_suffix('.tmp').replace(path)
    print('Verified and published',path)

if __name__=='__main__':main()
