"""Check all J diagnostics against their source checkpoints before publication."""
import csv
import hashlib
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent
RUN=BASE.parent/'runs'/'x4'/'jepa_j'
AN=RUN/'analysis'
PUBLIC=BASE/'dist'/'samples'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    status=read(RUN/'status.json')
    assert status==read(PUBLIC/'jepa_j.json') and status['stage']=='complete'
    audit=read(AN/'audit.json')
    replay=read(AN/'replay_000500.json')
    cost=read(RUN/'check.json')
    prev=read(RUN.parent/'jepa_gh'/'check.json')
    reg=read(AN/'regions.json')
    pos=read(AN/'position.json')
    ctx=read(AN/'context.json')
    grad=read(AN/'grad.json')
    assert audit['passed'] and replay['passed'] and replay['checks']==10
    assert status['step']==ctx['step']==reg['step']==replay['step']==audit['step']==500
    assert cost['same_sampling_as_D'] and cost['random_masks_as_D'] and cost['original_unchanged']
    assert ctx['images']==reg['n']==pos['validation']['n']==100 and reg['max_full_psnr_error']<1e-4
    assert pos['train']['n']==audit['window_rows']==2000
    assert grad['checkpoint']==ctx['checkpoint_sha256']==sha(RUN/'last.pt')
    assert sha(RUN/'valid_000500.csv')==replay['source_sha256']
    for k in 'RJ':
        assert sha(RUN/f'{k}_000500.pt')==replay['checkpoints'][k]
    with (AN/'paired_000500.csv').open(encoding='utf-8-sig') as f:
        pairs={r['comparison']:r for r in csv.DictReader(f)}
    row=status['valid'][-1]
    for key,comp in [('J','J-G'),('R','R-G'),('JR','J-R')]:
        assert all(math.isclose(row[key][v],float(pairs[comp][c]),abs_tol=1e-9)
                   for v,c in [('delta','psnr_delta'),('low','psnr_ci_low'),('high','psnr_ci_high')])
    pub=dict(step=500,updated=status['updated'],timing=dict(G=prev['median_cuda_ms']['G'],**cost['median_cuda_ms']),
             context=ctx['groups'],positions=pos,regions=reg,gradient=grad['median'],
             deltas={k:row[k]['delta'] for k in ('R','J','JR')})
    path=PUBLIC/'j_analysis.json'
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(pub,indent=2,allow_nan=False),encoding='utf8')
    temp.replace(path)
    print('Validated J checkpoint, aggregate, spatial and latent diagnostics.')

if __name__=='__main__':main()
