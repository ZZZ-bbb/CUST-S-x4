"""Publish the independent CUST diagnostics only after consistency checks."""
import csv,json,math
from pathlib import Path

BASE=Path(__file__).resolve().parent
RUN=BASE.parent/'runs'/'x4'/'jepa_ef'
OUT=RUN/'analysis'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def main():
    s=read(RUN/'status.json')
    chk=read(RUN/'check.json')
    a=read(OUT/'cust_regions.json')
    t=read(OUT/'teacher.json')
    assert s['stage']=='complete' and s['step']==chk['steps']==500
    assert chk['same_sampling_as_D'] and chk['same_masks_as_D'] and chk['original_unchanged']
    assert t['n']==a['n']==100 and t['exports_match'] and a['max_abs_psnr_diff']<.0001
    assert read(OUT/'replay_000500.json')['passed']
    speed=read(OUT/'speed.json')
    assert speed['n']==32 and speed['original_unchanged']
    with (OUT/'paired_000500.csv').open(encoding='utf-8-sig') as f:
        table={r['comparison']:r for r in csv.DictReader(f)}
    diff={k:[float(table[k][v]) for v in ('psnr_delta','psnr_ci_low','psnr_ci_high')] for k in ('E-D','F-E','E-A','F-A')}
    assert all(math.isclose(diff[k+'-A'][0],s['valid'][-1][k]['delta'],abs_tol=1e-8) for k in 'EF')
    pub=dict(step=500,pairs=diff,detector=a['mean_share'],retained=[t['per_image']['retained_'+str(n)]['mean'] for n in [2,4,8,16]],
             timing=chk['median_cuda_ms'],bench=speed['median'],initial=s['valid'][0]['E']['psnr'])
    path=BASE/'dist'/'samples'/'cust_analysis.json'
    path.with_suffix('.tmp').write_text(json.dumps(pub,allow_nan=False),encoding='utf8')
    path.with_suffix('.tmp').replace(path)
    print('CUST diagnostics:',pub['retained'],pub['timing'])

if __name__=='__main__':main()
