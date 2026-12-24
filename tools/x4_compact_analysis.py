"""Audit DIV2K-only selection of CUST bilinear inference options and training arms."""
import csv
import json
from pathlib import Path
import numpy as np
from train_x4 import read_csv,write_rows,atomic_json,MAN,digest
from x4_compact import OUT


def stats(values):
    x=np.asarray(values,dtype=np.float64)
    assert x.ndim==1 and np.isfinite(x).all()
    env=np.random.default_rng(2304).choice(x,(20000,len(x))).mean(1)
    a,b=np.quantile(env,[.025,.975])
    return dict(delta=float(np.mean(x)),lo=a,hi=b,wins=int(sum(x>0)),n=len(x))


def analyze():
    ref={r['id']:r for r in read_csv(OUT/'converted_valid.csv')}
    assert sorted(ref)==[r['id'] for r in read_csv(MAN/'valid_x4.csv')]
    sr,hd=[read_csv(OUT/n/'scores.csv') for n in ('combine01','hold01')]
    for name,items in [('combine01',sr),('hold01',hd)]:
        cfg=json.loads((OUT/name/'config.json').read_text(encoding='utf-8'))
        assert [r['id'] for r in items]==cfg['ids']
        assert cfg['sha']==digest(OUT/'v2_init.pt')
    assert len(sr)==25 and len(hd)==75
    assert set(ref)==set(r['id'] for r in sr+hd)
    table=[]
    for group,rows in [('screen',sr),('holdout',hd),('all',sr+hd)]:
        for k in ['base','base_bounded','4,1.05,1.1','4,1.05,1.1_bounded',
                  '6,1.06,1.1','6,1.06,1.1_bounded','8,1.08,1.10','8,1.08,1.10_bounded']:
            p=np.array([float(r[k+'_p']) for r in rows])
            s=np.array([float(r[k+'_s']) for r in rows])
            ema=np.array([float(ref[r['id']]['EMA_psnr']) for r in rows])
            base_ssim=np.array([float(ref[r['id']]['EMA_ssim']) for r in rows])
            table.append(dict(split=group,variant=k,psnr=p.mean(),ssim=s.mean(),reference=ema.mean(),**stats(p-ema),
                              ds=float((s-base_ssim).mean())))
    write_rows(OUT/'context_ablation.csv',table)
    atomic_json(OUT/'context_ablation.json',dict(rows=table))
    arms=[]
    for ctrl,trial in [('control01','kd01'),('control02','sst01'),('yctrl01','yfit01')]:
        if not (OUT/ctrl/'config.json').is_file():continue
        def cfg(tag):return json.loads((OUT/tag/'config.json').read_text(encoding='utf8'))
        a,b=cfg(ctrl),cfg(trial)
        assert {k for k in a if a[k]!=b[k]}=={'name','mix','teacher_sha'}
        for step in [*a['eval'],a['steps']]:
            path=f'ema_{step:06d}.csv'
            x,y=[read_csv(OUT/i/path) for i in (ctrl,trial)]
            if not x or not y:continue
            assert [r['id'] for r in x]==[r['id'] for r in y]==sorted(ref)
            changes=[float(n['psnr'])-float(m['psnr']) for m,n in zip(x,y)]
            arms.append(dict(control=ctrl,treated=trial,step=step,**stats(changes)))
    write_rows(OUT/'teacher_ablation.csv',arms)
    context={r['id']:r for r in sr+hd}
    fine=[]
    for folder in sorted(OUT.glob('y*')):
        if not (folder/'config.json').is_file():continue
        c=json.loads((folder/'config.json').read_text(encoding='utf8'))
        if c.get('offset')!=8:continue
        for f in sorted(folder.glob('ema_*.csv')):
            rows=read_csv(f)
            if len(rows)!=100:continue
            z=[float(v['psnr'])-float(context[v['id']]['8,1.08,1.10_p']) for v in rows]
            delta_ssim=[float(v['ssim'])-float(context[v['id']]['8,1.08,1.10_s']) for v in rows]
            fine.append(dict(run=folder.name,step=int(f.stem.split('_')[-1]),relative_to='context08 before correction',
                             **stats(z),ds=float(np.mean(delta_ssim))))
    if fine:write_rows(OUT/'context_finetune.csv',fine)
    # All optimization checkpoints, in execution order, with no test-set fields.
    runs=[]
    paths=sorted(OUT.glob('*/valid.json'),key=lambda f:(f.parent/'config.json').stat().st_mtime_ns)
    for path in paths:
        exp=path.parent
        settings=json.loads((exp/'config.json').read_text(encoding='utf8'))
        for row in json.loads(path.read_text(encoding='utf8')):
            values=read_csv(exp/(row['tag']+'.csv'))
            assert len(values)==row['n']==100 and [x['id'] for x in values]==sorted(ref)
            assert abs(np.mean([float(x['psnr']) for x in values])-row['psnr'])<1e-8
            teacher=('SST-XL+' if settings.get('cache') else 'Graphene-light') if settings['mix'] else ''
            runs.append(dict(run=exp.name,init=settings['init'],steps=row['step'],weights=settings['params'],
                             train_dataset=settings.get('dataset','DIV2K'),patch=settings['patch'],batch=settings['batch'],
                             lr=settings['lr'],seed=settings['seed'],objective=settings.get('objective','rgb'),
                             output_teacher=teacher,teacher_mix=settings['mix'],eval='DIV2K 0801-0900',
                             psnr=row['psnr'],ssim=row['ssim'],delta=row['delta'],delta_ssim=row['ds'],
                             wins=row['wins'],n=row['n'],per_image=digest(exp/(row['tag']+'.csv'))))
    write_rows(OUT/'training_summary.csv',runs)
    print(arms[-1],flush=True)


if __name__=='__main__':analyze()
