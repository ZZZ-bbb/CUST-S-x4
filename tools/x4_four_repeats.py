"""Check sensitivity to training seeds. This uses only the DIV2K validation set."""
import argparse
import numpy as np
from x4_four_eval import ROOT,tr,read
from x4_four_review import paired_effect,review,compare_csv
from x4_four_benchmark import record


def comparison(prefix,numbers,kind):
    values=[]
    entries=[]
    controls=set()
    for i in numbers:
        f=ROOT/f'pair{i:02d}'
        first=read(ROOT/'pair01/config.json')
        cfg=read(f/'config.json')
        assert all(cfg[key]==first[key] for key in first if key not in ('seed','name','eval','checkpoint_steps'))
        assert cfg['steps']==8000 and read(f/'status.json')['stage']=='paired_complete'
        review(f)
        prior=f/'plain_008000.pt'
        pa=record(str(prior.relative_to(ROOT)))
        if kind=='jepa':
            q=f/'jepa_008000.pt'
        else:
            d=ROOT/f'{prefix}{i:02d}'
            local_cfg=read(d/'config.json')
            for key in ['seed','steps','patch','batch','lr','head_lr','warmup','decay','init_sha','teacher_sha','train_sha','valid_sha']:
                assert local_cfg[key]==cfg[key],key
            assert local_cfg['replay']==f.name and local_cfg['method']=='local' and local_cfg['aux']==.0015 and not local_cfg['taper']
            assert read(d/'replayed.json')['sampler_state_match']
            q=d/'ema_008000.pt'
        pb=record(str(q.relative_to(ROOT)))
        effect=compare_csv(q.with_suffix('.csv'),prior.with_suffix('.csv'),kind,'plain')
        assert abs(effect['delta']-(pb['validation']-pa['validation']))<1.e-8
        m=read(f/'audit.json')['markers']
        assert len(m)==5
        controls.add(tuple(k['lr'] for k in m))
        entries.append(dict(seed=cfg['seed'],plain=pa['validation'],candidate_score=pb['validation'],**effect))
        a,b=(tr.read_csv(path.with_suffix('.csv')) for path in (prior,q))
        diff=np.array([[float(y[k])-float(x[k]) for k in ['psnr','ssim']] for x,y in zip(a,b)])
        values.append(diff)
    assert len(set(r['seed'] for r in entries))==len(entries)==len(controls)
    v=np.stack(values)
    avg=paired_effect(a,v.mean(axis=0),kind,'plain')
    psnrs=v.mean(axis=1)[:,0]
    assert abs(avg['delta']-psnrs.mean())<1.e-8
    return dict(entries=entries,mean=avg,between_seed_sd=float(psnrs.std(ddof=1)) if len(psnrs)>1 else None)


def main(n,local):
    assert n>=local>=1
    data=dict(jepa=comparison('',range(1,n+1),'jepa'),local=comparison('local',range(1,local+1),'local'),
              note='Within each seed all training examples and augmentations match. Means use each seed equally. Bootstrap pairs validation images after averaging the deltas over seeds; intervals do not incorporate training uncertainty.')
    tr.atomic_json(ROOT/'replications.json',data)
    for k in ['jepa','local']:
        d=data[k]
        print(k,'paired',[(v['seed'],round(v['delta'],6)) for v in d['entries']],
              'average',d['mean']['delta'],'seed sd',d['between_seed_sd'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--local',type=int,required=True)
    a=p.parse_args()
    main(a.n,a.local)
