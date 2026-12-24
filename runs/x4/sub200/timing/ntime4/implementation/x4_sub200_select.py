"""Rank checkpoints only on DIV2K validation, with emphasis on predictable structure."""
import argparse
import json
import numpy as np
from x4_sub200_quality import ROOT,groups,read

def describe(name):
    ids,top=groups()
    cfg=json.loads((ROOT/name/'config.json').read_text(encoding='utf8'))
    assert cfg['n']<200000
    for q in json.loads((ROOT/name/'valid.json').read_text(encoding='utf8')):
        path=ROOT/name/(q['tag']+'.csv')
        rows=read(path)
        assert len(rows)==100 and [k['id'] for k in rows]==ids
        d=np.asarray([-float(k['delta']) for k in rows])[top]
        assert abs(d.mean()+q['delta'])<1e-6
        top25=d[:25].mean()
        # Prevent an easy-image heavy mean from concealing a structural drop.
        objective=.65*d.mean()+.35*top25
        yield dict(weight=name+'/'+q['tag']+'.pt',sha=q['sha'],params=cfg['n'],n=100,
            mean=d.mean(),top25=top25,top10=d[:10].mean(),p90=np.quantile(d,.9),score=objective,
            under=int((d<.15).sum()),psnr=q['psnr'],ssim=q['ssim'],step=q['step'])

def rank(names):
    selected=[k for name in names for k in describe(name)]
    return sorted(selected,key=lambda k:(k['score'],k['mean'],k['params']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+')
    p.add_argument('--out')
    p.add_argument('--limit',type=int,default=8)
    a=p.parse_args()
    data=rank(a.runs)
    print('weight | parameters | loss | top 25 | top 10 | p90 | under 0.15 | score')
    for item in data[:a.limit]:
        print(item['weight'],item['params'],*[round(item[k],5) for k in ('mean','top25','top10','p90','under','score')])
    if a.out:
        assert a.out.isidentifier()
        dest=ROOT/'selection'/(a.out+'.json')
        dest.parent.mkdir(exist_ok=True)
        report=dict(order='ascending 65% mean loss, 35% loss on the 25 validation images with the largest fixed parent gain over bicubic',
                    validation='DIV2K 0801 to 0900',sets=a.runs,top_ids=[groups()[0][n] for n in groups()[1][:25]],ranking=data)
        with dest.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
