"""Compare JEPA weights on the same DIV2K validation pairs."""
import argparse
import json
from hashlib import sha256
from x4_jepa_s_review import GH, RJ, RUN as S, EMA, check, parse, analyze, save, np

WEIGHTS={'S':.0005,'T':.005,'T2':.01,'T3':.02}
def root(k):
    return S.parent/('jepa_'+k.lower())

def review(step,arm='T'):
    history=list(WEIGHTS)[:list(WEIGHTS).index(arm)+1]
    settings,prior=[json.loads((root(k)/'config.json').read_text(encoding='utf8')) for k in (arm,'S')]
    check(prior['aux_weight']==0.0005 and settings==dict(prior,aux_weight=WEIGHTS[arm]),'settings')
    modes={'G':GH,'J':RJ,**{k:root(k) for k in history}}
    keys={}
    for i in (len(history)-1,len(history)-2):
        name=history[i]
        for n,target in enumerate([*reversed(history[:i]),'J','G','EMA']):
            keys[name+'-'+target]=(name,name+('' if n==0 else target))
    ema=parse(EMA.read_bytes(),['EMA'],EMA)
    def load(t):
        values=ema.copy()
        for i,(name,run) in enumerate(modes.items()):
            path=run/f'valid_{t:06d}.csv'
            raw=path.read_bytes()
            if i<2: check(sha256(raw).hexdigest()==settings['reference_digest'][str(t)][i],'reference digest')
            values.update(parse(raw,[name],path))
        return values
    start,cur=load(0),load(step)
    check(all(np.array_equal(v,ema['EMA']) for v in start.values()),'inconsistent base')
    summary,pairs,detail=analyze(start,cur,step,list(modes),tuple(keys))
    snap={r:next(v for v in json.loads((root(r)/'scores.json').read_text()) if v['step']==step) for r in history[-2:]}
    for row in pairs:
        key=row['comparison']
        name,field=keys[key]
        expected=snap[name][field]
        for col,k in [('delta','delta'),('ci_low','low'),('ci_high','high'),('wins','wins')]:
            check(abs(row['psnr_'+col]-expected[k])<1e-10,'validation mismatch '+key)
        print(key,'{psnr_delta:+.7f} [{psnr_ci_low:+.7f}, {psnr_ci_high:+.7f}]'.format(**row))
    AN=root(arm)/'analysis'
    AN.mkdir(parents=True,exist_ok=True)
    for name,rows in [('summary',summary),('paired',pairs),('per_image',detail)]:
        save(AN/f'{name}_{step:06d}.csv',rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=('T','T2','T3'),default='T')
    arm=parser.parse_args().arm
    for n in (100,500):
        if (root(arm)/f'valid_{n:06d}.csv').exists():
            review(n,arm)
