"""Compare sampling priorities against the deployed candidate on training images only.

Both maps see exactly the same 10 crops per image and the same randomized
tie-breaking noise. This reports a training difficulty diagnostic. It is
neither PSNR on the validation set nor a measure of recovery after training.
"""
import argparse,csv,json
import numpy as np
from x4_sub200_focus import checked,lookup,priority,integral,STEP
from x4_sub200 import ROOT
from x4_four_eval import tr

def run(a):
    assert all(k.isidentifier() for k in (a.current,a.old,a.name))
    left=checked(a.old,'mentor')
    right=checked(a.current,'mentor')
    assert len(left)==len(right)==3391
    images=tr.read_csv(ROOT/a.current/'frames.csv')
    previous=tr.read_csv(ROOT/a.old/'frames.csv')
    for p,q in zip(images,previous):
        assert all(p[k]==q[k] for k in ('row','dataset','id','lr_sha','hr_sha'))
    records=[]
    rng=np.random.default_rng(a.seed)
    for i,(v,z) in enumerate(zip(left,right)):
        assert v.shape==z.shape and np.array_equal(v[...,1],z[...,1])
        h,w,_=z.shape
        old,now=integral(v),integral(z)
        for p in (64,128):
            # Aligned 8-LR-pixel positions make the integral sums exact.
            # Regular training can also draw unaligned positions.
            t,l=rng.integers([0,0],[h-p//STEP+1,w-p//STEP+1],size=(10,2)).T*STEP
            past=lookup(old,t,l,p)
            current=lookup(now,t,l,p)
            assert np.array_equal(current[1],past[1])
            noise=.055*rng.gumbel(size=10)
            j=int(np.argmax(priority(past)+noise))
            k=int(np.argmax(priority(current)+noise))
            gap=10.*np.log10((current[0]+4.)/(current[1]+4.))
            records.append(dict(index=i,patch=p,random=float(gap[0]),old=float(gap[j]),
                current=float(gap[k]),same_index=int(j==k),random_best=float(gap.max())))
    out=[]
    for p in (64,128):
        items=[r for r in records if r['patch']==p]
        assert len(items)==3391
        gap=np.asarray([[r[k] for k in ('random','old','current')] for r in items])
        d=gap[:,2]-gap[:,1]
        # Keep peak memory modest even with a full CPU image pool active.
        boot=np.concatenate([d[rng.integers(len(d),size=(100,len(d)))].mean(1) for _ in range(60)])
        lo,hi=np.percentile(boot,[2.5,97.5])
        summary=dict(patch=p,n=len(items),mean=dict(zip(('uniform','previous','current'),map(float,gap.mean(0)))),
            elevated=dict(zip(('uniform','previous','current'),map(int,(gap>.15).sum(0)))),
            same=int(sum(r['same_index'] for r in items)),change=float(d.mean()),lo=float(lo),hi=float(hi))
        out.append(summary)
        print(summary)
    folder=ROOT/'selection'
    table=folder/(a.name+'.csv')
    with table.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    obj=dict(source='Training difficulty only. Full-frame core Y, plus a floor of four 8-bit squared levels. Ten locations per image. A larger value means a more challenging region.',
        seed=a.seed,current=a.current,old=a.old,table_sha=tr.digest(table),records=out,
        hashes={k:tr.digest(ROOT/k/'finished.json') for k in (a.current,a.old)})
    with (folder/(a.name+'.json')).open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('current')
    p.add_argument('--old',default='focus6')
    p.add_argument('--seed',type=int,default=853871)
    run(p.parse_args())
