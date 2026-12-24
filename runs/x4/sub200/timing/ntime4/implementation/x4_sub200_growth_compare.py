"""Compare added CP directions or relative loss, holding crops and schedule fixed."""
import argparse, json, csv
import numpy as np
from x4_sub200_quality import ROOT,groups
from x4_sub200_budget import digest
from x4_sub200_pair import document,gain
from x4_sub200_select import describe

def verified(name):
    folder=ROOT/name
    cfg=document(folder/'config.json')
    assert cfg['name']==name and cfg['source']==digest(ROOT/cfg['init'])
    assert cfg['data'] in ('transfer','stream')
    assert document(folder/'sampling.json')['location_sha']==digest(folder/'locations.npy')
    x=np.load(folder/'locations.npy',allow_pickle=False)
    assert x.shape==(cfg['steps'],cfg['batch'],4)
    assert x[:,:,0].min()>=0 and x[:,:,0].max()<3391
    val={row['step']:row for row in describe(name)}
    assert sorted(val)==cfg['checkpoints']
    assert all(row['sha']==digest(ROOT/row['weight']) for row in val.values())
    return cfg,x,val

def run(a):
    assert all(e.isidentifier() for e in (a.name,a.left,a.right))
    left,x,A=verified(a.left)
    right,y,B=verified(a.right)
    changed={k for k in set(left)|set(right) if left.get(k)!=right.get(k)}
    if a.relative:
        assert changed=={'name','relative','relative_code'},changed
        assert left['kd']==right['kd'] and left['source']==right['source'] and right['relative']>0.
        checked=dict(sha=right['source'],relative=right['relative'],code=right['relative_code'])
        info=dict(add=[])
    else:
        assert changed=={'name','init','source','n','spec'},changed
        grow=ROOT/right['init']
        from x4_sub200_grow import verify
        checked=verify(grow)
        info=document(grow.parent/'config.json')
        assert info['source']==left['source'] and checked['sha']==right['source']
        assert info['before']==left['spec'] and info['spec']==right['spec']
    assert np.array_equal(x,y)
    ids,order=groups()
    rng=np.random.default_rng(304366)
    paired=[]
    for step in sorted(A):
        z=gain(A[step],B[step],ids,order,rng)
        z['base_loss']=z.pop('plain_loss')
        z['trial_loss']=z.pop('with_kd_loss')
        z['base_under']=z.pop('plain_under')
        z['trial_under']=z.pop('kd_under')
        paired.append(z)
    doc=dict(order='right minus left validation PSNR, with paired bootstrap over validation images',
        intervention='relative loss' if a.relative else 'CP rank',
        trials=[a.left,a.right],training_locations=digest(ROOT/a.left/'locations.npy'),
        images=int(len(np.unique(x[:,:,0]))),crops=int(np.prod(x.shape[:2])),growth=info['add'],
        parameters=[left['n'],right['n']],initial=checked,
        validation=left['valid_sha'],paired=paired)
    path=ROOT/'selection'/(a.name+'.csv')
    with path.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    with path.with_suffix('.json').open('x',encoding='utf8') as f:
        json.dump(doc,f,indent=2)
    print('Checkpoints',len(paired),'training crops',doc['crops'],'frames',doc['images'])
    for z in paired:print(z['step'],*[round(z[k],6) for k in ('gain','lo','hi','hard_gain','score_gain','score_lo','score_hi')])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('left')
    p.add_argument('right')
    p.add_argument('--relative',action='store_true')
    run(p.parse_args())
