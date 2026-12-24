"""Audit two matched training trajectories using only their DIV2K validation records."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from x4_sub200_quality import ROOT,read,groups
from x4_sub200_budget import digest
from x4_sub200_select import describe

def document(path):
    return json.loads(path.read_text(encoding='utf8'))

def checked(name):
    folder=ROOT/name
    config=document(folder/'config.json')
    assert config['name']==name and config['data']=='transfer' and config.get('secondary')
    assert config['source']==digest(ROOT/config['init'])
    assert config['secondary_sha']==digest(ROOT/config['secondary']/'finished.json')
    assert config['focus_sha']==digest(ROOT/config['focus']/'finished.json')
    sampling=document(folder/'sampling.json')
    assert digest(folder/'locations.npy')==sampling['location_sha']
    history=np.load(folder/'locations.npy',allow_pickle=False)
    assert history.shape==(config['steps'],config['batch'],4)
    assert history[:,:,0].min()>=0 and history[:,:,0].max()<3391
    events={v['step']:v for v in describe(name)}
    assert sorted(events)==config['checkpoints']
    for v in events.values():assert v['sha']==digest(ROOT/v['weight'])
    return config,history,events

def gain(plain,kd,ids,ordering,rng):
    samples=[]
    for item in (plain,kd):
        rows=read((ROOT/item['weight']).with_suffix('.csv'))
        assert [v['id'] for v in rows]==ids
        samples.append(np.array([float(v['psnr']) for v in rows])[ordering])
    difference=samples[1]-samples[0]
    assert abs(difference.mean()-plain['mean']+kd['mean'])<1e-6
    assert abs(difference[:25].mean()-plain['top25']+kd['top25'])<1e-6
    # Each bootstrap sample takes paired observations within each quartile.
    strata=np.arange(4)[None,:,None]*25
    index=rng.integers(25,size=(16000,4,25))+strata
    b=difference[index]
    mean=b.mean((1,2))
    hard=b[:,0].mean(1)
    score=mean*.65+hard*.35
    lower,upper=np.quantile(mean,[.025,.975])
    a,c=np.quantile(score,[.025,.975])
    return dict(step=kd['step'],plain_loss=plain['mean'],with_kd_loss=kd['mean'],
        gain=float(difference.mean()),lo=lower,hi=upper,hard_gain=float(difference[:25].mean()),
        score_gain=plain['score']-kd['score'],score_lo=a,score_hi=c,
        wins=int((difference>0).sum()),plain_under=int(plain['under']),kd_under=int(kd['under']))

def compare(a):
    assert all(k.isidentifier() for k in (a.name,a.first,a.second))
    c1,p,r1=checked(a.first)
    c2,q,r2=checked(a.second)
    diffs={k for k in c1.keys()|c2.keys() if c1.get(k)!=c2.get(k)}
    assert diffs=={'name','kd','teacher_sha'},diffs
    assert c1['kd']==0.<c2['kd']
    assert np.array_equal(p,q)
    ids,order=groups()
    rng=np.random.default_rng(304366)
    result=[gain(r1[step],r2[step],ids,order,rng) for step in c1['checkpoints']]
    directory=ROOT/'selection'
    dest=directory/(a.name+'.csv')
    with dest.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    audit=dict(crop_sha=digest(ROOT/a.first/'locations.npy'),source=c1['source'],n=c1['n'],seeds=[c1['seed'],c1['bank_seed']],
        trials=[a.first,a.second],kd=c2['kd'],samples=int(p.shape[0]*p.shape[1]),
        distinct=int(len(np.unique(p[:,:,0]))),sst_count=int((p[:,:,3]<0).sum()),
        focused=int((p[:,:,3]==10).sum()),uniform=int((p[:,:,3]==1).sum()),
        valid=c1['valid_sha'],paired_delta='PSNR with extra output supervision minus PSNR with only real HR in the loss.',
        notes='Same training images, crop coordinates, augmentation sequence, optimizer, schedule, EMA and branch withdrawal. Intervals resample validation images, not training seeds.',
        table=digest(dest),results=result)
    (directory/(a.name+'.json')).write_text(json.dumps(audit,indent=2),encoding='utf8')
    print('paired crops',audit['samples'],'distinct frames',audit['distinct'],'SST',audit['sst_count'])
    for row in result:
        print(row['step'],*[round(row[k],5) for k in ('plain_loss','with_kd_loss','gain','lo','hi','hard_gain','score_gain')])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('first')
    p.add_argument('second')
    compare(p.parse_args())
