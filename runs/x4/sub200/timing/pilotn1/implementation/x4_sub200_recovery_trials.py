"""Compare recovery recipes on identical crops and complete DIV2K validation trajectories.

Starting weights differ. This is a comparison of full compression workflows,
not an estimate of the effect of a single layer.
"""
import argparse,json,csv
import numpy as np
from x4_sub200_pair import checked,groups,digest,gain,ROOT

def run(args):
    assert all(k.isidentifier() for k in [args.name,*args.trials])
    assert len(args.trials)>=2 and len(set(args.trials))==len(args.trials)
    init,crops,reference=checked(args.trials[0])
    assert init['transition']>0
    ids,order=groups()
    previous=init['transition']
    output=[]
    delta=[]
    info={}
    for name in args.trials:
        cfg,loc,values=checked(name)
        keys={'init','name','spec','source','transition_start','fade_code','n'}
        diffs=sorted(k for k in init.keys()|cfg.keys() if cfg.get(k)!=init.get(k))
        assert not set(diffs)-keys,diffs
        assert np.array_equal(crops,loc)
        assert cfg['transition']==previous
        assert cfg['transition_start']['source_sha']==digest(ROOT/cfg['transition_start']['source'])
        lines=[]
        rng=np.random.default_rng(872947)
        for step in cfg['checkpoints']:
            entry=values[step]
            row={k:entry[k] for k in ('step','mean','top25','top10','p90','under','score','psnr','ssim')}
            output.append(dict(name=name,parameters=cfg['n'],depth=len(cfg['spec']['layers']),
                transition_over=step>previous,**row,hash=entry['sha']))
            lines.append(row)
            if name!=args.trials[0]:
                paired=gain(reference[step],entry,ids,order,rng)
                delta.append(dict(name=name,versus=args.trials[0],step=step,
                    **{k:paired[k] for k in ('gain','lo','hi','hard_gain','score_gain','score_lo','score_hi','wins')}))
        key=min((q for q in lines if q['step']>previous),key=lambda x:x['score'])
        info[name]=dict(n=cfg['n'],depth=len(cfg['spec']['layers']),source=cfg['source'],reference=cfg['init'],
            location_sha=digest(ROOT/name/'locations.npy'),lowest_cost=key,changed_fields=diffs)
        print(name,cfg['n'],key['step'],*[round(key[k],5) for k in ('mean','top25','under','score')])
    folder=ROOT/'selection'
    report=dict(notes='Workflow comparison. Same image locations, HR, augmentation seeds, training data, loss, EMA, LR, optimizer, transition schedule, steps and evaluation. Different initialization and architecture. Bootstrap units are validation images.',
        crops=int(np.prod(crops.shape[:2])),images=int(len(np.unique(crops[:,:,0]))),
        augmented_seed=init['seed'],sampling_seed=init['bank_seed'],trials=info,valid=init['valid_sha'],
        frozen_transition_steps=previous,files={})
    for kind,table in [('trajectories',output),('effects',delta)]:
        path=folder/(args.name+'_'+kind+'.csv')
        with path.open('x',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        report['files'][path.name]=digest(path)
    with (folder/(args.name+'.json')).open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print('verified',report['crops'],'training crops on',report['images'],'training images')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('trials',nargs='+')
    run(p.parse_args())
