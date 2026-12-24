"""Decompose the spatial diagnostic into fixed local prior and trained predictor."""
import argparse
import numpy as np
import torch
from x4_four_local import LocalPredictor,context_input,layer_norm,reconstruction,box
from train_x4_four import features
# Distances here are diagnostic quantities on a fixed set of patches.
from x4_four_eval import ROOT,read,teacher,tr,setup
from x4_four import load_four


def distances(ctx,goal,mask,head=None):
    valid=(~mask).float()
    prior=box(layer_norm(ctx)*valid,5)/box(valid,5).clamp_min(.001)
    full=head(ctx,mask) if head is not None else prior
    return torch.stack([reconstruction(v,t,mask) for v in (prior,full)
                        for t in (goal,goal.flip((2,3)))],dim=1)


@torch.inference_mode()
def inspect(name='local01',n=100):
    setup()
    folder=ROOT/name
    checkpoint=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    step=checkpoint['step']
    cfg=checkpoint['config']
    assert cfg['method']=='local' and 4<=n<=100 and n%4==0
    head=LocalPredictor().eval()
    head.load_state_dict(checkpoint['head'])
    original=load_four(ROOT/cfg['init'])
    trained=load_four(ROOT/cfg['init'])
    trained.load_state_dict(checkpoint['model'])
    frozen=teacher('cpu')
    rows=tr.get_rows(False)[1][:n]
    m=torch.zeros((4,1,64,64),dtype=torch.bool)
    m.reshape(4,1,16,4,16,4)[:,:,:,1:3,:,1:3]=True
    assert m.sum()==4*1024
    table=[]
    labels=['start_prior','trained_prior','trained_full']
    for start in range(0,n,4):
        batch=[]
        for r in rows[start:start+4]:
            x,_=tr.get_pair(r,False)
            y,z=((dim-64)//2 for dim in x.shape[:2])
            batch.append(torch.from_numpy(x[y:y+64,z:z+64].copy()).permute(2,0,1))
        lr=torch.stack(batch).float()/255
        target=layer_norm(features(frozen.core,lr))
        x=context_input(lr,m)
        a=distances(features(original.core,x),target,m)[:,:2]
        b=distances(features(trained.core,x),target,m,head)
        v=torch.cat((a,b),dim=1)
        for idx,values in enumerate(v.tolist()):
            item=dict(id=rows[start+idx]['id'])
            for i,key in enumerate(labels):
                item[key]=values[2*i]
                item[key+'_reversed']=values[2*i+1]
                item[key+'_penalty']=values[2*i+1]-values[2*i]
            table.append(item)
    out={k:float(np.mean([r[k] for r in table])) for k in table[0] if k!='id'}
    report=dict(name=name,step=step,n=n,distances=out,
                head_reduction=out['trained_prior']-out['trained_full'],
                wins=sum(r['trained_prior']>r['trained_full'] for r in table),
                note='Online context encoder on central 64x64 crops. Lower matched distance is better. Reversal penalty measures spatial sensitivity, not SR quality. Same trained features with or without the learned residual predictor.')
    if step==cfg['steps'] and n==100:
        m0=read(ROOT/'mechanism.json')['methods']['local']
        assert abs(out['trained_full']-m0['matched'])<1.e-6
        assert abs(out['trained_full_reversed']-m0['spatial_shuffle'])<1.e-6
        tr.atomic_json(ROOT/'spatial_prior.json',report)
    path=folder/f'prior_{step:06d}_n{n}'
    tr.atomic_json(path.with_suffix('.json'),report)
    tr.write_rows(path.with_suffix('.csv'),table)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=100)
    a=p.parse_args()
    inspect(n=a.n)
