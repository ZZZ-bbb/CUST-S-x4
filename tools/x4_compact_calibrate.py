"""Fit a single subpixel correction with a 3x3 kernel to DIV2K training residuals.
This uses 144 stored scalars if deployed. No validation or test image enters the fit.
"""
import argparse
import json
import time
import torch
import torch.nn.functional as F
import numpy as np
from train_x4 import get_rows,MAN,digest,atomic_json,write_rows
from x4_compact import OUT,setup
from x4_compact_fast import load_deploy


def fit_tiles(cache,seed,n):
    folder=OUT/cache
    info=json.loads((folder/'cache.json').read_text(encoding='utf8'))
    assert info['config']['channels']==51 and info['config']['dataset']=='DIV2K'
    assert info['config']['manifest']==digest(MAN/'train_x4.csv')
    assert info['finished'] and digest(folder/'pack.npy')==info['sha']
    records={r['id']:[] for r in get_rows(False)[0]}
    for i,(dataset,idx,y,x) in enumerate(info['positions']):
        assert dataset=='DIV2K'
        records[idx].append(i)
    g=np.random.default_rng(seed)
    selected=[g.choice(records[k]) for k in g.permutation(sorted(records))[:n]]
    patches=np.load(folder/'pack.npy',mmap_mode='r',allow_pickle=False)
    return patches,selected,[info['positions'][i] for i in selected],info['sha']


def symmetrize(weight):
    # Apply the same dihedral transformation to the 4x4 HR phases and 3x3 LR patch.
    v=weight.reshape(4,4,3,3)
    group=[]
    for k in range(4):
        w=v.rot90(k,[0,1]).rot90(k,[2,3])
        group.extend([w,w.flip((1,3))])
    return torch.stack(group).mean(0).reshape(16,9)


def recover(acc):
    output={}
    for name,(xx,xy,yy) in acc.items():
        ridge=1e-6*torch.eye(9,dtype=xx.dtype)*xx.diag().mean()
        xx,xy,yy=xx.cpu(),xy.cpu(),yy.cpu()
        weight=symmetrize(torch.linalg.solve(xx+ridge.cpu(),xy).T)
        loss=yy-2*(xy.T*weight).sum()+(weight*(weight@xx)).sum()
        assert torch.isfinite(weight).all()
        output[name]=dict(weight=weight.tolist(),gain_est_db=10*float(torch.log10(yy/loss)),dc=float(weight.sum()/16))
    return output


def prepared(z):
    # Grayscale is a linear combination; the same phase weights are shared by RGB.
    return .299*z[:,0:1]+.587*z[:,1:2]+.114*z[:,2:3]


@torch.inference_mode()
def run(a):
    setup()
    start=time.monotonic()
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    m=load_deploy(OUT/a.weight,a.device)
    data,indices,coords,sha=fit_tiles(a.cache,a.seed,a.images)
    config=dict(args=vars(a),model_sha=digest(OUT/a.weight),data_sha=sha,positions=coords)
    atomic_json(folder/'config.json',config)
    acc={}
    for i in range(0,len(indices),a.batch):
        piece=data[indices[i:i+a.batch],8:88,8:88,:].copy()
        batch=torch.from_numpy(piece).to(a.device).float().div_(255)
        x=batch[...,:3].permute(0,3,1,2).contiguous()
        y=batch[...,3:].reshape(-1,80,80,4,4,3).permute(0,5,1,3,2,4).reshape(-1,3,320,320)
        z=m(x).clamp_(0,1)
        residual=x-F.interpolate(z,scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
        error=prepared(y-z)
        gt=F.pixel_unshuffle(error,4)[:,:,8:-8,8:-8].flatten(2).transpose(1,2)
        # Approximate the derivative of per-image log MSE for small corrections.
        norm=(gt.square().mean((1,2),keepdim=True)+.000025).rsqrt()
        target=(gt*norm).reshape(-1,16).double()
        for tag,limit in [('raw',None),('quarter',.25),('half',.5),('one',1.),('two',2.)]:
            t=residual if limit is None else residual.clamp(-limit/255,limit/255)
            low=prepared(t)[:,:,7:-7,7:-7]
            features=F.unfold(low,3).transpose(1,2)
            flat=(features*norm).reshape(-1,9).double()
            if tag not in acc:acc[tag]=[0.,0.,0.]
            acc[tag][0]+=flat.T@flat
            acc[tag][1]+=flat.T@target
            acc[tag][2]+=target.square().sum()
        done=min(i+a.batch,len(indices))
        if done%80==0 or done==len(indices):
            result=recover(acc)
            print(done,round(time.monotonic()-start,1),[(k,round(v['gain_est_db'],6),round(v['dc'],4)) for k,v in result.items()],flush=True)
            atomic_json(folder/'kernels.json',dict(fitted=done,weights=result,sha=config['model_sha'],elapsed=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--cache',default='div96')
    p.add_argument('--weight',default='full01/ema_005000.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--images',type=int,default=800)
    p.add_argument('--seed',type=int,default=9941)
    run(p.parse_args())
