"""Fit the context and correlation gains using only held-out training crops."""
import argparse
import math
import time
import numpy as np
import torch

from x4_four import load_four,export,count,PARAMS
from x4_four_eval import OUT,ROOT,read,tr,setup
from x4_recovery_eval import D4


def crops(n,device):
    data=read(OUT/'div96/cache.json')
    assert data['config']['manifest']==tr.digest(tr.MAN/'train_x4.csv')
    assert data['sha']==tr.digest(OUT/'div96/pack.npy')
    excluded=set(x[1] for x in read(ROOT/'ridge/calibration.json')['positions'])
    gen=np.random.default_rng(203311)
    sel=[]
    for idx in gen.permutation(len(data['positions'])):
        ident=data['positions'][idx][1]
        if ident in excluded:continue
        assert 1<=int(ident)<=800
        excluded.add(ident)
        sel.append(int(idx))
        if len(sel)==n:break
    assert len(sel)==n
    samples=np.load(OUT/'div96/pack.npy',mmap_mode='r',allow_pickle=False)
    both=torch.tensor(samples[sel],device=device)
    low=both[:,:,:,:3].permute(0,3,1,2).float().div_(255.)
    high=both[:,:,:,3:].reshape(n,96,96,4,4,3).permute(0,5,1,3,2,4).reshape(n,3,384,384)
    return low,high,sel


def adjust(model,shift,meda_gain,cust_gain):
    for block in model.core.feats:
        p=block.patch_size
        assert p+shift<=32
        block.patch_size=p+shift
        ratio=math.sqrt(math.log(p+shift)/math.log(p))
        # MEDA keys, and CUST's packed query including its bias.
        w=block.meda.attn.qkv.weight
        w[30:54].mul_(ratio*meda_gain)
        joint=block.cust.attn.qvg
        joint.weight[:29].mul_(cust_gain)
        joint.bias[:29].mul_(cust_gain)
    return model


@torch.inference_mode()
def main(a):
    setup()
    folder=ROOT/a.name
    folder.mkdir(exist_ok=True)
    src=ROOT/a.start
    started=time.monotonic()
    device=a.device
    if a.recipe:
        probe=read(ROOT/a.recipe/'probe.json')
        h=probe['selected']
        original=load_four(src)
        picked=adjust(original,h['shift'],h['meda'],h['cust'])
        file=folder/'context.pt'
        export(picked,file,source=tr.digest(src),config=h)
        new=load_four(file)
        z=torch.rand(1,3,81,75)
        assert torch.equal(picked(z),new(z))
        tr.atomic_json(folder/'fit.json',dict(init_sha=tr.digest(src),fit=probe['start'],selected=h,
                file_sha=tr.digest(file),windows=[b.patch_size for b in new.core.feats]))
        print(h,flush=True)
        return
    x,y,sel=crops(a.n,device)
    def run(shift=0,meda=1.,cust=1.,passes=1):
        model=adjust(load_four(src,device),shift,meda,cust)
        if passes>1:model=D4(model,passes)
        assert count(model)==PARAMS
        scores=[]
        for z,target in zip(x.split(3),y.split(3)):
            sr=model(z).clamp(0,1).mul(255.).round()
            e=(sr-target)[:,:,16:-16,16:-16]
            e=(e[:,0]*65.481+e[:,1]*128.553+e[:,2]*24.966)/(255.*255.)
            scores.append(-10*torch.log10(e.square().mean((1,2))))
        scores=torch.cat(scores).double().cpu().numpy()
        r=dict(shift=shift,meda=meda,cust=cust,passes=passes,psnr=float(scores.mean()),
               first=float(scores[:len(scores)//2].mean()),second=float(scores[len(scores)//2:].mean()))
        print('trial',round(time.monotonic()-started),r,flush=True)
        return r
    results=[]
    for shift in [0,2,4,6,-2]:
        results.append(run(shift))
    h=max(results,key=lambda d:d['psnr'])['shift']
    for m,c in [(1.04,1.),(.96,1.),(1.,1.07),(1.,.93)]:
        results.append(run(h,m,c))
    best=max(results,key=lambda d:d['psnr'])
    base=results[0]
    check=best['first']>base['first'] and best['second']>base['second']
    if not check:best=base
    picked=adjust(load_four(src),best['shift'],best['meda'],best['cust'])
    file=folder/'context.pt'
    export(picked,file,source=tr.digest(src),config=best)
    new=load_four(file)
    random=torch.rand(1,3,67,84)
    assert torch.equal(new(random),picked(random))
    if a.ensemble:
        results.append(run(best['shift'],best['meda'],best['cust'],8))
    tr.atomic_json(folder/'probe.json',dict(start=a.start,init_sha=tr.digest(src),indices=sel,source='DIV2K train 96x96 crops, 16 HR shave',
                   candidates=results,selected=best,improved_in_both_halves=check,sha=tr.digest(file)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('start')
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--n',type=int,default=36)
    p.add_argument('--ensemble',action='store_true')
    p.add_argument('--recipe',help='Apply the previously fitted gains and window offsets to a later checkpoint')
    main(p.parse_args())
