"""DIV2K-only diagnostics for four-block CUST, without benchmark access."""
import datetime
import itertools
import json
import time
from pathlib import Path

import torch
import numpy as np

import train_x4 as tr
from x4_compact import count, OUT, BASE, setup
from x4_compact_fast import load_deploy
from x4_four import PARAMS, WINDOWS, from_eight, export, load_four

ROOT = OUT.parent / 'four'
ROOT.mkdir(exist_ok=True,parents=True)
TEACHER = OUT / 'compact_x4.pt'
SHA = 'eee134f4933d7625ee57d243ca4234010fdff429d16e2c3444c924d14314452d'
PUB = BASE / 'dashboard/dist/samples/four.json'
THRESHOLD = 0.10


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def stamp():
    return datetime.datetime.now().isoformat(timespec='seconds')


def update(**fields):
    current = read(ROOT/'live.json') if (ROOT/'live.json').is_file() else {}
    current.update(fields)
    current.update(updated=stamp(), params=PARAMS, baseline_params=296013, threshold=THRESHOLD)
    for p in (ROOT/'live.json', PUB):
        for j in range(20):
            try:
                tr.atomic_json(p,current)
                break
            except PermissionError:
                if j==19:raise
                time.sleep(.08)


def teacher(device='cuda'):
    assert tr.digest(TEACHER)==SHA
    return load_deploy(TEACHER,device).eval().requires_grad_(False)


def reference():
    obj=read(OUT/'locked_valid/verified.json')
    source=OUT/'locked_valid/per_image.csv'
    assert obj['config']['model_sha']==SHA and tr.digest(source)==obj['audit']['score_file_sha']
    assert obj['config']['manifest']==tr.digest(tr.MAN/'valid_x4.csv')
    ref=tr.read_csv(source)
    assert len(ref)==100
    return ref


def pairs():
    valid=tr.get_rows(False)[1]
    data=[]
    for rec in valid:
        x,y=tr.get_pair(rec,False)
        data.append(tuple(torch.from_numpy(v.copy()).to('cuda').permute(2,0,1)[None] for v in (x,y)))
    return valid,data


@torch.inference_mode()
def validate(net, valid, data, folder, tag, progress=None, subset=None):
    ref=reference()
    assert len(valid)==len(data)==len(ref)
    assert [r['id'] for r in valid]==[r['id'] for r in ref]
    ids=list(range(100)) if subset is None else list(subset)
    net.eval()
    stats=[]
    for j,i in enumerate(ids):
        x,y=data[i]
        sr=net(x.float()/255).clamp(0,1).mul(255).round()
        assert sr.shape==y.shape
        stats.append(tr.metrics(y,sr))
        if progress and ((j+1)%20==0 or j+1==len(ids)):progress(j+1,len(ids))
    z=torch.stack(stats).cpu().double().numpy()
    assert np.isfinite(z).all()
    base=np.array([[float(ref[i]['psnr']),float(ref[i]['ssim'])] for i in ids])
    delta=z-base
    score=dict(tag=tag,n=len(ids),psnr=float(z[:,0].mean()),ssim=float(z[:,1].mean()),
               reference=float(base[:,0].mean()),ssim_ref=float(base[:,1].mean()),
               delta=float(delta[:,0].mean()),ds=float(delta[:,1].mean()),wins=int((delta[:,0]>0).sum()))
    rows=[dict(id=ref[i]['id'],psnr=z[j,0],ssim=z[j,1],reference=base[j,0],ssim_reference=base[j,1],
               delta=delta[j,0],ds=delta[j,1]) for j,i in enumerate(ids)]
    tr.write_rows(folder/(tag+'.csv'),rows)
    print(stamp(),tag,score,flush=True)
    return score


def calibration(n=64,p=64):
    meta=read(OUT/'div96/cache.json')
    assert meta['config']['manifest']==tr.digest(tr.MAN/'train_x4.csv')
    assert meta['sha']==tr.digest(OUT/'div96/pack.npy')
    assert meta['config']['dataset']=='DIV2K' and meta['config']['channels']==51
    gen=np.random.default_rng(3418)
    raw=np.load(OUT/'div96/pack.npy',mmap_mode='r',allow_pickle=False)
    indices=gen.choice(len(raw),n,replace=False)
    a=(96-p)//2
    r=torch.tensor(raw[indices,a:a+p,a:a+p], device='cuda').float().div_(255)
    assert all(1<=int(meta['positions'][i][1])<=800 for i in indices)
    x=r[...,:3].permute(0,3,1,2).contiguous()
    y=r[...,3:].reshape(n,p,p,4,4,3).permute(0,5,1,3,2,4).reshape(n,3,p*4,p*4)
    return x,y,indices.tolist()


@torch.inference_mode()
def prune():
    setup()
    start=time.monotonic()
    folder=ROOT/'prune'
    folder.mkdir(exist_ok=True)
    cfg=dict(parent=SHA,blocks=4,parameters=PARAMS,windows=list(WINDOWS),seed=3418,
             split='DIV2K train 0001-0800 for ranking, DIV2K valid 0801-0900 for full resolution',
             ranking='mean Y PSNR over 64 LR tiles, crop 8 HR px, all 70 4-of-8 subsequences',
             severe_drop_db=THRESHOLD,valid_manifest=tr.digest(tr.MAN/'valid_x4.csv'),
             train_manifest=tr.digest(tr.MAN/'train_x4.csv'),device=torch.cuda.get_device_name())
    tr.atomic_json(folder/'config.json',cfg)
    update(stage='prune',name='direct',step=0,steps=70,valid=[],runs=[],config=cfg)
    parent=teacher()
    tiles,gt,idx=calibration()
    tr.atomic_json(folder/'train_indices.json',idx)
    lum=tiles.new_tensor([65.481,128.553,24.966]).reshape(1,3,1,1)
    def tile_score(model):
        out=[]
        for x,y in zip(tiles.split(8),gt.split(8)):
            p=model(x).clamp(0,1).mul(255).round().div(255)
            dy=((p-y)*lum).sum(1)/255
            out.append(-10*dy[:,8:-8,8:-8].square().mean((1,2)).clamp_min(1e-12).log10())
        return torch.cat(out)
    base=tile_score(parent)
    print('eight',float(base.mean()),flush=True)
    compare=[]
    for j,keep in enumerate(itertools.combinations(range(1,9),4),1):
        if j==1:
            student=from_eight(parent,keep).cuda()
            # Validate the constructor against a literal prefix on the same weights.
            eight=parent.core.feats
            parent.core.feats=eight[:4]
            xx=tiles[:2]
            assert torch.equal(parent(xx),student(xx))
            parent.core.feats=eight
        else:
            for b,k in zip(student.core.feats,keep):b.load_state_dict(parent.core.feats[k-1].state_dict())
        v=tile_score(student)
        key=''.join(map(str,keep))
        rec=dict(keep=key,psnr=float(v.mean()),delta=float((v-base).mean()))
        compare.append(rec)
        if j%5==0 or j==1:
            print(stamp(),'prune',j,rec,max(compare,key=lambda d:d['psnr']),flush=True)
            update(step=j,lead=max(compare,key=lambda d:d['psnr']))
    ordered=sorted(compare,key=lambda d:-d['psnr'])
    tr.write_rows(folder/'screen.csv',ordered)
    best=ordered[0]['keep']
    tr.atomic_json(folder/'selected.json',dict(best=best,ranking=ordered,train_n=64,teacher=float(base.mean())))
    update(stage='validation',step=0,steps=100,screen=ordered[:5])
    valid,data=pairs()
    values=[]
    for key in dict.fromkeys(['1234',best]):
        tag='cut_'+key
        path=folder/(tag+'.pt')
        m=from_eight(parent,[int(i) for i in key]).cuda()
        export(m,path,source_sha=SHA,keep=key)
        assert torch.equal(m(tiles[:2]),load_four(path,'cuda')(tiles[:2]))
        def report(i,n):
            update(stage='validation',name=tag,step=i,steps=n,valid=values)
        report(0,100)
        score=validate(m,valid,data,folder,tag,report)
        values.append(dict(score,keep=key,sha=tr.digest(path)))
        tr.atomic_json(folder/'valid.json',values)
        update(valid=values)
    severe=-values[-1]['delta']>=THRESHOLD
    update(stage='screened',severe=severe,valid=values,step=100)
    print('Done',best,severe,time.monotonic()-start,flush=True)


if __name__=='__main__':
    prune()
