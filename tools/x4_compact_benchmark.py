"""Final locked comparison for compact SR. A single pass per model; test data never enter training."""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from train_x4 import MAN,digest,read_csv,write_rows,metrics,atomic_json
from train_x4_compact import PUB,stamp
from x4_benchmark import SIZE as TEST_SIZES,check_manifest,load_images,tensor,scores
from x4_cust_dino import SHA
from x4_compact import OUT,count,setup,from_ema
from x4_compact_fast import load_deploy,DEPLOY_SIZE


def paired(rows,label):
    data=np.array([[v[k] for k in ('psnr','ssim','reference','ssim_reference')] for v in rows],dtype=np.float64)
    assert np.isfinite(data).all()
    a,b,c,d=data.mean(0)
    dp,ds=(data[:,:2]-data[:,2:]).T
    # Equal weight per image, paired resampling within each dataset.
    rng=np.random.default_rng(2304)
    sets=np.array([r['dataset'] for r in rows])
    sums=np.zeros((20000,2))
    for key in sorted(set(sets)):
        idx=np.flatnonzero(sets==key)
        for n in range(0,len(sums),2000):
            ix=rng.choice(idx,size=(2000,len(idx)))
            sums[n:n+2000,0]+=dp[ix].sum(1)
            sums[n:n+2000,1]+=ds[ix].sum(1)
    ci=np.quantile(sums/len(dp),[.025,.975],axis=0)
    return dict(dataset=label,n=len(dp),psnr=a,ssim=b,reference=c,ssim_reference=d,
                delta=a-c,ds=b-d,lo=ci[0,0],hi=ci[1,0],ssim_lo=ci[0,1],ssim_hi=ci[1,1],
                wins=int(sum(dp>0)),ties=int(sum(dp==0)),losses=int(sum(dp<0)),
                median=float(np.median(dp)),min=float(dp.min()),max=float(dp.max()))


@torch.inference_mode()
def run(a):
    setup()
    start=time.monotonic()
    model_path=Path(a.model).resolve()
    folder=OUT/a.name
    folder.mkdir(parents=True,exist_ok=True)
    cp=torch.load(model_path,map_location='cpu',weights_only=True)
    net=load_deploy(model_path,'cuda')
    ref=from_ema().cuda()
    num_weights=sum(t.numel() for t in cp['params'].values())
    assert count(ref)==309213
    assert count(net)==num_weights==cp['count']<300000
    assert not list(net.buffers())
    sets={'DIV2K':100} if a.valid else TEST_SIZES
    files=[r for r in read_csv(MAN/'valid_x4.csv')] if a.valid else check_manifest()
    assert len(files)==sum(sets.values())
    details=[]
    checks=[]
    table=[]
    records={}
    if not a.valid:
        records={(r['dataset'],r['id']):r for r in read_csv(OUT.parent/'benchmark_x4/per_image.csv')}
        assert len(records)==328
    config=dict(checkpoint=model_path.name,model_sha=digest(model_path),parameters=count(net),stored_scalars=num_weights,
                state_buffers=len(list(net.buffers())),reference_sha=SHA,reference_parameters=count(ref),
                ref_key='params_ema',vote='none',dtype='fp32',tf32=False,
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                split='valid' if a.valid else 'test',sets=sets,manifest=digest(MAN/('valid_x4.csv' if a.valid else 'test.csv')),
                metric='full image, RGB uint8, 4px crop, BT.601 Y, float64 PSNR/SSIM, 11x11 Gaussian sigma=1.5',
                group=cp['group'],flank=cp.get('flank',32),offset=cp['offset'],backend=cp['style'],info=cp['info'],
                sizes=cp.get('sizes'),ranks=cp.get('ranks'),reuse=cp.get('reuse','regular'),
                format=cp['format'],reduction=cp.get('reduction','none'),half_code_correction=cp.get('half_code_correction',False))
    if model_path.name=='compact_x4.pt':
        decision=json.loads((OUT/'selection.json').read_text(encoding='utf8'))
        assert decision['sha256']==config['model_sha']
        assert decision['selected']['params']==num_weights
        assert decision['validation_sha']==digest(OUT/decision['validation_run']/'scores.csv')
        assert decision['training_sha']==cp['info']['source_sha256']
        config['selection_sha']=digest(OUT/'selection.json')
    locked=folder/'config.json'
    if locked.exists():
        assert json.loads(locked.read_text(encoding='utf8'))==config,'change the run name rather than overwrite an unrelated result'
    atomic_json(locked,config)
    print('Model locked',config['model_sha'],config['parameters'],flush=True)
    def publish(stage):
        status=dict(updated=stamp(),elapsed=time.monotonic()-start,stage=stage,step=len(details),steps=len(files),
                    loss=[],valid=[],config=dict(params=num_weights,name=a.name,kind='probe'),
                    description='整图单次推理，亮度通道裁边 4 像素，同批复测 CUST-Small EMA 与选定模型。')
        atomic_json(folder/'status.json',status)
        if a.live:atomic_json(PUB,status)
    publish('validating' if a.valid else 'testing')
    with ThreadPoolExecutor(max_workers=4) as pool:
        waiting=[]
        def collect():
            v,f1,f2=waiting.pop(0)
            (v['psnr'],v['ssim']),(v['reference'],v['ssim_reference'])=f1.result(),f2.result()
            v['delta']=v['psnr']-v['reference']
            v['ds']=v['ssim']-v['ssim_reference']
            if records:
                old=records[v['dataset'],v['id']]
                v['replay_psnr']=abs(float(old['EMA_psnr'])-v['reference'])
                v['replay_ssim']=abs(float(old['EMA_ssim'])-v['ssim_reference'])
            details.append(v)
        for dataset,n in sets.items():
            items=[row for row in files if row['dataset']==dataset]
            assert len(items)==n
            for j,r in enumerate(items):
                low,y=load_images(r)
                x=tensor(low)/255.
                pending=[]
                for name,m in [('candidate',net),('reference',ref)]:
                    sr=m(x)
                    assert torch.isfinite(sr).all() and sr.shape==(1,3,*y.shape[:2])
                    u=sr.clamp(0,1).mul(255).round()
                    rgb=u.byte()[0].permute(1,2,0).cpu().numpy()
                    task=pool.submit(scores,y,rgb,4)
                    if j==0 or j==n-1:
                        p,q=metrics(tensor(y),u).tolist()
                        pa,qa=task.result()
                        checks.append(dict(dataset=dataset,id=r['id'],model=name,psnr_abs=abs(p-pa),ssim_abs=abs(q-qa)))
                        assert abs(p-pa)<1e-4 and abs(q-qa)<2e-4
                    pending.append(task)
                waiting.append((dict(dataset=dataset,id=r['id']),*pending))
                if len(waiting)>=3:collect()
                if (j+1)%20==0:
                    print(dataset,j+1,n,round(time.monotonic()-start,1),flush=True)
                    publish('validating' if a.valid else 'testing')
            while waiting:collect()
            write_rows(folder/'per_image.csv',details)
            write_rows(folder/'metric_check.csv',checks)
            table.append(paired(details[-n:],dataset))
            write_rows(folder/'summary.csv',table)
            print(dataset,table[-1],flush=True)
    assert len(details)==len(files)==len({(r['dataset'],r['id']) for r in details})
    assert digest(model_path)==config['model_sha']
    if not a.valid:table.append(paired(details,'总体'))
    write_rows(folder/'summary.csv',table)
    audit=dict(rows=len(details),score_file_sha=digest(folder/'per_image.csv'),metric_checks=len(checks),
               max_psnr_error=max(v['psnr_abs'] for v in checks),max_ssim_error=max(v['ssim_abs'] for v in checks),
               reference_replay_psnr=max(v.get('replay_psnr',0) for v in details) if records else None,
               reference_replay_ssim=max(v.get('replay_ssim',0) for v in details) if records else None,
               peak_bytes=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start)
    atomic_json(folder/'verified.json',dict(results=table,config=config,audit=audit))
    print('Summary',table[-1],audit,flush=True)
    publish('complete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--valid',action='store_true')
    p.add_argument('--live',action='store_true')
    run(p.parse_args())
