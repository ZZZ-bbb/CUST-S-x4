"""Validation-only evaluation of immutable candidate files, with optional D4 averaging."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from audit_bicubic import scores
from x4_four_eval import ROOT,read,setup,reference,tr,SHA,TEACHER,teacher
from x4_four import count,load_four,VERSION
from x4_four_review import paired_effect
from x4_depth_model import load_depth,FORMAT

BASE=ROOT.parent
FOLDER=ROOT/'recovery_scores'


def load(path,device='cpu'):
    if tr.digest(path)==SHA:return teacher(device)
    h=torch.load(path,map_location='cpu',weights_only=True)
    if h['format']==VERSION:return load_four(path,device)
    if h['format']==FORMAT:return load_depth(path,device)
    from x4_litehead import load_lite
    return load_lite(path,device)


class D4(nn.Module):
    def __init__(self,model,times=8):
        super().__init__()
        self.model=model
        self.times=times
        assert times in (1,2,4,8)

    def forward(self,x):
        result=None
        # Each prefix covers both orientations when more than one pass is requested.
        for k in (0,7,1,6,2,5,3,4)[:self.times]:
            z=x
            if k&1:z=z.flip(-1)
            if k&2:z=z.flip(-2)
            if k&4:z=z.transpose(-1,-2)
            z=self.model(z.contiguous())
            if k&4:z=z.transpose(-1,-2)
            if k&2:z=z.flip(-2)
            if k&1:z=z.flip(-1)
            if result is None:result=z
            else:result=result+z
        return result/self.times


@torch.inference_mode()
def validate_one(tag,path,device='cuda',passes=1,progress=None):
    assert tag.isidentifier() and path.is_file()
    checksum=tr.digest(path)
    folder=FOLDER/tag
    folder.mkdir(exist_ok=True,parents=True)
    net=load(path,device)
    if passes!=1:net=D4(net,passes).eval()
    assert count(net)==sum(z.numel() for z in net.state_dict().values())
    rows=tr.get_rows(False)[1]
    ref=reference()
    assert len(rows)==len(ref)==100 and all(r['id']==v['id'] for r,v in zip(rows,ref))
    cfg=dict(name=tag,file=path.resolve().relative_to(BASE.resolve()).as_posix(),sha=checksum,teacher=SHA,
             manifest=tr.digest(tr.MAN/'valid_x4.csv'),parameters=count(net),passes=passes,device=device,
             torch=str(torch.__version__),scoring='FP32 TF32 off, clip uint8 RGB, Y, shave 4, CPU metrics')
    dest=folder/'summary.json'
    if dest.is_file():
        item=read(dest)
        assert all(item[k]==v for k,v in cfg.items()) and item['csv_sha']==tr.digest(folder/'per_image.csv')
        print(tag,item['psnr'],item['delta'],'already complete',flush=True)
        return item
    if (folder/'protocol.json').exists():assert cfg==read(folder/'protocol.json')
    tr.atomic_json(folder/'protocol.json',cfg)
    start=time.monotonic()
    stats=tr.read_csv(folder/'per_image.csv')
    assert [v['id'] for v in stats]==[r['id'] for r in rows[:len(stats)]]
    def consume(pair):
        i,task=pair
        p,s=task.result()
        assert np.isfinite([p,s]).all()
        r=ref[i]
        stats.append(dict(id=r['id'],psnr=p,ssim=s,reference=float(r['psnr']),reference_ssim=float(r['ssim']),
                           delta=p-float(r['psnr']),ds=s-float(r['ssim'])))
        if len(stats)%10==0:
            tr.write_rows(folder/'per_image.csv',stats)
            if progress:progress(len(stats))
            print(tag,len(stats),'of 100',round(time.monotonic()-start,1),'seconds',flush=True)
    with ThreadPoolExecutor(max_workers=2 if device=='cuda' else 1) as pool:
        pending=[]
        for i in range(len(stats),100):
            x,y=tr.get_pair(rows[i],False)
            inp=torch.from_numpy(x.copy()).to(device).permute(2,0,1)[None].float()/255.
            sr=net(inp)
            assert sr.shape==(1,3,*y.shape[:2]) and sr.isfinite().all()
            rgb=sr[0].clamp(0,1).mul(255.).round().byte().permute(1,2,0).cpu().numpy()
            pending.append((i,pool.submit(scores,y,rgb,4)))
            if len(pending)>=3:consume(pending.pop(0))
        for item in pending:consume(item)
    assert len(stats)==100 and tr.digest(path)==checksum
    def avg(key):return math.fsum(float(v[key]) for v in stats)/len(stats)
    d=np.array([[float(r['delta']),float(r['ds'])] for r in stats])
    effect=paired_effect(stats,d,tag,'eight')
    s=dict(**cfg,n=len(stats),psnr=avg('psnr'),ssim=avg('ssim'),reference=avg('reference'),delta=avg('delta'),
           effect=effect,passes_threshold=avg('delta')>-.15,csv_sha=tr.digest(folder/'per_image.csv'))
    tr.atomic_json(dest,s)
    print('DONE',tag,s['psnr'],s['delta'],s['ssim'],s['passes_threshold'],flush=True)
    return s


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',required=True,metavar=('LABEL','FILE'))
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--passes',type=int,choices=(1,2,4,8),default=1)
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    setup()
    if a.device=='cpu':torch.set_num_threads(3)
    for index,(name,file) in enumerate(a.model):
        def progress(n):
            if a.live:
                from x4_four_eval import update
                update(stage='locked_validation',name=name,step=100*index+n,steps=len(a.model)*100,
                       point=dict(label=name,completed=n,total=100,passes=a.passes),
                       extra_cfg=None,extra_loss=[],extra_valid=[],loss_target=.15)
        progress(0)
        validate_one(name,BASE/file,a.device,a.passes,progress)
        progress(100)
