"""Build a resumable, training-only SST-XL+ RGB target cache for compact x4 experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path
import numpy as np
import torch
from train_x4 import get_rows,get_pair,read_csv,digest,MAN,atomic_json,metrics
from x4_compact import OUT, setup
from x4_compact_fast import DEPLOY_SIZE
from train_x4_compact import PUB,stamp
import x4_sst_encoder as sst

S=96
CHANNELS=99


def pack_rgb(arr):
    return arr.reshape(-1,S,4,S,4,3).transpose(0,1,3,2,4,5).reshape(-1,S,S,48)


def crops(row,n,seed):
    low,high=get_pair(row,False)
    h,w=low.shape[:2]
    rng=np.random.default_rng([seed,int(row['id']),int(row['dataset']=='Flickr2K')])
    inputs,targets,positions=[],[],[]
    for j in range(n):
        # One random patch per quadrant, or balanced random patches if n differs.
        if n%4==0:
            sx,sy=j%2,(j//2)%2
            top=rng.integers((h-S+1)*sy//2,(h-S+1)*(sy+1)//2)
            left=rng.integers((w-S+1)*sx//2,(w-S+1)*(sx+1)//2)
        else:
            top,left=rng.integers(0,h-S+1),rng.integers(0,w-S+1)
        inputs.append(low[top:top+S,left:left+S])
        targets.append(high[4*top:4*(top+S),4*left:4*(left+S)])
        positions.append([row['dataset'],row['id'],int(top),int(left)])
    return np.stack(inputs),np.stack(targets),positions


@torch.no_grad()
def main(a):
    setup()
    out=OUT/a.name
    out.mkdir(parents=True,exist_ok=True)
    train,valid=get_rows(False)
    manifest=MAN/'train_x4.csv'
    if a.flickr:
        manifest=MAN/'flickr2k_x4_unique.csv'
        train=read_csv(manifest)
    train=train[:a.images]
    assert all(r['split']=='train' and r['lr'].startswith('train/') for r in train)
    assert set(r['hr_sha256'] for r in train).isdisjoint(r['hr_sha256'] for r in valid)
    n=a.repeats*len(train)
    cfg=dict(name=a.name,dataset=train[0]['dataset'],seed=a.seed,images=len(train),
             patches=n,repeats=a.repeats,patch=S,channels=CHANNELS,teacher_sha=sst.SHA,manifest=digest(manifest))
    state=out/'cache.json'
    if state.exists():
        info=json.loads(state.read_text(encoding='utf8'))
        assert cfg==info['config']
        if info.get('finished'):
            assert info['sha']==digest(out/'pack.npy')
            return
        pos=info['positions']
        elapsed=info['elapsed']
        checks=info['checks']
        cache=np.lib.format.open_memmap(out/'pack.npy',mode='r+')
    else:
        pos,elapsed,checks=[],0.,[]
        cache=np.lib.format.open_memmap(out/'pack.npy',mode='w+',dtype=np.uint8,shape=(n,S,S,CHANNELS))
    assert cache.shape==(n,S,S,CHANNELS)
    start=time.monotonic()
    def publish(stage,sha=None):
        cache.flush()
        secs=time.monotonic()-start+elapsed
        info=dict(config=cfg,positions=pos,elapsed=secs,checks=checks,sha=sha,finished=(stage=='complete'))
        atomic_json(state,info)
        status=dict(config=dict(name=a.name,params=DEPLOY_SIZE,kind='cache'),stage=stage,step=len(pos),steps=n,
                    updated=stamp(),loss=[],valid=[],elapsed=secs,
                    description='SST-XL+ 仅生成训练用的超分参考图，学生部署不依赖教师。样本来自 '+cfg['dataset']+' 训练集。')
        atomic_json(out/'status.json',status)
        atomic_json(PUB,status)
        print(stamp(),stage,len(pos),n,round(secs,1),'sec',round(torch.cuda.max_memory_allocated()/2**30,2),'GiB',flush=True)
    publish('loading')
    model=sst.load_teacher()
    assert len(pos)%a.repeats==0
    begin=len(pos)//a.repeats
    with ThreadPoolExecutor(2) as pool:
        for i in range(begin,len(train),8):
            items=train[i:i+8]
            for lr,hr,coords in pool.map(lambda row:crops(row,a.repeats,a.seed),items):
                x=torch.from_numpy(lr).cuda().permute(0,3,1,2).contiguous().float()/255
                pred=torch.cat([model(chunk).float() for chunk in x.split(a.batch)])
                assert torch.isfinite(pred).all()
                rgb=pred.clamp(0,1).mul(255).round().byte().permute(0,2,3,1).cpu().numpy()
                assert rgb.shape==hr.shape
                index=len(pos)
                if index % 80 == 0:
                    target=torch.from_numpy(hr[:1]).permute(0,3,1,2).cuda()
                    p,q=metrics(target,pred[:1].clamp(0,1).mul(255).round()).tolist()
                    checks.append(dict(index=index,psnr=p,ssim=q))
                cache[index:index+a.repeats]=np.concatenate((lr,pack_rgb(hr),pack_rgb(rgb)),axis=-1)
                pos.extend(coords)
                if len(pos)==a.repeats:publish('training')
            publish('training')
            if (out/'STOP').exists():
                publish('paused')
                return
    assert len(pos)==n and all(p.grad is None for p in model.parameters())
    cache.flush()
    publish('complete',digest(out/'pack.npy'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--images',type=int,default=800)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--seed',type=int,default=2304)
    p.add_argument('--flickr',action='store_true')
    main(p.parse_args())
