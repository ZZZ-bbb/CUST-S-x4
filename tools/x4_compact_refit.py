"""Fit low-rank factors to the source layer's response before end-to-end recovery.
Only unlabelled LR crops belonging to the DIV2K training split are used.
"""
import argparse
import json
import time
import math
import copy
from pathlib import Path
import numpy as np
import torch
from x4_compact import setup, OUT, count
from x4_compact_fast import load_deploy,save_deploy,ranks_of
from train_x4_compact import PUB,stamp
from train_x4 import digest,atomic_json,write_rows,get_rows,MAN


def inputs(a):
    d=OUT/a.cache
    data=json.loads((d/'cache.json').read_text(encoding='utf8'))
    cfg=data['config']
    assert cfg['channels']==51 and cfg['dataset']=='DIV2K' and cfg['manifest']==digest(MAN/'train_x4.csv')
    assert data['finished'] and data['sha']==digest(d/'pack.npy')
    assert a.fit+a.check<=cfg['images']
    # Pick a single random crop from each distinct training image. Keep validation
    # for choosing the factor fit separate from the original moment calibration.
    used=json.loads((OUT/a.calibration/'metadata.json').read_text(encoding='utf8'))
    used={x[1] for x in used['positions']}
    ids={r['id'] for r in get_rows(False)[0]}-used
    g=np.random.default_rng(a.seed)
    groups={k:[] for k in sorted(ids)}
    for i,(_,idx,_,_) in enumerate(data['positions']):
        if idx in groups:groups[idx].append(i)
    order=g.permutation(sorted(groups))[:a.fit+a.check]
    assert len(order)==a.fit+a.check
    indices=[g.choice(groups[k]) for k in order]
    source=np.load(d/'pack.npy',mmap_mode='r',allow_pickle=False)
    inputs=source[indices,8:88,8:88,:3].copy()
    return torch.from_numpy(inputs).permute(0,3,1,2).float()/255,[data['positions'][i] for i in indices],data['sha']


@torch.no_grad()
def responses(t,patches,device):
    values=[[] for _ in t.feats]
    hooks=[]
    def capture(module,args,output,j):
        values[j].append((args[0].contiguous(),output.contiguous()))
    for j,layer in enumerate(t.feats):
        hooks.append(layer.meda.attn.register_forward_hook(lambda m,x,y,j=j:capture(m,x,y,j)))
    for p in patches.split(4):
        t(p.to(device))
    for hook in hooks:hook.remove()
    blocks=[]
    for j,group in enumerate(values):
        x,y=[torch.cat(tuples,dim=0) for tuples in zip(*group)]
        values[j].clear()
        assert x.shape==y.shape
        blocks.append((x,y))
    return blocks


@torch.no_grad()
def score(layer,data):
    x,y=data
    total=sum((layer(r)-v).square().sum() for r,v in zip(x.split(32),y.split(32)))
    return float(total/y.square().sum().clamp_min(1e-12))


def run(a):
    setup()
    start=time.monotonic()
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    cp=torch.load(OUT/a.init,map_location='cpu',weights_only=True)
    assert cp['info']['calibration']==a.calibration
    ref=OUT/cp['info']['source']
    assert digest(ref)==cp['info']['source_sha256'] and not (folder/'refit.pt').is_file()
    patches,coords,sha=inputs(a)
    teacher=load_deploy(ref,a.device).eval().requires_grad_(False)
    student=load_deploy(OUT/a.init,a.device).eval().requires_grad_(False)
    config=dict(vars(a),params=count(student),ranks=ranks_of(student),teacher=ref.as_posix(),teacher_sha=digest(ref),
                source=digest(OUT/a.init),cache_sha=sha,positions=coords)
    atomic_json(folder/'config.json',config)
    history,steps=[],[]
    def show(j,phase):
        state=dict(step=j,steps=a.steps*8,updated=stamp(),valid=[],loss=steps,elapsed=time.monotonic()-start,
                   stage=phase,config=dict(name=a.name,params=config['params'],ranks=config['ranks'],kind='calibrate'),
                   description='逐层拟合压缩前的局部注意力响应。拟合和校验分别取自 DIV2K 训练集中互不重合的图像。')
        atomic_json(folder/'status.json',state)
        if a.live:atomic_json(PUB,state)
    show(0,'loading')
    features=responses(teacher,patches,a.device)
    del teacher
    for i,layer in enumerate(student.feats):
        t=layer.meda.attn
        x,y=features[i]
        bound=len(x)*a.fit//len(patches)
        assert bound*len(patches)==len(x)*a.fit
        val=x[bound:],y[bound:]
        x,y=x[:bound],y[:bound]
        trainable=[t.qkv.weight,t.expand.weight,t.pe.bias]
        if hasattr(t,'extra'):trainable.append(t.extra.weight)
        for p in trainable:p.requires_grad_(True)
        opt=torch.optim.Adam(trainable,lr=a.lr,fused=(a.device=='cuda'))
        gen=torch.Generator(device=a.device).manual_seed(a.seed+i)
        baseline=best=score(t,val)
        beststep=0
        weights=copy.deepcopy(t.state_dict())
        scale=y.square().mean().clamp_min(1e-8)
        batch=[]
        for step in range(1,a.steps+1):
            idx=torch.randint(bound,(a.batch,),generator=gen,device=a.device)
            inp=x.index_select(0,idx)
            target=y.index_select(0,idx)
            lr=a.lr*min(step/20.,1.)*(.55+.45*math.cos(math.pi*step/a.steps))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            pred=t(inp)
            loss=(pred-target).square().mean()/scale
            loss.backward()
            # Keep the position-only projection exactly as it was.
            t.qkv.weight.grad[:30].zero_()
            opt.step()
            batch.append(loss.detach())
            if step%50==0 or step==a.steps:
                value=float(torch.stack(batch).mean())
                assert math.isfinite(value)
                steps.append(dict(step=i*a.steps+step,loss=value))
                batch.clear()
                show(i*a.steps+step,'training')
            if step%200==0 or step==a.steps:
                error=score(t,val)
                if error<best:
                    best,beststep,weights=error,step,copy.deepcopy(t.state_dict())
        t.load_state_dict(weights)
        t.requires_grad_(False)
        history.append(dict(layer=i+1,windows=bound,validation=len(val[0]),before=baseline,after=best,ratio=best/baseline,step=beststep))
        print('MEDA',history[-1],round(time.monotonic()-start,2),flush=True)
        write_rows(folder/'fit.csv',history)
        features[i]=None
    meta=dict(source=a.init,source_sha256=config['source'],teacher=cp['info']['source'],teacher_sha=config['teacher_sha'])
    save_deploy(student,folder/'refit.pt',offset=cp['offset'],sizes=cp['sizes'],extra=meta)
    student=student.cpu()
    copy_model=load_deploy(folder/'refit.pt')
    with torch.no_grad():assert torch.equal(copy_model(patches[:1]),student(patches[:1]))
    write_rows(folder/'loss.csv',steps)
    show(a.steps*8,'complete')
    print('Exported',count(student),digest(folder/'refit.pt'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--cache',default='div96')
    p.add_argument('--calibration',default='spec01')
    p.add_argument('--init',default='thin16_init.pt')
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--fit',type=int,default=384)
    p.add_argument('--check',type=int,default=32)
    p.add_argument('--seed',type=int,default=3082)
    p.add_argument('--batch',type=int,default=20)
    p.add_argument('--lr',type=float,default=.0006)
    p.add_argument('--live',action='store_true')
    run(p.parse_args())
