"""Optional reconstruction-only fine-tuning for the alternative depths.

This uses the unmasked SR objective, sampling, clipping, augmentation and EMA
of ridge01. GPU runs are explicit. The --smoke-cpu mode uses synthetic images.
The four-block trainer, logs, dashboard and model files remain untouched.
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from x4_depth_eval import selected,inspect
from x4_depth_model import DEPTH_ROOT,load_depth,export
from x4_four_eval import setup,validate,tr,read,stamp
from x4_four_step import Update
from train_x4_four import file_save,augment,checksum


def coefficients(x):
    return torch.zeros(3,device=x.device,dtype=x.dtype)


def smoke(source):
    setup()
    folder=DEPTH_ROOT/'smoke'
    folder.mkdir(exist_ok=True)
    meta=inspect(source)
    model=load_depth(source).train()
    x=torch.rand(2,3,64,64)
    y=torch.rand(2,3,256,256)
    m=torch.zeros((len(x),1,64,64),dtype=torch.bool)
    opt=torch.optim.Adam(model.parameters(),lr=1.e-5)
    old=model.core.to_feat.weight.detach().clone()
    engine=Update(model)
    result=engine(x,y,m,coefficients(x))
    assert torch.isfinite(result).all() and engine.grads().isfinite().all()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.step()
    assert not torch.equal(old,model.core.to_feat.weight)
    p=folder/(meta['tag']+'.pt')
    export(model,p,meta['keep'],smoke=True)
    with torch.no_grad():
        a,b=model.eval()(x),load_depth(p)(x)
        assert torch.equal(a,b)
    print('Synthetic CPU step, reload, pixel check',meta['tag'],meta['params'],result.tolist(),flush=True)


def train(a,source):
    setup()
    assert a.name.isidentifier() and a.steps>0 and a.batch>0 and a.warmup>0
    assert 48<=a.patch<=96 and a.patch%4==0 and 0<a.decay<1
    tr.PATCH,tr.BATCH=a.patch,a.batch
    meta=inspect(source)
    folder=DEPTH_ROOT/a.name
    folder.mkdir(exist_ok=True)
    cfg=dict(vars(a),source=meta,train_sha=tr.digest(tr.MAN/'train_x4.csv'),
             valid_sha=tr.digest(tr.MAN/'valid_x4.csv'),device=torch.cuda.get_device_name(),
             torch=str(torch.__version__),precision='fp32 tf32 off',
             train='DIV2K 800, full-image uniform sampling and D4 augmentation',
             objective='0.25 L1 + 0.75 scaled log Y-MSE + 0.0025 FFT. No auxiliary loss.',
             checkpoint_steps=sorted({a.steps,*[k for k in a.eval if 0<k<=a.steps]}))
    if (folder/'config.json').exists():assert read(folder/'config.json')==cfg
    tr.atomic_json(folder/'config.json',cfg)
    torch.manual_seed(a.seed+3)
    gen=torch.Generator(device='cuda').manual_seed(a.seed)
    codes=np.random.default_rng(a.seed+2).integers(8,size=a.steps)
    model=load_depth(source,'cuda').train()
    ema=load_depth(source,'cuda').requires_grad_(False).eval()
    opt=torch.optim.Adam(model.parameters(),lr=a.lr,fused=True)
    engine=Update(model)
    last=folder/'last.pt'
    step,elapsed=0,0.
    log,valid,markers=[],[],[]
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        step,elapsed,log,valid,markers=(state[k] for k in ('step','elapsed','log','valid','markers'))
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        gen.set_state(state['gen'])
        del state
    start=time.monotonic()
    def seconds():return round(elapsed+time.monotonic()-start,2)
    def status(stage,**kw):
        d=dict(stage=stage,name=a.name,step=step,steps=a.steps,seconds=seconds(),source=meta,
               details=kw,valid=valid,latest=log[-1:] or [])
        tr.atomic_json(folder/'status.json',d)
        if stage!='training' or step%500==0 or step==1:print(stamp(),a.name,stage,step,kw or log[-1:],flush=True)
    def save():
        file_save(last,dict(config=cfg,step=step,elapsed=seconds(),gen=gen.get_state(),
                            model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                            log=log,valid=valid,markers=markers))
        tr.atomic_json(folder/'valid.json',valid)
        tr.write_rows(folder/'loss.csv',log)
        tr.atomic_json(folder/'audit.json',dict(markers=markers,graph=engine.capture_info,source=meta))
    if step>=a.steps:
        status('complete')
        return
    status('loading')
    data=tr.Data(False)
    assert len(data.train)==800 and len(data.valid)==100
    m=torch.zeros((a.batch,1,a.patch,a.patch),device='cuda',dtype=torch.bool)
    coeff=coefficients(model.core.to_feat.weight)
    if a.graph:
        g=torch.Generator(device='cuda').manual_seed(18427)
        x,y,_=data.sample(g)
        engine.capture((x.contiguous(),y.contiguous(),m,coeff))
        tr.atomic_json(folder/'graph_check.json',engine.capture_info)
    acc=[]
    while step<a.steps:
        x,y,_=data.sample(gen)
        x,y=augment(x,int(codes[step])),augment(y,int(codes[step]))
        if step in (0,99,999,a.steps//2,a.steps-1):
            markers.append(dict(step=step+1,lr=checksum(x),hr=checksum(y)))
        factor=min(1.,(step+1)/a.warmup)*(.55+.45*math.cos(math.pi*step/a.steps))
        opt.param_groups[0]['lr']=a.lr*factor
        vals=engine(x,y,m,coeff)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        with torch.no_grad():
            tau=min(a.decay,(step+1)/(step+10))
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),1.-tau)
        acc.append(torch.cat([vals,norm.reshape(1)]))
        step+=1
        if step==1 or step%100==0 or step in cfg['checkpoint_steps']:
            values=torch.stack(acc).mean(0).tolist()
            assert np.isfinite(values).all()
            acc=[]
            log.append(dict(step=step,seconds=seconds(),lr=a.lr*factor,fit=values[0],l1=values[1],grad=values[-1]))
            status('training')
        if step in cfg['checkpoint_steps']:
            tag=f'ema_{step:06d}'
            path=folder/(tag+'.pt')
            export(ema,path,meta['keep'],name=a.name,step=step,initial_sha=meta['sha'],seed=a.seed)
            def report(i,n):status('validation',completed=i,total=n)
            report(0,100)
            result=validate(ema,data.valid,data.vpairs,folder,tag,report)
            valid.append(dict(result,step=step,params=meta['params'],sha=tr.digest(path),
                              passes=result['delta']>-.15))
        if step%1000==0 or step in cfg['checkpoint_steps'] or (folder/'STOP').exists():
            save()
            if (folder/'STOP').exists():
                status('paused')
                return
    status('complete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--depth',type=int,choices=[6,7],help='Automatic selection from completed CPU screen.')
    g.add_argument('--init',help='Specific checkpoint relative to runs/x4/depth_alt.')
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--eval',nargs='+',type=int,default=[500,1500])
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--seed',type=int,default=4151)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--patch',type=int,default=64)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--decay',type=float,default=.996)
    p.add_argument('--graph',action='store_true')
    p.add_argument('--smoke-cpu',action='store_true')
    a=p.parse_args()
    path=DEPTH_ROOT/a.init if a.init else selected((a.depth,))[0]
    if a.smoke_cpu:smoke(path)
    else:train(a,path)
