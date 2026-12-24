"""Four-block recovery runs and a replayed local masked prediction ablation.

Training never reads the five benchmark datasets. 'local' shares the original
8,000-step control's exact training crops if --replay pair01 is given.
"""
import argparse
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from x4_four import load_four,export,PARAMS
from x4_four_eval import ROOT,SHA,read,teacher,update,validate,stamp
from train_x4_four import tr,features,crop,augment,distill,setup,count,file_save,checksum
from x4_four_local import LocalPredictor,random_mask,context_input,layer_norm,reconstruction


def tail(core,latent,lr):
    u=core.lrelu(core.pixel_shuffle(core.upconv1(latent)))
    u=core.lrelu(core.pixel_shuffle(core.upconv2(u)))
    base=F.interpolate(lr,scale_factor=4,mode='bilinear',align_corners=False)
    return core.last_conv(u)+base


def progressive_forward(student,eight,x,factor):
    """Only for training. Fade the four original intermediate residuals to zero."""
    root=student.to_feat(x)
    z=student.feats[1](student.feats[0](root))
    for idx in (2,3,4,5):
        y=eight.feats[idx](z)
        z=z+factor*(y-z)
    z=student.feats[3](student.feats[2](z))
    return z+root


def response_loss(output,ground_truth,fixed):
    # Trust the full teacher mostly on cells where it is closer to the HR.
    with torch.no_grad():
        e1=F.avg_pool2d((output-ground_truth).abs().mean(1,keepdim=True),8)
        e2=F.avg_pool2d((fixed-ground_truth).abs().mean(1,keepdim=True),8)
        trust=torch.sigmoid(6*(e1-e2)/(e1+e2+.003))
        trust=F.interpolate(trust,scale_factor=8,mode='nearest')
    return ((output-fixed).abs()*trust).mean()


def main(a):
    setup()
    tr.PATCH=a.patch
    tr.BATCH=a.batch
    assert a.method in ['plain','local','response','anneal']
    assert a.patch%4==0 and a.patch>=48 and a.aux>=0 and a.steps>0
    local=a.method=='local'
    anneal=a.method=='anneal'
    if anneal:assert a.init=='prune/cut_1278.pt' and 0<a.fade<a.steps
    if a.replay:
        prior=read(ROOT/a.replay/'config.json')
        assert a.method in ('local','response','anneal') and prior['steps']==a.steps
        for k in ('seed','batch','patch','lr','decay','warmup','head_lr'):
            assert prior[k]==getattr(a,k),(k,prior[k],getattr(a,k))
        audit=read(ROOT/a.replay/'audit.json')
        checks={v['step']:v for v in audit['markers']}
        assert len(checks)==5 and max(checks)==a.steps
        assert tr.digest(ROOT/a.init)==prior['init_sha']
    folder=ROOT/a.name
    folder.mkdir(exist_ok=True)
    cfg=dict(vars(a),init_sha=tr.digest(ROOT/a.init),teacher_sha=SHA if a.method!='plain' else None,
             params=PARAMS,train_sha=tr.digest(tr.MAN/'train_x4.csv'),valid_sha=tr.digest(tr.MAN/'valid_x4.csv'),
             device=torch.cuda.get_device_name(),torch=str(torch.__version__),
             split='DIV2K train 0001..0800, full-image validation 0801..0900',
             reconstruction='0.25 L1 + 0.75 log Y-MSE scaled + 0.0025 FFT, train crop HR border 8',
             checkpoint_steps=sorted(set([a.steps]+[i for i in a.eval if 0<i<=a.steps])))
    if local:
        cfg.update(method_detail='visible-only 5x5 neighbor prior + trainable 3x3 convolutional predictor, 2x2 mask within each 4x4 LR cell, complete frozen pre-upsampling LN30 target. Cosine on 25% hidden pixels.',
                   schedule='aux constant' if not a.taper else 'cosine fade over final 25 percent')
    if (folder/'config.json').exists():assert read(folder/'config.json')==cfg
    tr.atomic_json(folder/'config.json',cfg)
    gen=torch.Generator(device='cuda').manual_seed(a.seed)
    mg=torch.Generator(device='cuda').manual_seed(a.seed+1)
    codes=np.random.default_rng(a.seed+2).integers(8,size=a.steps)
    torch.manual_seed(a.seed+3)
    net=load_four(ROOT/a.init,'cuda').train().requires_grad_(True)
    ema=load_four(ROOT/a.init,'cuda').eval().requires_grad_(False)
    assert count(net)==count(ema)==PARAMS
    teach=teacher() if a.method!='plain' else None
    fingerprint=lambda:checksum(torch.cat([p.reshape(-1) for p in teach.parameters()])) if teach else None
    initial=fingerprint()
    head=LocalPredictor().cuda() if local else None
    groups=[dict(params=net.parameters(),lr=a.lr)]
    if head:groups.append(dict(params=head.parameters(),lr=a.head_lr))
    opt=torch.optim.Adam(groups,fused=True)
    start=time.monotonic()
    elapsed=0.
    step=0
    log,valid,markers,grads=[],[],[],[]
    last=folder/'last.pt'
    if last.is_file():
        state=torch.load(last,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        net.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        if head:head.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
        gen.set_state(state['gen'])
        mg.set_state(state['mg'])
        step,elapsed,log,valid,markers,grads=(state[k] for k in ('step','elapsed','log','valid','markers','grads'))
        del state
    def seconds():return round(time.monotonic()-start+elapsed,2)
    def status(stage,**details):
        o=dict(stage=stage,step=step,steps=a.steps,name=a.name,elapsed=seconds(),
               extra_cfg=cfg,extra_loss=log[-2:],extra_valid=valid,point=details,
               peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
        tr.atomic_json(folder/'status.json',o)
        update(**o)
        print(stamp(),a.name,stage,step,details or log[-1:],flush=True)
    def save():
        state=dict(model=net.state_dict(),ema=ema.state_dict(),head=head.state_dict() if head else None,
                   opt=opt.state_dict(),config=cfg,step=step,elapsed=seconds(),log=log,valid=valid,grads=grads,
                   gen=gen.get_state(),mg=mg.get_state(),markers=markers)
        file_save(last,state)
        tr.write_rows(folder/'loss.csv',log)
        tr.atomic_json(folder/'valid.json',valid)
        assert fingerprint()==initial
        tr.atomic_json(folder/'audit.json',dict(markers=markers,grads=grads,teacher_unchanged=True,
                    head_parameters=count(head) if head else 0,replay=a.replay,n_matching=len(markers) if a.replay else 0))
    if step==a.steps:
        status('tuned')
        return
    status('extra_loading')
    data=tr.Data(False)
    status('tuning')
    buff=[]
    while step<a.steps:
        x,y,_=data.sample(gen)
        x,y=augment(x,int(codes[step])),augment(y,int(codes[step]))
        check=step in (0,99,999,a.steps//2,a.steps-1)
        if check:
            h=dict(step=step+1,lr=checksum(x),hr=checksum(y))
            if a.replay:assert all(checks[step+1][k]==h[k] for k in h)
            markers.append(h)
        sched=min(1.,(step+1)/a.warmup)*(.55+.45*math.cos(math.pi*step/a.steps))
        for group,lr in zip(opt.param_groups,(a.lr,a.head_lr)):group['lr']=lr*sched
        opt.zero_grad(set_to_none=True)
        taper=.5*(1+math.cos(math.pi*max(0.,4*step/a.steps-3))) if a.taper else 1.
        weight=a.aux*taper
        factor=0.
        if anneal and step<a.fade:
            factor=.5*(1.+math.cos(math.pi*step/a.fade))
            ctx=progressive_forward(net.core,teach.core,x,factor)
        else:ctx=features(net.core,x)
        rgb=tail(net.core,ctx,x)
        fit,l1,_=distill(crop(rgb,8),crop(y,8),None,0,.0025,'psnr')
        aux=fit.new_zeros(())
        if local:
            m=random_mask(len(x),a.patch,mg,x.device)
            hidden=context_input(x,m)
            with torch.no_grad():
                t=features(teach.core,x)
                target=layer_norm(t)
            z=features(net.core,hidden)
            pred=head(z,m)
            aux=reconstruction(pred,target,m).mean()
            if check:
                with torch.no_grad():
                    if a.replay:
                        pooled=F.avg_pool2d(t,4).flatten(2).transpose(1,2)
                        assert checksum(F.layer_norm(pooled,(30,)))==checks[step+1]['target']
                    assert torch.all(m.sum((1,2,3))==a.patch*a.patch//4)
                    assert torch.equal(context_input(torch.where(m,1.-x,x),m),hidden)
                    assert torch.equal(head(torch.where(m,-z,z),m),pred.detach())
                    markers[-1].update(mask=checksum(m),matched=aux.item(),
                         reverse=reconstruction(pred,target.flip((2,3)),m).mean().item(),
                         swapped=reconstruction(pred,target.roll(1,0),m).mean().item())
        elif a.method in ('anneal','response'):
            with torch.no_grad():
                goal=features(teach.core,x)
                fixed=tail(teach.core,goal,x)
                if check and a.replay:
                    pooled=F.avg_pool2d(goal,4).flatten(2).transpose(1,2)
                    assert checksum(F.layer_norm(pooled,(30,)))==checks[step+1]['target']
            aux=response_loss(crop(rgb,8),crop(y,8),crop(fixed,8))
            if a.latent:
                aux=aux+a.latent*(1.-F.cosine_similarity(layer_norm(ctx),layer_norm(goal),dim=1)).mean()
        if check and a.method!='plain':
            param=net.core.to_feat.weight
            ga=torch.autograd.grad(aux,param,retain_graph=True)[0]
            gp=torch.autograd.grad(fit,param,retain_graph=True)[0]
            rec=dict(step=step+1,aux=ga.norm().item(),primary=gp.norm().item(),
                     ratio=(weight*ga.norm()/gp.norm().clamp_min(1e-10)).item(),
                     cosine=F.cosine_similarity(ga.flatten(),gp.flatten(),dim=0).item())
            assert np.isfinite(list(rec.values())).all() and (not local or rec['aux']>0)
            grads.append(rec)
            print('grad',rec,flush=True)
        (fit+weight*aux).backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        if head:nn.utils.clip_grad_norm_(head.parameters(),1.,foreach=True)
        opt.step()
        with torch.no_grad():
            decay=min(a.decay,(step+1)/(step+10))
            torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1.-decay)
        buff.append(torch.stack([fit.detach(),l1.detach(),aux.detach(),norm.detach()]))
        step+=1
        if step==1 or step%50==0 or step in cfg['checkpoint_steps']:
            values=torch.stack(buff).mean(0).tolist()
            assert np.isfinite(values).all(),values
            if a.replay and step==1:
                assert abs(values[0]-float(tr.read_csv(ROOT/a.replay/'loss.csv')[0]['plain_fit']))<1e-7
            log.append(dict(step=step,seconds=seconds(),lr=a.lr*sched,weight=weight,factor=factor,
                            **dict(zip(('fit','l1','aux','grad'),values))))
            buff=[]
            status('tuning')
        if step in cfg['checkpoint_steps']:
            tag=f'ema_{step:06d}'
            ck=folder/(tag+'.pt')
            export(ema,ck,source_sha=cfg['init_sha'],run=a.name,arm=a.method,step=step,seed=a.seed)
            def report(i,n):status('tune_validation',completed=i,total=n)
            report(0,100)
            score=validate(ema,data.valid,data.vpairs,folder,tag,report)
            valid.append(dict(score,step=step,arm=a.method,sha=tr.digest(ck)))
        if step%500==0 or step in cfg['checkpoint_steps'] or (folder/'STOP').exists():
            save()
            if (folder/'STOP').exists():
                status('paused')
                return
    if a.replay:
        parent=torch.load(ROOT/a.replay/'last.pt',map_location='cpu',weights_only=True)
        assert torch.equal(parent['gen'],gen.get_state())
        assert parent['step']==step==a.steps
        tr.atomic_json(folder/'replayed.json',dict(initialization_same=True,step=step,
                    matching_input_steps=[v['step'] for v in markers],sampler_state_match=True,
                    prior_sha=tr.digest(ROOT/a.replay/'config.json')))
    status('tuned')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--method',choices=['local','plain','response','anneal'],default='local')
    p.add_argument('--init',default='prune/cut_1278.pt')
    p.add_argument('--replay')
    p.add_argument('--seed',type=int,default=4151)
    p.add_argument('--patch',type=int,default=64)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--steps',type=int,default=8000)
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--head-lr',type=float,default=.0005)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--decay',type=float,default=.996)
    p.add_argument('--aux',type=float,default=.0015)
    p.add_argument('--latent',type=float,default=0.)
    p.add_argument('--fade',type=int,default=3000)
    p.add_argument('--taper',action='store_true')
    p.add_argument('--eval',nargs='+',type=int,default=[250,1000,3000,5000])
    args=p.parse_args()
    try:main(args)
    except Exception:
        update(stage='failed',point=dict(error=traceback.format_exc()[-1000:]))
        raise
