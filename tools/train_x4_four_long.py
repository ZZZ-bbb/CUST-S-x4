"""Continue fixed four-block SR training or ablate alternate initializations.

The optional graph mode runs the same FP32 loss and parameter gradients as
eager execution, with input-swap and gradient checks before any optimizer step.
"""
import argparse
import math
import time
import traceback
from pathlib import Path
import torch
import numpy as np
from x4_four_step import Update
from x4_four_local import LocalPredictor, random_mask
from x4_four_eval import ROOT, teacher, tr, setup, validate, update, read, SHA, stamp
from train_x4_four import file_save,augment,checksum
from x4_four import PARAMS, WINDOWS, count, load_four, export


def train(a):
    setup()
    assert 48<=a.patch<=112 and a.patch%4==0 and a.batch>0 and a.steps>0
    tr.BATCH=a.batch
    tr.PATCH=a.patch
    # Alternate depths use their own checkpoints. Never mix their scores with
    # the four-block results or let their files replace four-block weights.
    arch=vars(a).pop('architecture','four')
    assert a.name.isidentifier()
    if arch=='four':
        base,load_model,save_model,parameters,sizes=ROOT,load_four,export,PARAMS,WINDOWS
    else:
        from x4_depth_model import DEPTH_ROOT,windows_for,param_count,load_depth,export as save_depth
        assert not a.same_crops and a.method in ('plain','response')
        if arch=='lite':
            from x4_litehead import LITE_ROOT,load_lite,export_lite,PARAMS as n_lite
            base,load_model,save_model,parameters=LITE_ROOT,load_lite,export_lite,n_lite
        elif arch=='sparse':
            from x4_sparse_six import ROOT as S_ROOT,load_sparse,export_sparse,PARAMS as n_sparse
            base,load_model,save_model,parameters=S_ROOT,load_sparse,export_sparse,n_sparse
        elif arch=='depth':
            base,load_model=DEPTH_ROOT,load_depth
        else:raise ValueError(arch)
        spec=torch.load(base/a.init,map_location='cpu',weights_only=True)
        keep=spec['keep']
        sizes=windows_for(keep)
        if arch=='depth':
            parameters=param_count(len(keep))
            def save_model(net,path,**info):save_depth(net,path,keep,**info)
    src=base/a.init
    assert src.resolve().is_relative_to(base.resolve())
    folder=base/a.name
    folder.mkdir(exist_ok=True)
    local=a.method in ('local','both')
    response=a.method in ('response','both')
    assert (a.weight>0)==response and (a.aux>0)==local
    cfg=dict(vars(a),init_sha=tr.digest(src),teacher_sha=SHA if response or local else None,
             parameters=parameters,train_sha=tr.digest(tr.MAN/'train_x4.csv'),valid_sha=tr.digest(tr.MAN/'valid_x4.csv'),
             device=torch.cuda.get_device_name(),torch=str(torch.__version__),precision='fp32 tf32 off',
             train='DIV2K 800, D4 augment, uniform images, uniform crops',
             checkpoint_steps=sorted({a.steps,*[k for k in a.eval if 0<k<=a.steps]}),
             objective='0.25 L1 + 0.75 log Y-MSE scaled + 0.0025 FFT. Masked latent and response terms separately controlled.',
             description=a.description)
    if arch!='four':cfg.update(architecture=arch,blocks=len(keep),keep=list(keep))
    if a.bank_seed is not None:
        from x4_four_data import FLICKR,Extended,SIDE,PER_IMAGE
        cfg.update(train='DIV2K 800 and unique Flickr2K 2591, four random 112x112 windows per image, D4',
                   extra_manifest=FLICKR,bank_side=SIDE,tiles_per_image=PER_IMAGE)
    if (folder/'config.json').is_file():assert cfg==read(folder/'config.json')
    tr.atomic_json(folder/'config.json',cfg)
    prev=None
    checks={}
    if a.same_crops:
        prev=read(ROOT/a.same_crops/'config.json')
        for k in ('seed','steps','patch','batch','lr','decay','warmup'):
            assert prev[k]==cfg[k],(k,prev[k],cfg[k])
        assert prev.get('bank_seed')==cfg.get('bank_seed')
        ref=read(ROOT/a.same_crops/'audit.json')
        checks={v['step']:v for v in ref['markers']}
        assert max(checks)==a.steps
    torch.manual_seed(a.seed+3)
    gen=torch.Generator(device='cuda').manual_seed(a.seed)
    mg=torch.Generator(device='cuda').manual_seed(a.seed+1)
    codes=np.random.default_rng(a.seed+2).integers(8,size=a.steps)
    model=load_model(src,'cuda').requires_grad_(True).train()
    ema=load_model(src,'cuda').requires_grad_(False).eval()
    assert count(model)==parameters and tuple(q.patch_size for q in model.core.feats)==sizes
    frozen=teacher() if local or response else None
    head=LocalPredictor().cuda() if local else None
    def fingerprint():
        return checksum(torch.cat([q.flatten() for q in frozen.parameters()])) if frozen else None
    t0=fingerprint()
    groups=[dict(params=model.parameters(),lr=a.lr)]
    if head:groups.append(dict(params=head.parameters(),lr=a.head_lr))
    opt=torch.optim.Adam(groups,betas=(.9,a.beta2),fused=True)
    engine=Update(model,frozen,head,distillation=response,bands=a.edge>0)
    statepath=folder/'last.pt'
    step,elapsed=0,0.
    log,valid,markers=[],[],[]
    if statepath.is_file():
        state=torch.load(statepath,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        step,elapsed,log,valid,markers=(state[k] for k in ('step','elapsed','log','valid','markers'))
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        if head:head.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
        gen.set_state(state['gen'])
        mg.set_state(state['mg'])
        del state
    start=time.monotonic()
    def seconds():return round(elapsed+time.monotonic()-start,2)
    def status(stage,**details):
        obj=dict(name=a.name,stage=stage,step=step,steps=a.steps,elapsed=seconds(),extra_cfg=cfg,
                 extra_valid=valid,extra_loss=log[-2:],point=details,peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
        tr.atomic_json(folder/'status.json',obj)
        update(**obj)
        if stage!='tuning' or step%500==0 or step==1:
            print(stamp(),a.name,stage,step,details or log[-1:],flush=True)
    def save():
        assert fingerprint()==t0
        file_save(statepath,dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
            config=cfg,step=step,elapsed=seconds(),gen=gen.get_state(),mg=mg.get_state(),log=log,valid=valid,
            markers=markers,head=head.state_dict() if head else None))
        tr.atomic_json(folder/'valid.json',valid)
        tr.write_rows(folder/'loss.csv',log)
        tr.atomic_json(folder/'audit.json',dict(markers=markers,graph=engine.capture_info,teacher_unchanged=True,
            inference_params=parameters,extra_head=count(head) if head else 0))
    if step>=a.steps:
        status('long_complete')
        return
    status('extra_loading')
    if a.bank_seed is None:
        data=tr.Data(False)
        assert len(data.train)==800
    else:
        data=Extended(folder,a.bank_seed)
        assert len(data.images)==3391
        if a.same_crops:assert read(folder/'bank.json')==read(ROOT/a.same_crops/'bank.json')
    assert len(data.valid)==100
    # Do not consume training RNG state during graph warmup and replay checks.
    if a.graph:
        g=torch.Generator(device='cuda').manual_seed(18427)
        x,y,_=data.sample(g)
        m=random_mask(a.batch,a.patch,g,x.device)
        engine.capture((x.contiguous(),y.contiguous(),m,x.new_tensor([a.weight,a.aux,a.edge])))
        tr.atomic_json(folder/'graph_check.json',engine.capture_info)
    status('tuning')
    acc=[]
    empty=torch.zeros((a.batch,1,a.patch,a.patch),device='cuda',dtype=torch.bool)
    coeff=torch.tensor([a.weight,a.aux,a.edge],device='cuda')
    while step<a.steps:
        x,y,_=data.sample(gen)
        x,y=augment(x,int(codes[step])),augment(y,int(codes[step]))
        m=random_mask(len(x),a.patch,mg,x.device) if local else empty
        if step in (0,99,999,a.steps//2,a.steps-1) or step+1 in checks:
            h=dict(step=step+1,lr=checksum(x),hr=checksum(y))
            if step+1 in checks:assert all(h[k]==checks[step+1][k] for k in h)
            markers.append(h)
        t=step/a.steps
        decay=a.end+(1-a.end)*.5*(1+math.cos(math.pi*t))
        lr_factor=min(1.,(step+1)/a.warmup)*decay
        factor=1.
        if a.taper<1 and t>a.taper:factor=.5*(1+math.cos(math.pi*(t-a.taper)/(1-a.taper)))
        for group,lr in zip(opt.param_groups,(a.lr,a.head_lr)):group['lr']=lr_factor*lr
        values=engine(x,y,m,coeff*factor)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        if head:torch.nn.utils.clip_grad_norm_(head.parameters(),1.,foreach=True)
        opt.step()
        with torch.no_grad():
            tau=min(a.decay,(step+1)/(step+10))
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),1.-tau)
        acc.append(torch.cat((values,norm.reshape(1))))
        step+=1
        if step==1 or step%100==0 or step in cfg['checkpoint_steps']:
            vals=torch.stack(acc).mean(0).tolist()
            acc=[]
            assert np.isfinite(vals).all(),vals
            log.append(dict(step=step,seconds=seconds(),lr=a.lr*lr_factor,coeff=factor,
                **dict(zip(['fit','l1','aux','kd','total','grad'],vals))))
            status('tuning')
        if step in cfg['checkpoint_steps']:
            tag=f'ema_{step:06d}'
            checkpoint=folder/(tag+'.pt')
            save_model(ema,checkpoint,run=a.name,method=a.method,source_sha=cfg['init_sha'],step=step,seed=a.seed)
            def report(j,n):status('tune_validation',completed=j,total=n)
            report(0,100)
            result=validate(ema,data.valid,data.vpairs,folder,tag,report)
            valid.append(dict(result,step=step,arm=a.method,sha=tr.digest(checkpoint)))
        if step%1000==0 or step in cfg['checkpoint_steps'] or (folder/'STOP').exists():
            save()
            if (folder/'STOP').exists():
                status('paused')
                return
    if a.same_crops:
        other=torch.load(ROOT/a.same_crops/'last.pt',map_location='cpu',weights_only=True)
        assert torch.equal(other['gen'],gen.get_state())
        tr.atomic_json(folder/'matched.json',dict(prior=a.same_crops,steps=step,sampler_state_match=True,
                      matching_inputs=sorted(checks),same_init=prev['init_sha']==cfg['init_sha']))
    status('long_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--method',choices=['plain','local','response','both'],default='plain')
    p.add_argument('--init',required=True)
    p.add_argument('--seed',type=int,default=4151)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--patch',type=int,default=64)
    p.add_argument('--steps',type=int,default=8000)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--decay',type=float,default=.996)
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--end',type=float,default=.10)
    p.add_argument('--beta2',type=float,default=.999)
    p.add_argument('--head-lr',type=float,default=.0005)
    p.add_argument('--weight',type=float,default=0.)
    p.add_argument('--aux',type=float,default=0.)
    p.add_argument('--edge',type=float,default=0.)
    p.add_argument('--taper',type=float,default=1.)
    p.add_argument('--graph',action='store_true')
    p.add_argument('--same-crops')
    p.add_argument('--bank-seed',type=int,help='Use the optional mixed DIV2K + deduplicated Flickr2K window bank')
    p.add_argument('--architecture',choices=['four','depth','lite','sparse'],default='four')
    p.add_argument('--description',default='')
    p.add_argument('--eval',nargs='+',type=int,default=[250,1000,3000,5000])
    args=p.parse_args()
    try:train(args)
    except Exception:
        update(stage='failed',point={'error':traceback.format_exc()[-1200:]})
        raise
