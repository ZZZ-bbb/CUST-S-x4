"""Paired four-block recovery experiment on DIV2K. Supports safe checkpoint restart.

Never read a benchmark here. Each arm receives the same LR, HR, and augmentation.
Only the auxiliary arm runs a second (masked) context pass and a target encoder.
"""
import argparse
import copy
import hashlib
import math
import time
import traceback
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import train_x4 as tr
from train_x4_compact import augment, crop
from x4_compact_cache import distill
from x4_compact import setup, count
from x4_four import load_four, export, PARAMS
from x4_four_eval import ROOT, SHA, teacher, read, update, stamp, validate


def features(net,x):
    shallow=net.to_feat(x)
    return net.feats(shallow)+shallow


def tokens(z):
    return F.avg_pool2d(z,4).flatten(2).transpose(1,2)


def mask_grid(n,gen):
    # Four non-overlapping 4x4 blocks in different quadrants of a 16x16 grid.
    anchors=torch.randint(5,(2,n,2,2,1,1),generator=gen,device='cuda')
    u=torch.arange(8,device='cuda')
    yy=u[:,None]-anchors[0]
    xx=u[None,:]-anchors[1]
    return ((yy>=0)&(yy<4)&(xx>=0)&(xx<4)).permute(0,1,3,2,4).reshape(n,16,16)


class Predictor(nn.Module):
    """Query hidden locations by position. Context keys and values are visible only."""
    def __init__(self):
        super().__init__()
        self.pos=nn.Parameter(torch.randn(1,256,96)*.02)
        self.query=nn.Parameter(torch.randn(1,1,96)*.02)
        self.input=nn.Sequential(nn.LayerNorm(30),nn.Linear(30,96))
        self.attn=nn.MultiheadAttention(96,4,batch_first=True)
        self.readout=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,192),nn.GELU(),nn.Linear(192,30))

    def forward(self,z,mask):
        q=(self.query+self.pos).expand(len(z),-1,-1)
        ctx=self.input(tokens(z))+self.pos
        p,_=self.attn(q,ctx,ctx,key_padding_mask=mask.flatten(1),need_weights=False)
        return self.readout(p+q)


def mask_input(x,m):
    return x.masked_fill(m[:,None].repeat_interleave(4,2).repeat_interleave(4,3),.5)


def checksum(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def file_save(path,blob):
    tmp=path.with_suffix('.tmp')
    torch.save(blob,tmp)
    tmp.replace(path)


def optimize(a):
    setup()
    assert a.patch==64 and a.aux>0 and a.seed>0
    tr.PATCH=a.patch
    tr.BATCH=a.batch
    folder=ROOT/a.name
    folder.mkdir(exist_ok=True)
    raw=read(ROOT/'prune/valid.json')[-1]
    assert raw['n']==100 and raw['delta']<=-0.10
    source=ROOT/'prune'/(raw['tag']+'.pt')
    assert tr.digest(source)==raw['sha']
    cfg=dict(vars(a),init_sha=raw['sha'],init=raw['tag'],teacher_sha=SHA,parameters=PARAMS,
             train_sha=tr.digest(tr.MAN/'train_x4.csv'),valid_sha=tr.digest(tr.MAN/'valid_x4.csv'),
             device=torch.cuda.get_device_name(),torch=str(torch.__version__),arms=['plain','jepa'],
             target='fixed CUST-296K on complete LR; feature after long skip, avg4, LN30',
             mask='four disjoint 16x16 LR blocks before context encoder, 64/256 pooled positions; visible KV only',
             loss='0.25 L1 + 0.75 log Y MSE (scaled) + 0.0025 FFT on raw RGB crop. JEPA adds cosine prediction on masked positions',
             train='DIV2K 800 random crops and D4 augmentation. EMA solely for reporting. Validation includes fixed correction.',
             endpoint=a.steps,checkpoint_steps=sorted(set(a.eval+[a.steps])))
    if (folder/'config.json').exists():
        assert read(folder/'config.json')==cfg
    tr.atomic_json(folder/'config.json',cfg)
    gen=torch.Generator(device='cuda').manual_seed(a.seed)
    mg=torch.Generator(device='cuda').manual_seed(a.seed+1)
    codes=np.random.default_rng(a.seed+2).integers(8,size=a.steps)
    torch.manual_seed(a.seed+3)
    nets={k:load_four(source,'cuda').requires_grad_(True).train() for k in cfg['arms']}
    emas={k:load_four(source,'cuda').requires_grad_(False).eval() for k in cfg['arms']}
    for k in cfg['arms']:
        assert count(nets[k])==PARAMS
    teach=teacher()
    predictor=Predictor().cuda()
    opts={}
    for k,model in nets.items():
        groups=[dict(params=model.parameters(),lr=a.lr)]
        if k=='jepa':groups.append(dict(params=predictor.parameters(),lr=a.head_lr))
        opts[k]=torch.optim.Adam(groups,fused=True)
    start=time.monotonic()
    step,elapsed=0,0.
    log,valid,markers,gradients=[],[],[],[]
    last=folder/'last.pt'
    if last.is_file():
        state=torch.load(last,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        for name,units in (('models',nets),('ema',emas),('opt',opts)):
            for k,o in units.items():o.load_state_dict(state[name][k])
        predictor.load_state_dict(state['head'])
        step,elapsed,log,valid,markers,gradients=(state[k] for k in ['step','elapsed','log','valid','markers','gradients'])
        gen.set_state(state['gen'])
        mg.set_state(state['mg'])
        del state
    def seconds():
        return round(time.monotonic()-start+elapsed,2)
    def save():
        state=dict(config=cfg,head=predictor.state_dict(),step=step,elapsed=seconds(),log=log,valid=valid,markers=markers,
                   gradients=gradients,gen=gen.get_state(),mg=mg.get_state())
        for name,units in (('models',nets),('ema',emas),('opt',opts)):
            state[name]={k:o.state_dict() for k,o in units.items()}
        file_save(last,state)
        if log: tr.write_rows(folder/'loss.csv',log)
        tr.atomic_json(folder/'valid.json',valid)
        tr.atomic_json(folder/'audit.json',dict(markers=markers,gradients=gradients,teacher_frozen=all(not p.requires_grad for p in teach.parameters()),head_parameters=count(predictor)))
    def status(stage,**details):
        o=dict(stage=stage,name=a.name,step=step,steps=a.steps,elapsed=seconds(),runs=valid,training=cfg,loss=log[-2:],
               peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3),point=details)
        tr.atomic_json(folder/'status.json',o)
        if a.name=='pair01':
            update(**o)
        else:
            # Keep the original pre-specified control visible during replications.
            repeat=dict(cfg,method='repeat',description=f'重复原始配对实验，种子 {a.seed}。每步普通组与大块 JEPA 共用输入，独立于首次主对照。')
            paired=[dict(q,comparison=t['psnr']) for q in valid if q['arm']=='jepa' for t in valid
                    if t['arm']=='plain' and q['step']==t['step']]
            update(stage='replica_'+stage,name=a.name,step=step,steps=a.steps,
                   elapsed=o['elapsed'],point=details,extra_cfg=repeat,extra_valid=paired,extra_loss=log[-2:],
                   peak_gib=o['peak_gib'])
        print(stamp(),stage,step,'/',a.steps,details if details else log[-1:] if log else '-',flush=True)
    if step==a.steps:
        status('paired_complete')
        return
    status('loading')
    data=tr.Data(False)
    assert len(data.train)==800 and len(data.valid)==100
    stats=[]
    status('training')
    teacher_sum=checksum(torch.cat([p.reshape(-1) for p in teach.parameters()]))
    while step<a.steps:
        x,y,_=data.sample(gen)
        x,y=augment(x,int(codes[step])),augment(y,int(codes[step]))
        m=mask_grid(len(x),mg)
        hidden=mask_input(x,m)
        sched=min(1.,(step+1)/a.warmup)*(.55+.45*math.cos(math.pi*step/a.steps))
        with torch.no_grad():
            target=F.layer_norm(tokens(features(teach.core,x)),(30,))
        check=step in (0,99,999,a.steps//2,a.steps-1)
        if check:
            assert not target.requires_grad and (m.sum((1,2))==64).all()
            assert torch.equal(hidden,mask_input(torch.where(mask_input(torch.ones_like(x),m)==.5,1-x,x),m))
            markers.append(dict(step=step+1,lr=checksum(x),hr=checksum(y),target=checksum(target),mask=checksum(m)))
        row=[]
        for key in cfg['arms']:
            net=nets[key].core
            opt=opts[key]
            for group,lr in zip(opt.param_groups,(a.lr,a.head_lr)):group['lr']=lr*sched
            opt.zero_grad(set_to_none=True)
            pred=net(x)
            fit,pix,_=distill(crop(pred,8),crop(y,8),None,0,.0025,'psnr')
            aux=fit.new_zeros(())
            if key=='jepa':
                estimate=predictor(features(net,hidden),m)
                assert estimate.shape==target.shape
                aux=((1.-F.cosine_similarity(estimate,target,dim=-1))*m.flatten(1)).sum()/(len(x)*64)
                if check:
                    param=net.to_feat.weight
                    ga=torch.autograd.grad(aux,param,retain_graph=True)[0]
                    gp=torch.autograd.grad(fit,param,retain_graph=True)[0]
                    record=dict(step=step+1,aux=float(ga.norm()),primary=float(gp.norm()),
                                ratio=float(a.aux*ga.norm()/gp.norm().clamp_min(1e-10)),cos=float(F.cosine_similarity(ga.flatten(),gp.flatten(),dim=0)))
                    assert record['aux']>0 and np.isfinite(list(record.values())).all()
                    assert all(p.grad is None for p in teach.parameters())
                    gradients.append(record)
                    print('JEPA gradient',record,flush=True)
            (fit+a.aux*aux).backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
            if key=='jepa':nn.utils.clip_grad_norm_(predictor.parameters(),1.,foreach=True)
            opt.step()
            with torch.no_grad():
                decay=min(a.decay,(step+1)/(step+10))
                torch._foreach_lerp_(list(emas[key].parameters()),list(net.parameters()),1-decay)
            row.extend([fit.detach(),pix.detach(),aux.detach(),norm.detach()])
        stats.append(torch.stack(row))
        step+=1
        if step==1 or step%50==0 or step in cfg['checkpoint_steps']:
            vals=torch.stack(stats).mean(0).tolist()
            stats=[]
            assert np.isfinite(vals).all(),vals
            if step==1:assert abs(vals[0]-vals[4])<1e-7
            log.append(dict(step=step,seconds=seconds(),lr=a.lr*sched,
                            **dict(zip([f'{k}_{what}' for k in cfg['arms'] for what in ['fit','l1','aux','grad']],vals))))
            status('training')
        if step in cfg['checkpoint_steps']:
            for key in cfg['arms']:
                tag=f'{key}_{step:06d}'
                ck=folder/(tag+'.pt')
                export(emas[key],ck,run=a.name,arm=key,step=step,source_sha=cfg['init_sha'],seed=a.seed)
                def prog(j,n):
                    status('paired_validation',arm=key,completed=j,total=n)
                prog(0,100)
                v=validate(emas[key],data.valid,data.vpairs,folder,tag,prog)
                valid.append(dict(v,step=step,arm=key,sha=tr.digest(ck)))
                tr.atomic_json(folder/'valid.json',valid)
            assert teacher_sum==checksum(torch.cat([p.reshape(-1) for p in teach.parameters()]))
        if step%500==0 or step in cfg['checkpoint_steps'] or (folder/'STOP').exists():
            save()
            if (folder/'STOP').exists():
                status('paused')
                return
    status('paired_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--seed',type=int,default=4151)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--patch',type=int,default=64)
    p.add_argument('--steps',type=int,default=8000)
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--head-lr',type=float,default=.0005)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--decay',type=float,default=.996)
    p.add_argument('--aux',type=float,default=.005)
    p.add_argument('--eval',nargs='+',type=int,default=[250,1000,3000,5000])
    args=p.parse_args()
    try:optimize(args)
    except Exception:
        update(stage='failed',point={'error':traceback.format_exc()[-1000:]})
        raise
