"""DIV2K recovery training for the compact CUST with an optional frozen Graphene teacher.
Validation uses only DIV2K. There is deliberately no test-data loading in this module.
"""
import argparse
import copy
import datetime
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import train_x4 as tr
from x4_compact import BASE, OUT, SIZE, setup, count, load, save_model
from train_x4 import digest, atomic_json, write_rows, read_csv, metrics

PUB = BASE/'dashboard/dist/samples/compact.json'
GDIR = tr.RUN/'benchmark_x4/graphene'
GNAME = 'graphene-lightweight_x4.pth'
GSHA = '1785a0fe77376b7699593deef0ab8a0fa02961a86ed57dd6c987836f3546ee44'


def teacher(patch):
    assert digest(GDIR/GNAME) == GSHA
    sys.path.insert(0,str(GDIR))
    from models import build
    assert Path(build.__file__).resolve()==GDIR/'models/build.py'
    cfg = build.read_config(GDIR/'configs/graphene-lightweight_x4.json')
    m=build.build_model(cfg,GDIR/GNAME).eval().requires_grad_(False).cuda()
    build.prepare_masks(m,patch,patch)
    return m


def stamp():
    return datetime.datetime.now().isoformat(timespec='seconds')


def crop(z, s):
    return z[...,s:-s,s:-s] if s else z


def augment(z, code):
    if code & 1: z=z.flip(-1)
    if code & 2: z=z.flip(-2)
    if code & 4: z=z.transpose(-1,-2)
    return z.contiguous()


def objective(sr, hr, gt, mix, border, yweight, mse):
    preds=crop(sr,border)
    target=crop(hr,border)
    kd=crop(gt,border) if gt is not None else None
    def distance(a,b):
        diff=a-b
        if yweight:
            lum=diff[:,0]*0.299+diff[:,1]*0.587+diff[:,2]*0.114
            return ((1-yweight)*diff.abs().mean()+yweight*lum.abs().mean()
                    + mse*lum.square().mean())
        return diff.abs().mean() + mse*diff.square().mean()
    pix=distance(preds,target)
    imitation=distance(preds,kd) if kd is not None else pix.new_zeros(())
    return (1-mix)*pix+mix*imitation,pix.detach(),imitation.detach()


@torch.no_grad()
def validate(model,pairs,valid,folder,tag,subset=None):
    ref=read_csv(tr.RUN/'jepa/valid_000000.csv')
    assert [v['id'] for v in ref]==[v['id'] for v in valid] and len(valid)==100
    record=[]
    model.eval()
    for i in (range(100) if subset is None else subset):
        x,y=pairs[i]
        sr=model(x.float()/255).clamp(0,1).mul(255).round()
        scores=metrics(y,sr).tolist()
        record.append(dict(id=valid[i]['id'],psnr=scores[0],ssim=scores[1],
                           EMA_psnr=float(ref[i]['A_psnr']),EMA_ssim=float(ref[i]['A_ssim'])))
    assert len(record)>0
    write_rows(folder/(tag+'.csv'),record)
    a=np.array([[x[k] for k in ['psnr','ssim','EMA_psnr','EMA_ssim']] for x in record])
    assert np.isfinite(a).all()
    p,s,pr,sr=a.mean(0)
    d=a[:,0]-a[:,2]
    sims=np.random.default_rng(2304).choice(d,(10000,len(d))).mean(1)
    lo,hi=np.quantile(sims,[.025,.975])
    return dict(n=len(record),psnr=p,ssim=s,reference=pr,ssim_reference=sr,delta=p-pr,ds=s-sr,
                lo=lo,hi=hi,wins=int(sum(d>0)),tag=tag)


def main(a):
    setup()
    folder=OUT/a.name
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    init=OUT/a.init
    params=SIZE
    teacher_sha=GSHA if a.mix else None
    fields=dict(vars(a))
    if a.group==10:fields.pop('group')
    if a.flank==32:fields.pop('flank')
    if a.relative_temp==1:fields.pop('relative_temp')
    if not a.from_deploy:assert (a.group,a.flank,a.relative_temp)==(10,32,1.)
    if not a.sizes:fields.pop('sizes',None)
    else:assert a.cache and a.from_deploy and not a.offset and len(a.sizes)==8
    if a.cache:
        from x4_compact_cache import PairedCache,distill
        from x4_compact_fast import deploy,DEPLOY_SIZE,save_deploy,load_deploy
        from x4_sst_encoder import SHA as SST_SHA
        params=DEPLOY_SIZE
        if a.from_deploy:
            init_conf=torch.load(init,map_location='cpu',weights_only=True)
            assert not init_conf.get('half_code_correction')
            if init_conf.get('ranks'):
                fields['ranks']=init_conf['ranks']
                params=init_conf['count']
            del init_conf
        if a.cache=='full':
            assert a.mix==0 and a.from_deploy
            info=dict(config=dict(teacher_sha=None,dataset='DIV2K',patches=800),finished=True,sha=digest(tr.MAN/'train_x4.csv'))
        else:
            info=json.loads((OUT/a.cache/'cache.json').read_text(encoding='utf8'))
        assert info['finished'] and info['config']['teacher_sha'] in (SST_SHA,None)
        assert not a.mix or info['config']['teacher_sha']==SST_SHA
        fields.update(cache_sha=info['sha'],dataset=info['config']['dataset'],target_patches=info['config']['patches'])
        teacher_sha=SST_SHA if a.mix else None
    else:
        for k in ('cache','fft','objective','offset','from_deploy'):
            fields.pop(k,None)
        assert not a.fft and not a.offset and not a.from_deploy and a.objective=='rgb'
    cfg=dict(fields,params=params,base=digest(init),teacher_sha=teacher_sha,
             train_sha=digest(tr.MAN/'train_x4.csv'),valid_sha=digest(tr.MAN/'valid_x4.csv'),
             device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if (folder/'config.json').is_file():
        assert json.loads((folder/'config.json').read_text(encoding='utf8'))==cfg,'run name is already used'
    atomic_json(folder/'config.json',cfg)
    vals,log=[],[]
    step,prev=0,0.
    def status(stage, note):
        elapsed=prev+time.monotonic()-start
        o=dict(stage=stage,note=note,step=step,steps=a.steps,updated=stamp(),config=cfg,valid=vals,
               loss=log[-400:],elapsed=round(elapsed,2),peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
        if a.cache:
            src='SST-XL+ 输出蒸馏' if a.mix else '仅高清图监督'
            entity='幅整图随机采样' if a.cache=='full' else '个参考块'
            o['description']=(f"{cfg['dataset']} 训练集 · {cfg['target_patches']:,} {entity} · {src}。"
                              f"低清裁块 {a.patch} × {a.patch}，批量 {a.batch}，频域损失系数 {a.fft:g}。教师不参与推理。")
            if cfg.get('ranks'):
                widths=sorted(set(q for q,v in cfg['ranks']))
                o['description']+=f"注意力内部通道 {'、'.join(map(str,widths))}，聚类分组 {a.group} × {a.group}，局部窗口边长在原版基础上增加 {a.offset}。"
        atomic_json(folder/'status.json',o)
        atomic_json(PUB,o)
        print(stamp(),stage,step,note,flush=True)
    try:
        status('loading','Loading inputs')
        tr.PATCH=a.patch
        tr.BATCH=a.batch
        if a.cache:
            if a.cache=='full':
                data=tr.Data(False)
                assert cfg['cache_sha']==cfg['train_sha']
            else:
                data=PairedCache(a.cache,a.patch,a.batch)
                assert data.sha==cfg['cache_sha']
            m=load_deploy(init) if a.from_deploy else deploy(load(init),offset=a.offset)
            for b,ps in zip(m.feats,a.sizes or [12,14,16,18]*2):
                b.patch_size=ps+a.offset
                b.cust.attn.group_size=a.group
                b.cust.attn.flank=a.flank
                if a.relative_temp!=1:
                    attn=b.meda.attn
                    assert hasattr(attn,'extra')
                    with torch.no_grad():attn.qkv.weight[30:30+attn.rank_q].mul_(a.relative_temp)
            m=m.cuda().train().requires_grad_(True)
            frozen=None
        else:
            data=tr.Data(False)
            m=load(init,'cuda').train().requires_grad_(True)
            frozen=teacher(a.patch) if a.mix else None
        ema=copy.deepcopy(m).eval().requires_grad_(False)
        assert count(m)==params
        opt=torch.optim.Adam(m.parameters(),lr=a.lr,fused=True)
        gen=torch.Generator(device='cuda').manual_seed(a.seed)
        def save():
            state=dict(model=m.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),gen=gen.get_state(),
                       step=step,valid=vals,loss=log,elapsed=prev+time.monotonic()-start)
            torch.save(state,folder/'last.tmp')
            (folder/'last.tmp').replace(folder/'last.pt')
        if (folder/'last.pt').is_file():
            ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
            m.load_state_dict(ck['model'])
            ema.load_state_dict(ck['ema'])
            opt.load_state_dict(ck['opt'])
            gen.set_state(ck['gen'])
            vals,log,step,prev=ck['valid'],ck['loss'],ck['step'],ck['elapsed']
            del ck
        if step==0 and not vals and 0 in a.eval:
            status('validating','Validating the initial weights')
            v=validate(ema,data.vpairs,data.valid,folder,'ema_000000')
            vals.append(dict(step=0,**v))
            atomic_json(folder/'valid.json',vals)
            from x4_compact_history import update
            update()
            status('training',f'Initial Y-PSNR={v["psnr"]:.6f}, delta={v["delta"]:+.6f} dB')
            save()
        status('training','Running')
        codes=np.random.default_rng(a.seed).integers(8,size=a.steps)
        buff=[]
        while step<a.steps:
            x,y,target=data.sample(gen)
            if not a.no_aug:
                x=augment(x,codes[step])
                y=augment(y,codes[step])
                if a.cache and target is not None:target=augment(target,codes[step])
            lr=a.lr*min(1.,(step+1)/a.warmup)*(.55+.45*math.cos(math.pi*step/a.steps))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                tg=frozen(x) if frozen is not None else None
            pred=m(x)
            if a.cache:
                target=crop(target,a.border) if a.mix else None
                loss,pix,kd=distill(crop(pred,a.border),crop(y,a.border),target,a.mix,a.fft,a.objective)
            else:
                loss,pix,kd=objective(pred,y,tg,a.mix,a.border,a.yweight,a.mse)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),a.clip,foreach=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(m.parameters()),1-a.decay)
                buff.append(torch.stack([loss.detach(),pix,kd,norm]))
            step+=1
            if step==1 or step%25==0 or step==a.steps:
                averages=torch.stack(buff).mean(0).tolist()
                assert np.isfinite(averages).all()
                buff=[]
                log.append(dict(step=step,lr=lr,loss=averages[0],pixel=averages[1],kd=averages[2],
                                grad=averages[3],seconds=round(prev+time.monotonic()-start,2)))
                if step==1 or step%100==0 or step==a.steps:
                    write_rows(folder/'loss.csv',log)
                status('training',f'loss={averages[0]:.6f}')
            if step in a.eval or step==a.steps:
                status('validating','Evaluating DIV2K')
                tag=f'ema_{step:06d}'
                meta=dict(name=a.name,step=step,source=cfg['base'],mix=a.mix)
                if a.cache:
                    save_deploy(ema,folder/(tag+'.pt'),offset=a.offset,extra=meta,sizes=a.sizes,group=a.group)
                else:
                    save_model(ema,folder/(tag+'.pt'),meta)
                v=validate(ema,data.vpairs,data.valid,folder,tag)
                vals.append(dict(step=step,**v))
                atomic_json(folder/'valid.json',vals)
                from x4_compact_history import update
                update()
                status('training',f'Y-PSNR={v["psnr"]:.6f}, delta={v["delta"]:+.6f} dB')
            if step%250==0 or step in a.eval or step==a.steps:
                save()
            if (folder/'STOP').exists():
                save()
                status('paused','Stopped at a checkpoint')
                return
        if frozen is not None:assert all(t.grad is None for t in frozen.parameters())
        status('complete','Completed')
    except BaseException:
        status('error',traceback.format_exc().splitlines()[-1])
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--init',default='converted.pt')
    p.add_argument('--seed',type=int,default=2304)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--patch',type=int,default=64)
    p.add_argument('--steps',type=int,default=2500)
    p.add_argument('--eval',nargs='+',type=int,default=[500,1250])
    p.add_argument('--mix',type=float,default=.4)
    p.add_argument('--yweight',type=float,default=.25)
    p.add_argument('--mse',type=float,default=0.0)
    p.add_argument('--border',type=int,default=8)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--clip',type=float,default=1.0)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--decay',type=float,default=.995)
    p.add_argument('--no-aug',action='store_true')
    p.add_argument('--cache')
    p.add_argument('--fft',type=float,default=0.)
    p.add_argument('--objective',choices=['rgb','gated','psnr'],default='rgb')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--group',type=int,choices=range(7,11),default=10)
    p.add_argument('--flank',type=int,choices=range(0,65),default=32)
    p.add_argument('--relative-temp',type=float,default=1.)
    p.add_argument('--sizes',type=int,nargs=8)
    p.add_argument('--from-deploy',action='store_true')
    p.add_argument('--replicate',action='store_true',help='Keep the published model and its progress separate')
    args=p.parse_args()
    if args.replicate:
        PUB=PUB.with_name('compact_repeat.json')
    del args.replicate
    main(args)
