"""Train a structured sub-200k model on DIV2K or deduplicated DF2K. No benchmark access."""
import argparse
from pathlib import Path
import math
import copy
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F

from train_x4_compact import augment
from x4_four_eval import teacher,read,tr,validate,SHA,stamp,PUB
from x4_four_step import Update
from x4_sub200 import ROOT,export,setup,check,store
from x4_sub200_hybrid import load
from x4_compact_cache import PairedCache,distill
from train_x4_four_extra import response_loss

def progress_history():
    records=[]
    for file in ROOT.glob('*/valid.json'):
        folder=file.parent
        cfg=read(folder/'config.json')
        if not cfg.get('n') or cfg['n']>=200000:continue
        values=read(file)
        if not values:continue
        best=max(values,key=lambda v:v['psnr'])
        records.append(dict(name=cfg['name'],n=cfg['n'],blocks=len(cfg['spec']['layers']),
                         step=best['step'],psnr=best['psnr'],loss=-best['delta'],data=cfg['data'],
                         kd=cfg.get('kd',0.),structure=bool(cfg.get('structure')),patch=cfg['patch'],
                         middle='dense' if all(layer[2:]==[30,30] for layer in cfg['spec']['layers']) else cfg['spec'].get('middle','tucker'),sha=best['sha']))
    return sorted(records,key=lambda r:r['name'])

def previous_benchmark(spec,n):
    # Preliminary numbers may be displayed only for identical network layouts.
    # A trained candidate must still be benchmarked with its own checkpoint.
    for src in sorted((ROOT/'timing').glob('*/results.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        t=read(src)
        if t.get('params',{}).get('fast')!=n or 'real_frames' not in t:continue
        if t['batch']!=1 or t['dtype']!='fp32' or t['tf32'] or t['rounds']<11:continue
        if t['device']!=torch.cuda.get_device_name() or 'parent_fast' not in t['params']:continue
        if t['parent']!=SHA or not (ROOT/t['file']).is_file():continue
        from x4_sub200_speed import sources
        if t['model_code']!=sources(ROOT/t['file']):continue
        if tr.digest(ROOT/t['file'])!=t['sha']:continue
        other=torch.load(ROOT/t['file'],map_location='cpu',weights_only=True)
        if other['spec']!=spec:continue
        fields=['fps','gain','lo','hi','base','matched_gain','matched_base','matched_lo','matched_hi']
        speed={size:{k:value['fast'][k] for k in fields} for size,value in t['shapes'].items()}
        return dict(name=t['tag'],weights=t['file'],n=n,rounds=t['rounds'],speed=speed)
    return None

def publish(**fields):
    fields['updated']=stamp()
    if 'experiments' not in fields:fields['experiments']=progress_history()
    fixed=ROOT/'release/latest.json'
    if fields.get('stage')=='ready' and 'test' in fields:
        fixed.parent.mkdir(exist_ok=True,parents=True)
        tr.atomic_json(fixed,fields)
        # Keep the fully verified inference and quality tables accessible
        # while a different experiment publishes its live training status.
        archived=PUB.parent/'sub200'/'verified.json'
        archived.parent.mkdir(exist_ok=True,parents=True)
        tr.atomic_json(archived,fields)
    elif fixed.exists():
        current=read(fixed)
        fields['verified']={k:current[k] for k in ['n','blocks','speed','test','updated','local','download','notes','name','torch_table'] if k in current}
    for path in (ROOT/'live.json',PUB.with_name('sub200.json')):
        for retry in range(20):
            try:
                tr.atomic_json(path,fields)
                break
            except PermissionError:
                if retry==19:raise
                time.sleep(.1)

class Reconstruction(Update):
    def __init__(self,net,kd,fft,l1,offline=False,consistent=False,relative=0.):
        super().__init__(net,teacher() if kd and not offline else None)
        self.offline=offline and bool(kd)
        self.relative=relative
        if relative:
            from x4_sub200_margin import relative_loss
            self.relative_loss=relative_loss
        self.consistent=consistent
        self.fft=fft
        self.l1=l1
        self.transition=None
    def loss(self,x,y,mask,coeff):
        if self.transition is not None:rgb=self.transition(x,coeff[1])
        else:rgb=self.model(x) if self.consistent else self.model.core(x)
        sr,gt=rgb[...,8:-8,8:-8],y[...,8:-8,8:-8]
        main,pix,_=distill(sr,gt,None,0,self.fft,'rgb' if self.l1 else 'psnr')
        kd=main.new_zeros(())
        if self.teacher is not None:
            with torch.no_grad():
                fixed=(self.teacher(x) if self.consistent else self.teacher.core(x))[...,8:-8,8:-8]
            kd=response_loss(sr,gt,fixed)
        if self.offline:
            # Full-frame, soft output supervision on clean training images.
            # Prefer teacher pixels when the teacher is measurably more accurate.
            def luma(z):return .299*z[:,:1]+.587*z[:,1:2]+.114*z[:,2:3]
            target=mask[...,8:-8,8:-8]
            pred=luma(sr)
            with torch.no_grad():
                truth=luma(gt)
                err=F.avg_pool2d((pred-truth).square(),8)
                mentor=F.avg_pool2d((target-truth).square(),8)
                w=.15+.85*torch.sigmoid(6*(err-mentor)/(err+mentor+.000035))
                w=F.interpolate(w,size=pred.shape[-2:],mode='nearest')
            kd=(w*((pred-target).square()+.00000225).sqrt()).mean()
        if self.relative:
            main=main+self.relative*self.relative_loss(sr,gt,mask[...,8:-8,8:-8])
        total=main+coeff[0]*kd
        total.backward()
        return torch.stack([main.detach(),pix,kd.detach(),total.detach()])

def train(a, *, run_dir=None, on_status=None, until=None, stop_file=None):
    setup()
    tr.PATCH=a.patch
    tr.BATCH=a.batch
    assert a.name.isidentifier() and a.steps>0 and a.batch>0 and a.patch%4==0
    # 160 is the largest multiple of 16 supported by all 3,391 intact
    # training pairs. Use the audited structure sampler for these crops.
    if a.patch==160:
        assert a.data=='transfer' and a.structure and a.consistent and not a.kd
    else:
        assert 48<=a.patch<=96 or (a.patch==128 and a.data in ('stream','transfer','div'))
    assert not (a.consistent and a.data=='transfer' and a.kd)
    if getattr(a,'relative',0.):
        assert 0<a.relative<=.05 and a.data=='transfer' and a.patch in (64,128)
        assert not a.secondary and not a.consistent and not a.l1
    path=ROOT/a.init
    assert path.resolve().is_relative_to(ROOT.resolve()) and path.is_file()
    assert a.init.split('/')[0] not in ('cal7a','cal8a')
    folder=ROOT/a.name if run_dir is None else Path(run_dir)
    assert folder.resolve().is_relative_to(ROOT.resolve())
    folder.mkdir(exist_ok=True,parents=True)
    # A frozen downstream recipe may use an intermediate EMA. Keep the
    # original schedule denominator, decay and sampling stream unchanged.
    last_update=a.steps if until is None else until
    assert last_update==a.steps or (0<last_update<a.steps and last_update in a.eval)
    def stopped():
        return (folder/'STOP').exists() or (stop_file is not None and stop_file.exists())
    torch.manual_seed(a.seed)
    raw=load(path,'cpu')
    n=check(raw)
    assert n<200000
    net=raw.to('cuda').train().requires_grad_(True)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    cfg=dict(**vars(a),spec=net.spec,n=n,source=tr.digest(path),teacher_sha=SHA if a.kd else None,
             device=torch.cuda.get_device_name(),torch=str(torch.__version__),train_sha=tr.digest(tr.MAN/'train_x4.csv'),
             valid_sha=tr.digest(tr.MAN/'valid_x4.csv'),checkpoints=sorted({a.steps,*[s for s in a.eval if 0<s<a.steps]}),
             train='DIV2K 800 train' if a.data not in ('mixed','detailed','stream','transfer') else 'DIV2K 800 + Flickr2K unique 2591')
    if not a.consistent:cfg.pop('consistent')
    if getattr(a,'relative',0.):
        cfg['relative_code']=tr.digest(Path(__file__).with_name('x4_sub200_margin.py'))
        cfg['teacher_sha']=SHA
    else:cfg.pop('relative',None)
    if a.transition:
        from x4_sub200_transition import Transition,config as transition_config
        assert 0<a.transition<a.steps and not a.consistent
        if 'routes' in net.spec and read(path.parent/'config.json').get('operation')=='collapse':
            from x4_sub200_retire import Retire as Transition
            cfg['fade_code']=tr.digest(Path(__file__).with_name('x4_sub200_retire.py'))
        elif 'routes' in net.spec:
            from x4_sub200_fade import Fade as Transition
            cfg['fade_code']=tr.digest(Path(__file__).with_name('x4_sub200_fade.py'))
        else:assert not net.spec.get('no_window_ffn')
        cfg['transition_start']=transition_config(a.init)
        cfg['transition_code']=tr.digest(Path(__file__).with_name('x4_sub200_transition.py'))
    else:cfg.pop('transition')
    if a.focus:
        assert a.data=='transfer' and a.focus.isidentifier() and a.patch%8==0 and 0.<=a.bias<1.
        cfg['focus_sha']=tr.digest(ROOT/a.focus/'finished.json')
        assert read(ROOT/a.focus/'checked.json')['sha']==cfg['focus_sha']
        assert read(ROOT/a.focus/'finished.json')['config']['mentor']==a.mentor
        cfg['focus_sampler']=tr.digest(Path(__file__).with_name('x4_sub200_focus.py'))
    else:cfg.pop('focus')
    if getattr(a,'challenge',None):
        assert a.focus and not a.structure and not a.secondary and a.data=='transfer'
        assert a.patch==128 and a.batch==2 and 0.<a.bias<1.
        from x4_sub200_challenge import proof
        cfg['challenge_sha']=proof(a.challenge,a.focus,a.mentor,a.batch,a.patch)
    else:cfg.pop('challenge',None)
    if getattr(a,'structure',None):
        assert a.structure.isidentifier() and a.data=='transfer' and not a.focus and not a.secondary
        proof=ROOT/'probe'/a.structure/'checked.json'
        cfg['structure_sha']=tr.digest(proof)
        cfg['structure_sampler']=tr.digest(Path(__file__).with_name('x4_sub200_structure.py'))
        audited=read(proof)
        assert audited['sampler']==cfg['structure_sampler']
        assert audited['mentor']==tr.digest(ROOT/a.mentor/'finished.json')
        assert any(v['patch']==a.patch and v['aligned']>=12 and v['resumed']>=4 for v in audited['records'])
        if a.patch==160:
            assert audited['audit_code']==tr.digest(Path(__file__).with_name('x4_sub200_contextcheck.py'))
            assert audited['images']==3391 and audited['minimum_side']>=a.patch
            assert audited['batch']==a.batch
    else:cfg.pop('structure',None)
    if a.secondary:
        # With kd=0, keep the identical crop coordinates for a paired control.
        # Reconstruction.offline is False in this case and no teacher image
        # participates in the objective.
        assert a.data=='transfer' and a.kd>=0 and a.secondary.isidentifier()
        assert 0<a.secondary_rate<1 and 48<=a.patch<=88
        folder2=ROOT/a.secondary
        cfg['secondary_sha']=tr.digest(folder2/'finished.json')
        assert cfg['secondary_sha']==read(folder2/'checked.json')['sha']
        cfg['secondary_sampler']=tr.digest(Path(__file__).with_name('x4_sub200_secondary.py'))
    else:
        cfg.pop('secondary')
        cfg.pop('secondary_rate')
    if a.data!='transfer':cfg.pop('mentor')
    if a.data=='transfer':
        from x4_sub200_teacher import TeacherStream,FLICKR,CHECK
        assert 0<=a.bias<=1 and a.mentor.isidentifier()
        cfg.pop('detail_bank')
        cfg['extra_manifest']=FLICKR
        cfg['overlap_audit']=CHECK
        cfg['sampler']=tr.digest(Path(__file__).with_name('x4_sub200_teacher.py'))
        cfg['mentor_manifest']=tr.digest(ROOT/a.mentor/'finished.json')
        assert read(ROOT/a.mentor/'aligned.json')['config']==cfg['mentor_manifest']
    elif a.data=='stream':
        from x4_sub200_stream import Stream,FLICKR,CHECK
        assert 0<=a.bias<=1
        cfg.pop('detail_bank')
        cfg['extra_manifest']=FLICKR
        cfg['overlap_audit']=CHECK
        cfg['sampler']=tr.digest(Path(__file__).with_name('x4_sub200_stream.py'))
    elif a.data!='detailed':
        for key in ['detail_bank','bias']:cfg.pop(key,None)
    else:
        from x4_sub200_data import Details
        assert 0<=a.bias<=1 and a.detail_bank.isidentifier()
        cfg['cache']=tr.digest(ROOT/a.detail_bank/'cache.json')
    if a.data=='mixed':
        from x4_four_data import Extended,FLICKR
        cfg['extra_manifest']=FLICKR
    if (folder/'config.json').exists():assert cfg==read(folder/'config.json')
    tr.atomic_json(folder/'config.json',cfg)
    gen=torch.Generator(device='cuda').manual_seed(a.seed+1)
    codes=np.random.default_rng(a.seed+2).integers(8,size=a.steps)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,betas=(.9,a.beta2),fused=True)
    engine=Reconstruction(net,a.kd,a.fft,a.l1,a.data=='transfer',a.consistent,getattr(a,'relative',0.))
    if a.transition:engine.transition=Transition(net,a.init)
    stream=a.data in ('stream','transfer')
    last=folder/'last.pt'
    i,elapsed,losses,valid=0,0.,[],[]
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        net.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        i,elapsed,losses,valid=(state[k] for k in ('step','elapsed','losses','valid'))
        gen.set_state(state['gen'])
        del state
    pilot=previous_benchmark(net.spec,n) if run_dir is None else None
    started=time.monotonic()
    def seconds():return round(elapsed+time.monotonic()-started,2)
    def status(stage,**extra):
        info=dict(name=a.name,stage=stage,step=i,steps=a.steps,n=n,blocks=len(net.spec['layers']),
                  val=valid,losses=losses[-2:],elapsed=seconds(),peak=round(torch.cuda.max_memory_allocated()/2**30,2),
                  cfg=cfg,**extra)
        if pilot is not None:info['pilot']=pilot
        tr.atomic_json(folder/'status.json',info)
        if on_status is not None:on_status(info)
        elif run_dir is None:publish(**info)
        if stage!='training' or not i%500 or i==1:
            print(stamp(),a.name,stage,i,extra or losses[-1:],flush=True)
    def save():
        if stream:data.save_log(folder)
        store(dict(config=cfg,step=i,elapsed=seconds(),net=net.state_dict(),ema=ema.state_dict(),
            opt=opt.state_dict(),losses=losses,valid=valid,gen=gen.get_state()),last)
        tr.atomic_json(folder/'valid.json',valid)
        tr.write_rows(folder/'loss.csv',losses)
    assert i<=last_update
    if i==last_update:
        status('complete');return
    status('loading')
    if getattr(a,'challenge',None):
        from x4_sub200_challenge import ChallengeStream
        data=ChallengeStream(a.focus,a.mentor,a.bank_seed,a.bias,a.steps,i)
    elif a.focus:
        from x4_sub200_focus import FocusStream
        data=FocusStream(a.focus,a.mentor,a.bank_seed,a.bias,a.steps,i)
    elif getattr(a,'structure',None):
        from x4_sub200_structure import StructureStream
        data=StructureStream(a.mentor,a.bank_seed,a.bias,a.steps,i)
    elif a.data=='transfer':data=TeacherStream(a.mentor,a.bank_seed,a.bias,a.steps,i)
    elif a.data=='stream':data=Stream(a.bank_seed,a.bias,a.steps,i)
    elif a.data=='mixed':data=Extended(folder,a.bank_seed)
    elif a.data=='detailed':data=Details(a.detail_bank,a.bias)
    elif a.data=='tiles':data=PairedCache('div96',a.patch,a.batch)
    else:data=tr.Data(False)
    if a.secondary:
        from x4_sub200_secondary import Mixed
        Mixed(data,ROOT/a.secondary,a.secondary_rate)
    assert len(data.valid)==100
    empty=torch.zeros((a.batch,1,a.patch,a.patch),device='cuda',dtype=torch.bool)
    coeff=torch.tensor([a.kd,float(bool(a.transition)),0.],device='cuda')
    if not a.eager:
        x,y,extra=data.sample(None,advance=False) if stream else data.sample(torch.Generator(device='cuda').manual_seed(1128))
        context=extra.contiguous() if a.data=='transfer' else empty
        engine.capture((x.contiguous(),y.contiguous(),context,coeff))
        tr.atomic_json(folder/'graph.json',engine.capture_info)
    def evaluate():
        tag=f'ema_{i:06d}'
        snapshot=folder/(tag+'.pt')
        export(ema,snapshot,source=cfg['source'],run=a.name,step=i,seed=a.seed)
        def progress(k,n):status('validation',processed=k,total=n)
        progress(0,100)
        result=validate(ema,data.valid,data.vpairs,folder,tag,progress)
        from x4_sub200_quality import groups as validation_groups
        ids,indices=validation_groups()
        entries=tr.read_csv(folder/(tag+'.csv'))
        assert len(entries)==100 and [q['id'] for q in entries]==ids
        diff=np.asarray([-float(q['delta']) for q in entries])
        assert abs(float(diff.mean())+result['delta'])<1e-6
        valid.append(dict(**result,step=i,sha=tr.digest(snapshot),under=int((diff<.15).sum()),
                          top25=float(diff[indices[:25]].mean())))
        tr.atomic_json(folder/'valid.json',valid)
    if not i and a.init_eval:evaluate()
    status('training')
    buf=[]
    while i<last_update:
        x,y,extra=data.sample(gen)
        x,y=augment(x,int(codes[i])),augment(y,int(codes[i]))
        context=augment(extra,int(codes[i])) if a.data=='transfer' else empty
        t=i/a.steps
        scale=min(1.,(i+1)/a.warmup)*(a.end+(1-a.end)*.5*(1+math.cos(math.pi*t)))
        fade=1. if t<=a.taper else .5*(1.+math.cos(math.pi*(t-a.taper)/(1.-a.taper)))
        opt.param_groups[0]['lr']=a.lr*scale
        if a.transition:
            alpha=.5*(1.+math.cos(math.pi*min(1.,i/a.transition)))
            coeff[0].fill_(a.kd*fade)
            coeff[1].fill_(alpha)
            values=engine(x,y,context,coeff)
        else:values=engine(x,y,context,coeff*fade)
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(1.-a.decay,9/(i+10)))
        buf.append(torch.cat([values,norm.view(1)]))
        i+=1
        if i==1 or i%100==0 or i in cfg['checkpoints']:
            result=torch.stack(buf).mean(0).tolist()
            buf=[]
            assert np.isfinite(result).all(),result
            losses.append(dict(step=i,seconds=seconds(),lr=a.lr*scale,fit=result[0],l1=result[1],kd=result[2],loss=result[3],norm=result[4]))
            status('training')
        if i in cfg['checkpoints']:evaluate()
        if i%1000==0 or i in cfg['checkpoints'] or stopped():
            save()
            if stopped():
                if stream:data.close()
                status('paused')
                return
    if stream:data.close()
    status('complete')

def argument_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--init',required=True)
    p.add_argument('--seed',type=int,default=4319)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--patch',type=int,default=64)
    p.add_argument('--steps',type=int,default=16000)
    p.add_argument('--warmup',type=int,default=160)
    p.add_argument('--decay',type=float,default=.997)
    p.add_argument('--lr',type=float,default=.00018)
    p.add_argument('--end',type=float,default=.1)
    p.add_argument('--beta2',type=float,default=.99)
    p.add_argument('--kd',type=float,default=0.)
    p.add_argument('--relative',type=float,default=0.,help='Weight for a soft Y error penalty above the frozen training-frame reference')
    p.add_argument('--fft',type=float,default=.0025)
    p.add_argument('--l1',action='store_true')
    p.add_argument('--consistent',action='store_true',help='Train through the single inference correction')
    p.add_argument('--transition',type=int,default=0,help='Steps to fade frozen source branches to zero in training only')
    p.add_argument('--taper',type=float,default=.55)
    p.add_argument('--data',choices=['tiles','div','mixed','detailed','stream','transfer'],default='div')
    p.add_argument('--mentor',default='mentor')
    p.add_argument('--secondary',default='',help='Additional frozen SST-XL+ reconstructed outputs on paired training tiles')
    p.add_argument('--secondary-rate',type=float,default=.32)
    p.add_argument('--focus',default='',help='Pilot error maps over DF2K training frames for transfer crops')
    p.add_argument('--challenge',default='',help='Preflight for choosing predictable high-error crops across six training images')
    p.add_argument('--structure',default='',help='Name of the verified training-only structural crop sampler')
    p.add_argument('--detail-bank',default='bank1')
    p.add_argument('--bias',type=float,default=.22)
    p.add_argument('--bank-seed',type=int,default=5530)
    p.add_argument('--init-eval',action='store_true')
    p.add_argument('--eager',action='store_true')
    p.add_argument('--eval',nargs='+',type=int,default=[1000,4000,8000,12000])
    return p

if __name__=='__main__':
    a=argument_parser().parse_args()
    try:train(a)
    except Exception:
        publish(name=a.name,stage='failed',error=traceback.format_exc()[-900:])
        raise
