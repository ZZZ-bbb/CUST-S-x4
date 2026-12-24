"""Frozen SST-XL+ target encoder for matched CUST-Small x4 masked prediction."""
import json, math, time, traceback, msvcrt, hashlib
from train_x4_jepa import (SEED, STEPS, BATCH, EVAL, HEAD_LR, AUX, LR, MODEL, SHA,
    torch,nn,F,tr,np,cv2,now,require,read_csv,write_rows,atomic_json,MAN,digest,
    encode,discrepancy,masked,network,cust_windows,RUN)
from train_x4_jepa_ef import init_head
from train_x4_jepa_gh import FFT,frequency,OUT as GH
from train_x4_jepa_j import OUT as JDIR,PUBLIC as JPUB,guided_forward,diagnostic
import x4_sst_encoder as sst

OUT=RUN/'jepa_s'
PUBLIC=JPUB.with_name('jepa_s.json')
MODES='S'
FIELDS=('S','S_aux','S_fft','S_share')

def refs(step,valid):
    ref={}
    for k,root in [('G',GH),('J',JDIR),('EMA',JDIR)]:
        rows=read_csv(root/f"valid_{step if k!='EMA' else 0:06d}.csv")
        require([r['id'] for r in rows]==[r['id'] for r in valid],'validation manifest')
        mode='J' if k=='EMA' else k
        ref[k]=np.array([[float(r[mode+'_psnr']),float(r[mode+'_ssim'])] for r in rows])
    return ref

def build_head():
    # Keep J's predictor and identical initial weights except for the new output layer.
    h=init_head()
    h.readout[-1]=nn.Linear(192,sst.DIM).cuda()
    return h

def replay_masks():
    rows=read_csv(JDIR/'windows.csv')
    require(len(rows)==BATCH*STEPS and all(int(r['crop'])==i for i,r in enumerate(rows,1)),'J crop order')
    starts=torch.tensor([int(r['guided']) for r in rows],device='cuda')[:,None,None]
    require(((starts>=0)&(starts<=80)).all(),'range')
    grid=torch.arange(16,device='cuda')
    dy,dx=grid[:,None]-starts//9,grid[None,:]-starts%9
    masks=(dy>=0)&(dy<8)&(dx>=0)&(dx<8)
    require((masks.sum((1,2))==64).all(),'mask area')
    return masks.view(STEPS,BATCH,16,16)

class Trial:
    arm='S'
    aux_weight=AUX
    out=OUT
    public=PUBLIC
    references=staticmethod(refs)
    comparisons=(('J','S'),('G','SG'),('EMA','SEMA'))
    fields=FIELDS

    def check_config(self):
        pass

    def check_replay(self):
        return {}

    def __init__(self):
        self.start=time.monotonic()
        self.prior=0.
        self.step=0
        self.loss=[]
        self.valid=[]
        self.details=[]
        self.ms=[]
    def status(self,stage,note):
        t=dict(stage=stage,step=self.step,steps=STEPS,updated=now(),elapsed_sec=round(self.prior+time.monotonic()-self.start,2),
               batch=BATCH,n_valid=100,loss=self.loss,valid=self.valid,note=note)
        atomic_json(self.out/'status.json',t)
        atomic_json(self.public,t)
        print(now(),stage,self.step,note,flush=True)
    def setup(self):
        tr.BATCH=BATCH
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(SEED)
        self.g=torch.Generator(device='cuda').manual_seed(SEED)
        self.status('loading','核对教师权重与 J 的采样、遮挡和验证记录')
        cust_windows.install()
        self.masks=replay_masks()
        self.net={self.arm:network().requires_grad_(True)}
        self.head={self.arm:build_head()}
        self.teacher=sst.load_teacher()
        print('SST-XL+ frozen',sum(p.numel() for p in self.teacher.parameters()),flush=True)
        self.opt={self.arm:torch.optim.Adam([dict(params=self.net[self.arm].parameters(),lr=LR),
                         dict(params=self.head[self.arm].parameters(),lr=HEAD_LR)],fused=True)}
        previous=json.loads((JDIR/'config.json').read_text())
        shared=dict(steps=STEPS,validation=list(EVAL),seed=SEED,batch=BATCH,patch=64,train=800,valid=100,scale=4,
                    params=309213,aux_weight=self.aux_weight,fft_weight=FFT,lr=LR,head_lr=HEAD_LR,optimizer='Adam',precision='fp32',
                    schedule='cosine to 10%',base_sha=SHA,validation_sha=digest(MAN/'valid_x4.csv'),
                    train_sha=digest(MAN/'train_x4.csv'),mask='8x8 of 16x16',torch=str(torch.__version__),
                    device=torch.cuda.get_device_name())
        require(all(previous[k]==v for k,v in dict(shared,aux_weight=AUX).items()),'J comparison settings changed')
        self.cfg=dict(shared,teacher='SST-XL+ x4 DFLIP params_ema frozen, complete LR',
                      teacher_sha=sst.SHA,teacher_rev=sst.REV,hf_rev=sst.HF_REV,
                      teacher_params=sum(p.numel() for p in self.teacher.parameters()),teacher_dim=sst.DIM,
                      features='proj + body before upsampling, 4x4 average pool, LayerNorm over 224',
                      attention='torch efficient SDPA, BF16 RIB',mask_sha=digest(JDIR/'windows.csv'),
                      head_params=sum(p.numel() for p in self.head[self.arm].parameters()),
                      reference_digest={str(s):[digest(root/f'valid_{s:06d}.csv') for root in (GH,JDIR)] for s in (0,*EVAL)})
        self.check_config()
        self.data=tr.Data(False)
        if (self.out/'config.json').exists():
            require(self.cfg==json.loads((self.out/'config.json').read_text()),'incompatible run')
        atomic_json(self.out/'config.json',self.cfg)
        if (self.out/'last.pt').exists():
            state=torch.load(self.out/'last.pt',map_location='cpu',weights_only=True)
            for key in ('net','head','opt'):
                for k,o in getattr(self,key).items():o.load_state_dict(state[key][k])
            self.g.set_state(state['g'])
            for key in ('loss','valid','details','step','ms'):setattr(self,key,state[key])
            self.prior=state['elapsed']
            return
        base=self.references(0,self.data.valid)
        require(np.array_equal(base['G'],base['J']),'initial metrics')
        with torch.no_grad():
            x,y=self.data.vpairs[0]
            pred=self.net[self.arm](x.float()/255.).clamp(0,1).mul(255.).round()
            require(np.max(abs(tr.metrics(y,pred).cpu().numpy()-base['J'][0]))<1e-5,'initial replay')
        self.record({self.arm:base['J']})
        self.save()
    def save(self):
        state={key:getattr(self,key) for key in ('loss','valid','details','step','ms')}
        state.update(elapsed=self.prior+time.monotonic()-self.start,g=self.g.get_state())
        for key in ('net','head','opt'):
            state[key]={k:o.state_dict() for k,o in getattr(self,key).items()}
        torch.save(state,self.out/'last.tmp')
        (self.out/'last.tmp').replace(self.out/'last.pt')
    def record(self,values):
        ref=self.references(self.step,self.data.valid)
        stats=dict(step=self.step)
        for k in ref:
            if k=='EMA':continue
            stats[k]=dict(psnr=float(ref[k][:,0].mean()),ssim=float(ref[k][:,1].mean()))
        idx=np.random.default_rng(SEED).integers(0,100,(20000,100))
        v=values[self.arm]
        require(v.shape==(100,2) and np.isfinite(v).all(),self.arm+' metrics')
        for source,key in self.comparisons:
            d=v[:,0]-ref[source][:,0]
            lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
            stats[key]=dict(delta=float(d.mean()),wins=int((d>0).sum()),low=float(lo),high=float(hi))
        stats[self.arm].update(psnr=float(v[:,0].mean()),ssim=float(v[:,1].mean()))
        rows=[dict(id=r['id'],**{k+'_'+name:values[k][i,j] for k in (self.arm,) for j,name in enumerate(('psnr','ssim'))})
              for i,r in enumerate(self.data.valid)]
        write_rows(self.out/f'valid_{self.step:06d}.csv',rows)
        self.valid.append(stats)
        atomic_json(self.out/'scores.json',self.valid)
        print(now(),self.step,stats,flush=True)
    def one(self):
        x,y,_=self.data.sample(self.g)
        m=self.masks[self.step]
        decay=.55+.45*math.cos(math.pi*self.step/STEPS)
        start,mid,end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start.record()
        t=sst.target(self.teacher,x)
        mid.record()
        net=self.net[self.arm].train()
        opt=self.opt[self.arm]
        opt.zero_grad(set_to_none=True)
        for pg,lr in zip(opt.param_groups,(LR,HEAD_LR)):pg['lr']=lr*decay
        if self.step==0:
            sr,mask,_=guided_forward(net,x)
            require(torch.equal(m,mask),'first mask did not replay')
        else:sr=net(x)
        rgb,fft=F.l1_loss(sr,y),frequency(sr,y)
        pred=self.head[self.arm](encode(net,masked(x,m)),m)
        aux=discrepancy(pred,t,m)
        if self.step==0:
            ref=read_csv(JDIR/'loss.csv')[0]
            require(abs(float(rgb.detach())-float(ref['J']))<1e-6 and abs(float(fft.detach())-float(ref['J_fft']))<1e-6,'J first batch')
            require(t.shape==pred.shape==(BATCH,256,sst.DIM) and not t.requires_grad and torch.isfinite(t).all(),'target')
            grad=torch.autograd.grad(aux,net.to_feat.weight,retain_graph=True)[0]
            require(torch.isfinite(grad).all() and grad.norm()>0,'no JEPA gradient')
            print('First step',float(rgb.detach()),float(fft.detach()),float(aux.detach()),'aux gradient',float(grad.norm()),flush=True)
        (rgb+fft+self.aux_weight*aux).backward()
        opt.step()
        end.record()
        share,_=diagnostic(sr,y,m)
        if self.step<20:
            self.details.append(dict(step=self.step+1,x_sha=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
                        target_sha=hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()))
        return torch.stack([rgb.detach(),aux.detach(),fft.detach(),share.mean()]),{self.arm:(start,end),'teacher':(start,mid),'student':(mid,end)}
    @torch.inference_mode()
    def validate(self):
        self.status('validating',f'{self.arm} 全图复测 0 / 100')
        torch.cuda.empty_cache()
        values={k:[] for k in (self.arm,)}
        for k,net in self.net.items():
            net.eval()
            path=self.out/f'{k}_{self.step:06d}.pt'
            torch.save(dict(params=net.state_dict(),step=self.step,mode=k),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        for i,(x,y) in enumerate(self.data.vpairs,1):
            inp=x.float()/255
            for k,net in self.net.items():
                pred=net(inp).clamp(0,1).mul(255.).round()
                values[k].append(tr.metrics(y,pred))
            if i%5==0:
                torch.cuda.synchronize()
                self.status('validating',f'{self.arm} 全图复测 {i} / 100')
        self.record({k:torch.stack(v).cpu().double().numpy() for k,v in values.items()})
        torch.cuda.empty_cache()
    def run(self):
        self.setup()
        chunk=[]
        while True:
            if self.step in EVAL and self.valid[-1]['step']!=self.step:
                self.validate()
                self.save()
            if self.step>=STEPS:break
            if not chunk and (self.out/'PAUSE').exists():
                self.save()
                return self.status('paused','已保存断点')
            if self.step%100==0:self.status('training','SST-XL+ 教师冻结，学生预测 J 的遮挡区域')
            chunk.append(self.one())
            self.step+=1
            if self.step in (1,5) or self.step%10==0:
                values=torch.stack([a for a,_ in chunk]).mean(0).cpu().tolist()
                require(np.isfinite(values).all(),'non-finite')
                for _,events in chunk:
                    self.ms.append(dict(step=len(self.ms)+1,**{k:a.elapsed_time(b) for k,(a,b) in events.items()}))
                row=dict(step=self.step,**dict(zip(self.fields,values)))
                self.loss.append(row)
                chunk=[]
                write_rows(self.out/'loss.csv',self.loss)
                write_rows(self.out/'timings.csv',self.ms)
                self.status('training','SST-XL+ 教师冻结，学生预测 J 的遮挡区域')
                if self.step%50==0:self.save()
        base=torch.load(JDIR/'last.pt',weights_only=True,map_location='cpu')
        require(torch.equal(base['g'],self.g.get_state()),'J sampling mismatch')
        require(digest(MODEL)==SHA and digest(sst.WEIGHTS)==sst.SHA and all(p.grad is None for p in self.teacher.parameters()),'frozen target')
        require(all(int(v['step'].item())==STEPS for o in self.opt.values() for v in o.state.values()),'missed update')
        ms={k:float(np.median([r[k] for r in self.ms if r['step']>10])) for k in (self.arm,'teacher','student')}
        atomic_json(self.out/'check.json',dict(steps=STEPS,same_sampling_as_J=True,mask_replay=STEPS*BATCH,original_unchanged=True,
                  frozen_teacher=True,median_cuda_ms=ms,peak_allocated=torch.cuda.max_memory_allocated(),**self.check_replay()))
        self.status('complete',f'{self.arm} 完成 500 步，复用 J 的 2,000 个遮挡窗口，100 张整图验证完成')

def main(trial_cls=Trial):
    trial_cls.out.mkdir(parents=True,exist_ok=True)
    with (trial_cls.out/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        trial=trial_cls()
        try:trial.run()
        except BaseException:
            traceback.print_exc()
            trial.status('failed',f'{trial.arm} 运行中断，检查训练记录')
            raise
if __name__=='__main__':main()
