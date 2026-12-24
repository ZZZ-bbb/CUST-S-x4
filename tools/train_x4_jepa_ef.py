"""CUST x4 E/F matched runs. Keep A-D and the released EMA weights read-only."""
import json, math, copy, time, traceback, msvcrt
import train_x4_jepa as prev
from train_x4_jepa import (SEED, STEPS, BATCH, EVAL, HEAD_LR, AUX, EMA, LR, MODEL, SHA,
    torch,nn,F,tr,np,cv2,now,require,read_csv,write_rows,atomic_json,MAN,digest,
    encode,masks,masked,ContextPredictor,network,cust_windows)

OUT=prev.RUN/'jepa_ef'
PUBLIC=prev.PUBLIC.with_name('jepa_ef.json')
MODES='EF'
VISIBLE=.5

def target(ema,view,k):
    # Identical 16x16 token positions. Each E cell covers 4x4 LR, each F cell 16x16 HR.
    size=4 if k=='E' else 16
    with torch.no_grad():
        z=F.avg_pool2d(encode(ema,view),size).flatten(2).transpose(1,2)
        require(z.shape==(len(view),256,30),'teacher grid')
        return F.layer_norm(z,(30,))

def terms(z,t,m):
    error=1-F.cosine_similarity(z,t,dim=-1)
    mask=m.flatten(1)
    hidden=(error*mask).sum()/(64*len(m))
    visible=(error*~mask).sum()/(192*len(m))
    return hidden,visible,(hidden+VISIBLE*visible)/(1+VISIBLE)

def original_state():
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64'))]):
        return torch.load(prev.OUT/'last.pt',weights_only=True,map_location='cpu')

def references(step,valid):
    rows=read_csv(prev.OUT/f'valid_{step:06d}.csv')
    require([r['id'] for r in rows]==[r['id'] for r in valid],'unpaired rows')
    return {k:np.array([[float(r[k+'_psnr']),float(r[k+'_ssim'])] for r in rows]) for k in 'AD'}

def init_head():
    # Reproduce the exact CPU initialization stream of the D predictor. Nothing from
    # the prior DINOv3 model contributes to the E and F objectives.
    m=prev.load_model('cuda')
    del m
    dummy=nn.Sequential(nn.AvgPool2d(4),nn.Conv2d(30,96,3,padding=1),nn.GELU(),nn.Conv2d(96,384,3,padding=1)).cuda()
    del dummy
    return ContextPredictor().cuda()

class Trial:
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
        atomic_json(OUT/'status.json',t)
        atomic_json(PUBLIC,t)
        print(now(),stage,self.step,note,flush=True)
    def setup(self):
        tr.BATCH=BATCH
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(SEED)
        self.g=torch.Generator(device='cuda').manual_seed(SEED)
        self.mg=torch.Generator(device='cuda').manual_seed(SEED+1)
        self.status('loading','核对 E、F 与原四组的训练和验证清单')
        cust_windows.install()
        self.data=tr.Data(False)
        self.net={'E':network().requires_grad_(True)}
        self.net['F']=copy.deepcopy(self.net['E'])
        self.ema={k:copy.deepcopy(self.net[k]).requires_grad_(False).eval() for k in MODES}
        self.head={'E':init_head()}
        self.head['F']=copy.deepcopy(self.head['E'])
        self.opt={k:torch.optim.Adam([dict(params=self.net[k].parameters(),lr=LR),
                         dict(params=self.head[k].parameters(),lr=HEAD_LR)],fused=True) for k in MODES}
        previous=json.loads((prev.OUT/'config.json').read_text())
        shared=dict(steps=STEPS,validation=list(EVAL),seed=SEED,batch=BATCH,patch=64,train=800,valid=100,scale=4,
                    params=309213,aux_weight=AUX,ema_momentum=EMA,lr=LR,head_lr=HEAD_LR,optimizer='Adam',precision='fp32',
                    schedule='cosine to 10%',base_sha=SHA,validation_sha=digest(MAN/'valid_x4.csv'),
                    train_sha=digest(MAN/'train_x4.csv'),mask='8x8 of 16x16',torch=str(torch.__version__),
                    device=torch.cuda.get_device_name())
        require(all(previous[k]==v for k,v in shared.items()),'changed comparison settings')
        self.cfg=dict(shared,teacher={'E':'EMA LR 64','F':'EMA HR 256'},pool={'E':4,'F':16},
                      visible=VISIBLE,heads={k:sum(p.numel() for p in h.parameters()) for k,h in self.head.items()},
                      reference_digest={str(s):digest(prev.OUT/f'valid_{s:06d}.csv') for s in (0,*EVAL)})
        if (OUT/'config.json').exists():
            require(self.cfg==json.loads((OUT/'config.json').read_text()),'incompatible run')
        atomic_json(OUT/'config.json',self.cfg)
        if (OUT/'last.pt').exists():
            state=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
            for key in ('net','head','ema','opt'):
                for k,o in getattr(self,key).items():o.load_state_dict(state[key][k])
            for key in ('g','mg'):getattr(self,key).set_state(state[key])
            for key in ('loss','valid','details','step','ms'):setattr(self,key,state[key])
            self.prior=state['elapsed']
            return
        base=references(0,self.data.valid)
        require(np.array_equal(base['A'],base['D']),'reference')
        with torch.no_grad():
            x,y=self.data.vpairs[0]
            pred=self.net['E'](x.float()/255.).clamp(0,1).mul(255.).round()
            require(np.max(abs(tr.metrics(y,pred).cpu().numpy()-base['A'][0]))<1e-5,'initial replay')
        self.record({k:base['A'] for k in MODES})
        self.save()
    def save(self):
        state={key:getattr(self,key) for key in ('loss','valid','details','step','ms')}
        state.update(elapsed=self.prior+time.monotonic()-self.start,g=self.g.get_state(),mg=self.mg.get_state())
        for key in ('net','head','ema','opt'):
            state[key]={k:o.state_dict() for k,o in getattr(self,key).items()}
        torch.save(state,OUT/'last.tmp')
        (OUT/'last.tmp').replace(OUT/'last.pt')
    def record(self,values):
        stats={'step':self.step}
        ref=references(self.step,self.data.valid)
        idx=np.random.default_rng(SEED).integers(0,100,(20000,100))
        for k,v in values.items():
            require(v.shape==(100,2) and np.isfinite(v).all(),k)
            d=v[:,0]-ref['A'][:,0]
            lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
            stats[k]=dict(psnr=float(v[:,0].mean()),ssim=float(v[:,1].mean()),delta=float(d.mean()),wins=int((d>0).sum()),low=float(lo),high=float(hi))
        rows=[dict(id=r['id'],**{k+'_'+name:values[k][i,j] for k in MODES for j,name in enumerate(('psnr','ssim'))})
              for i,r in enumerate(self.data.valid)]
        write_rows(OUT/f'valid_{self.step:06d}.csv',rows)
        self.valid.append(stats)
        atomic_json(OUT/'scores.json',self.valid)
        print(now(),self.step,stats,flush=True)
    def one(self):
        x,y,_=self.data.sample(self.g)
        m=masks(BATCH,self.mg)
        hidden=masked(x,m)
        decay=.55+.45*math.cos(math.pi*self.step/STEPS)
        row={}
        times={}
        for k in (MODES if self.step%2==0 else MODES[::-1]):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            teacher=self.ema[k]
            t=target(teacher,x if k=='E' else y,k)
            net=self.net[k].train()
            opt=self.opt[k]
            opt.zero_grad(set_to_none=True)
            for pg,lr in zip(opt.param_groups,(LR,HEAD_LR)):pg['lr']=lr*decay
            sr=net(x)
            rgb=F.l1_loss(sr,y)
            z=self.head[k](encode(net,hidden),m)
            miss,seen,aux=terms(z,t,m)
            if self.step==0:
                d=read_csv(prev.OUT/'loss.csv')[0]
                require(abs(float(rgb)-float(d['D']))<1e-6,'initial crop')
                if k=='E':require(abs(float(miss)-float(d['D_aux']))<1e-5,'D reproduction')
                grad=torch.autograd.grad(aux,net.to_feat.weight,retain_graph=True)[0]
                require(torch.isfinite(grad).all() and grad.norm()>0,'no aux gradient')
                print('First step',k,'L1',float(rgb),'masked',float(miss),'D masked',d['D_aux'],'visible',float(seen),'gradient',float(grad.norm()),flush=True)
            (rgb+AUX*aux).backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(teacher.parameters()),list(net.parameters()),1-EMA)
            row[k]=torch.stack([rgb,aux,miss,seen]).detach()
            end.record()
            times[k]=(start,end)
        return torch.cat([row[k] for k in MODES]),times
    @torch.inference_mode()
    def validate(self):
        self.status('validating','E、F 全图复测 0 / 100')
        torch.cuda.empty_cache()
        values={k:[] for k in MODES}
        for k,net in self.net.items():
            net.eval()
            path=OUT/f'{k}_{self.step:06d}.pt'
            torch.save(dict(params=net.state_dict(),step=self.step,mode=k),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        for i,(x,y) in enumerate(self.data.vpairs,1):
            inp=x.float()/255
            for k,net in self.net.items():
                pred=net(inp).clamp(0,1).mul(255.).round()
                values[k].append(tr.metrics(y,pred))
            if i%5==0:
                torch.cuda.synchronize()
                self.status('validating',f'E、F 全图复测 {i} / 100')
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
            if not chunk and (OUT/'PAUSE').exists():
                self.save()
                return self.status('paused','已保存断点')
            if self.step%100==0:self.status('training','可见区域对照与跨尺度教师同步更新')
            chunk.append(self.one())
            self.step+=1
            if self.step in (1,5) or self.step%10==0:
                values=torch.stack([a for a,_ in chunk]).mean(0).cpu().tolist()
                require(np.isfinite(values).all(),'non-finite')
                for _,events in chunk:
                    self.ms.append(dict(step=len(self.ms)+1,**{k:a.elapsed_time(b) for k,(a,b) in events.items()}))
                row=dict(step=self.step,**dict(zip([k+s for k in MODES for s in ('','_aux','_hidden','_seen')],values)))
                self.loss.append(row)
                chunk=[]
                write_rows(OUT/'loss.csv',self.loss)
                write_rows(OUT/'timings.csv',self.ms)
                self.status('training','可见区域对照与跨尺度教师同步更新')
                if self.step%50==0:self.save()
        base=original_state()
        require(all(torch.equal(base[k],getattr(self,k).get_state()) for k in ('g','mg')),'D sampling mismatch')
        require(digest(MODEL)==SHA and all(p.grad is None for t in self.ema.values() for p in t.parameters()),'frozen target')
        require(all(int(v['step'].item())==STEPS for o in self.opt.values() for v in o.state.values()),'missed update')
        ms={k:float(np.median([r[k] for r in self.ms if r['step']>10])) for k in MODES}
        atomic_json(OUT/'check.json',dict(steps=STEPS,same_sampling_as_D=True,same_masks_as_D=True,original_unchanged=True,
                                       median_cuda_ms=ms,peak_allocated=torch.cuda.max_memory_allocated()))
        self.status('complete','E、F 各完成 500 步和 100 张全图验证，采样状态与 D 一致')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        trial=Trial()
        try:trial.run()
        except BaseException:
            traceback.print_exc()
            trial.status('failed','E、F 运行中断，检查训练记录')
            raise
if __name__=='__main__':main()
