"""CUST x4 G/H. Matched to A, with FFT loss and optional detached MEDA reweighting."""
import json, math, copy, time, traceback, msvcrt
import train_x4_jepa as prev
from train_x4_jepa import (SEED, STEPS, BATCH, EVAL, LR, MODEL, SHA, torch,F,tr,np,cv2,
    now,require,read_csv,write_rows,atomic_json,MAN,digest,network,cust_windows)
from train_x4_jepa_ef import original_state, references

OUT=prev.RUN/'jepa_gh'
PUBLIC=prev.PUBLIC.with_name('jepa_gh.json')
MODES='GH'
FFT=.05
FRACTION=.20

def frequency(sr,y):
    a,b=torch.fft.rfft2(sr),torch.fft.rfft2(y)
    return FFT*F.l1_loss(torch.view_as_real(a),torch.view_as_real(b))

def region_forward(net,x):
    changes=[]
    @torch.no_grad()
    def watch(module,inputs,output):
        delta=(output-inputs[0]).abs().mean(1,keepdim=True)
        changes.append(F.avg_pool2d(delta,4,4))
    handles=[b.meda.lth.register_forward_hook(watch) for b in net.feats]
    try:
        sr=net(x)
    finally:
        for h in handles:h.remove()
    raw=torch.stack(changes)
    require(raw.shape==(8,len(x),1,16,16) and not raw.requires_grad,'detached MEDA grid')
    score=(raw/raw.mean((-1,-2),keepdim=True).clamp_min(1e-10)).mean(0).flatten(1)
    top=score.topk(round(FRACTION*score.shape[1]),dim=-1).indices
    weights=torch.ones_like(score).scatter_(1,top,2.)
    weights=weights/weights.mean(1,keepdim=True)
    return sr,weights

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
        self.status('loading','核对 G、H 与 A 的训练和验证清单')
        cust_windows.install()
        self.data=tr.Data(False)
        self.net={'G':network().requires_grad_(True)}
        self.net['H']=copy.deepcopy(self.net['G'])
        self.opt={k:torch.optim.Adam(self.net[k].parameters(),lr=LR,fused=True) for k in MODES}
        previous=json.loads((prev.OUT/'config.json').read_text())
        shared=dict(steps=STEPS,validation=list(EVAL),seed=SEED,batch=BATCH,patch=64,train=800,valid=100,scale=4,
                    params=309213,lr=LR,optimizer='Adam',precision='fp32',
                    schedule='cosine to 10%',base_sha=SHA,validation_sha=digest(MAN/'valid_x4.csv'),
                    train_sha=digest(MAN/'train_x4.csv'),torch=str(torch.__version__),device=torch.cuda.get_device_name())
        require(all(previous[k]==v for k,v in shared.items()),'changed comparison settings')
        self.cfg=dict(shared,fft_weight=FFT,fft='rfft2 real+imag L1 backward',top_fraction=FRACTION,
                      region='H detached per-layer normalized MEDA change',ratio=2,lr_block=4,
                      reference_digest={str(s):digest(prev.OUT/f'valid_{s:06d}.csv') for s in (0,*EVAL)})
        if (OUT/'config.json').exists():
            require(self.cfg==json.loads((OUT/'config.json').read_text()),'incompatible run')
        atomic_json(OUT/'config.json',self.cfg)
        if (OUT/'last.pt').exists():
            state=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
            for key in ('net','opt'):
                for k,o in getattr(self,key).items():o.load_state_dict(state[key][k])
            self.g.set_state(state['g'])
            for key in ('loss','valid','details','step','ms'):setattr(self,key,state[key])
            self.prior=state['elapsed']
            return
        base=references(0,self.data.valid)
        require(np.array_equal(base['A'],base['D']),'reference')
        with torch.no_grad():
            x,y=self.data.vpairs[0]
            pred=self.net['G'](x.float()/255.).clamp(0,1).mul(255.).round()
            require(np.max(abs(tr.metrics(y,pred).cpu().numpy()-base['A'][0]))<1e-5,'initial replay')
        self.record({k:base['A'] for k in MODES})
        self.save()
    def save(self):
        state={key:getattr(self,key) for key in ('loss','valid','details','step','ms')}
        state.update(elapsed=self.prior+time.monotonic()-self.start,g=self.g.get_state())
        for key in ('net','opt'):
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
        decay=.55+.45*math.cos(math.pi*self.step/STEPS)
        row={}
        times={}
        for k in (MODES if self.step%2==0 else MODES[::-1]):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            net=self.net[k].train()
            opt=self.opt[k]
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=LR*decay
            if k=='H':sr,w=region_forward(net,x)
            else:sr=net(x)
            rgb=F.l1_loss(sr,y)
            aux=frequency(sr,y)
            primary=rgb
            if k=='H':
                blocks=F.avg_pool2d((sr-y).abs().mean(1,keepdim=True),16,16).flatten(1)
                primary=(w*blocks).mean()
                row['H_weighted']=primary.detach()
            if self.step==0:
                require(abs(float(rgb.detach())-float(read_csv(prev.OUT/'loss.csv')[0]['A']))<1e-6,'initial crop')
                with torch.no_grad():
                    a,b=torch.fft.rfft2(sr),torch.fft.rfft2(y)
                    expected=FFT*F.l1_loss(torch.stack([a.real,a.imag],-1),torch.stack([b.real,b.imag],-1))
                    require(torch.allclose(aux,expected),'frequency mismatch')
                    if k=='H':
                        require(not w.requires_grad and torch.allclose(w.mean(1),torch.ones_like(w[:,0])),'weights')
                        require((w>1).sum(1).eq(51).all() and w.max()==2*w.min(),'regional ratio')
                        require(torch.allclose(blocks.mean(),rgb),'spatial alignment')
                grad=torch.autograd.grad(aux,net.to_feat.weight,retain_graph=True)[0]
                require(torch.isfinite(grad).all() and grad.norm()>0,'no frequency gradient')
                print('First step',k,'L1',float(rgb.detach()),'primary',float(primary.detach()),'FFT',float(aux.detach()),'gradient',float(grad.norm()),flush=True)
            (primary+aux).backward()
            opt.step()
            row[k]=rgb.detach()
            row[k+'_aux']=aux.detach()
            end.record()
            times[k]=(start,end)
        return torch.stack([row[k] for k in ('G','H','G_aux','H_aux','H_weighted')]),times
    @torch.inference_mode()
    def validate(self):
        self.status('validating','G、H 全图复测 0 / 100')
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
                self.status('validating',f'G、H 全图复测 {i} / 100')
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
            if self.step%100==0:self.status('training','G 恢复 FFT 损失，H 同步加入 MEDA 区域加权')
            chunk.append(self.one())
            self.step+=1
            if self.step in (1,5) or self.step%10==0:
                values=torch.stack([a for a,_ in chunk]).mean(0).cpu().tolist()
                require(np.isfinite(values).all(),'non-finite')
                for _,events in chunk:
                    self.ms.append(dict(step=len(self.ms)+1,**{k:a.elapsed_time(b) for k,(a,b) in events.items()}))
                row=dict(step=self.step,**dict(zip(['G','H','G_aux','H_aux','H_weighted'],values)))
                self.loss.append(row)
                chunk=[]
                write_rows(OUT/'loss.csv',self.loss)
                write_rows(OUT/'timings.csv',self.ms)
                self.status('training','G 恢复 FFT 损失，H 同步加入 MEDA 区域加权')
                if self.step%50==0:self.save()
        base=original_state()
        require(torch.equal(base['g'],self.g.get_state()),'A sampling mismatch')
        require(digest(MODEL)==SHA,'original weights changed')
        require(all(int(v['step'].item())==STEPS for o in self.opt.values() for v in o.state.values()),'missed update')
        ms={k:float(np.median([r[k] for r in self.ms if r['step']>10])) for k in MODES}
        atomic_json(OUT/'check.json',dict(steps=STEPS,same_sampling_as_A=True,original_unchanged=True,
                                       median_cuda_ms=ms,peak_allocated=torch.cuda.max_memory_allocated()))
        self.status('complete','G、H 各完成 500 步和 100 张全图验证，采样状态与 A 一致')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        trial=Trial()
        try:trial.run()
        except BaseException:
            traceback.print_exc()
            trial.status('failed','G、H 运行中断，检查训练记录')
            raise
if __name__=='__main__':main()
