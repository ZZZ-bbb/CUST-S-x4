"""CUST x4 matched FFT + LR-JEPA. R random window, J MEDA window."""
import json, math, copy, time, traceback, msvcrt
import train_x4_jepa as prev
from train_x4_jepa import (SEED, STEPS, BATCH, EVAL, HEAD_LR, AUX, EMA, LR, MODEL, SHA,
    torch,F,tr,np,cv2,now,require,read_csv,write_rows,atomic_json,MAN,digest,
    encode,pooled,discrepancy,masks,masked,network,cust_windows)
from train_x4_jepa_ef import original_state,init_head
from train_x4_jepa_gh import FFT,frequency,OUT as GH

OUT=prev.RUN/'jepa_j'
PUBLIC=prev.PUBLIC.with_name('jepa_j.json')
MODES='RJ'
FIELDS=('R','J','R_aux','J_aux','R_fft','J_fft','R_share','J_share')

def references(step,valid):
    rows=read_csv(GH/f'valid_{step:06d}.csv')
    require([r['id'] for r in rows]==[r['id'] for r in valid],'unpaired G rows')
    return np.array([[float(r['G_psnr']),float(r['G_ssim'])] for r in rows])

def guided_forward(net,x):
    """Use the clean LR branch only to choose a location. No target features are copied."""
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
    score=(raw/raw.mean((-1,-2),keepdim=True).clamp_min(1e-10)).mean(0)
    wins=F.avg_pool2d(score,8,1).flatten(1)
    i=wins.argmax(1)[:,None,None]
    r=torch.arange(16,device=x.device)
    dy,dx=r[:,None]-i//9,r[None,:]-i%9
    return sr,(dy>=0)&(dy<8)&(dx>=0)&(dx<8),wins

@torch.no_grad()
def diagnostic(sr,y,m):
    # For diagnosis only, on clean predictions before quantization. Region decisions
    # are complete before the target y is read.
    luma=sr.new_tensor([65.481,128.553,24.966]).view(1,3,1,1)/255.
    err=((sr.detach()-y)*luma).sum(1,keepdim=True).square()
    mse=F.avg_pool2d(err,16,16)[:,0]
    share=(mse*m).sum((1,2))/mse.sum((1,2)).clamp_min(1e-20)
    return share,mse

def start_index(m):
    idx=m.flatten(1).float().argmax(1)
    return idx//16*9+idx%16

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
        self.status('loading','核对 J、R 与 G 的训练和验证清单')
        cust_windows.install()
        self.data=tr.Data(False)
        self.net={'R':network().requires_grad_(True)}
        self.net['J']=copy.deepcopy(self.net['R'])
        self.ema={k:copy.deepcopy(self.net[k]).requires_grad_(False).eval() for k in MODES}
        self.head={'R':init_head()}
        self.head['J']=copy.deepcopy(self.head['R'])
        self.opt={k:torch.optim.Adam([dict(params=self.net[k].parameters(),lr=LR),
                         dict(params=self.head[k].parameters(),lr=HEAD_LR)],fused=True) for k in MODES}
        previous=json.loads((prev.OUT/'config.json').read_text())
        shared=dict(steps=STEPS,validation=list(EVAL),seed=SEED,batch=BATCH,patch=64,train=800,valid=100,scale=4,
                    params=309213,aux_weight=AUX,ema_momentum=EMA,lr=LR,head_lr=HEAD_LR,optimizer='Adam',precision='fp32',
                    schedule='cosine to 10%',base_sha=SHA,validation_sha=digest(MAN/'valid_x4.csv'),
                    train_sha=digest(MAN/'train_x4.csv'),mask='8x8 of 16x16',torch=str(torch.__version__),
                    device=torch.cuda.get_device_name())
        require(all(previous[k]==v for k,v in shared.items()),'changed comparison settings')
        old=json.loads((GH/'config.json').read_text())
        require(old['fft_weight']==FFT and all(old[k]==v for k,v in shared.items() if k in old),'G changed')
        self.cfg=dict(shared,teacher='full LR EMA',fft_weight=FFT,lr_block=4,
                      selection={'R':'D random','J':'argmax 81 windows, clean student, detached normalized MEDA change'},
                      heads={k:sum(p.numel() for p in h.parameters()) for k,h in self.head.items()},
                      reference_digest={str(s):digest(GH/f'valid_{s:06d}.csv') for s in (0,*EVAL)})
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
        with torch.no_grad():
            x,y=self.data.vpairs[0]
            pred=self.net['R'](x.float()/255.).clamp(0,1).mul(255.).round()
            require(np.max(abs(tr.metrics(y,pred).cpu().numpy()-base[0]))<1e-5,'initial replay')
        self.record({k:base for k in MODES})
        self.save()
    def save(self):
        state={key:getattr(self,key) for key in ('loss','valid','details','step','ms')}
        state.update(elapsed=self.prior+time.monotonic()-self.start,g=self.g.get_state(),mg=self.mg.get_state())
        for key in ('net','head','ema','opt'):
            state[key]={k:o.state_dict() for k,o in getattr(self,key).items()}
        torch.save(state,OUT/'last.tmp')
        (OUT/'last.tmp').replace(OUT/'last.pt')
    def record(self,values):
        ref=references(self.step,self.data.valid)
        stats=dict(step=self.step,G=dict(psnr=float(ref[:,0].mean()),ssim=float(ref[:,1].mean())))
        idx=np.random.default_rng(SEED).integers(0,100,(20000,100))
        def paired(d):
            lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
            return dict(delta=float(d.mean()),wins=int((d>0).sum()),low=float(lo),high=float(hi))
        for k,v in values.items():
            require(v.shape==(100,2) and np.isfinite(v).all(),k)
            stats[k]=dict(psnr=float(v[:,0].mean()),ssim=float(v[:,1].mean()),**paired(v[:,0]-ref[:,0]))
        stats['JR']=paired(values['J'][:,0]-values['R'][:,0])
        rows=[dict(id=r['id'],**{k+'_'+name:values[k][i,j] for k in MODES for j,name in enumerate(('psnr','ssim'))})
              for i,r in enumerate(self.data.valid)]
        write_rows(OUT/f'valid_{self.step:06d}.csv',rows)
        self.valid.append(stats)
        atomic_json(OUT/'scores.json',self.valid)
        print(now(),self.step,stats,flush=True)
    def one(self):
        x,y,_=self.data.sample(self.g)
        random=masks(BATCH,self.mg)
        decay=.55+.45*math.cos(math.pi*self.step/STEPS)
        row={}
        times={}
        for k in (MODES if self.step%2==0 else MODES[::-1]):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            teacher=self.ema[k]
            with torch.no_grad():
                t=F.layer_norm(pooled(encode(teacher,x)),(30,))
            net=self.net[k].train()
            opt=self.opt[k]
            opt.zero_grad(set_to_none=True)
            for pg,lr in zip(opt.param_groups,(LR,HEAD_LR)):pg['lr']=lr*decay
            if k=='J':
                sr,m,wins=guided_forward(net,x)
                guided=m
            else:
                sr,m=net(x),random
            rgb=F.l1_loss(sr,y)
            fft=frequency(sr,y)
            pred=self.head[k](encode(net,masked(x,m)),m)
            aux=discrepancy(pred,t,m)
            if self.step==0:
                d=read_csv(prev.OUT/'loss.csv')[0]
                g=read_csv(GH/'loss.csv')[0]
                require(abs(float(rgb.detach())-float(g['G']))<1e-6 and abs(float(fft.detach())-float(g['G_aux']))<1e-6,'G first batch')
                if k=='R':require(abs(float(aux.detach())-float(d['D_aux']))<1e-5,'D reproduction')
                require((m.sum((1,2))==64).all() and not t.requires_grad,'JEPA target')
                if k=='J':
                    require(torch.equal(start_index(m),wins.argmax(1)),'J index')
                    covered=m[:,None].repeat_interleave(4,2).repeat_interleave(4,3)
                    require(torch.equal(masked(x,m),masked(x+covered.float(),m)),'hidden pixels leaked')
                grad=torch.autograd.grad(aux,net.to_feat.weight,retain_graph=True)[0]
                require(torch.isfinite(grad).all() and grad.norm()>0,'no JEPA gradient')
                print('First step',k,float(rgb.detach()),float(fft.detach()),float(aux.detach()),'aux gradient',float(grad.norm()),flush=True)
            (rgb+fft+AUX*aux).backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(teacher.parameters()),list(net.parameters()),1-EMA)
            row[k]=rgb.detach()
            row[k+'_aux']=aux.detach()
            row[k+'_fft']=fft.detach()
            end.record()
            times[k]=(start,end)
            share,mse=diagnostic(sr,y,m)
            row[k+'_share']=share.mean()
            if k=='J':jerr=mse
        with torch.no_grad():
            ri,ji=start_index(random),start_index(guided)
            other=(jerr*random).sum((1,2))/jerr.sum((1,2)).clamp_min(1e-20)
            chosen=(jerr*guided).sum((1,2))/jerr.sum((1,2)).clamp_min(1e-20)
            det=torch.stack([ri,ji,other,chosen,wins.gather(1,ri[:,None])[:,0],wins.amax(1),
                             (random&guided).sum((1,2)),guided.sum((1,2))],dim=1)
        return torch.stack([row[k] for k in FIELDS]),times,det
    @torch.inference_mode()
    def validate(self):
        self.status('validating','R、J 全图复测 0 / 100')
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
                self.status('validating',f'R、J 全图复测 {i} / 100')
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
            if self.step%100==0:self.status('training','R 随机遮挡与 J 按 MEDA 选区，同步预测隐藏特征')
            chunk.append(self.one())
            self.step+=1
            if self.step in (1,5) or self.step%10==0:
                values=torch.stack([a for a,_,_ in chunk]).mean(0).cpu().tolist()
                require(np.isfinite(values).all(),'non-finite')
                for _,events,_ in chunk:
                    self.ms.append(dict(step=len(self.ms)+1,**{k:a.elapsed_time(b) for k,(a,b) in events.items()}))
                det=torch.cat([d for _,_,d in chunk]).cpu().tolist()
                for ri,ji,u,v,a,b,overlap,n in det:
                    require(n==64 and b>=a and 0<=ji<=80 and 0<=ri<=80,'mask diagnostic')
                    self.details.append(dict(crop=len(self.details)+1,random=int(ri),guided=int(ji),
                        random_share=u,guided_share=v,random_score=a,guided_score=b,overlap=int(overlap)))
                row=dict(step=self.step,**dict(zip(FIELDS,values)))
                self.loss.append(row)
                chunk=[]
                write_rows(OUT/'loss.csv',self.loss)
                write_rows(OUT/'timings.csv',self.ms)
                self.status('training','R 随机遮挡与 J 按 MEDA 选区，同步预测隐藏特征')
                if self.step%50==0:
                    write_rows(OUT/'windows.csv',self.details)
                    self.save()
        base=original_state()
        require(all(torch.equal(base[k],getattr(self,k).get_state()) for k in ('g','mg')),'D sampling mismatch')
        require(digest(MODEL)==SHA and all(p.grad is None for t in self.ema.values() for p in t.parameters()),'frozen target')
        require(all(int(v['step'].item())==STEPS for o in self.opt.values() for v in o.state.values()),'missed update')
        ms={k:float(np.median([r[k] for r in self.ms if r['step']>10])) for k in MODES}
        atomic_json(OUT/'check.json',dict(steps=STEPS,same_sampling_as_D=True,random_masks_as_D=True,original_unchanged=True,
                                       median_cuda_ms=ms,peak_allocated=torch.cuda.max_memory_allocated()))
        self.status('complete','R、J 各完成 500 步和 100 张全图验证，裁剪和 R 遮挡复现 D')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        trial=Trial()
        try:trial.run()
        except BaseException:
            traceback.print_exc()
            trial.status('failed','R、J 运行中断，检查训练记录')
            raise
if __name__=='__main__':main()
