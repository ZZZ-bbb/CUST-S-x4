"""Matched CUST-Small x4 fine-tunes on DIV2K. Local CUDA runner, restart from last.pt."""
import copy,os,json,time,math,traceback,msvcrt
from pathlib import Path
from x4_cust_dino import network, MODEL, SHA
from x4_v3_routes import load_model,HASH
from x4_jepa_probe import targets
import train_x4 as tr
from train_x4 import torch, nn, F, np, cv2, require, now, MAN, RUN, digest, read_csv, write_rows, atomic_json
import cust_windows

OUT=RUN/"jepa"
PUBLIC=RUN.parents[1]/"dashboard"/"dist"/"samples"/"jepa.json"
MODES="ABCD"
STEPS=500
EVAL=(100,500)
BATCH=4
SEED=2304
AUX=.0005
EMA=.996
LR=1e-5
HEAD_LR=5e-4

def encode(net,x):
    z=net.to_feat(x)
    return net.feats(z)+z

def pooled(z):
    return F.avg_pool2d(z,4).flatten(2).transpose(1,2)

def masked(x,m):
    return x.masked_fill(m[:,None].repeat_interleave(4,2).repeat_interleave(4,3),.5)

def masks(n,g):
    # One 8x8 target block out of 16x16; every feature cell covers 4x4 LR pixels.
    y,x=torch.randint(9,(2,n,1,1),generator=g,device='cuda')
    r=torch.arange(16,device='cuda')
    dy=r[:,None]-y
    dx=r[None,:]-x
    return (dy>=0)&(dy<8)&(dx>=0)&(dx<8)

class ContextPredictor(nn.Module):
    """Position queries attend only to visible LR features, after masking BEFORE encoding."""
    def __init__(self):
        super().__init__()
        self.pos=nn.Parameter(torch.randn(1,256,96)*.02)
        self.query=nn.Parameter(torch.randn(1,1,96)*.02)
        self.input=nn.Sequential(nn.LayerNorm(30), nn.Linear(30,96))
        self.attn=nn.MultiheadAttention(96,4,batch_first=True)
        self.readout=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,192),nn.GELU(),nn.Linear(192,30))
    def forward(self,z,m):
        n=len(z)
        visible=self.input(pooled(z))+self.pos
        q=(self.query+self.pos).expand(n,-1,-1)
        pred,_=self.attn(q,visible,visible,key_padding_mask=m.flatten(1),need_weights=False)
        return self.readout(pred+q)

def discrepancy(pred,target,mask):
    err=1-F.cosine_similarity(pred.float(),target.float(),dim=-1)
    return (err*mask.flatten(1)).sum()/(64*len(mask))

class Experiment:
    def __init__(self):
        self.start=time.monotonic()
        self.prior=0.
        self.step=0
        self.loss=[]
        self.valid=[]
        self.probes=[]
    def status(self,stage,note=""):
        t=dict(stage=stage,step=self.step,steps=STEPS,updated=now(),elapsed_sec=round(self.prior+time.monotonic()-self.start,2),
               batch=BATCH,n_valid=100,loss=self.loss,valid=self.valid,note=note,probes=self.probes)
        atomic_json(OUT/"status.json",t)
        atomic_json(PUBLIC,t)
        print(now(),stage,self.step,note,flush=True)
    def setup(self):
        tr.BATCH=BATCH
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(SEED)
        self.g=torch.Generator(device="cuda").manual_seed(SEED)
        self.mg=torch.Generator(device="cuda").manual_seed(SEED+1)
        self.status('loading','核对 800 对训练图和 100 对验证图')
        cust_windows.install()
        self.data=tr.Data(False)
        self.net={'A':network().requires_grad_(True)}
        for k in 'BCD':self.net[k]=copy.deepcopy(self.net['A'])
        self.ema=copy.deepcopy(self.net['D']).requires_grad_(False).eval()
        self.teacher=load_model("cuda").requires_grad_(False).eval()
        self.head={'B':nn.Sequential(nn.AvgPool2d(4),nn.Conv2d(30,96,3,padding=1),nn.GELU(),
                       nn.Conv2d(96,384,3,padding=1)).cuda(),'D':ContextPredictor().cuda()}
        self.head['C']=copy.deepcopy(self.head['B'])
        self.opt={}
        for k,net in self.net.items():
            groups=[dict(params=net.parameters(),lr=LR)]
            if k!='A':groups.append(dict(params=self.head[k].parameters(),lr=HEAD_LR))
            self.opt[k]=torch.optim.Adam(groups,fused=True)
        config=dict(steps=STEPS,validation=list(EVAL),seed=SEED,batch=BATCH,patch=64,train=800,valid=100,scale=4,
                    params=309213,aux_weight=AUX,ema_momentum=EMA,lr=LR,head_lr=HEAD_LR,optimizer='Adam',precision='fp32',
                    schedule='cosine to 10%',base_sha=SHA,teacher_sha=HASH,validation_sha=digest(MAN/"valid_x4.csv"),
                    train_sha=digest(MAN/"train_x4.csv"),mask="8x8 of 16x16",torch=str(torch.__version__),
                    heads={k:sum(p.numel() for p in head.parameters()) for k,head in self.head.items()},
                    device=torch.cuda.get_device_name())
        if (OUT/'config.json').is_file():
            require(json.loads((OUT/'config.json').read_text())==config,'configuration changed')
        atomic_json(OUT/'config.json',config)
        if (OUT/'last.pt').exists():
            # The first 100-step checkpoint stores NumPy float64 bootstrap endpoints.
            with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype("float64"))]):
                t=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
            for name in ('net','head','opt'):
                for k,obj in getattr(self,name).items():obj.load_state_dict(t[name][k])
            self.ema.load_state_dict(t['ema'])
            for key in ('g','mg'):getattr(self,key).set_state(t[key])
            self.step,self.loss,self.valid,self.probes,self.prior=t['step'],t['loss'],t['valid'],t['probes'],t['elapsed']
            return
        require(all(torch.equal(a,b) for k in 'BCD' for a,b in zip(self.net['A'].parameters(),self.net[k].parameters())),'init')
        require(all(torch.equal(a,b) for a,b in zip(self.head['B'].parameters(),self.head['C'].parameters())),'heads')
        # Reuse the exact, already evaluated public EMA. Check a fresh full-frame forward.
        ref=read_csv(RUN/'analysis'/'reference'/'CUST-Small_params_ema.csv')
        source=json.loads((RUN/'analysis'/'cust_dino'/'eval.json').read_text())
        require(source['model_sha256']==SHA and source['valid_sha256']==config['validation_sha'] and
            [r['id'] for r in ref]==[r['id'] for r in self.data.valid],'wrong reference')
        base=np.array([[float(r['psnr']),float(r['ssim'])] for r in ref])
        with torch.no_grad():
            x,y=self.data.vpairs[0]
            pred=self.net['A'](x.float()/255.).clamp(0,1).mul(255.).round()
            require(np.max(abs(tr.metrics(y,pred).cpu().numpy()-base[0]))<1e-5,'initial replay')
        self.record({k:base for k in MODES})
        self.diagnostic()
        self.save()
    def save(self):
        state=dict(step=self.step,loss=self.loss,valid=self.valid,probes=self.probes,elapsed=time.monotonic()-self.start+self.prior,
            g=self.g.get_state(),mg=self.mg.get_state(),ema=self.ema.state_dict())
        for key in ('net','head','opt'):
            state[key]={k:o.state_dict() for k,o in getattr(self,key).items()}
        torch.save(state,OUT/'last.tmp')
        (OUT/'last.tmp').replace(OUT/'last.pt')
    def record(self,values):
        stats={'step':self.step}
        idx=np.random.default_rng(SEED).integers(0,100,(20000,100))
        for k,v in values.items():
            require(v.shape==(100,2) and np.isfinite(v).all(),k)
            d=v[:,0]-values['A'][:,0]
            lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
            stats[k]=dict(psnr=float(v[:,0].mean()),ssim=float(v[:,1].mean()),delta=float(d.mean()),wins=int((d>0).sum()),low=float(lo),high=float(hi))
        rows=[dict(id=r['id'],**{k+'_'+name:values[k][i,j] for k in MODES for j,name in enumerate(('psnr','ssim'))})
              for i,r in enumerate(self.data.valid)]
        write_rows(OUT/f'valid_{self.step:06d}.csv',rows)
        self.valid.append(stats)
        atomic_json(OUT/'scores.json',self.valid)
        print(now(),self.step,stats,flush=True)

    @torch.no_grad()
    def diagnostic(self):
        # Fixed central block. Change context only, keep target, positions, mask and teacher fixed.
        net=self.net['D'].eval()
        scores=[]
        for i in range(0,100,4):
            views=[]
            for lr,_ in self.data.vpairs[i:i+4]:
                a,b=[(n-64)//2 for n in lr.shape[-2:]]
                views.append(lr[:,:,a:a+64,b:b+64])
            x=torch.cat(views).float()/255.
            m=torch.zeros(4,16,16,dtype=torch.bool,device='cuda')
            m[:,4:12,4:12]=True
            y=F.layer_norm(pooled(encode(self.ema,x)),(30,))
            z=self.head['D'](encode(net,masked(x,m)),m)
            def dist(u):
                return ((1-F.cosine_similarity(u,y,dim=-1))*m.flatten(1)).sum(1)/64
            scores.append(torch.stack([dist(z),dist(z.roll(1,0)),dist(z.mean(0,keepdim=True).expand_as(z))],dim=1))
        vals=torch.cat(scores).cpu().double().numpy()
        write_rows(OUT/f'context_{self.step:06d}.csv',[dict(id=r['id'],matched=a,swapped=b,batch_mean=c)
                           for r,(a,b,c) in zip(self.data.valid,vals)])
        self.probes.append(dict(step=self.step,matched=float(vals[:,0].mean()),swapped=float(vals[:,1].mean()),
                           mean_pred=float(vals[:,2].mean()),wins=int((vals[:,0]<vals[:,1]).sum())))
        print('context',self.probes[-1],flush=True)
        atomic_json(OUT/'context.json',self.probes)
    def one(self):
        x,y,_=self.data.sample(self.g)
        m=masks(BATCH,self.mg)
        hidden=masked(x,m)
        tgt=targets(self.teacher,y).flatten(2).transpose(1,2)
        with torch.no_grad():
            ema_z=F.layer_norm(pooled(encode(self.ema,x)),(30,))
        decay=.55+.45*math.cos(math.pi*self.step/STEPS)
        vals=[]
        auxes=[]
        for k in MODES:
            net=self.net[k].train()
            opt=self.opt[k]
            opt.zero_grad(set_to_none=True)
            for pg,lr in zip(opt.param_groups,(LR,HEAD_LR)):pg['lr']=lr*decay
            if k=='B':
                from x4_cust_dino import predict
                sr,h=predict(net,x)
            else:
                sr=net(x)
            l1=F.l1_loss(sr,y)
            vals.append(l1.detach())
            total=l1
            if k!='A':
                if k in 'CD':
                    h=encode(net,hidden)
                if k=='D':
                    z=self.head[k](h,m)
                    aux=discrepancy(z,ema_z,m)
                else:
                    z=self.head[k](h).flatten(2).transpose(1,2)
                    aux=discrepancy(z,tgt,m)
                auxes.append(aux.detach())
                total=l1+AUX*aux
                if self.step==0:
                    g=torch.autograd.grad(aux,net.to_feat.weight,retain_graph=True)[0]
                    require(torch.isfinite(g).all() and g.norm()>0,'auxiliary gradient')
                    print(k,'auxiliary gradient',float(g.norm()),flush=True)
            total.backward()
            opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()),list(self.net['D'].parameters()),1-EMA)
        return torch.stack(vals+auxes)
    @torch.inference_mode()
    def validate(self):
        self.status('validating','全图复测 0 / 100')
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
                self.status('validating',f'四组全图复测 {i} / 100')
        self.diagnostic()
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
            if not chunk and (OUT/'PAUSE').is_file():
                self.save()
                return self.status('paused','已保存断点')
            if self.step%100==0:self.status('training','同一批低清裁剪，四组同步更新')
            chunk.append(self.one())
            self.step+=1
            if self.step in (1,5) or self.step%10==0:
                values=torch.stack(chunk).mean(0).cpu().tolist()
                require(np.isfinite(values).all(),'non-finite loss')
                row=dict(step=self.step,**dict(zip(['A','B','C','D','B_aux','C_aux','D_aux'],values)))
                self.loss.append(row)
                chunk=[]
                write_rows(OUT/'loss.csv',self.loss)
                self.status('training','同一批低清裁剪，四组同步更新')
                if self.step%50==0:self.save()
        require(digest(MODEL)==SHA and all(p.grad is None for p in self.ema.parameters()),'frozen target')
        self.status('complete','四组均完成 500 步，已复测 100 张完整验证图')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        runner=Experiment()
        try:runner.run()
        except BaseException:
            traceback.print_exc()
            runner.status('failed','训练中断，检查训练记录')
            raise

if __name__=='__main__':main()
