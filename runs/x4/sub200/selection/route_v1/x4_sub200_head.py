"""Learn only the dense pixel decoder, using frozen six/seven/eight feature maps on train images."""
import argparse,math,time,copy
import numpy as np
import torch
from torch.nn import functional as F
from x4_sub200 import ROOT,head,setup,count,store
from x4_four_eval import teacher,read,tr,SHA,stamp,OUT
from x4_depth_model import load_depth,DEPTH_ROOT

def bank():
    folder=OUT/'div96'
    info=read(folder/'cache.json')
    c=info['config']
    assert c['dataset']=='DIV2K' and c['manifest']==tr.digest(tr.MAN/'train_x4.csv')
    assert info['sha']==tr.digest(folder/'pack.npy')
    assert len(info['positions'])==3200 and all(1<=int(r[1])<=800 for r in info['positions'])
    raw=np.load(folder/'pack.npy',mmap_mode='c')
    return raw,info

def sample(raw,indices,side=64):
    a=(96-side)//2
    z=torch.tensor(raw[indices,a:a+side,a:a+side],device='cuda').float().div_(255.)
    low=z[...,:3].permute(0,3,1,2).contiguous()
    high=z[...,3:].reshape(len(z),side,side,4,4,3).permute(0,5,1,3,2,4).reshape(len(z),3,side*4,side*4)
    return low,high

@torch.no_grad()
def collect(args,folder):
    raw,info=bank()
    if args.depth==8:
        net=teacher('cuda')
        key=SHA
    else:
        path=DEPTH_ROOT/('sevenplus/ema_006500.pt' if args.depth==7 else 'six01/ema_011000.pt')
        net=load_depth(path,'cuda')
        key=tr.digest(path)
    model=net.core
    gen=np.random.default_rng(28162)
    order=gen.permutation(800)
    n=args.patches
    assert n%8==0 and 72<=n<=3008
    ids=np.concatenate([order[:48]*4+gen.integers(4,size=48),gen.permutation((order[48:,None]*4+np.arange(4)).ravel())[:n-48]])
    tr.atomic_json(folder/'split.json',dict(train='DIV2K 0001-0800',source=key,cache_sha=info['sha'],
        development_batch_size=48,indices=list(map(int,ids))))
    xx=torch.empty((n,30,64,64),device='cuda')
    yy=torch.empty((n,3,256,256),device='cuda')
    high=torch.empty_like(yy)
    for i in range(0,n,8):
        x,y=sample(raw,ids[i:i+8])
        z=model.to_feat(x)
        z=model.feats(z)+z
        t=model.lrelu(model.pixel_shuffle(model.upconv1(z)))
        t=model.lrelu(model.pixel_shuffle(model.upconv2(t)))
        t=model.last_conv(t)
        xx[i:i+8]=z
        yy[i:i+8]=t
        high[i:i+8]=y-F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)
        if i%256==0:print(stamp(),'encoded',i,n,flush=True)
    scale=xx[48:].square().mean((0,2,3)).sqrt().clamp_min_(1.e-4)
    xx.div_(scale[None,:,None,None])
    print(stamp(),'cache ready',len(xx),'mean RMS',float(scale.mean()),'output',float(yy.std()))
    return xx,yy,high,scale,key

def run(a):
    setup()
    folder=ROOT/a.name
    folder.mkdir(exist_ok=True)
    tr.atomic_json(folder/'config.json',vars(a))
    started=time.monotonic()
    xx,yy,high,scale,key=collect(a,folder)
    torch.manual_seed(a.seed)
    net=head(a.head).cuda()
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    print('parameters',count(net))
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,betas=(.9,.99),fused=True)
    g=torch.Generator(device='cuda').manual_seed(a.seed+3)
    dev=48
    b=a.batch
    s=a.patch
    mag=10.
    def lum(x):return .299*x[:,0]+.587*x[:,1]+.114*x[:,2]
    def core(x):return x[...,8:-8,8:-8]
    def score(err):return -10*torch.log10(lum(core(err)).square().mean((1,2)))
    def batches():
        ids=torch.randint(dev,len(xx),(b,),device='cuda',generator=g)
        y,x=torch.randint(64-s+1,(2,b),generator=g,device='cuda')
        def pieces(arr,side,f):
            u=torch.arange(f*s,device='cuda')
            iy=(y*f)[:,None]+u
            ix=(x*f)[:,None]+u
            return arr.permute(0,2,3,1)[ids[:,None,None],iy[:,:,None],ix[:,None,:]].permute(0,3,1,2).contiguous()
        return pieces(xx,s,1),pieces(yy,s,4),pieces(high,s,4)
    def calc(z,t,gt):
        sr=core(net(z))
        e=sr-core(t)*mag
        y=sr-core(gt)*mag
        def loss(e):
            v=lum(e)
            return torch.log(.0002+.78*v.square().mean((1,2))+.22*e.square().mean((1,2,3))).mean()
        main=loss(e)+.1*e.abs().mean()+.12*loss(y)
        main.backward()
        return main.detach()
    fixed=batches()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            ref=calc(*fixed)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph,stream=stream):
        value=calc(*fixed)
    graph.replay()
    assert torch.allclose(value,ref,rtol=1.e-5)
    logs=[]
    for i in range(1,a.steps+1):
        for old,fresh in zip(fixed,batches()):old.copy_(fresh)
        lr=a.lr*min(1.,i/150)*(.018+.982*(.5+.5*math.cos(math.pi*i/a.steps)))
        opt.param_groups[0]['lr']=lr
        graph.replay()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,foreach=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()),list(net.parameters()),max(.004,3/(i+3)))
            if i in [1,500,a.steps] or i%2000==0:
                sr=torch.cat([avg(u)/mag for u in xx[:dev].split(8)])
                ref=score(yy[:dev]-high[:dev])
                delta=score(sr-high[:dev])-ref
                log=dict(step=i,sec=round(time.monotonic()-started,2),loss=float(value),delta=float(delta.mean()),
                         kd=float(score(sr-yy[:dev]).mean()),base=float(ref.mean()),worst=float(delta.min()))
                assert np.isfinite(list(log.values())).all()
                logs.append(log)
                print(stamp(),log,flush=True)
                real=copy.deepcopy(avg)
                real[0].weight.div_(scale[None,:,None,None])
                real[-1].weight.div_(mag);real[-1].bias.div_(mag)
                assert (real(xx[:2]*scale[None,:,None,None])-sr[:2]).abs().max()<1.e-4
                store(dict(count=count(net),source=key,head=a.head,step=i,params=real.cpu().state_dict()),folder/'decoder.pt')
                tr.atomic_json(folder/'fit.json',logs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--depth',type=int,default=8,choices=[6,7,8])
    p.add_argument('--steps',type=int,default=24000)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--patch',type=int,default=20)
    p.add_argument('--patches',type=int,default=1600)
    p.add_argument('--seed',type=int,default=36878)
    p.add_argument('--head',nargs=3,type=int,default=[36,18,12])
    run(p.parse_args())
