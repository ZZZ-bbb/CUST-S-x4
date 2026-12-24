"""Frozen CUST only. Does a local, LR-only cue rank difficult reconstruction areas?"""
import torch,cv2,numpy as np
from torch.nn import functional as F
import cust_windows
from x4_cust_dino import network, tensor, MODEL, SHA
from train_x4 import RUN,read_csv,write_rows,atomic_json,require,get_rows,get_pair,digest

OUT=RUN/'jepa_ef'/'analysis'
NAMES=('lr_gradient','meda_energy','meda_change')
def blocks(t):
    # Same 4x4 LR / 16x16 HR support as the training predictor.
    y=F.avg_pool2d(t[None,None],4,4)[0,0]
    # Interior only: discard any block intersecting the outer LR pixel.
    h,w=t.shape
    return y[1:(h-1)//4,1:(w-1)//4]

def energy_hook(mod,args,output):
    x=args[0]
    # The two feature differences used internally by MEDA, unmodified.
    h,w=x.shape[-2:]
    a=F.adaptive_avg_pool2d(x,(h//2,w//2))
    b=F.adaptive_avg_pool2d(a,(h//4,w//4))
    a=F.interpolate(a,(h,w),mode='bilinear',align_corners=False)
    b=F.interpolate(b,(h,w),mode='bilinear',align_corners=False)
    raw=blocks(((x-a).abs()+(a-b).abs()).mean((0,1)))
    change=blocks((output-x).abs().mean((0,1)))
    scores.append(torch.stack([raw,change]))

@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(5.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cust_windows.install()
    OUT.mkdir(exist_ok=True,parents=True)
    net=network().eval()
    hooks=[a.meda.lth.register_forward_hook(energy_hook) for a in net.feats]
    _,valid=get_rows(False)
    ref=read_csv(RUN/'analysis'/'reference'/'CUST-Small_params_ema.csv')
    require([r['id'] for r in valid]==[r['id'] for r in ref],'order')
    rows=[]
    worst=0.
    for i,(r,b) in enumerate(zip(valid,ref),1):
        scores.clear()
        low,high=get_pair(r,False)
        x=tensor(low)/255.
        y=tensor(high)
        sr=(net(x).clamp(0,1)*255.).round()
        require(len(scores)==8,'expected 8 blocks')
        # Layer-normalized energy scales so no one block dominates by magnitude.
        raw=torch.stack(scores)
        energy,change=(raw/raw.mean((-1,-2),keepdim=True).clamp_min(1e-10)).mean(0)
        rgb2y=sr.new_tensor([65.481,128.553,24.966]).view(1,3,1,1)/255.
        lum=(x*rgb2y).sum(1,keepdim=True)
        sobel=lum.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])
        kernel=torch.stack((sobel,sobel.T))[:,None]
        gradient=blocks(F.conv2d(lum,kernel,padding=1).square().sum(1).sqrt()[0])
        err=((sr-y)*rgb2y).sum(1,keepdim=True).square()
        psnr=float(10*torch.log10(255**2/err[:,:,4:-4,4:-4].mean()))
        worst=max(worst,abs(psnr-float(b['psnr'])))
        require(worst<1e-4,'reference mismatch')
        mse=blocks(F.avg_pool2d(err,4,4)[0,0])
        a=torch.stack([mse,gradient,energy,change]).flatten(1).cpu().double().numpy()
        require(np.isfinite(a).all() and a[0].sum()>0,'finite')
        n=a.shape[1]
        count=round(.2*n)
        row=dict(id=r['id'],eligible=n,top_count=count)
        tie=np.random.default_rng(2304+i).random(n)
        for k,s in zip(NAMES,a[1:]):
            top=np.lexsort((tie,-s))[:count]
            row[k]=a[0,top].sum()/a[0].sum()
        row['oracle']=np.sort(a[0])[-count:].sum()/a[0].sum()
        rows.append(row)
        del sr,x,y,err,raw
        if i%20==0:print('CUST regions',i,flush=True)
    for handle in hooks:handle.remove()
    require(digest(MODEL)==SHA,'original model')
    idx=np.random.default_rng(2304).integers(0,len(rows),(20000,len(rows)))
    def describe(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return dict(mean=float(v.mean()),lo=float(lo),hi=float(hi))
    data={k:np.array([r[k] for r in rows]) for k in (*NAMES,'oracle')}
    summary={k:describe(v) for k,v in data.items()}
    for k in NAMES[1:]:
        d=data[k]-data['lr_gradient']
        summary[k+'_minus_gradient']=dict(**describe(d),wins=int((d>0).sum()))
    result=dict(n=len(rows),model=SHA,max_abs_psnr_diff=worst,rank_fraction=.20,
                mean_share=summary,peak_memory=torch.cuda.max_memory_allocated())
    write_rows(OUT/'cust_regions.csv',rows)
    atomic_json(OUT/'cust_regions.json',result)
    print(result)
scores=[]
if __name__=='__main__':main()
