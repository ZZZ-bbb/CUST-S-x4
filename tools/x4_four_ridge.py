"""Collapse eight residual blocks into four with a training-only ridge fit.

For a retained block and a student input s, let X be 3x3 unfold(MEDA(CUST(s))).
Fit the output convolution and bias towards the desired teacher stage T via
    min || XW - (T - s) ||^2 + lambda ||W - W0||^2 .
W0 is the pretrained convolution. Each successive fit sees actual student
activations. The 4-block parameter count and inference operators stay unchanged.
"""
from pathlib import Path
import time
import torch
import torch.nn.functional as F
import numpy as np
from x4_four import WINDOWS,from_eight,export,load_four
from x4_four_eval import setup,teacher,read,tr,OUT,ROOT,SHA

CAL=ROOT/'ridge'
SEED=7508
B=4
LAMBDAS=[.00001,.0001,.001,.01,.1]
GROUPS=[(1,4,7,8),(2,4,6,8),(1,3,6,8),(1,2,7,8),(1,5,7,8),(1,3,7,8)]


def input_tiles(n_fit,n_check):
    base=OUT/'div96'
    info=read(base/'cache.json')
    assert info['sha']==tr.digest(base/'pack.npy')
    assert info['config']['manifest']==tr.digest(tr.MAN/'train_x4.csv')
    skip=read(ROOT/'prune/train_indices.json')
    ids={info['positions'][i][1] for i in skip}
    choose=[]
    rng=np.random.default_rng(SEED)
    for i in rng.permutation(len(info['positions'])):
        dataset,key,_,_=info['positions'][i]
        assert dataset=='DIV2K' and 1<=int(key)<=800
        if key in ids:continue
        ids.add(key)
        choose.append(int(i))
        if len(choose)==n_fit+n_check:break
    assert len(choose)==n_fit+n_check
    tr.atomic_json(CAL/'calibration.json',dict(source=info['sha'],seed=SEED,fit=choose[:n_fit],check=choose[n_fit:],
                   positions=[info['positions'][i] for i in choose],groups=GROUPS,lambdas=LAMBDAS,teacher=SHA))
    z=torch.tensor(np.load(base/'pack.npy',mmap_mode='r',allow_pickle=False)[choose,16:80,16:80]).float()/255.
    x=z[...,:3].permute(0,3,1,2).contiguous()
    v=z[n_fit:,...,3:].reshape(n_check,64,64,4,4,3).permute(0,5,1,3,2,4).reshape(n_check,3,256,256)
    return x,v


def apply(function,values):
    return torch.cat([function(z) for z in values.split(B)])


def solve(x,y,conv,nfit):
    w0=conv.weight.flatten(1).t().double()
    b0=conv.bias.double()
    # Fit deltas, centering the design so the bias is unpenalized.
    stats=torch.zeros(301,301,dtype=torch.float64)
    for a,b in zip(x[:nfit].split(B),y[:nfit].split(B)):
        left=F.unfold(a,3,padding=1).transpose(1,2).reshape(-1,270)
        right=b.permute(0,2,3,1).reshape(-1,30)
        # Subsample 1024 spatial locations per crop with deterministic offsets.
        samples=torch.cat((left,right),dim=1)
        samples=samples.reshape(len(a),32,2,32,2,300)
        i=torch.arange(len(a))
        flat=samples[i,:,i%2,:,(i//2)%2,:].reshape(-1,300).double()
        z=F.pad(flat,(0,1),value=1.)
        stats.addmm_(z.t(),z)
    assert stats[-1,-1]==nfit*1024
    means=stats[-1,:300]/stats[-1,-1]
    cov=stats[:300,:300]-torch.outer(means,means)*stats[-1,-1]
    a=cov[:270,:270]
    b=cov[:270,270:]-a@w0
    reg=a.diag().mean()
    assert reg>0
    hold_y=y[nfit:]
    hold_x=x[nfit:]
    def err(w,c):
        out=F.conv2d(hold_x,w,c,padding=1)
        mse=(out-hold_y).square().mean((1,2,3))
        return float(mse.mean())
    orig=err(conv.weight,conv.bias)
    best=(orig,conv.weight.clone(),conv.bias.clone(),None)
    for ratio in LAMBDAS:
        w=w0+torch.linalg.solve(a+torch.eye(270,dtype=a.dtype)*(reg*ratio),b)
        bias=(means[270:]-means[:270]@w).float()
        w=w.t().reshape_as(conv.weight).contiguous().float()
        loss=err(w,bias)
        if np.isfinite(loss) and loss<best[0]:
            best=loss,w,bias,ratio
    return best,orig


@torch.no_grad()
def run(n_fit=96,n_check=32):
    setup()
    CAL.mkdir(exist_ok=True)
    t0=time.monotonic()
    teacher_net=teacher('cpu')
    original=teacher_net.core
    x,y=input_tiles(n_fit,n_check)
    targets=[apply(original.to_feat,x)]
    for j,b in enumerate(original.feats):
        targets.append(apply(b,targets[-1]))
        print('teacher activations',j+1,round(time.monotonic()-t0,1),flush=True)
    def score(net):
        high=apply(net,x[n_fit:]).clamp_(0,1).mul_(255).round_().div_(255)
        err=((high-y)*high.new_tensor([65.481,128.553,24.966])[None,:,None,None]).sum(1)/255
        return float((-10*err[:,8:-8,8:-8].square().mean((1,2)).log10()).mean())
    ref=score(teacher_net)
    cut=score(load_four(ROOT/'prune/cut_1278.pt'))
    print('holdout',ref,cut,flush=True)
    trial=[]
    for points in GROUPS:
        keep=[]
        states=[]
        details=[]
        s=targets[0]
        lo=0
        for j,hi in enumerate(points):
            target=targets[hi]-s
            best=None
            for i in range(lo,hi):
                block=original.feats[i]
                def before_conv(v):
                    return block.meda(block.cust(v),WINDOWS[j])
                acts=apply(before_conv,s)
                (err,w,bias,lam),orig=solve(acts,target,block.mid_conv,n_fit)
                if best is None or err<best[0]:
                    after=apply(lambda z:F.conv2d(z,w,bias,padding=1),acts)
                    # Preserve MainBlock's channels-last output stride, including
                    # the first branch where the residual input is channels-first.
                    best=(err,w,bias,lam,orig,i+1,after+s)
                del acts
            err,w,bias,lam,orig,idx,s=best
            del best,target
            keep.append(idx)
            states.append((w,bias))
            details.append(dict(target=hi,block=idx,pre=orig,post=err,reg=lam))
            lo=hi
            print(points,details[-1],round(time.monotonic()-t0,2),flush=True)
        net=from_eight(teacher_net,keep)
        for b,(w,bs) in zip(net.core.feats,states):
            b.mid_conv.weight.copy_(w)
            b.mid_conv.bias.copy_(bs)
        replay=apply(lambda q:net.core.feats(net.core.to_feat(q)),x[n_fit:])
        delta=float((replay-s[n_fit:]).abs().max())
        print('forward replay max error',delta,flush=True)
        assert torch.equal(replay,s[n_fit:]),delta
        score_value=score(net)
        name='ridge_'+''.join(map(str,points))
        path=CAL/(name+'.pt')
        export(net,path,keep=keep,aligned=list(points),source_sha=SHA)
        entry=dict(name=name,keep=keep,points=points,details=details,psnr=score_value,
                   delta=score_value-ref,gain_vs_cut=score_value-cut,sha=tr.digest(path))
        trial.append(entry)
        tr.atomic_json(CAL/'screen.json',dict(reference=ref,cut=cut,split='DIV2K train 32 disjoint tiles',
                       trials=trial,best=max(trial,key=lambda q:q['psnr'])['name']))
        print(name,keep,score_value,entry['gain_vs_cut'],round(time.monotonic()-t0,1),flush=True)
    print('completed',time.monotonic()-t0,flush=True)


if __name__=='__main__':
    run()
