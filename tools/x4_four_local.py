"""Masked, local latent prediction for 4x SR. None of these operators are deployed."""
import torch
from torch import nn
import torch.nn.functional as F


def layer_norm(x):
    return F.layer_norm(x.permute(0,2,3,1),(x.shape[1],)).permute(0,3,1,2)


def random_mask(batch,size,g,device):
    """One 2x2 hole per 4x4 LR cell, offset independently within each cell."""
    assert size%4==0
    k=size//4
    y,x=torch.randint(3,(2,batch,k,k,1,1),generator=g,device=device)
    grid=torch.arange(4,device=device)
    a=grid[:,None]-y
    b=grid[None,:]-x
    return ((a>=0)&(a<2)&(b>=0)&(b<2)).permute(0,1,3,2,4).reshape(batch,1,size,size)


def box(x,k):
    return F.avg_pool2d(x,k,stride=1,padding=k//2,count_include_pad=False)


def context_input(lr,mask):
    """The hidden input contains only a local mean of visible pixels."""
    w=(~mask).to(lr.dtype)
    fill=box(lr*w,7)/box(w,7).clamp_min(.001)
    return torch.where(mask,fill,lr)


class LocalPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(31,64,3,1,1),nn.GELU(),
                               nn.Conv2d(64,64,3,1,1,groups=64),nn.GELU(),nn.Conv2d(64,30,3,1,1))
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].weight.mul_(.1)

    def forward(self,features,mask):
        w=(~mask).to(features.dtype)
        z=layer_norm(features)*w
        contextual=box(z,5)/box(w,5).clamp_min(.001)
        return contextual+self.net(torch.cat([z,w],dim=1))


def reconstruction(pred,targ,mask):
    # Use every hidden location at LR resolution. Targets are pre-normalized.
    err=1-F.cosine_similarity(pred,targ,dim=1)
    return (err*mask[:,0]).mean((1,2))*4


def pilot():
    from x4_four_eval import setup,teacher,ROOT,OUT
    from x4_four import load_four,count
    from train_x4_four import features,crop,distill
    import numpy as np
    setup()
    n=4
    raw=np.load(OUT/'div96/pack.npy',mmap_mode='r',allow_pickle=False)
    z=torch.tensor(raw[13:13+n,16:80,16:80]).float()/255.
    x=z[...,:3].permute(0,3,1,2).contiguous()
    y=z[...,3:].reshape(n,64,64,4,4,3).permute(0,5,1,3,2,4).reshape(n,3,256,256)
    g=torch.Generator().manual_seed(567)
    m=random_mask(n,64,g,'cpu')
    assert m.sum()==n*1024
    masked=context_input(x,m)
    assert torch.equal(masked,context_input(torch.where(m,1-x,x),m))
    pred=LocalPredictor()
    parent=teacher('cpu')
    target=layer_norm(features(parent.core,x))
    for source in ['prune/cut_1278.pt','pair01/plain_001000.pt']:
        student=load_four(ROOT/source).train()
        output=student.core(x)
        main=distill(crop(output,8),crop(y,8),None,0,.0025,'psnr')[0]
        ctx=features(student.core,masked)
        v=pred(ctx,m)
        assert torch.equal(v,pred(torch.where(m,-ctx,ctx),m))
        aux=reconstruction(v,target,m).mean()
        par=student.core.to_feat.weight
        gs=torch.autograd.grad(main,par)[0]
        ga=torch.autograd.grad(aux,par)[0]
        ratio=.005*ga.norm()/gs.norm()
        print(source,'predictor',count(pred),'grad ratio',ratio.item(),'cosine',float(F.cosine_similarity(gs.flatten(),ga.flatten(),dim=0)),'loss',aux.item(),'reverse',reconstruction(v,target.flip((2,3)),m).mean().item())
        assert gs.norm()>0 and ga.norm()>0 and torch.isfinite(ratio)


if __name__=='__main__':
    pilot()
