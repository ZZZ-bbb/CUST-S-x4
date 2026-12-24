"""Fixed-size CUDA training step for the longer recovery runs.

The batch sampler, learning-rate schedule, Adam, clipping and EMA stay eager.
A capture holds one forward and backward pass only. Its outputs and gradients
are validated against an ordinary pass on independent data before training.
"""
import torch
from torch.nn import functional as F

from train_x4_four import features,distill,crop
from train_x4_four_extra import tail,response_loss
from x4_four_local import layer_norm,context_input,reconstruction


class Update:
    def __init__(self,model,teacher=None,head=None,distillation=False,bands=False):
        self.model=model
        self.teacher=teacher
        self.head=head
        self.distillation=distillation
        self.bands=bands
        self.graph=None
        self.par=list(model.parameters())+(list(head.parameters()) if head else [])
        self.capture_info={}

    def zero(self):
        for p in self.par:p.grad=None

    def grads(self):
        assert all(p.grad is not None for p in self.par)
        return torch.cat([p.grad.reshape(-1) for p in self.par])

    def loss(self,x,y,mask,coeff):
        rgb=self.model.core(x)
        sr,gt=crop(rgb,8),crop(y,8)
        main,pix,_=distill(sr,gt,None,0,.0025,'psnr')
        aux=main.new_zeros(())
        kd=main.new_zeros(())
        if self.teacher is not None:
            with torch.no_grad():
                t=features(self.teacher.core,x)
                if self.distillation:fixed=tail(self.teacher.core,t,x)
            if self.distillation:kd=response_loss(sr,gt,crop(fixed,8))
            if self.head is not None:
                pred=self.head(features(self.model.core,context_input(x,mask)),mask)
                aux=reconstruction(pred,layer_norm(t),mask).mean()
        total=main+coeff[0]*kd+coeff[1]*aux
        if self.bands:
            # Optional late-stage emphasis on HR edges, never applied to the
            # fixed paired JEPA comparison. All filtering is differentiable.
            e=sr-gt
            dy=e[:,:,1:]-e[:,:,:-1]
            dx=e[:,:,:,1:]-e[:,:,:,:-1]
            total=total+coeff[2]*(dy.abs().mean()+dx.abs().mean())*.5
        total.backward()
        return torch.stack([main.detach(),pix,aux.detach(),kd.detach(),total.detach()])

    def capture(self,batch):
        self.inputs=tuple(t.clone().contiguous() for t in batch)
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.zero()
                warmup=self.loss(*self.inputs)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.zero()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=s):
            self.values=self.loss(*self.inputs)
        self.live_grads=[p.grad for p in self.par]
        self.graph.replay()
        assert torch.isfinite(self.values).all()
        assert torch.allclose(warmup,self.values,atol=1e-6,rtol=1e-5)
        # Compare a different batch to guard against stale tensors or .grad accumulation.
        z=tuple(t.flip(0) for t in batch)
        z=(z[0].flip(2).contiguous(),z[1].flip(2).contiguous(),z[2],z[3]*.5)
        self.zero()
        expected=self.loss(*z)
        expected_grad=self.grads()
        for p,g in zip(self.par,self.live_grads):p.grad=g
        for _ in range(2):actual=self(*z)
        actual_grad=self.grads()
        err=float((actual-expected).abs().max())
        grad_relative=float((actual_grad-expected_grad).norm()/expected_grad.norm().clamp_min(1e-12))
        self.capture_info=dict(max_loss_error=err,relative_grad_error=grad_relative,
                               checks=2,live_grads=len(self.par),memory_gib=torch.cuda.max_memory_allocated()/2**30)
        assert err<1e-6 and grad_relative<.001,self.capture_info
        print('graph verified',self.capture_info,flush=True)

    def __call__(self,*batch):
        if self.graph is None:
            self.zero()
            return self.loss(*batch)
        for dst,src in zip(self.inputs,batch):dst.copy_(src)
        self.graph.replay()
        return self.values.clone()


def test(mode,patch,batch):
    from x4_four import load_four
    from x4_four_eval import ROOT,teacher,setup,stamp,tr
    from x4_four_local import LocalPredictor,random_mask
    setup()
    model=load_four(ROOT/'prune/cut_1278.pt','cuda').train()
    teach=teacher() if mode!='plain' else None
    head=LocalPredictor().cuda() if mode=='local' else None
    runner=Update(model,teach,head,mode=='response')
    g=torch.Generator(device='cuda').manual_seed(947)
    x=torch.rand((batch,3,patch,patch),device='cuda',generator=g)
    y=torch.rand((batch,3,4*patch,4*patch),device='cuda',generator=g)
    m=random_mask(batch,patch,g,'cuda')
    cf=torch.tensor([.25,.0015,0.],device='cuda')
    trial=(x,y,m,cf)
    runner.capture(trial)
    opt=torch.optim.Adam(runner.par,lr=1e-5,fused=True)
    marker=model.core.to_feat.weight.clone()
    times=[]
    for r in range(4):
        start,end=[torch.cuda.Event(enable_timing=True) for _ in (0,1)]
        start.record()
        for i in range(15):
            values=runner(*trial)
            torch.nn.utils.clip_grad_norm_(runner.par,1.,foreach=True)
            opt.step()
            if i==0:assert not torch.equal(marker,model.core.to_feat.weight)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)/15)
    assert torch.isfinite(values).all()
    obj=dict(**runner.capture_info,mode=mode,shape=[batch,patch],milliseconds=times,stamp=stamp())
    print('smoke',obj,flush=True)
    tr.atomic_json(ROOT/f'graph_{mode}.json',obj)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['plain','response','local'])
    p.add_argument('--patch',type=int,default=64)
    p.add_argument('--batch',type=int,default=8)
    a=p.parse_args()
    test(a.mode,a.patch,a.batch)
