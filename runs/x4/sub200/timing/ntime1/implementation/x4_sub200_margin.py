"""A differentiable upper-tail penalty on training-image reconstruction.

Use the frozen reference's full-frame Y reconstruction as a difficulty
baseline. The gradient always points toward the paired HR target. A small
floor bounds gradients on very flat images. The margin is a training proxy,
not a constraint on the actual benchmark values.
"""
import math
import torch
from torch.nn import functional as F

STEP=math.log(10.)/10.
MARGIN=.15*STEP
TEMPERATURE=.25*STEP
FLOOR=4./(255.*255.)

def intensity(rgb):
    return rgb[:,0:1]*.299+rgb[:,1:2]*.587+rgb[:,2:3]*.114

def relative_loss(sr,gt,mentor):
    assert sr.ndim==gt.ndim==mentor.ndim==4 and sr.shape==gt.shape
    assert sr.shape[1]==3 and mentor.shape==gt[:,:1].shape
    h,w=sr.shape[-2:]
    assert h==w and h in (240,496)
    # The incoming crop has already lost 8 HR pixels on each side.
    cells=2 if h==240 else 4
    cell=h//cells
    target=intensity(gt.detach())
    def powers(image):
        squared=(image-target).square()
        return squared.reshape(-1,cells,cell,cells,cell).mean((2,4))
    model=powers(intensity(sr))
    base=powers(mentor.detach())
    def penalty(ms,mb):
        gap=(ms+FLOOR).log()-(mb+FLOOR).log()
        return (F.softplus((gap-MARGIN)/TEMPERATURE)*TEMPERATURE).mean()
    return .5*(penalty(model,base)+penalty(model.mean((1,2)),base.mean((1,2))))

def check():
    torch.manual_seed(29017)
    torch.set_num_threads(2)
    for h in (240,496):
        y=torch.rand(2,3,h,h,dtype=torch.double)*.7+.15
        teacher=(intensity(y)+.03).requires_grad_(True)
        for d in (.0,.024,.03,.04,.09):
            z=(y+d).requires_grad_(True)
            loss=relative_loss(z,y,teacher)
            gap=math.log((d*d+FLOOR)/(.03**2+FLOOR))-MARGIN
            expected=math.log1p(math.exp(gap/TEMPERATURE))*TEMPERATURE
            assert abs(float(loss)-expected)<1.e-9
            loss.backward()
            assert teacher.grad is None and torch.isfinite(z.grad).all()
            actual=float(z.grad.sum())
            analytic=2*d/(d*d+FLOOR)/(1.+math.exp(-gap/TEMPERATURE))
            assert abs(actual-analytic)<1.e-8
        low=(y+.03).requires_grad_(True)
        easy=intensity(y)+.035
        tough=intensity(y)+.023
        first=relative_loss(low,y,easy)
        second=relative_loss(low,y,tough)
        g_easy,=torch.autograd.grad(first,low)
        g_tough,=torch.autograd.grad(second,low)
        assert first<second and g_easy.norm()<g_tough.norm()
        y0=torch.rand(3,3,h,h)
        x0=(y0+.04*torch.randn_like(y0)).requires_grad_(True)
        t0=intensity(y0)+.025*torch.randn_like(y0[:,:1])
        l=relative_loss(x0,y0,t0)
        gi,=torch.autograd.grad(l,x0)
        assert ((intensity(x0)-intensity(y0))*gi>=0).all()
        torch.testing.assert_close(l,relative_loss(x0.transpose(-1,-2),y0.transpose(-1,-2),t0.transpose(-1,-2)))
        assert relative_loss(y0,y0,t0)<l
        print(h,'scalar, gradient, direction, no teacher gradients and transposition OK')

if __name__=='__main__':check()
