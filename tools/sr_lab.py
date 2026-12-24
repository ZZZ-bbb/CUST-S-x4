"""Small SR research components. Run directly for CPU-only synthetic checks.

No training images, network calls, pretrained weights or inference service needed.
All images are NCHW RGB floats in [0,1]. Teacher samples are NKCHW, pre-aligned.
"""
import math
import json
import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(width,width,3,padding=1), nn.ReLU(),
                                    nn.Conv2d(width,width,3,padding=1))

    def forward(self, x):
        return x + 0.1*self.branch(x)


class Student(nn.Module):
    def __init__(self, width=48, blocks=8, scale=4):
        super().__init__()
        self.scale = scale
        self.stem = nn.Conv2d(3,width,3,padding=1)
        self.body = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.head = nn.Sequential(nn.Conv2d(width,3*scale*scale,3,padding=1),
                                  nn.PixelShuffle(scale))

    def forward(self, x):
        base = F.interpolate(x,scale_factor=self.scale,mode="bilinear",align_corners=False)
        return base+self.head(self.body(self.stem(x)))


def blocks(x, side=16):
    if x.ndim != 4 or side <= 0 or any(d % side for d in x.shape[-2:]):
        raise ValueError("Use NCHW inputs tiled by whole patches")
    return F.avg_pool2d(x.mean(1,keepdim=True),side,side)


@torch.no_grad()
def teacher_stats(samples, side=16):
    if samples.ndim!=5 or samples.size(1)<2:
        raise ValueError("At least two registered samples per LR are needed")
    mean = samples.mean(1)
    score = blocks(samples.std(1,unbiased=False),side)
    return mean, score


@torch.no_grad()
def calibrate(score, local_error, alpha=0.05, grid=None):
    """Nested confidence sets. Each row must be one independent calibration image.
    score is teacher disagreement. local_error must be fixed and bounded in [0,1].
    The returned threshold is -inf when no nonempty feasible mask exists.
    """
    if score.shape!=local_error.shape or not len(score) or not 0 < alpha < 1:
        raise ValueError("Check calibration data or risk budget")
    if (not torch.isfinite(score).all() or not torch.isfinite(local_error).all()
            or local_error.min()<0 or local_error.max()>1):
        raise ValueError("Expected finite scores and normalized errors")
    grid = [i/200 for i in range(101)] if grid is None else sorted(grid)
    best = -math.inf
    for t in grid:
        keep = (score<=t)
        risk = (local_error*keep).flatten(1).amax(1).double()
        if (risk.sum().item()+1)/(len(risk)+1)>alpha:
            break
        if keep.any():
            best = float(t)
    return best


def hf_energy(x,side=16):
    # Absolute Haar responses in three bands, averaged per patch.
    if side<2 or side%2 or any(d%side for d in x.shape[-2:]):
        raise ValueError("Expected even patch size and full patches")
    a,b,c,d = (x[...,i::2,j::2] for i,j in ((0,0),(0,1),(1,0),(1,1)))
    bands = [(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2]
    return torch.cat([blocks(y.abs(),side//2) for y in bands],dim=1)


def sr_loss(pred, gt, teachers, threshold, side=16, weight=0.02):
    """Real HR anchors all patches. Extra supervision only on trusted ones."""
    with torch.no_grad():
        mu, score = teacher_stats(teachers, side)
        err = blocks((mu-gt).abs(),side)
        target = hf_energy(mu,side)
        trust = (score<=threshold) & (err<=0.05)
    residual = (hf_energy(pred,side)-target).abs().mean(1,keepdim=True)
    return F.l1_loss(pred,gt)+weight*(residual*trust).sum()/trust.sum().clamp_min(1)


def preference_loss(reward_win, reward_lose):
    return F.softplus(reward_lose-reward_win).mean()


@torch.no_grad()
def polar_direction(momentum, steps=5):
    """Cubic Newton-Schulz direction only. Apply learning-rate scaling separately."""
    if momentum.ndim not in (2,4) or steps<1:
        raise ValueError("Expected a linear or dense convolution kernel")
    x = momentum.flatten(1).float()
    x = x/x.norm().clamp_min(1e-12)
    transposed = x.size(0)>x.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        x = 1.5*x - 0.5*((x@x.T)@x)
    if transposed:
        x = x.T
    return x.reshape_as(momentum).to(momentum.dtype)


@torch.no_grad()
def output_gram(conv, batches):
    """Sum Y.T @ Y on uncentered pre-bias outputs of a standard conv."""
    if conv.groups!=1 or conv.padding_mode!="zeros":
        raise ValueError("Only dense zero-padded convolutions supported")
    gram = conv.weight.new_zeros((conv.out_channels,conv.out_channels),dtype=torch.double)
    for x in batches:
        y = F.conv2d(x,conv.weight,None,conv.stride,conv.padding,conv.dilation)
        y = y.movedim(1,-1).reshape(-1,conv.out_channels).double()
        gram.addmm_(y.T,y)
    return gram


@torch.no_grad()
def factor_conv(conv,gram,rank):
    if conv.groups!=1 or conv.padding_mode!="zeros" or not 1<=rank<=conv.out_channels:
        raise ValueError("Unsupported layer or rank")
    val,vec = torch.linalg.eigh(gram)
    v = vec[:,-rank:].to(conv.weight)
    left = nn.Conv2d(conv.in_channels,rank,conv.kernel_size,conv.stride,
                     conv.padding,conv.dilation,bias=False).to(conv.weight)
    right = nn.Conv2d(rank,conv.out_channels,1,bias=conv.bias is not None).to(conv.weight)
    left.weight.copy_((v.T@conv.weight.flatten(1)).reshape_as(left.weight))
    right.weight.copy_(v[:,:,None,None])
    if conv.bias is not None:
        right.bias.copy_(conv.bias)
    return nn.Sequential(left,right),val[:-rank].sum().item()


def checks():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = Student()
    x = torch.rand(2,3,16,16)
    y = model(x)
    assert y.shape==(2,3,64,64)
    gt = torch.rand_like(y)
    samples = (gt[:,None]+.02*torch.randn(2,3,3,64,64)).clamp(0,1)
    score = torch.tensor([[.01,.08]]).repeat(64,1)
    threshold = calibrate(score, torch.tensor([[.02,.25]]).repeat(64,1))
    assert .01<=threshold<.08
    assert calibrate(score[:8],torch.zeros_like(score[:8]))==-math.inf
    assert sr_loss(y,gt,samples,-math.inf).item()==F.l1_loss(y,gt).item()
    loss = sr_loss(y,gt,samples,threshold)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert preference_loss(torch.ones(1),torch.zeros(1)) < math.log(2.)
    mat = torch.randn(24,48)
    u,_,vt = torch.linalg.svd(mat,full_matrices=False)
    residuals = [float((polar_direction(mat,k)-u@vt).norm()) for k in (3,5,18)]
    assert residuals[2] < 1e-4 and residuals[1] < residuals[0]
    layer = model.body[0].branch[0].double()
    features = torch.randn(3,48,12,12,dtype=torch.double)
    gram = output_gram(layer,features.split(1))
    reduced,tail = factor_conv(layer,gram,24)
    measured = float((layer(features)-reduced(features)).square().sum().detach())
    assert math.isclose(measured,tail,rel_tol=1e-10)
    return dict(inputs="synthetic only",student_parameters=sum(p.numel() for p in model.parameters()),
                example_output_shape=list(y.shape),empty_mask_falls_back_to_l1=True,
                polar_frobenius_error_steps_3_5_18=residuals,
                rank24_sum_squared_error=measured,tail_eigenvalue_sum=tail)


if __name__=="__main__":
    print(json.dumps(checks(),indent=2))
