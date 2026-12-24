"""Compact x4 CUST. No teacher or source checkpoint required for load and inference."""
import argparse
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import x4_cust_ref as ref
import cust_windows

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'runs/x4/compact'
LIMIT = 300000
SIZE = 299853
PATCHES = [12,14,16,18]*2


def count(net):
    return sum(p.numel() for p in net.parameters())


def base_net():
    return ref.CUSTNet(dim=30, upscaling_factor=4, patch_size=PATCHES, window_size=8, group_size=10)


class ZeroMeanLinear(nn.Linear):
    """Input is the output of a 30-D affine-free LayerNorm."""
    def __init__(self):
        super().__init__(29, 60)
    def forward(self, x):
        # A zero final column is a fixed, non-learned choice of gauge.
        return F.linear(x, F.pad(self.weight, (0,1)), self.bias)


@torch.no_grad()
def compact(model, convert=True):
    """Rewrite a CUST-Small in place. Convert on CPU in double precision, store FP32."""
    assert count(model) == 309213
    for block in model.feats:
        att = block.cust.attn
        if convert:
            # K bias contributes a per-query constant on all unmasked entries.
            kt = att.to_k.weight.double().T
            att.to_q.weight.copy_(kt @ att.to_q.weight.double())
            att.to_q.bias.copy_(kt @ att.to_q.bias.double())
        att.to_k = nn.Identity()
        for branch in (block.cust, block.meda):
            norm = branch.norm2.norm
            before = branch.ffn.fc1
            layer = ZeroMeanLinear().to(before.weight)
            if convert:
                w = before.weight.double()
                a = w * norm.weight.double()
                layer.weight.copy_(a[:, :-1] - a[:, -1:])
                layer.bias.copy_(before.bias.double() + w @ norm.bias.double())
            branch.norm2.norm = nn.LayerNorm(30, eps=norm.eps, elementwise_affine=False)
            branch.ffn.fc1 = layer
    assert count(model) == SIZE
    assert sum(t.numel() for t in model.state_dict().values()) == SIZE
    return model


def from_ema():
    from x4_cust_dino import MODEL, SHA
    from train_x4 import digest
    assert digest(MODEL)==SHA
    src=base_net()
    src.load_state_dict(torch.load(MODEL, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    return src.eval()


def save_model(model, path, extra=None):
    obj = dict(format='cust-bilinear-x4-v1', params={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
               count=count(model), info=extra or {})
    assert sum(t.numel() for t in obj['params'].values())==obj['count']==SIZE
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def load(path, device='cpu'):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    assert obj['format']=='cust-bilinear-x4-v1' and obj['count']==SIZE
    model=compact(base_net(), convert=False)
    model.load_state_dict(obj['params'],strict=True)
    return model.to(device).eval()


def setup():
    torch.manual_seed(2304)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    cust_windows.install()


@torch.inference_mode()
def restore(path, source, dest, device, loader=load):
    setup()
    model=loader(path,device)
    low=cv2.imdecode(np.fromfile(source,dtype=np.uint8),cv2.IMREAD_COLOR)
    if low is None: raise ValueError(source)
    x=torch.from_numpy(low[:,:,::-1].copy()).permute(2,0,1)[None].to(device).float()/255.
    h,w=x.shape[-2:]
    # Original CUST reflect padding requires at least 41 pixels on both axes.
    if min(h,w)<41:
        x=F.pad(x,(0,max(0,41-w),0,max(0,41-h)),mode='replicate')
    y=model(x)[0,:,:4*h,:4*w].float()
    assert torch.isfinite(y).all()
    result=y.clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()[:,:,::-1]
    if Path(dest).suffix.lower()!='.png' or Path(dest).exists():
        raise ValueError('Choose a new .png output path')
    Path(dest).parent.mkdir(parents=True,exist_ok=True)
    cv2.imencode('.png',result)[1].tofile(dest)


@torch.no_grad()
def initial():
    from train_x4 import get_rows, get_pair, write_rows, atomic_json, digest, metrics
    from x4_cust_dino import SHA
    from audit_bicubic import scores
    import copy
    setup()
    start=time.monotonic()
    original=from_ema()
    reduced=compact(copy.deepcopy(original)).eval()
    target=OUT/'converted.pt'
    save_model(reduced,target,dict(derived_from='CUST-Small params_ema',sha256=SHA,steps=0))
    compact_net=load(target)
    assert all(torch.equal(a,b) for a,b in zip(reduced.parameters(),compact_net.parameters()))
    # Test paired isolated branches in float64 before converting to float32.
    d=copy.deepcopy(original).double()
    ref64=compact(copy.deepcopy(d)).double().eval()
    x=torch.randn(1,3,51,62,dtype=torch.float64)
    dd=(d(x)-ref64(x)).abs().max().item()
    assert dd<1e-8,dd
    print('equivalence fp64',dd, 'parameters',count(original), count(compact_net),flush=True)
    original.cuda()
    compact_net.cuda()
    rows=get_rows(False)[1]
    values=[]
    for i,row in enumerate(rows):
        lr,hr=get_pair(row,False)
        x=torch.from_numpy(lr.copy()).cuda().permute(2,0,1)[None].float()/255
        a,b=original(x),compact_net(x)
        assert torch.isfinite(b).all()
        errs=(a-b).abs()
        rgb=[t.clamp(0,1).mul(255).round().byte()[0].permute(1,2,0).cpu().numpy() for t in [a,b]]
        (pa,sa),(pb,sb)=[scores(hr,t,4) for t in rgb]
        values.append(dict(id=row['id'],EMA_psnr=pa,EMA_ssim=sa,model_psnr=pb,model_ssim=sb,
                           delta_psnr=pb-pa,delta_ssim=sb-sa,mae=float(errs.mean()),
                           max_error=float(errs.max()),frac_changed=float(np.mean(rgb[0]!=rgb[1]))))
        if (i+1)%10==0:
            write_rows(OUT/'converted_valid.csv',values)
            print(i+1,round(time.monotonic()-start,2),np.mean([v['delta_psnr'] for v in values]),flush=True)
    stats={k:float(np.mean([r[k] for r in values])) for k in values[0] if k!='id'}
    stats.update(max_pixel_error=float(max(r['max_error'] for r in values)),fp64=dd,params=count(compact_net),
                 n=len(values),sha=digest(target),peak_bytes=torch.cuda.max_memory_allocated())
    print(stats,flush=True)
    atomic_json(OUT/'converted_valid.json',stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--convert',action='store_true')
    p.add_argument('--model',default=OUT/'converted.pt')
    p.add_argument('--input')
    p.add_argument('--output')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    if args.convert:
        initial()
    elif args.input and args.output:
        restore(args.model,args.input,args.output,args.device)
    else:
        p.error('Specify --convert or both --input and --output')
