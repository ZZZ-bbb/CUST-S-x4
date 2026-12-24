import torch
from torch import nn
from torch.nn import functional as F

from pathlib import Path
import cv2
import numpy as np
import cust_windows

def count(net):
    return sum(p.numel() for p in net.parameters())

def setup():
    torch.manual_seed(2304)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    cust_windows.install()

@torch.inference_mode()
def restore(path, source, dest, device, loader):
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
