"""One image or a reproducible GPU-resident benchmark of the released x4 model."""
import argparse
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from x4_sub200 import setup,load,check
from x4_sub200_fast import Fast

HERE=Path(__file__).resolve().parent

def model(path,device,mode):
    setup()
    path=Path(path)
    if path.resolve()==(HERE/'model.pt').resolve() and (HERE/'manifest.json').is_file():
        record=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Unexpected model.pt checksum')
    which=mode
    if mode=='auto':which='fast' if device=='cuda' else 'torch'
    if which!='torch' and device!='cuda':raise ValueError('Use --mode torch for CPU')
    spec=torch.load(path,map_location='cpu',weights_only=True)['spec']
    if 'branches' in spec:
        from x4_sub200_hybrid import load as select_load,Fast as select_fast
    else:
        select_load,select_fast=load,Fast
    net=select_load(path,device)
    if which!='torch':net=select_fast(net,exact_assign=(which=='ordered'))
    print('x4',which,device,'FP32',check(net),'parameters',flush=True)
    return net

@torch.inference_mode()
def restore(net,source,dest):
    src,dst=Path(source),Path(dest)
    if dst.suffix.lower()!='.png' or dst.exists():raise ValueError('Use a new .png output file')
    low=cv2.imdecode(np.fromfile(src,dtype=np.uint8),cv2.IMREAD_COLOR)
    if low is None:raise ValueError('Cannot read '+str(src))
    x=torch.from_numpy(low[:,:,::-1].copy()).to(next(net.parameters()).device).permute(2,0,1)[None].float().div_(255)
    h,w=x.shape[2:]
    if min(h,w)<41:
        x=F.pad(x,(0,max(41-w,0),0,max(41-h,0)),mode='replicate')
    y=net(x)[0,:,:4*h,:4*w]
    if y.shape!=(3,4*h,4*w) or not torch.isfinite(y).all():raise RuntimeError('Unexpected x4 output')
    bgr=y.clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()[:,:,::-1]
    dst.parent.mkdir(parents=True,exist_ok=True)
    ok,packed=cv2.imencode('.png',bgr)
    if not ok:raise RuntimeError('PNG encoder failed')
    with dst.open('xb') as f:f.write(packed)
    print(w,'x',h,'->',4*w,'x',4*h,str(dst))

@torch.inference_mode()
def measure(net,rounds):
    if not next(net.parameters()).is_cuda:raise ValueError('Use --device cuda to benchmark FPS')
    print(torch.cuda.get_device_name(),torch.__version__,'batch 1')
    for h,w,inner in [(180,320,3),(270,480,2)]:
        # As in restore(), the source is HWC. Preserve its strides on input.
        x=torch.rand(h,w,3,device='cuda').permute(2,0,1)[None]
        y=net(x)
        assert y.shape==(1,3,h*4,w*4) and torch.isfinite(y).all()
        times=[]
        for _ in range(rounds):
            for _ in range(inner):net(x)
            torch.cuda.synchronize()
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(inner):net(x)
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b)/inner)
        ms=float(np.median(times))
        print(f'{4*w}x{4*h}   {1000/ms:.3f} FPS   {ms:.3f} ms',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',nargs='?')
    p.add_argument('output',nargs='?')
    p.add_argument('--model',type=Path,default=HERE/'model.pt')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--mode',choices=['auto','fast','ordered','torch'],default='auto')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--rounds',type=int,default=15)
    a=p.parse_args()
    if a.benchmark:
        if a.rounds<1:p.error('Use a positive number of rounds')
        measure(model(a.model,a.device,a.mode),a.rounds)
    elif a.input and a.output:
        restore(model(a.model,a.device,a.mode),a.input,a.output)
    else:p.error('Supply input and output files, or --benchmark')
