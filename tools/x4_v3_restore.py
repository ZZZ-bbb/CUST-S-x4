"""Standalone Joint-12 V3 inference. Reads only the LR, fitted prototype and weights."""
import argparse
from pathlib import Path
import time
import json
import numpy as np
import torch
import cv2
import x4_v3_routes as routes
from train_x4 import RUN, ROOT, RoutedStudent, require, digest

@torch.inference_mode()
def restore(lr,step=50000,device="cuda"):
    proto=ROOT/"routes_x4"/"v3joint12.npz"
    path=RUN/"v3joint12"/f"weights_{step:06d}.pt"
    ck=torch.load(path,map_location="cpu",weights_only=True)
    require(ck["config"]["mode"]=="v3joint12" and not ck["config"]["pilot"]
            and ck["step"]==step and ck["config"]["scale"]==4,"unexpected checkpoint")
    meta=json.loads((path.parent/"config.json").read_text(encoding="utf8"))
    require(ck["config"]==meta,"different training experiment")
    require(lr.dtype==np.uint8 and lr.ndim==3 and lr.shape[2]==3,"expected 8-bit RGB")
    encoder=routes.load_model(device)
    net=RoutedStudent("v3joint12")
    net.load_state_dict(ck["model"],strict=True)
    net=net.eval().to(device=device,memory_format=torch.channels_last)
    m=routes.route_rgb(lr,proto,encoder,device)
    x=torch.from_numpy(lr.copy()).permute(2,0,1)[None].to(device).float()/255.
    y=net(x,torch.from_numpy(m)[None].to(device))
    result=y.clamp(0,1).mul(255).round().byte()[0].permute(1,2,0).cpu().numpy()
    require(result.shape==(4*lr.shape[0],4*lr.shape[1],3),"output size")
    return result,m

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--step",type=int,choices=(1000,5000,50000),default=50000)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    require(args.output.suffix.lower()==".png" and not args.output.exists(),"Select a new PNG output file")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    cv2.setNumThreads(1)
    start=time.monotonic()
    im=cv2.imdecode(np.frombuffer(args.input.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    require(im is not None,"cannot decode input")
    y,m=restore(im[:,:,::-1].copy(),args.step,args.device)
    ok,b=cv2.imencode(".png",y[:,:,::-1])
    require(ok,"PNG encode")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("xb") as f:f.write(b.tobytes())
    print("V3 Joint-12",args.step,"->",args.output,tuple(y.shape),"seconds incl load",round(time.monotonic()-start,2))
if __name__=="__main__":main()
