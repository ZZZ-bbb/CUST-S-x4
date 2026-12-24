"""Re-evaluate five preselected DIV2K scenes with the unmodified CUST windows.

py -3.11 -B tools/x4_jepa_s_replay.py --step 100
py -3.11 -B tools/x4_jepa_s_replay.py --step 500

Select the arm with --arm. Only its own PNGs and fine_*.json change.
"""
import sys
from pathlib import Path
import argparse
import json
import math
import time

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"dashboard"))

import x4_cust_dino as cust
import x4_cust_ref as architecture
from sample_results import H,W,OUTPUT,SCENES,VALID,atomic_write,indexed,save_crop,scenes
from train_x4 import RUN,metrics,require,digest,torch,np,write_rows,atomic_json
from audit_bicubic import luminance

PSNR_TOL,SSIM_TOL=1.e-4,1.e-5


def checkpoint(step,arm="S"):
    path=RUN/f"jepa_{arm.lower()}"/f"{arm}_{step:06d}.pt"
    state=torch.load(path,weights_only=True,map_location="cpu")
    require(state["mode"]==arm and state["step"]==step,path)
    net=architecture.CUSTNet(dim=30,upscaling_factor=4,patch_size=[12,14,16,18]*2,
                             window_size=8,group_size=10)
    net.load_state_dict(state["params"],strict=True)
    require(sum(p.numel() for p in net.parameters())==309213,path)
    return net.requires_grad_(False).eval().cuda(),digest(path)


@torch.inference_mode()
def replay(step,arm="S"):
    require(arm in ("S","T","T2","T3"),"unknown arm")
    EXPERIMENT=RUN/f"jepa_{arm.lower()}"
    OUT=EXPERIMENT/"analysis"
    start=time.monotonic()
    require(architecture.patch_divide.__module__=="x4_cust_ref" and
            architecture.patch_reverse.__module__=="x4_cust_ref","CUST windows replaced")
    require((W,H)==(512,384) and len(SCENES)==5,"scene metadata")
    if (EXPERIMENT/"config.json").exists():
        config=json.loads((EXPERIMENT/"config.json").read_text(encoding="utf-8-sig"))
        if "validation_sha" in config:
            require(config["validation_sha"]==digest(VALID),"validation manifest changed")
        if "base_sha" in config:
            require(config["base_sha"]==cust.SHA,"unexpected initialization")
    source=EXPERIMENT/f"valid_{step:06d}.csv"
    logged=indexed(source)
    # Leave room below the 4 GiB job limit for the CUDA context.
    torch.cuda.set_per_process_memory_fraction(2.75 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    net,sha=checkpoint(step,arm)
    entries,checks,crops=[],[],{}
    for row,title,x,y,lr,hr,target_y,_ in scenes():
        ident=row["id"]
        entry=dict(id=ident,title=title,step=step,crop=dict(x=x,y=y,width=W,height=H))
        inp,truth=cust.tensor(lr)/255.,cust.tensor(hr)
        image=net(inp).clamp(0,1).mul(255.).round()
        require(image.shape==truth.shape,(ident,arm,"shape"))
        p,s=map(float,metrics(truth,image).cpu().tolist())
        rgb=image[0].permute(1,2,0).byte().cpu().numpy()
        cpu_psnr=float(-10*np.log10(np.mean((target_y-luminance(rgb[4:-4,4:-4]))**2)/255**2))
        p0,s0=(float(logged[ident][arm+"_"+k]) for k in ("psnr","ssim"))
        require(all(map(math.isfinite,(p,s,cpu_psnr,p0,s0))),(ident,arm))
        name=f"{ident}_fine_{arm.lower()}_{arm}_{step:06d}"
        crops[name]=rgb[y:y+H,x:x+W].copy()
        entry[arm]="/samples/"+name+".png"
        entry[arm+"_psnr"],entry[arm+"_ssim"]=p,s
        checks.append(dict(step=step,id=ident,mode=arm,psnr=p,ssim=s,logged_psnr=p0,logged_ssim=s0,
                           psnr_abs=abs(p-p0),ssim_abs=abs(s-s0),cpu_psnr=cpu_psnr,cpu_abs=abs(cpu_psnr-p),
                           crop_x=x,crop_y=y,path=entry[arm]))
        del image,rgb
        entries.append(entry)
        if torch.cuda.memory_reserved()>2*2**30:
            torch.cuda.empty_cache()
        print(ident,"checked",flush=True)
    require(len(checks)==len(crops)==len(SCENES) and [e["id"] for e in entries]==[s[0] for s in SCENES],"scene count")
    diff={key:max(c[key] for c in checks) for key in ("psnr_abs","ssim_abs","cpu_abs")}
    passed=diff["psnr_abs"]<PSNR_TOL and diff["ssim_abs"]<SSIM_TOL and diff["cpu_abs"]<PSNR_TOL
    OUT.mkdir(parents=True,exist_ok=True)
    meta=dict(step=step,images=len(entries),checks=len(checks),passed=passed,max_abs=diff,
              source_sha256=digest(source),checkpoints={arm:sha},original_windows=True,
              tolerances=dict(psnr=PSNR_TOL,ssim=SSIM_TOL),
              peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
              seconds=time.monotonic()-start)
    write_rows(OUT/f"replay_{step:06d}.csv",checks)
    atomic_json(OUT/f"replay_{step:06d}.json",meta)
    print(meta,flush=True)
    require(passed,("replay disagrees with validation records",diff))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    for name,crop in crops.items():
        require(save_crop(name,crop,0,0)=="/samples/"+name+".png",name)
    payload=json.dumps(entries,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    output=OUTPUT/f"fine_{arm.lower()}.json"
    atomic_write(output,payload.encode("utf-8"))
    print("Published",output.name,"and 5 aligned crops.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step",type=int,choices=(100,500),required=True)
    parser.add_argument("--arm",choices=("S","T","T2","T3"),default="S")
    args=parser.parse_args()
    replay(args.step,args.arm)
