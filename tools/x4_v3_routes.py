"""DINOv3-S/16 on the existing 14-pixel route grid. No test images or HR inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/".runtime"/"v3"))
import x4_routes as r
import argparse, json, hashlib, time
import torch
from torch.nn import functional as F
import cv2
import numpy as np
from safetensors.torch import load_file
from train_x4 import read_csv, MAN, atomic_json, digest, require

V3="vit_small_patch16_dinov3.lvd1689m"
HASH="2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
REV="3bf4720a82ec2066db88137180ff1f83a675cef0"
WEIGHTS=r.ROOT/"models"/"dinov3_vits16"/"model.safetensors"
CACHE=r.DEST/"features_v3s16_grid14"
VERSION="v3s16_grid14"

def load_model(device):
    import timm
    if not WEIGHTS.is_file():
        import requests
        WEIGHTS.parent.mkdir(exist_ok=True,parents=True)
        url="https://huggingface.co/timm/"+V3+"/resolve/"+REV+"/model.safetensors"
        a=requests.get(url,timeout=120)
        a.raise_for_status()
        require(hashlib.sha256(a.content).hexdigest()==HASH,"download verification")
        WEIGHTS.write_bytes(a.content)
    require(digest(WEIGHTS)==HASH and timm.__version__=="1.0.32","encoder or timm version mismatch")
    net=timm.create_model(V3,pretrained=False,num_classes=0)
    net.load_state_dict(load_file(str(WEIGHTS)),strict=True)
    require(net.num_prefix_tokens==5 and tuple(net.patch_embed.patch_size)==(16,16),"unexpected encoder")
    return net.eval().to(device)

@torch.inference_mode()
def feature(rgb,model,device):
    # Exactly one S/16 token per old S/14 cell. Texture comes from the unscaled original LR.
    h,w=rgb.shape[:2]
    padded=np.pad(rgb,((0,-h%14),(0,-w%14),(0,0)),mode="reflect")
    a,b=padded.shape[0]//14,padded.shape[1]//14
    x=torch.from_numpy(padded).to(device).permute(2,0,1)[None].float()/255
    x=F.interpolate(x,size=(a*16,b*16),mode="bicubic",align_corners=False).clamp_(0,1)
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    t=model.forward_features(x)[0,model.num_prefix_tokens:]
    require(t.shape==(a*b,384),"patch token count")
    return np.column_stack((F.normalize(t,dim=1).cpu().numpy(),r.texture(padded)))

def route_rgb(rgb,prototype,model,device="cuda"):
    with np.load(prototype) as f:
        require(str(f["encoder_hash"])==HASH and str(f["version"])==VERSION,"prototype mismatch")
        x=(feature(rgb,model,device)[:,r.MODES[str(f["method"])]]-f["mean"])/f["scale"]
        c=f["centers"]
        lab=(x@c.T-.5*(c*c).sum(1)).argmax(1).astype("u1")
    return r.expand(lab,*rgb.shape[:2])

def extract(model,device):
    CACHE.mkdir(exist_ok=True)
    records=json.loads((r.DEST/"inputs.json").read_text(encoding="utf8"))
    rows=read_csv(MAN/"train_x4.csv")+read_csv(MAN/"valid_x4.csv")
    require(len(rows)==len(records)==900,"manifest")
    replay={}
    n=0
    for idx,(row,rec) in enumerate(zip(rows,records),1):
        key=f"{idx:04d}"
        split="train" if idx<=800 else "valid"
        require(row["id"]==rec["id"]==key and row["split"]==split and row["lr"]==f"{split}/DIV2K/LR_bicubic/X4/{key}x4.png",key)
        require(rec["sha256"]==row["lr_sha256"] and rec["start"]==n,key)
        n=rec["end"]
        raw=(r.ROOT/row["lr"]).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==rec["sha256"],key)
        path=CACHE/(key+".npz")
        if path.is_file():
            with np.load(path) as old:
                require(str(old["sha256"])==rec["sha256"] and str(old["weight_hash"])==HASH,key)
                f=old["features"]
        else:
            rgb=r.decode(raw)
            f=feature(rgb,model,device)
            r.atomic_npz(path,features=f,sha256=rec["sha256"],weight_hash=HASH,size=rgb.shape[:2])
        require(f.shape==(n-rec["start"],390) and np.isfinite(f).all(),key)
        with np.load(r.DEST/"features_v1"/(key+".npz")) as old:
            require(np.array_equal(old["features"][:,384:],f[:,384:]),"texture differs "+key)
        if idx in (1,799,801,900):replay[key]=r.decode(raw)
        if idx%100==0 or idx==1:r.log(f"V3 {idx}/900, texture identical to V2")
    return records,replay

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variants",nargs="+",choices=["joint12","joint6","dino6"],default=["joint12"])
    args=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    r.LOG=r.RUNS/"v3_routes.log"
    device="cuda"
    net=load_model(device)
    start=time.monotonic()
    r.log(f"Starting {V3} {REV} SHA256 {HASH}, timm 1.0.32, prefix tokens 5, LR grid 14")
    rows,replay=extract(net,device)
    r.VERSION=VERSION
    x,mean,scale,boundary=r.normalize(rows,800,device)
    require(boundary==742035 and len(x)-boundary==94313,"v2 grid mismatch")
    for variant in args.variants:
        mode="joint" if variant.startswith("joint") else "dino"
        k=int(variant[len(mode):])
        name="v3"+variant
        cols=r.MODES[mode]
        a=x[:,cols]
        centers,shifts=r.kmeans(a[:boundary],k)
        ids=torch.cat([i for _,i in r.assign(a,centers)]).byte().cpu().numpy()
        stats=r.save_maps(r.DEST/name,rows,800,ids,k)
        proto=r.DEST/(name+".npz")
        r.atomic_npz(proto,method=mode,k=k,side=14,seed=r.SEED,mean=mean[cols],scale=scale[cols],
                     centers=centers.cpu().numpy(),model=V3,encoder_hash=HASH,version=VERSION,
                     train_images=800,train_tokens=boundary)
        for key,image in replay.items():
            test=route_rgb(image,proto,net)
            require(np.array_equal(test,np.load(r.DEST/name/(key+".npy"))),f"LR replay {key}")
        stats.update(method=mode,k=k,seed=r.SEED,iterations=len(shifts),max_center_shift=shifts,
                     encoder=V3,revision=REV,sha256=HASH,grid=14,patch=16,version=VERSION,replay=list(replay))
        atomic_json(r.DEST/(name+".json"),stats)
        r.log(f"PASS {name}: {len(shifts)} iterations, {stats['train']['pixels']}, LR replay {list(replay)}")
    r.log(f"V3 ready in {time.monotonic()-start:.2f} s")

if __name__=="__main__":
    main()
