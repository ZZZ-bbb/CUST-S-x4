"""Matched short continuations of Dense-6. No access to the test sets or writes to the original run."""
import math
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from train_x4 import (RUN, MAN, Data, RoutedStudent, atomic_json, read_csv, write_rows, digest,
                      packed, require, evaluate, PATCH, BATCH)
OUT = RUN / "analysis" / "data_probe"
MODES = ("div", "div_hard", "flickr", "flickr_hard")
SEEDS = (913, 1731)
STEPS = 1500
N = 384


class ExtraCache:
    """GPU cache for an independent uniformly drawn Flickr2K subset."""
    def __init__(self, rows):
        sz = [(int(r["lr_height"]), int(r["lr_width"])) for r in rows]
        self.train = rows
        total = sum(h*w for h,w in sz)
        require(torch.cuda.mem_get_info()[0] > total*51 + 3*2**30, "Insufficient free VRAM")
        self.pix = torch.empty((total,51), dtype=torch.uint8, device="cuda")
        idx, offset = [], 0
        with ThreadPoolExecutor(3) as pool:
            for i in range(0,len(rows),24):
                for j,v in enumerate(pool.map(packed,[(r,False) for r in rows[i:i+24]]),i):
                    idx.append((offset,*sz[j]))
                    self.pix[offset:offset+len(v)].copy_(torch.from_numpy(v))
                    offset += len(v)
        require(offset==total,"Flickr cache size")
        self.index = torch.tensor(idx,device="cuda")
        self.axis = torch.arange(PATCH,device="cuda")
        self.mask = None
    sample = Data.sample


def verify_pool(data):
    rows = read_csv(MAN/"flickr2k_x4_unique.csv")
    require(len(rows)==2591 and len(set(r["lr_sha256"] for r in rows))==2591, "unique pool")
    for r in rows:
        require(r["split"]=="train" and r["scale"]=="4" and r["dataset"]=="Flickr2K" and
                all(r[k].startswith("train/Flickr2K/") for k in ("lr","hr")),r)
    for k in ("lr_sha256", "hr_sha256"):
        require(set(r[k] for r in rows).isdisjoint(r[k] for r in data.train+data.valid),"overlap")
    ids = np.random.default_rng(7423).choice(len(rows), N, replace=False)
    return [rows[i] for i in ids]


def run(data, extra, checkpoint, seed, mode):
    torch.manual_seed(seed)
    net = RoutedStudent("dense6").to(device="cuda",memory_format=torch.channels_last)
    net.load_state_dict(checkpoint["model"])
    opt = torch.optim.Adam(net.parameters(),lr=6.25e-5,fused=True)
    opt.load_state_dict(checkpoint["optimizer"])
    # Always 12 shared random DIV2K patches. Last 4 come from a separate pool.
    g_common = torch.Generator(device="cuda").manual_seed(seed)
    g_pool = torch.Generator(device="cuda").manual_seed(seed+10000)
    bank = extra if mode.startswith("flickr") else data
    stats = torch.zeros(3,device="cuda")
    started = time.time()
    for step in range(1,STEPS+1):
        rate=6.25e-5 if step<=STEPS*2//3 else 3.125e-5
        opt.param_groups[0]["lr"]=rate
        x,y,_ = data.sample(g_common)
        px,py,_ = bank.sample(g_pool)
        bilinear=F.interpolate(px,scale_factor=4,mode="bilinear",align_corners=False)
        error=(bilinear-py).abs().mean((1,2,3))
        index=error.topk(4).indices if mode.endswith("_hard") else torch.arange(4,device="cuda")
        x[12:]=px.index_select(0,index)
        y[12:]=py.index_select(0,index)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            pred=net(x)
            loss=F.l1_loss(pred,y)
        loss.backward()
        opt.step()
        stats+=torch.stack((loss.detach(),error.mean(),error.index_select(0,index).mean()))
    details, (p,s) = evaluate(net,data)
    require(len(details)==100 and math.isfinite(p+s), "bad validation")
    loss, p0, p1 = (stats/STEPS).cpu().tolist()
    write_rows(OUT/f"{mode}_{seed}.csv", details)
    return dict(mode=mode, seed=seed, steps=STEPS, psnr=float(p),ssim=float(s),
                gain_vs_50k=float(p-checkpoint["psnr"]),mean_train_l1=loss,
                candidate_l1=p0,selected_l1=p1,elapsed=round(time.time()-started,1))


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    require(BATCH==16 and PATCH==64 and torch.cuda.is_available(),"environment")
    OUT.mkdir(exist_ok=True,parents=True)
    path=RUN/"dense6"/"last.pt"
    ck=torch.load(path,map_location="cpu",weights_only=True)
    config=ck["config"]
    require(ck["step"]==50000 and config["mode"]=="dense6" and not config["pilot"]
            and config["valid_sha256"]==digest(MAN/"valid_x4.csv")
            and config["train_sha256"]==digest(MAN/"train_x4.csv"),"checkpoint")
    data=Data(False)
    data.set_mode("dense6",6)
    original=RoutedStudent("dense6").to(device="cuda",memory_format=torch.channels_last)
    original.load_state_dict(ck["model"])
    reproduction, (p,s)=evaluate(original,data)
    ref=read_csv(RUN/"dense6"/"valid_050000.csv")
    require(len(ref)==100 and max(abs(a["psnr"]-float(b["psnr"])) for a,b in zip(reproduction,ref))<.00015,"original")
    ck["psnr"]=float(p)
    pool=verify_pool(data)
    extra=ExtraCache(pool)
    write_rows(OUT/"flickr_subset.csv",pool)
    atomic_json(OUT/"setup.json",dict(source_sha256=digest(path),source_config=config,source_psnr=float(p),
                source_ssim=float(s),modes=MODES,seeds=SEEDS,steps=STEPS,pool_seed=7423,pool_count=N,
                schedule=[6.25e-5,3.125e-5],batch=16,shared=12,candidates=16,selected=4,
                selection="random or top 4 by bilinear HR RGB L1",optimizer="restore Adam state separately for every run"))
    print("Reproduced original",p,s,"Flickr2K ready",len(pool),flush=True)
    rows=[]
    for seed in SEEDS:
        for mode in MODES:
            # The optimizer loader may preserve references, so reload from disk each time.
            fresh=torch.load(path,map_location="cpu",weights_only=True)
            fresh["psnr"]=float(p)
            result=run(data,extra,fresh,seed,mode)
            rows.append(result)
            print(result,flush=True)
            write_rows(OUT/"summary.csv",rows)
    require(digest(path)==__import__("json").loads((OUT/"setup.json").read_text())["source_sha256"],"original changed")


if __name__=="__main__":
    main()
