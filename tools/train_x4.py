"""DIV2K x4 experiment. No test set access. Default launch via tools/run_x4.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import time
import os
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sr_data import ROOT, MAN, require, digest
from sr_lab import Student

RUN = ROOT.parent/"runs"/"x4"
PILOT=ROOT/"pilot"/"x4"
DEVICE="cuda"
PATCH=64
BATCH=16
SEED=2304
MODES=("baseline","joint6","texture6","dino6","dense6","joint4","joint8","joint12")


def atomic_json(path, value):
    temp=path.with_suffix(".new")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    temp.replace(path)


def write_rows(path,rows):
    t=path.with_suffix(".tmp")
    with t.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t.replace(path)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def get_rows(pilot):
    if pilot:
        return [[dict(id=f"{n:04d}",lr_width=168,lr_height=168) for n in r]
                for r in (range(1,33),range(33,49))]
    sets=[]
    for split,ids in [("train",range(1,801)),("valid",range(801,901))]:
        rows=read_csv(MAN/(split+"_x4.csv"))
        require([r["id"] for r in rows]==[f"{i:04d}" for i in ids],split)
        for r in rows:
            require(r["scale"]=="4" and r["split"]==split and r["dataset"]=="DIV2K",r)
            for key in ("lr","hr"):
                require(r[key].startswith(split+"/DIV2K/") and (ROOT/r[key]).is_file(),r)
        sets.append(rows)
    require({r["hr_sha256"] for r in sets[0]}.isdisjoint({r["hr_sha256"] for r in sets[1]}),"overlap")
    return sets


def get_pair(item,pilot):
    if pilot:
        lr,hr=(np.load(PILOT/(item["id"]+"_"+q+".npy")) for q in ["lr","hr"])
    else:
        imgs=[]
        for key in ("lr","hr"):
            data=(ROOT/item[key]).read_bytes()
            require(hashlib.sha256(data).hexdigest()==item[key+"_sha256"],item[key])
            imgs.append(cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1])
        lr,hr=imgs
    h,w=lr.shape[:2]
    require([h,w]==[int(item[k]) for k in ("lr_height","lr_width")],item)
    require((hr.shape[0]//4,hr.shape[1]//4)==(h,w) and min(h,w)>=PATCH,item)
    return lr,hr[:h*4,:w*4]


def packed(args):
    r,pilot=args
    x,y=get_pair(r,pilot)
    h,w=x.shape[:2]
    return np.concatenate((x.reshape(-1,3),y.reshape(h,4,w,4,3).transpose(0,2,1,3,4).reshape(-1,48)),axis=1)


def labels(r,mode,k,pilot):
    h,w=int(r["lr_height"]),int(r["lr_width"])
    if mode=="baseline" or mode.startswith("dense"):
        return None
    path=(PILOT if pilot else ROOT/"routes_x4")/mode/(r["id"]+".npy")
    m=np.load(path)
    require(m.dtype==np.uint8 and m.shape==(h,w) and m.max()<k,path)
    return m


class Data:
    """Each LR pixel and its 4x4 RGB target share one row in the GPU cache."""
    def __init__(self,pilot):
        self.train,self.valid=get_rows(pilot)
        self.pilot=pilot
        sizes=[[int(r["lr_height"]),int(r["lr_width"])] for r in self.train]
        total=sum(h*w for h,w in sizes)
        free,_=torch.cuda.mem_get_info()
        print("cache",round(total*52/2**30,2),"GiB, free",round(free/2**30,2),"GiB",flush=True)
        require(free>total*52+3*2**30,"Insufficient free GPU memory")
        self.pix=torch.empty((total,51),dtype=torch.uint8,device=DEVICE)
        indices=[]
        offset=0
        with ThreadPoolExecutor(3) as pool:
            for j in range(0,len(sizes),24):
                chunk=self.train[j:j+24]
                for i,v in enumerate(pool.map(packed,[(a,pilot) for a in chunk]),j):
                    indices.append((offset,*sizes[i]))
                    self.pix[offset:offset+len(v)].copy_(torch.from_numpy(v))
                    offset+=len(v)
                if j%120==0:
                    print("cached",j+len(chunk),flush=True)
        require(offset==total,"GPU cache size")
        self.index=torch.tensor(indices,device=DEVICE)
        self.axis=torch.arange(PATCH,device=DEVICE)
        self.mask=None
        self.vpairs=[]
        for r in self.valid:
            a,b=get_pair(r,pilot)
            self.vpairs.append(tuple(torch.from_numpy(t.copy()).to(DEVICE).permute(2,0,1)[None] for t in (a,b)))
        print("cache ready",len(self.train),len(self.valid),flush=True)

    def set_mode(self,mode,k):
        self.mask=None
        self.vmask=[None]*len(self.valid)
        sig=hashlib.sha256()
        if mode=="baseline" or mode.startswith("dense"):
            return None
        self.mask=torch.empty(len(self.pix),dtype=torch.uint8,device=DEVICE)
        start=0
        for r in self.train:
            a=labels(r,mode,k,self.pilot).ravel()
            sig.update(a.tobytes())
            self.mask[start:start+a.size].copy_(torch.from_numpy(a))
            start+=a.size
        require(start==len(self.mask),"label cache size")
        for i,r in enumerate(self.valid):
            a=labels(r,mode,k,self.pilot)
            sig.update(a.tobytes())
            self.vmask[i]=torch.from_numpy(a).to(DEVICE)[None]
        return sig.hexdigest()

    def sample(self,g):
        # Same generator per arm. Do not rotate cached directional labels.
        ids=torch.randint(len(self.train),(BATCH,),device=DEVICE,generator=g)
        base,h,w=self.index.index_select(0,ids).unbind(1)
        uy,ux=torch.rand((2,BATCH),device=DEVICE,generator=g)
        y=(uy*(h-PATCH+1)).long()
        x=(ux*(w-PATCH+1)).long()
        start=base+y*w+x
        pick=((start[:,None]+self.axis*w[:,None])[:,:,None]+self.axis).flatten()
        t=self.pix.index_select(0,pick).reshape(BATCH,PATCH,PATCH,51)
        lr=t[:,:,:,:3].permute(0,3,1,2).float().mul_(1/255)
        hr=t[:,:,:,3:].reshape(BATCH,PATCH,PATCH,4,4,3).permute(0,1,3,2,4,5)
        hr=hr.reshape(BATCH,PATCH*4,PATCH*4,3).permute(0,3,1,2).float().mul_(1/255)
        mask=None if self.mask is None else self.mask.index_select(0,pick).reshape(BATCH,PATCH,PATCH)
        return lr,hr,mask


class RoutedStudent(Student):
    def __init__(self,mode):
        super().__init__()
        self.k=0 if mode=="baseline" else int(re.search(r"\d+$",mode).group())
        self.dense=mode.startswith("dense")
        if self.k:
            self.down=nn.Conv2d(48,self.k*8,1)
            self.up=nn.Conv2d(self.k*8,48,1,bias=False)
            nn.init.zeros_(self.up.weight)
            self.register_buffer("codes",torch.arange(self.k,dtype=torch.uint8).reshape(1,-1,1,1))

    def forward(self,x,m=None):
        skip=F.interpolate(x,scale_factor=4,mode="bilinear",align_corners=False)
        features=self.body(self.stem(x))
        rgb=self.head[0](features)
        if self.k:
            low=F.relu(self.down(features))
            if not self.dense:
                weights=(m[:,None]==self.codes).to(low.dtype)
                weights=F.avg_pool2d(weights,5,1,2,count_include_pad=False)
                b,_,h,w=low.shape
                low=(low.reshape(b,self.k,8,h,w)*weights[:,:,None]).reshape(b,self.k*8,h,w)
            rgb=rgb+self.up(low)
        return skip+F.pixel_shuffle(rgb,4)


def metrics(ref,output):
    # Both inputs in [0,255], RGB, quantized. Y-PSNR/Y-SSIM, border 4.
    pair=torch.cat([ref.float(),output.float()],0)[:,:,4:-4,4:-4]
    v=pair.new_tensor([65.481,128.553,24.966]).view(1,3,1,1)
    y=16+(pair*v).sum(1,keepdim=True)/255
    a,b=y.chunk(2)
    psnr=-10*torch.log10(((a-b)/255).square().mean())
    k=torch.arange(-5,6,device=y.device,dtype=y.dtype)
    kernel=torch.softmax(-k.square()/4.5,dim=0)
    t=torch.cat((a,b,a.square(),b.square(),a*b),0)
    t=F.conv2d(t,kernel.reshape(1,1,1,11))
    mu,mv,u,v,uv=F.conv2d(t,kernel.reshape(1,1,11,1)).chunk(5)
    c1,c2=(.01*255)**2,(.03*255)**2
    ssim=((2*mu*mv+c1)/(mu.square()+mv.square()+c1))*((2*(uv-mu*mv)+c2)/(u+v-mu.square()-mv.square()+c2))
    return torch.stack([psnr,ssim.mean()])


@torch.inference_mode()
def evaluate(net,data):
    net.eval()
    result=[]
    previous=torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32=False
    try:
        for (lr,gt),mask in zip(data.vpairs,data.vmask):
            pred=net(lr.float()/255,mask)
            out=pred.mul(255).round().clamp(0,255)
            result.append(metrics(gt,out))
        vals=torch.stack(result).cpu().numpy()
    finally:
        torch.backends.cudnn.allow_tf32=previous
        net.train()
    require(np.isfinite(vals).all(),"non-finite validation")
    details=[dict(id=r["id"],psnr=float(p),ssim=float(s)) for r,(p,s) in zip(data.valid,vals)]
    return details,vals.astype(float).mean(0)


def now():
    return datetime.now().isoformat(timespec="seconds")


def train(mode,data,steps,limit=None,*,pause_name="PAUSE",report_callback=None):
    root=RUN/"pilot" if data.pilot else RUN
    out=root/mode
    out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(SEED)
    gen=torch.Generator(device=DEVICE).manual_seed(SEED)
    model=RoutedStudent(mode).to(device=DEVICE,memory_format=torch.channels_last)
    opt=torch.optim.Adam(model.parameters(),lr=5e-4,fused=True)
    count=sum(p.numel() for p in model.parameters())
    routehash=data.set_mode(mode,model.k)
    config=dict(mode=mode,pilot=data.pilot,steps=steps,seed=SEED,batch=BATCH,patch=PATCH,
                train=len(data.train),valid=len(data.valid),params=count,route_sha256=routehash,
                scale=4,precision="BF16 AMP / FP32 validation",optimizer="Adam",loss="L1 RGB",
                lr=0.0005,halvings=[0.5,0.8,0.94],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                train_sha256=None if data.pilot else digest(MAN/"train_x4.csv"),
                valid_sha256=None if data.pilot else digest(MAN/"valid_x4.csv"))
    state=out/"last.pt"
    initial,spent,best=0,0.,-1.
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=True)
        require(config==ck["config"],"Resume configuration mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"])
        initial,spent,best=ck["step"],ck["elapsed"],ck["best"]
        del ck
    atomic_json(out/"config.json",config)
    print(now(),mode,"start",initial,"target",steps,"params",count,flush=True)
    if initial==steps:
        return True
    validation=[r for r in read_csv(out/"validation.csv") if int(r["step"])<=initial]
    history=[r for r in read_csv(out/"train.csv") if int(r["step"])<=initial]
    start=time.monotonic()
    target=min(limit or steps,steps)
    elapsed=lambda: spent+time.monotonic()-start
    def save_state(step):
        temp=state.with_suffix(".tmp")
        torch.save(dict(step=step,config=config,model=model.state_dict(),optimizer=opt.state_dict(),
                        generator=gen.get_state(),best=float(best),elapsed=elapsed()),temp)
        temp.replace(state)
    def status(step,stage,loss=None):
        atomic_json(out/"status.json",dict(time=now(),pid=os.getpid(),mode=mode,stage=stage,step=step,
                    target=steps,loss=loss,elapsed_sec=round(elapsed(),2),best_psnr=float(best) if best>=0 else None,
                    last_validation=validation[-1] if validation else None))
    log_every=50 if data.pilot else 100
    check_every=500 if data.pilot else 5000
    total_loss=torch.zeros((),device=DEVICE)
    logged=initial
    status(initial,"running")
    for step in range(initial+1,target+1):
        rate=config["lr"]*(0.5**sum(step>int(p*steps) for p in config["halvings"]))
        opt.param_groups[0]["lr"]=rate
        lr,gt,m=data.sample(gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            pred=model(lr,m)
            loss=F.l1_loss(pred,gt)
        loss.backward()
        opt.step()
        total_loss+=loss.detach()
        if step%log_every==0 or step==target or step==10:
            value=total_loss.item()/(step-logged)
            require(math.isfinite(value),f"Non-finite loss at step {step}")
            total_loss.zero_()
            logged=step
            history.append(dict(step=step,loss=value,lr=rate,elapsed_sec=round(elapsed(),3)))
            write_rows(out/"train.csv",history)
            status(step,"training",value)
            print(now(),mode,"step",step,"L1",round(value,6),"lr",rate,"seconds",round(elapsed(),1),flush=True)
            if (root/pause_name).exists() and step<steps:
                save_state(step)
                status(step,"paused")
                return False
        validate=(step%check_every==0 or step==steps or step==(100 if data.pilot else 1000))
        if validate:
            status(step,"validating")
            details,(p,s)=evaluate(model,data)
            write_rows(out/f"valid_{step:06d}.csv",details)
            record=dict(step=step,psnr=float(p),ssim=float(s),elapsed_sec=round(elapsed(),2),params=count)
            validation.append(record)
            write_rows(out/"validation.csv",validation)
            if not data.pilot and step in (1000,5000,steps):
                temp=out/"snapshot.tmp"
                torch.save(dict(model=model.state_dict(),step=step,psnr=float(p),config=config),temp)
                temp.replace(out/f"weights_{step:06d}.pt")
            if p>best:
                best=float(p)
                temp=out/"best.tmp"
                torch.save(dict(model=model.state_dict(),step=step,psnr=best,config=config),temp)
                temp.replace(out/"best.pt")
            print(now(),mode,"VALID",step,"Y-PSNR",round(p,5),"Y-SSIM",round(s,6),flush=True)
        if validate or step%1000==0 or step==target:
            save_state(step)
            status(step,"complete" if step==steps else ("milestone" if step==target else "training"))
            if validate and not data.pilot and report_callback is not None:
                report_callback()
            elif validate and not data.pilot:
                import subprocess,sys
                subprocess.run([sys.executable,str(Path(__file__).with_name("x4_report.py")),
                                "--experiments",*MODES],check=False,cwd=ROOT.parent)
    return target==steps


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--modes",nargs="+",choices=MODES,default=["baseline","joint6","texture6"])
    parser.add_argument("--steps",type=int,default=50000)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"Need BF16 GPU")
    data=Data(args.pilot)
    for mode in args.modes:
        if not train(mode,data,args.steps,args.limit):
            print("Paused at checkpoint",flush=True)
            break


if __name__=="__main__":
    main()
