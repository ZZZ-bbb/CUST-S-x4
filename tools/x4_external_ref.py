"""Pure PyTorch inference with author-released IMDN, RLFN and PLKSR-tiny x4 weights.
Uses only DIV2K validation, no reference code is downloaded or executed.
"""
import sys
sys.dont_write_bytecode = True
import hashlib
from pathlib import Path
import requests
import torch
from torch.nn import functional as F
import numpy as np
from train_x4 import get_pair, metrics, MAN, read_csv, write_rows, require

OUT = Path(__file__).resolve().parents[1]/"runs"/"x4"/"analysis"/"reference"
WEIGHTS = {
    "RLFN":("team04_rlfn.pth","https://raw.githubusercontent.com/ofsoundof/NTIRE2022_ESR/main/model_zoo/team04_rlfn.pth",
            "ca81b7757708ce749ac3766589690db6c2729961d026c0137e7659924ec36622"),
    "IMDN":("IMDN_x4.pth","https://raw.githubusercontent.com/Zheng222/IMDN/master/checkpoints/IMDN_x4.pth",
            "e660c38221147217a136debeb99eb304d62d9c0f73ac421ed66281b619719714"),
    "PLKSR-tiny":("PLKSR_tiny_X4_DIV2K.pth",
                  "https://drive.usercontent.google.com/download?id=1d8d_6TF0SrEMiX1jrnLqKnPdKjDJahOK&export=download&confirm=t",
                  "5dd06179ca2190439577348409f181c61dc9fd6c46c08500b2fab2eddd56300a")
}


def load(name,device):
    filename,url,sha = WEIGHTS[name]
    p = OUT/filename
    if not p.exists():
        response = requests.get(url,timeout=35)
        response.raise_for_status()
        require(hashlib.sha256(response.content).hexdigest()==sha,filename)
        p.write_bytes(response.content)
    require(hashlib.sha256(p.read_bytes()).hexdigest()==sha,filename)
    data = torch.load(p,map_location="cpu",weights_only=True)
    if name=="PLKSR-tiny":
        data=data["params"]
    return {key.removeprefix("module."):v.to(device) for key,v in data.items()}


def infer(name,weights,lr):
    used = set()
    def conv(tag,x,stride=1):
        a,b = tag+".weight",tag+".bias"
        used.update((a,b))
        kernel = weights[a]
        return F.conv2d(x,kernel,weights[b],stride=stride,padding=kernel.shape[-1]//2 if stride==1 else 0)
    if name=="RLFN":
        initial=conv("fea_conv",lr*255.)
        x=initial
        for i in range(1,5):
            prefix=f"B{i}."
            v=x
            for stage in (1,2,3):
                v=F.leaky_relu(conv(prefix+f"c{stage}_r",v),.05)
            features=conv(prefix+"c5",x+v)
            esa=prefix+"esa.conv"
            reduced=conv(esa+"1",features)
            pool=F.max_pool2d(conv(esa+"2",reduced,2),7,3)
            large=F.interpolate(conv(esa+"3",pool),features.shape[2:],mode="bilinear",align_corners=False)
            x=features*conv(esa+"4",large+conv(esa+"_f",reduced)).sigmoid()
        feat=conv("upsampler.0",initial+conv("LR_conv",x))/255.
    elif name=="IMDN":
        initial = conv("fea_conv",lr)
        x = initial
        blocks = []
        for block in range(1,7):
            b = f"IMDB{block}."
            residual, parts = x,[]
            for stage in (1,2,3):
                z = F.leaky_relu(conv(b+f"c{stage}",x),.05)
                parts.append(z[:,:16])
                x = z[:,16:]
            parts.append(conv(b+"c4",x))
            u = torch.cat(parts,1)
            def avg(v):
                return v.sum(3,keepdim=True).sum(2,keepdim=True)/(v.shape[-2]*v.shape[-1])
            y = F.adaptive_avg_pool2d(u,1)+avg((u-avg(u)).square()).sqrt()
            att = conv(b+"cca.conv_du.2",F.relu(conv(b+"cca.conv_du.0",y))).sigmoid()
            x = residual+conv(b+"c5",u*att)
            blocks.append(x)
        x = F.leaky_relu(conv("c.0",torch.cat(blocks,1)),.05)
        feat = conv("upsampler.0",initial+conv("LR_conv",x))
    else:
        x = conv("feats.0",lr)
        for i in range(1,13):
            b = f"feats.{i}."
            z = conv(b+"channe_mixer.2",F.gelu(conv(b+"channe_mixer.0",x)))
            u = torch.cat([conv(b+"lk.conv",z[:,:16]),z[:,16:]],1)
            x = x+conv(b+"refine",u)
        feat = conv("feats.13",x)+lr.repeat_interleave(16,dim=1)
    require(used==set(weights),name)
    return F.pixel_shuffle(feat,4)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    rows = read_csv(MAN/"valid_x4.csv")
    require([r["id"] for r in rows]==[f"{i:04d}" for i in range(801,901)],"IDs")
    require(all(r["dataset"]=="DIV2K" and r["split"]=="valid" and r["scale"]=="4" and
                all(r[k].startswith("valid/DIV2K/") for k in ("hr","lr")) for r in rows),"split")
    weights = {n:load(n,device) for n in WEIGHTS}
    scores = {n:[] for n in weights}
    def tensor(a):
        return torch.from_numpy(a.copy()).to(device).permute(2,0,1)[None].float()
    for i,r in enumerate(rows,1):
        a,b = get_pair(r,False)
        lr,gt = tensor(a)/255,tensor(b)
        for n,w in weights.items():
            sr = infer(n,w,lr).clamp(0,1).mul(255).round()
            require(sr.shape==gt.shape,"size")
            scores[n].append(metrics(gt,sr))
        if i%20==0:
            print(i,flush=True)
    summary = []
    for n,results in scores.items():
        v=torch.stack(results).cpu().numpy().astype(float)
        require(np.isfinite(v).all(),n)
        write_rows(OUT/(n+".csv"),[dict(id=r["id"],psnr=p,ssim=s) for r,(p,s) in zip(rows,v)])
        summary.append(dict(model=n,params=sum(t.numel() for t in weights[n].values()),n=len(v),
                            psnr=v[:,0].mean(),ssim=v[:,1].mean(),sha256=WEIGHTS[n][2],url=WEIGHTS[n][1],
                            device=device,torch=torch.__version__))
        print(summary[-1],flush=True)
    write_rows(OUT/"summary.csv",summary)


if __name__=="__main__":
    main()
