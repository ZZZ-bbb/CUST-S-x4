"""X4, image-disjoint, frozen DINOv2 vs texture routing. Run after dino_sample.py."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="2"
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from scipy.cluster.vq import kmeans2,vq
import torch
from audit_bicubic import resize, luminance
from dino_sample import PILOT
from sr_data import decode

OUT=Path(__file__).resolve().parents[1]/"reports"/"dino"
OUT.mkdir(parents=True,exist_ok=True)
TRAIN=32
TOTAL=48
N=168
G=N//14
B=G*G
K=6
SEEDS=(11,23,47)
NS=TRAIN*B
NV=TOTAL-TRAIN
RIDGE=1.e-6
VMASK=np.ones((N*4,N*4),bool)
VMASK[:4]=VMASK[-4:]=False
VMASK[:,:4]=VMASK[:,-4:]=False


def patchify(a, side):
    return a.reshape(G,side,G,side,-1).transpose(0,2,1,3,4).reshape(B,side*side,-1)


def examples(idx):
    hr=decode((PILOT/f"{idx:04d}.png").read_bytes())
    a,b=[(s-4*N)//2 for s in hr.shape[:2]]
    assert min(a,b)>=0
    hr=hr[a:a+4*N,b:b+4*N]
    lr=resize(hr,N,N)
    y=luminance(lr)/255.
    gt=luminance(hr)/255.
    dx,dy=np.gradient(y)
    lap=cv2.Laplacian(y,cv2.CV_64F)
    def avg(x):return patchify(x,14).mean(1).ravel()
    xx,yy,xy=avg(dx*dx),avg(dy*dy),avg(dx*dy)
    mag=xx+yy+1.e-7
    amp=np.stack([patchify(y,14).std(1).ravel(),np.sqrt(mag),np.sqrt(avg(lap*lap)),
                  np.sqrt(avg((y-cv2.GaussianBlur(y,(7,7),1.5))**2))],1)
    tex=np.column_stack([np.log(amp+1.e-4),(xx-yy)/mag,2*xy/mag])
    window=np.lib.stride_tricks.sliding_window_view(np.pad(y,2,"symmetric"),(5,5))
    design=window.reshape(N,N,25)-y[:,:,None]
    design=np.delete(design,12,axis=2)
    response=gt.reshape(N,4,N,4).transpose(0,2,1,3).reshape(N,N,16)-y[:,:,None]
    z=patchify(np.concatenate([design,response],axis=2),14)
    gram=z.transpose(0,2,1)@z
    return lr,tex,gram,gt


def dino(lr):
    from transformers import Dinov2Model
    net=Dinov2Model.from_pretrained("facebook/dinov2-small",local_files_only=True).eval()
    dev="cuda" if torch.cuda.is_available() else "cpu"
    net=net.to(dev)
    x=torch.tensor(lr,dtype=torch.float32).permute(0,3,1,2)/255.
    x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        h=torch.cat([net(s.to(dev)).last_hidden_state[:,1:].cpu() for s in x.split(6)])
        assert h.shape==(TOTAL,B,384)
        return torch.nn.functional.normalize(h,dim=-1).reshape(-1,384).numpy().astype("float64")


def fit(grams):
    a=grams.sum(0)
    return np.linalg.solve(a[:24,:24]+RIDGE*len(grams)*196*np.eye(24),a[:24,24:])


def predict_errors(bank, lr, gt):
    errors=[]
    for im,ref in zip(lr,gt):
        y=luminance(im)/255.
        w=np.lib.stride_tricks.sliding_window_view(np.pad(y,2,"symmetric"),(5,5))
        X=np.delete(w.reshape(N*N,25)-y.reshape(-1,1),12,axis=1)
        est=(X@bank)+y.reshape(-1,1)
        est=est.reshape(len(bank),N,N,4,4).transpose(0,1,3,2,4).reshape(len(bank),4*N,4*N)
        e=((ref-est.clip(0,1))**2)*VMASK
        errors.append(e.reshape(len(bank),G,56,G,56).sum((2,4)).reshape(len(bank),B).T)
    return np.stack(errors)


def psnr(e):
    return -10*np.log10(e.sum(1)/VMASK.sum())


def gather(e,labels):
    return np.take_along_axis(e,labels.reshape(NV,B,1),axis=2).squeeze(-1)


def interval(values):
    rng=np.random.default_rng(447)
    reps=values[rng.integers(0,NV,(10000,NV))].mean(axis=1)
    return np.percentile(reps,[2.5,97.5])


def write(filename,rows):
    with (OUT/filename).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with ThreadPoolExecutor(4) as pool:
        bundle=list(pool.map(examples,range(1,TOTAL+1)))
    lr,tex,cov,gt=[np.stack(batch) for batch in zip(*bundle)]
    cov=cov.reshape(-1,40,40)
    sem=dino(lr)
    print("LR features",sem.shape,flush=True)
    tex=tex.reshape(-1,6)
    tex=(tex-tex[:NS].mean(0))/tex[:NS].std(0)/np.sqrt(6)
    sem=sem-sem[:NS].mean(0)
    sem=sem/np.sqrt((sem[:NS]**2).sum(1).mean())
    features={"DINOv2":sem,"texture":tex,"joint":np.column_stack([sem,tex])}
    images=lr[TRAIN:]
    refs=gt[TRAIN:]
    base=predict_errors(fit(cov[:NS])[None],images,refs).squeeze(-1)
    base_db=psnr(base)
    print("global",base_db.mean(),flush=True)
    rows=[]
    bycluster=[]
    detail={"lr":images,"base":base}
    bymethod={}
    summary=[]
    for name,feat in features.items():
        runs=[]
        for seed in SEEDS:
            centers,_=kmeans2(feat[:NS],K,minit="++",iter=35,seed=seed,missing="raise")
            labels=vq(feat[:NS],centers)[0]
            val=vq(feat[NS:],centers)[0].reshape(NV,B)
            bank=np.stack([fit(cov[:NS][labels==j]) for j in range(K)])
            e=predict_errors(bank,images,refs)
            act=gather(e,val)
            # Exact conditional expected SSE of random within-image reassignment.
            shares=np.eye(K)[val].mean(1)
            rand=(e*shares[:,None,:]).sum(-1)
            oracle=e.min(-1)
            a,r,o=psnr(act),psnr(rand),psnr(oracle)
            runs.append(np.stack([a,r,o],axis=1))
            if seed==SEEDS[0]:
                detail[name+"_ids"]=val
                detail[name+"_sse"]=act
                detail[name+"_all"]=e
            for j in range(K):
                sel=val==j
                bycluster.append(dict(mode=name,seed=seed,cluster=j,fit_blocks=int((labels==j).sum()),
                                      holdout_blocks=int(sel.sum()),images_present=int(sel.any(axis=1).sum()),
                                      global_sse=base[sel].sum(),assigned_sse=act[sel].sum(),
                                      saved_sse=(base[sel]-act[sel]).sum()))
            for i in range(NV):
                rows.append(dict(source_id=f"{TRAIN+i+1:04}",mode=name,seed=seed,global_db=base_db[i],
                                 routed_db=a[i],gain_db=a[i]-base_db[i],permuted_expected_mse_db=r[i],
                                 oracle_db=o[i]))
        a,r,o=np.mean(runs,axis=0).T
        bymethod[name]=a
        low,high=interval(a-base_db)
        summary.append(dict(mode=name,global_db=base_db.mean(),routed_db=a.mean(),gain_db=(a-base_db).mean(),
                            low95=low,high95=high,better_images=int((a>base_db).sum()),
                            shuffle_db=r.mean(),oracle_db=o.mean()))
        print(summary[-1],flush=True)
    for mode in ("DINOv2","joint"):
        delta=bymethod[mode]-bymethod["texture"]
        print(mode,"minus texture",delta.mean(),interval(delta),flush=True)
    write("per_image.csv",rows)
    write("per_cluster.csv",bycluster)
    write("summary.csv",summary)
    np.savez_compressed(OUT/"blocks.npz",**detail)


if __name__=="__main__":
    main()
