"""Frozen CUST-Small x4 calibration on DIV2K. Run --extract, --fit, --evaluate.

Fit and evaluation use cached LR-only labels. --restore INPUT.png uses local
encoders and training-fitted prototypes to compute a fresh map in memory.
"""
import os
import sys
sys.dont_write_bytecode=True
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse
import hashlib
import time
from pathlib import Path
import json
import cv2
import torch
import numpy as np
from torch.nn import functional as F

from x4_cust_ref import CUSTNet
from train_x4 import ROOT, MAN, get_rows, get_pair, metrics, require, digest, read_csv, write_rows, atomic_json

OUT=ROOT.parent/"runs"/"x4"/"analysis"/"cust_dino"
CACHE=OUT/"samples"
REF=OUT.parent/"reference"
MODEL=REF/"cust_small_x4.pth"
SHA="0c7f4fe58b6819e2f1e23b8af293d2bde734f9e7327ec6bf5739f16b41cfab29"
ROUTES=ROOT/"routes_x4"
MODES=("texture12","joint12","v3joint12")
N=2048
SEED=2304
K=12
RIDGE=.01
LIMIT=2.0  # maximum absolute correction per RGB value on the 0..255 scale
MAX_GIB=6.25
SIGNATURE=f"{SHA}_ema_pre_upconv1_n{N}_seed{SEED}_v1"


def setup_cuda():
    torch.cuda.set_per_process_memory_fraction(MAX_GIB*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    print("CUDA allocator limit GiB",MAX_GIB,flush=True)


def network():
    require(digest(MODEL)==SHA,"CUST checkpoint checksum")
    state=torch.load(MODEL,map_location="cpu",weights_only=True)
    net=CUSTNet(dim=30,upscaling_factor=4,patch_size=[12,14,16,18]*2,window_size=8,group_size=10)
    net.load_state_dict(state["params_ema"],strict=True)
    require(sum(p.numel() for p in net.parameters())==309213,"unexpected CUST")
    return net.requires_grad_(False).eval().cuda()


def predict(net,lr):
    pre=[]
    hook=net.upconv1.register_forward_pre_hook(lambda _,args:pre.append(args[0]))
    try:
        sr=net(lr)
    finally:
        hook.remove()
    require(len(pre)==1 and pre[0].shape[1]==30,"unexpected features")
    return sr,pre[0]


def tensor(rgb):
    return torch.from_numpy(rgb.copy()).cuda().permute(2,0,1)[None].float()


def draw(row):
    h,w=int(row["lr_height"]),int(row["lr_width"])
    rng=np.random.default_rng([SEED,int(row["id"])])
    loc=rng.choice((h-2)*(w-2),N,replace=False)
    return ((loc//(w-2)+1)*w+(loc%(w-2)+1)).astype(np.int64)


def load_sample(row):
    p=CACHE/(row["id"]+".npz")
    with np.load(p,allow_pickle=False) as z:
        require(str(z["signature"])==SIGNATURE and str(z["lr"])==row["lr_sha256"]
                and str(z["hr"])==row["hr_sha256"],p)
        idx,x,y=z["idx"],z["x"],z["y"]
    require(np.array_equal(idx,draw(row)) and x.shape==(N,30) and y.shape==(N,48),p)
    require(np.isfinite(x).all() and np.isfinite(y).all(),p)
    return idx,x,y


@torch.inference_mode()
def extract():
    setup_cuda()
    CACHE.mkdir(exist_ok=True,parents=True)
    net=network()
    rows,_=get_rows(False)
    start=time.monotonic()
    for i,row in enumerate(rows,1):
        path=CACHE/(row["id"]+".npz")
        if path.exists():
            load_sample(row)
            continue
        lr,gt=get_pair(row,False)
        sr,z=predict(net,tensor(lr)/255.)
        coords=draw(row)
        idx=torch.as_tensor(coords,device="cuda")
        x=z.flatten(2)[0].T.index_select(0,idx)
        residual=F.pixel_unshuffle(tensor(gt)-255.*sr,4)
        y=residual.flatten(2)[0].T.index_select(0,idx)
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f,signature=SIGNATURE,lr=row["lr_sha256"],hr=row["hr_sha256"],idx=coords,
                     x=x.cpu().numpy(),y=y.cpu().numpy())
        tmp.replace(path)
        del z,sr,residual,x,y
        if torch.cuda.memory_reserved()>5*2**30:
            torch.cuda.empty_cache()
        if i==1 or i%20==0:
            print(time.strftime("%H:%M:%S"),i,"/ 800",round(time.monotonic()-start,1),"s",
                  "peak reserved GiB",round(torch.cuda.max_memory_reserved()/2**30,3),flush=True)
    atomic_json(OUT/"extraction.json",dict(signature=SIGNATURE,n_images=len(rows),n_samples=N*len(rows),
                manifest_sha256=digest(MAN/"train_x4.csv"),peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved()))
    print("TRAIN FEATURES READY",flush=True)


ALL=("frozen","global","dense",*MODES)


def route(row,name):
    labels=np.load(ROUTES/name/(row["id"]+".npy"),allow_pickle=False)
    h,w=int(row["lr_height"]),int(row["lr_width"])
    require(labels.shape==(h,w) and labels.dtype==np.uint8 and labels.max()<K,name)
    grid=labels[::14,::14]
    require(np.array_equal(grid.repeat(14,0).repeat(14,1)[:h,:w],labels),row["id"])
    return labels


def solve(G,B):
    # Last feature is the intercept. G[-1,-1] is the number of samples.
    n=G[-1,-1]
    require(n>0,"empty expert")
    return np.linalg.solve(G+RIDGE*n*np.eye(len(G)),B)


def nonlinear(z,projection):
    return F.gelu(z@projection)


def moments(X,Y,index=None,dense=None):
    width=31 if dense is None else 372
    g=np.zeros((width,width))
    b=np.zeros((width,48))
    n=len(X) if index is None else len(index)
    for i in range(0,n,8192):
        sel=slice(i,i+8192) if index is None else index[i:i+8192]
        x=X[sel]
        if dense is not None:
            x=nonlinear(torch.from_numpy(x),dense).numpy()
        a=np.ones((len(x),width),dtype=np.float64)
        a[:,:-1]=x
        g+=a.T@a
        b+=a.T@Y[sel].astype(np.float64)
    return g,b


def fit():
    torch.set_num_threads(1)
    start=time.monotonic()
    meta=json.loads((OUT/"extraction.json").read_text())
    require(meta["signature"]==SIGNATURE and meta["manifest_sha256"]==digest(MAN/"train_x4.csv"),"cache")
    rows,_=get_rows(False)
    size=len(rows)*N
    X=np.empty((size,30),np.float32)
    Y=np.empty((size,48),np.float32)
    classes={name:np.empty(size,dtype=np.uint8) for name in MODES}
    info=json.loads((ROUTES/"inputs.json").read_text())
    sig={name:hashlib.sha256() for name in MODES}
    prototypes={}
    for name in MODES:
        file=ROUTES/(name+".npz")
        prototypes[name]=digest(file)
        with np.load(file,allow_pickle=False) as cfg:
            require(int(cfg["train_images"])==800 and int(cfg["k"])==K and int(cfg["side"])==14,name)
    for i,r in enumerate(rows):
        require(r["id"]==info[i]["id"] and r["lr_sha256"]==info[i]["sha256"],r["id"])
        s=slice(i*N,(i+1)*N)
        idx,x,y=load_sample(r)
        X[s],Y[s]=x,y
        for name in MODES:
            lab=route(r,name)
            sig[name].update(lab.tobytes())
            classes[name][s]=lab.ravel()[idx]
        if (i+1)%200==0:
            print("train maps",i+1,flush=True)
    mu=X.mean(0,dtype=np.float64).astype(np.float32)
    sd=X.std(0,dtype=np.float64).clip(1e-6).astype(np.float32)
    X-=mu
    X/=sd
    # A fixed projection (not optimized) supplies a dense equal-budget control.
    P=np.random.default_rng(SEED).normal(0,30**-.5,size=(30,371)).astype(np.float32)
    params=dict(mu=mu,sd=sd,projection=P,signature=SIGNATURE,limit=LIMIT,ridge=RIDGE)
    counts={}
    for name in MODES:
        counts[name]=np.bincount(classes[name],minlength=K).tolist()
        require(sum(counts[name])==size and min(counts[name])>0,name)
        weights=[solve(*moments(X,Y,np.flatnonzero(classes[name]==j))) for j in range(K)]
        params[name]=np.stack(weights).astype("f")
        print(name,counts[name],flush=True)
    params["global"]=solve(*moments(X,Y)).astype("f")
    g,b=moments(X,Y,dense=torch.from_numpy(P))
    # Standardize the nonlinear features using only training moments. Fold
    # this affine standardization into the saved output matrix after fitting.
    mean=g[:-1,-1]/size
    scale=np.sqrt(np.maximum(np.diag(g)[:-1]/size-mean**2,1e-12))
    T=np.diag(np.r_[1/scale,1.])
    T[-1,:-1]=-mean/scale
    params["dense"]=(T@solve(T.T@g@T,T.T@b)).astype("f")
    for mode in ALL[1:]:
        require(np.isfinite(params[mode]).all(),mode)
    tmp=OUT/"heads.tmp"
    with tmp.open("wb") as f:
        np.savez(f,**params)
    tmp.replace(OUT/"heads.npz")
    fit_info=dict(signature=SIGNATURE,head_sha256=digest(OUT/"heads.npz"),source_sha256=SHA,
                  n=size,seed=SEED,n_per_image=N,limit=LIMIT,ridge=RIDGE,counts=counts,projection_shape=list(P.shape),
                  train_sha256=meta["manifest_sha256"],prototype_sha256=prototypes,
                  train_label_sha256={name:h.hexdigest() for name,h in sig.items()},
                  seconds=time.monotonic()-start,learned={m:params[m].size for m in ALL[1:]})
    atomic_json(OUT/"fit.json",fit_info)
    print("fit ready",fit_info["seconds"],flush=True)


def load_heads():
    cfg=json.loads((OUT/"fit.json").read_text())
    require(cfg["signature"]==SIGNATURE and cfg["ridge"]==RIDGE and cfg["limit"]==LIMIT,"experiment changed")
    require(cfg["head_sha256"]==digest(OUT/"heads.npz"),"wrong coefficients")
    with np.load(OUT/"heads.npz",allow_pickle=False) as data:
        return {k:torch.from_numpy(data[k]).cuda() for k in ("mu","sd","projection",*ALL[1:])}


def calibrate(sr,feat,head,mode,labels=None):
    if mode=="frozen":
        return sr
    _,_,h,w=feat.shape
    z=(feat[0].flatten(1).T-head["mu"])/head["sd"]
    weight=head[mode]
    if mode in MODES:
        require(labels is not None and labels.shape==(h,w),mode)
        ids=torch.from_numpy(labels.ravel()).to(device=z.device,dtype=torch.long)
        out=torch.empty((h*w,48),device=z.device)
        for j in range(K):
            idx=torch.where(ids==j)[0]
            out.index_copy_(0,idx,z.index_select(0,idx)@weight[j,:-1]+weight[j,-1])
    else:
        if mode=="dense":
            z=nonlinear(z,head["projection"])
        out=z@weight[:-1]+weight[-1]
    correction=F.pixel_shuffle(out.clamp(-LIMIT,LIMIT).T.reshape(1,48,h,w),4)
    return sr+correction/255.


def report(scores,details):
    counts={"frozen":0,"global":1488,"dense":17856,**{m:17856 for m in MODES}}
    rows=[]
    for name,vals in scores.items():
        rows.append(dict(mode=name,n=len(vals),params_head=counts[name],
                         params_sr=309213+counts[name],psnr=vals[:,0].mean(),ssim=vals[:,1].mean(),
                         delta_psnr=(vals[:,0]-scores["frozen"][:,0]).mean(),
                         delta_ssim=(vals[:,1]-scores["frozen"][:,1]).mean()))
    write_rows(OUT/"summary.csv",rows)
    write_rows(OUT/"per_image.csv",details)
    boot=np.random.default_rng(42026).integers(0,len(scores["frozen"]),(10000,len(scores["frozen"])))
    comparisons=[]
    for a,b in [(m,"frozen") for m in ALL[1:]]+[("v3joint12",m) for m in ("joint12","texture12","dense","global")]:
        diff=scores[a]-scores[b]
        lo,hi=np.percentile(diff[boot].mean(1),[2.5,97.5],axis=0)
        r=dict(method=a,reference=b)
        for i,k in enumerate(("psnr","ssim")):
            r[k+"_delta"]=diff[:,i].mean()
            r[k+"_lo"]=lo[i]
            r[k+"_hi"]=hi[i]
            r[k+"_better"]=int((diff[:,i]>0).sum())
        comparisons.append(r)
    write_rows(OUT/"paired.csv",comparisons)
    print(rows,flush=True)


def route_new(rgb,mode):
    """Route a new LR image using the same frozen centers, entirely offline."""
    cfg=json.loads((OUT/"fit.json").read_text())
    proto=ROUTES/(mode+".npz")
    require(digest(proto)==cfg["prototype_sha256"][mode],"prototype no longer matches fitted head")
    if mode=="v3joint12":
        import x4_v3_routes as routes
        require(routes.WEIGHTS.is_file(),"DINOv3-S/16 weights required locally")
        net=routes.load_model("cuda")
        labels=routes.route_rgb(rgb,proto,net,"cuda")
    else:
        import x4_routes as routes
        net=routes.load_model("cuda") if mode=="joint12" else None
        labels=routes.route_rgb(rgb,proto,net)
    del net
    torch.cuda.empty_cache()
    return labels


@torch.inference_mode()
def restore_rgb(rgb,mode="v3joint12"):
    """Return a uint8 RGB array at 4x. Processing is full-frame, without tiling."""
    require(mode in ALL and rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3,"expected RGB8")
    h,w=rgb.shape[:2]
    if min(h,w)<41:
        rgb=np.pad(rgb,((0,max(0,80-h)),(0,max(0,80-w)),(0,0)),mode="reflect")
    lab=route_new(rgb,mode) if mode in MODES else None
    heads=load_heads() if mode!="frozen" else None
    net=network()
    sr,z=predict(net,tensor(rgb)/255.)
    pred=calibrate(sr,z,heads,mode,lab).clamp(0,1).mul(255.).round()
    return pred[0,:,:h*4,:w*4].permute(1,2,0).byte().cpu().numpy(),lab


def restore(path,mode):
    setup_cuda()
    start=time.monotonic()
    bgr=cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
    require(bgr is not None,"image read failed")
    sr,lab=restore_rgb(bgr[:,:,::-1].copy(),mode)
    basename=digest(path)[:16]+"_"+mode
    out=OUT/"examples"
    out.mkdir(exist_ok=True,parents=True)
    ok,data=cv2.imencode(".png",sr[:,:,::-1])
    require(ok,"output encoding failed")
    dest=out/(basename+".png")
    dest.write_bytes(data.tobytes())
    sha=hashlib.sha256(lab.tobytes()).hexdigest() if lab is not None else "-"
    atomic_json(dest.with_suffix(".json"),dict(input_sha256=digest(path),output_sha256=digest(dest),
        mode=mode,shape=list(sr.shape),label_sha256=sha,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-start))
    print(dest, "RGB",sr.shape,"label hash",sha,"peak reserved GiB",
          round(torch.cuda.max_memory_reserved()/2**30,3))


def verify_restore():
    # This step follows standalone inference. No HR image is read by restore().
    from audit_bicubic import scores
    _,valid=get_rows(False)
    row=valid[0]
    path=OUT/"examples"/(row["lr_sha256"][:16]+"_v3joint12.png")
    stored=json.loads(path.with_suffix(".json").read_text())
    require(stored["input_sha256"]==row["lr_sha256"] and stored["output_sha256"]==digest(path),path)
    require(stored["label_sha256"]==hashlib.sha256(route(row,"v3joint12").tobytes()).hexdigest(),"fresh labels differ")
    sr=cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
    _,gt=get_pair(row,False)
    require(gt.shape==sr.shape,"unexpected result shape")
    expected=next(r for r in read_csv(OUT/"per_image.csv") if r["id"]==row["id"] and r["mode"]=="v3joint12")
    cpu=np.array(scores(gt,sr,4))
    gpu=np.array([float(expected["psnr"]),float(expected["ssim"])])
    dif=np.abs(cpu-gpu)
    require(dif[0]<1.e-4 and dif[1]<1.e-4,dif)
    data=dict(image=row["id"],labels_match=True,fresh_cpu=cpu.tolist(),cached_gpu=gpu.tolist(),
              abs_dif=dif.tolist(),example=path.relative_to(OUT).as_posix(),**stored)
    atomic_json(OUT/"restore_check.json",data)
    print(data)
    write_report(data)


def write_report(smoke):
    def metadata(name):
        return json.loads((OUT/(name+".json")).read_text())
    raw,fit_meta,ev=map(metadata,("extraction","fit","eval"))
    results=read_csv(OUT/"summary.csv")
    paired=read_csv(OUT/"paired.csv")
    names={"frozen":"原版 EMA","global":"单一线性头","dense":"稠密随机特征",
           "texture12":"纹理 12 簇","joint12":"DINOv2 + 纹理","v3joint12":"DINOv3 + 纹理"}
    def paired_line(r):
        values = [float(r[key]) for key in ("psnr_delta","psnr_lo","psnr_hi","ssim_delta","ssim_lo","ssim_hi")]
        d,l,h,s,a,b=values
        return (f"| {names[r['method']]} | {names[r['reference']]} | {d:+.6f} | [{l:+.6f}, {h:+.6f}] | "
                f"{r['psnr_better']} | {s:+.7f} | [{a:+.7f}, {b:+.7f}] |")
    def direction(r):
        if float(r["psnr_lo"])>0:
            return "区间在零以上"
        if float(r["psnr_hi"])<0:
            return "区间在零以下"
        return "区间包含零"
    v3=[r for r in paired if r["method"]=="v3joint12"]
    lines=["# 冻结 CUST-Small ×4 后的残差校正","",
           "在 100 张 DIV2K 验证图上，比较同样大小、相同拟合流程的校正头，考察路由特征的贡献。"
           "原版为公开 CUST-Small 的 EMA 权重，所有校正方案共用该主干。",""]
    by_ref={r["reference"]:r for r in v3}
    if (float(by_ref["frozen"]["psnr_hi"])<0 and float(by_ref["joint12"]["psnr_lo"])>0 and
            float(by_ref["texture12"]["psnr_lo"])<=0<=float(by_ref["texture12"]["psnr_hi"])):
        lines += ["**若以 PSNR 为目标，建议保留原版 EMA。** DINOv3 相对 DINOv2 的提升很小，"
                  "两者都低于原版。与只用纹理的分区相比，本次结果也无法确认 DINOv3 带来额外增益。"
                  "此结论限于冻结主干、只拟合线性校正头的实验。",""]
    for r in v3:
        lines.append(f"- 与「{names[r['reference']]}」相比，DINOv3 + 纹理的平均 Y-PSNR 差为 "
                     f"{float(r['psnr_delta']):+.6f} dB，95% 配对{direction(r)}。")
    lines+=["","## 验证结果","",
            "| 方法 | 拟合系数 | 超分主干与拟合系数 | Y-PSNR（dB） | Y-SSIM | 对原版 ΔPSNR（dB） | 对原版 ΔSSIM |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {names[r['mode']]} | {int(r['params_head']):,} | {int(r['params_sr']):,} | "
                     f"{float(r['psnr']):.6f} | {float(r['ssim']):.7f} | {float(r['delta_psnr']):+.6f} | "
                     f"{float(r['delta_ssim']):+.7f} |")
    lines+=["","参数列只计超分网络和拟合系数。DINO 组还要运行外部冻结编码器及聚类匹配。"
            "稠密组另有 11,130 个固定投影元素。相同拟合系数数量不保证相同端到端成本。","",
            "| 方法 | 对照 | ΔPSNR（dB） | 95% 区间 | PSNR 胜图数 / 100 | ΔSSIM | 95% 区间 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    lines.extend(paired_line(r) for r in paired)
    lines+=["",
        "差值为方法减对照。固定训练数据及随机种子，在同一组 100 张图上按图有放回配对抽样 10,000 次，"
        "种子 42026，取 2.5% 与 97.5% 分位。区间未经多重比较校正，也不覆盖训练种子波动。"
        "这些结果仅描述当前验证集和本次固定主干实验。","",
        "## 训练与复核","",
        "1. 仅取 [DIV2K ×4 训练集](../../../../datasets/manifests/train_x4.csv) 0001–0800。"
        "冻结 CUST-Small 的 309,213 个参数，在首个上采样卷积前读取 30 维特征。"
        f"固定种子 {SEED} 和图像编号，每张从去除最外圈后的 LR 网格无放回抽 {N:,} 点，"
        f"合计 {fit_meta['n']:,} 点。预测目标是每点对应的 4×4×3 个 HR 真值减去原始浮点输出，使用 0–255 尺度。",
        "2. 三个分区方案分别使用纹理、DINOv2 + 纹理、DINOv3 + 纹理。三者使用相同的 14×14 LR 网格和相同训练点。"
        "DINOv3-S/16 在反射补边后按 16/14 重采样，纹理取自原始 LR。训练图拟合的聚类中心在验证时冻结。"
        "DINOv2 与 DINOv3 之间同时存在编码器和输入重采样的区别。",
        "3. 训练特征按通道标准化，每个簇拟合一个带偏置的 30→48 线性映射，硬路由。"
        "全局头使用相同原始特征。稠密对照采用固定高斯投影和 GELU 生成 371 个训练集标准化特征，加 1 个常数项。"
        f"每个头最小化样本平均残差平方和加 {RIDGE} 倍系数平方和，含截距。"
        f"每个通道的校正上限为 ±{LIMIT:g} 个灰度级，预设固定，不用验证图调节。"
        "分区头与稠密头各拟合 17,856 个系数。主干未微调，原始检查点保留。",
        "4. [DIV2K 验证集](../../../../datasets/manifests/valid_x4.csv) 0801–0900 整图前向。"
        "按 8 位 RGB 量化后四边去除 4 像素，使用 [train_x4.metrics](../../../../tools/train_x4.py) 的 Y 通道指标。"
        f"复测原版与既有 EMA 逐图结果最大差为 {ev['ema_replay_maxdiff'][0]:.8g} dB 和 {ev['ema_replay_maxdiff'][1]:.8g}。"
        "未读取五套测试图片。","",
        "## 单张部署检查","",
        f"使用验证 LR 0801 重新提取 DINOv3 特征生成路由，标签与缓存逐像素一致。"
        f"[落盘输出]({smoke['example']}) 经 CPU 复算与 GPU 配对结果之差为 "
        f"{smoke['abs_dif'][0]:.8g} dB、{smoke['abs_dif'][1]:.8g} SSIM。"
        "真值仅供事后核验，恢复命令只输入 LR 图。","",
        "| 阶段 | PyTorch 分配峰值（GiB） | PyTorch 预留峰值（GiB） |","|---|---:|---:|"]
    for tag,r in (("训练特征采集",raw),("全量验证",ev),("单图在线路由与超分",smoke)):
        lines.append(f"| {tag} | {r['peak_allocated']/2**30:.3f} | {r['peak_reserved']/2**30:.3f} |")
    lines+=["","显存数值为当前进程的 PyTorch 统计，不包括 CUDA 上下文和其他进程。系数拟合在 CPU 上完成。","",
        "## 复现及调用","",
        "在项目根目录运行。前两条命令复用已拟合的 [残差头](heads.npz) 和 [CUST-Small 权重](../reference/cust_small_x4.pth)。"
        "第一条使用 DINOv3，第二条关闭全部校正。输出保存在本目录的 examples 子目录。","",
        "```powershell",
        "py -3.11 -B tools/x4_cust_dino.py --restore datasets/valid/DIV2K/LR_bicubic/X4/0801x4.png --head v3joint12",
        "py -3.11 -B tools/x4_cust_dino.py --restore datasets/valid/DIV2K/LR_bicubic/X4/0801x4.png --head frozen",
        "```","",
        "重新生成时依次执行 `--extract`、`--fit`、`--evaluate`，再运行上方首条命令和 `--verify-restore`。"
        "完整过程使用 [脚本](../../../../tools/x4_cust_dino.py)、[DINOv3 路由](../../../../tools/x4_v3_routes.py) 和本地编码器。"
        "部署依赖与训练一致的原型，模型使用和分发需满足 [DINOv3 许可](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)。"
        "发表使用该模型的研究结果时请注明 DINOv3。","",
        "[汇总](summary.csv) · [逐图指标](per_image.csv) · [配对差异](paired.csv) · [拟合记录](fit.json) · "
        "[验证记录](eval.json) · [单图验证](restore_check.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


@torch.inference_mode()
def evaluate():
    setup_cuda()
    start=time.monotonic()
    net=network()
    head=load_heads()
    cfg=json.loads((OUT/"fit.json").read_text())
    _,rows=get_rows(False)
    sig={m:hashlib.sha256() for m in MODES}
    for m in MODES:
        require(digest(ROUTES/(m+".npz"))==cfg["prototype_sha256"][m],m)
    ref=read_csv(REF/"CUST-Small_params_ema.csv")
    require([x["id"] for x in ref]==[r["id"] for r in rows],"wrong baseline")
    records=json.loads((ROUTES/"inputs.json").read_text())
    values={m:[] for m in ALL}
    for i,r in enumerate(rows,1):
        require(records[799+i]["sha256"]==r["lr_sha256"],r["id"])
        lr,gt=get_pair(r,False)
        sr,feat=predict(net,tensor(lr)/255.)
        truth=tensor(gt)
        for name in ALL:
            lab=None
            if name in MODES:
                lab=route(r,name)
                sig[name].update(lab.tobytes())
            pred=calibrate(sr,feat,head,name,lab).clamp(0,1).mul(255.).round()
            values[name].append(metrics(truth,pred))
            del pred
        del sr,feat,truth
        if torch.cuda.memory_reserved()>5*2**30:
            torch.cuda.empty_cache()
        if i%10==0:
            print("evaluated",i,round(time.monotonic()-start,2),flush=True)
    scores={m:torch.stack(v).cpu().numpy().astype(float) for m,v in values.items()}
    expected=np.array([[float(v["psnr"]),float(v["ssim"])] for v in ref])
    replay=np.abs(scores["frozen"]-expected).max(0)
    require(replay[0]<1.e-3 and replay[1]<1.e-4,("EMA replay",replay))
    require(all(np.isfinite(v).all() for v in scores.values()),"non-finite")
    details=[dict(mode=m,id=row["id"],psnr=p,ssim=s) for m in ALL
             for row,(p,s) in zip(rows,scores[m])]
    report(scores,details)
    atomic_json(OUT/"eval.json",dict(signature=SIGNATURE,model_sha256=SHA,
                heads_sha256=cfg["head_sha256"],valid_sha256=digest(MAN/"valid_x4.csv"),
                map_sha256={m:h.hexdigest() for m,h in sig.items()},ema_replay_maxdiff=replay.tolist(),
                bootstrap_seed=42026,bootstrap_reps=10000,seconds=time.monotonic()-start,
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract",action="store_true")
    mode.add_argument("--fit",action="store_true")
    mode.add_argument("--evaluate",action="store_true")
    mode.add_argument("--restore",type=Path,metavar="INPUT.png")
    mode.add_argument("--verify-restore",action="store_true",help="Check the standalone 0801 v3 result using CPU")
    p.add_argument("--head",choices=ALL,default="v3joint12")
    args=p.parse_args()
    if args.extract:
        extract()
    elif args.fit:
        fit()
    elif args.restore is not None:
        restore(args.restore,args.head)
    elif args.verify_restore:
        verify_restore()
    else:
        evaluate()
