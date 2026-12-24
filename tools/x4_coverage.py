"""CPU-only coverage of DIV2K LR routing maps, including the 64x64 crop sampler.

Run: py -3.11 -B tools/x4_coverage.py
Inputs are restricted to datasets/routes_x4. No model weights or RGB images.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "datasets" / "routes_x4"
OUT = ROOT / "runs" / "x4" / "analysis"
MODES = {"joint6":6, "dino6":6, "texture6":6, "joint12":12}
TRAIN, VALID, SIDE, PATCH, BATCH = 800, 100, 14, 64, 16
SEED, REPS = 20261221, 5000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def export(stem, rows):
    dest = OUT / (stem+".csv")
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


@lru_cache(None)
def axis(n):
    # All possible top-left positions. Group the starts that intersect the
    # same set of 14-pixel cells for exact crop-level presence probabilities.
    starts = np.arange(n-PATCH+1)
    intervals = np.column_stack([starts//SIDE, (starts+PATCH-1)//SIDE+1])
    spans, counts = np.unique(intervals, axis=0, return_counts=True)
    # 1D contribution of each hard input label to total gate mass after
    # avg_pool2d(5, stride=1, padding=2, count_include_pad=False).
    window = np.ones(5)
    ones = np.ones(PATCH)
    smooth = np.convolve(1./np.convolve(ones,window,"same"), window,"same")
    def masses(kernel):
        raw = np.convolve(np.ones(len(starts)), kernel)/(len(starts)*PATCH)
        return np.add.reduceat(raw,np.arange(0,n,SIDE))
    return spans[:,0], spans[:,1], counts/len(starts), masses(ones), masses(smooth)


def crop_stats(cells, h, w, k):
    y0,y1,yp,yw,ys = axis(h)
    x0,x1,xp,xw,xs = axis(w)
    labels = cells.ravel()
    def mass(a,b):
        return np.bincount(labels, weights=np.outer(a,b).ravel(),minlength=k)
    # Integral images over one-hot grid labels. No cell padding is counted
    # as observed LR area, and a crop may contain multiple clusters.
    mask = np.eye(k,dtype=np.int32)[cells]
    prefix = np.zeros((len(yw)+1,len(xw)+1,k),dtype=np.int32)
    prefix[1:,1:] = mask.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    band = prefix[y1]-prefix[y0]
    hit = band[:,x1] > band[:,x0]
    present = np.outer(yp,xp).ravel() @ hit.reshape(-1,k)
    return np.clip(present,0,1), mass(yw,xw), mass(ys,xs)


def self_test():
    # Compare compressed calculations against enumeration including a partial edge.
    h,w,k = 73,77,4
    cells = np.random.default_rng(91).integers(0,2,((h+13)//14,(w+13)//14))
    cells[:4,:4] = 0
    cells[4:,4:] = 1
    cells[0,0],cells[-1,-1] = 2,3
    image = cells.repeat(SIDE,0).repeat(SIDE,1)[:h,:w]
    weights = np.abs(np.arange(PATCH)[:,None]-np.arange(PATCH)[None,:])<=2
    weights = weights/weights.sum(1,keepdims=True)
    values = []
    for i in range(h-PATCH+1):
        for j in range(w-PATCH+1):
            region = image[i:i+PATCH,j:j+PATCH]
            masks = region==np.arange(k)[:,None,None]
            values.append([masks.any((1,2)), masks.mean((1,2)),
                           (weights @ masks @ weights.T).mean((1,2))])
    np.testing.assert_allclose(crop_stats(cells,h,w,k),np.mean(values,axis=0),atol=1e-12)


def bootstrap(counts):
    # Resample whole images within each split, preserving all pixels of each draw.
    # Use the same sequence across methods, with fitted prototypes held fixed.
    rng = np.random.default_rng(SEED)
    def resample(x):
        out = []
        for start in range(0,REPS,100):
            draw = rng.integers(len(x),size=(min(100,REPS-start),len(x)))
            totals = x[draw].sum(1)
            out.append(totals/totals.sum(1,keepdims=True))
        return np.vstack(out)
    train = resample(counts[:TRAIN])
    valid = resample(counts[TRAIN:])
    return 100*(valid-train)


def calculate(name,k,inputs):
    meta = json.loads((CACHE/(name+".json")).read_text(encoding="utf-8"))
    require(meta["k"]==k and meta["method"]+str(k)==name, name)
    pixels, tokens, crops, hard, smooth, details = [],[],[],[],[],[]
    for index,item in enumerate(inputs,1):
        ident = item["id"]
        h,w = item["height"],item["width"]
        require(ident==f"{index:04d}" and min(h,w)>=PATCH,ident)
        labels = np.load(CACHE/name/(ident+".npy"),allow_pickle=False)
        require(labels.dtype==np.uint8 and labels.shape==(h,w) and labels.max()<k,ident)
        grid = labels[::SIDE,::SIDE]
        require(grid.size==item["end"]-item["start"],ident)
        expanded = grid.repeat(SIDE,0).repeat(SIDE,1)[:h,:w]
        require(np.array_equal(expanded,labels),ident)
        token = np.bincount(grid.ravel(),minlength=k)
        count = np.bincount(labels.ravel(),minlength=k)
        tokens.append(token)
        pixels.append(count)
        hit,mass,pooled = crop_stats(grid,h,w,k)
        require(np.all(mass<=hit+1e-10) and np.all(pooled<=hit+1e-10),ident)
        crops.append(hit)
        hard.append(mass)
        smooth.append(pooled)
        for c in range(k):
            details.append(dict(mode=name,cluster=c,split="train" if index<=TRAIN else "valid",
                                image=ident,grid_cells=token[c],lr_pixels=count[c],image_lr_pixels=h*w,
                                image_grid_cells=grid.size,uniform_crop_hit_pct=100*hit[c],
                                uniform_crop_lr_pct=100*mass[c],uniform_crop_gate_pct=100*pooled[c]))
    tokens,pixels,crops,hard,smooth = map(np.array,(tokens,pixels,crops,hard,smooth))
    for x in (hard,smooth):
        np.testing.assert_allclose(x.sum(1),1.,atol=1e-11)
    rows = [dict(mode=name,cluster=i) for i in range(k)]
    for split,part in [("train",slice(None,TRAIN)),("valid",slice(TRAIN,None))]:
        ref = meta[split]
        values = pixels[part]
        t,p,n = tokens[part].sum(0),values.sum(0),(values>0).sum(0)
        for key,arr in [("tokens",t),("pixels",p),("images_containing",n)]:
            require(ref[key]==arr.tolist(),f"{name}/{split}/{key}")
        top = np.sort(values,axis=0)[::-1].cumsum(0)
        for c,row in enumerate(rows):
            metric = dict(cells=t[c],cells_pct=100*t[c]/t.sum(),lr_pixels=p[c],
                          lr_pct=100*p[c]/p.sum(),images=n[c],images_pct=100*n[c]/len(values),
                          top1_image_share_pct=100*top[0,c]/p[c],
                          images_for_half_pixels=int(np.searchsorted(2*top[:,c],p[c])+1))
            row.update({split+"_"+key:value for key,value in metric.items()})
    samples = bootstrap(pixels)
    lo,hi = np.percentile(samples,[2.5,97.5],axis=0)
    for c,row in enumerate(rows):
        q = crops[:TRAIN,c].mean()
        row.update(valid_minus_train_pp=row["valid_lr_pct"]-row["train_lr_pct"],
                   boot_low_pp=lo[c],boot_high_pp=hi[c],
                   valid_train_ratio=row["valid_lr_pct"]/row["train_lr_pct"],
                   train_crop_hit_pct=100*q,train_batch_absent_pct=100*(1-q)**BATCH,
                   train_crop_lr_pct=100*hard[:TRAIN,c].mean(),
                   train_crop_gate_pct=100*smooth[:TRAIN,c].mean())
    return rows,details,samples


def summarize(rows,details,samples):
    # All modes reused the same image draws. Estimate simultaneous bands by
    # the 95th percentile of the maximum standardized absolute deviation.
    diff = np.array([r["valid_minus_train_pp"] for r in rows])
    sd = samples.std(0,ddof=1)
    require(sd.min()>0, "Unexpected zero variation")
    critical = np.percentile(np.max(np.abs((samples-diff)/sd),axis=1),95)
    for r,delta,half in zip(rows,diff,critical*sd):
        r.update(simul_low_pp=delta-half,simul_high_pp=delta+half)
    summary = []
    for name in MODES:
        group = [r for r in rows if r["mode"]==name]
        rare = min(group,key=lambda r:r["train_lr_pct"])
        shift = max(group,key=lambda r:abs(r["valid_minus_train_pp"]))
        miss = max(group,key=lambda r:r["train_batch_absent_pct"])
        summary.append(dict(mode=name,rarest_train_lr_cluster=rare["cluster"],
                            train_lr_pct=rare["train_lr_pct"],valid_lr_pct=rare["valid_lr_pct"],
                            train_images=rare["train_images"],valid_images=rare["valid_images"],
                            max_abs_shift_cluster=shift["cluster"],signed_shift_pp=shift["valid_minus_train_pp"],
                            tv_pct=sum(abs(r["valid_minus_train_pp"]) for r in group)/2,
                            most_missed_cluster=miss["cluster"],max_absent_batch_pct=miss["train_batch_absent_pct"]))
    export("coverage_summary",summary)
    rare = min(rows,key=lambda r:r["train_lr_pct"])
    selected = [x for x in details if x["mode"]==rare["mode"] and x["cluster"]==rare["cluster"]
                and x["split"]=="valid"]
    top = max(selected,key=lambda x:x["lr_pixels"])
    other = [r for r in selected if r is not top]
    leave_one_out = 100*sum(x["lr_pixels"] for x in other)/sum(x["image_lr_pixels"] for x in other)
    with np.load(CACHE/"texture6.npz",allow_pickle=False) as data:
        centers = (data["centers"]*data["scale"]+data["mean"])[:,:4]
    values = np.exp(centers)-1.e-4
    export("coverage_texture",[dict(cluster=i,luma_std=v[0],gradient_rms=v[1],laplace_rms=v[2],
                                     highpass_rms=v[3]) for i,v in enumerate(values)])
    verify = sum(r["simul_low_pp"]>0 or r["simul_high_pp"]<0 for r in rows)
    lines = [
        "# DIV2K ×4 路由覆盖与验证分布",
        "",
        f"训练像素占比最低的是 **{rare['mode']} 的 {rare['cluster']} 号簇**。"
        f"它出现在 {rare['train_images']}/800 张训练图中，按该簇像素数降序取前 "
        f"{rare['train_images_for_half_pixels']} 张就覆盖一半。单次裁块命中率为 "
        f"{rare['train_crop_hit_pct']:.2f}%，每批 16 块完全没有它的概率为 "
        f"{rare['train_batch_absent_pct']:.2f}%。5×5 平均池化后，它占训练门控权重的 "
        f"{rare['train_crop_gate_pct']:.3f}%。这些是按采样器计算的期望值，无法直接推断梯度大小或重建误差。",
        "",
        f"该簇验证像素占比是训练的 {rare['valid_train_ratio']:.2f} 倍，但验证图 "
        f"{top['image']} 一张贡献了该簇验证像素的 {rare['valid_top1_image_share_pct']:.2f}%。"
        f"仅做敏感性分析时，去掉这张图后，剩余 99 张的合计像素占比为 {leave_one_out:.3f}%。"
        f"主结果保留 100 张验证图。该簇差值的逐簇 95% 区间为 "
        f"[{rare['boot_low_pp']:+.3f}, {rare['boot_high_pp']:+.3f}] 个百分点。",
        "",
        "从 [texture6 纹理中心](coverage_texture.csv) 看，2 号簇的亮度标准差、梯度、拉普拉斯和高通残差四项均为六组中最低，属于近乎平坦的区域。"
        "表中值由聚类中心撤销标准化后取指数并减 0.0001 得到，近似描述归一化亮度下的典型幅度。"
        "单凭覆盖度不足以建议过采样这类区域，可先对照它的验证误差与高频簇误差。",
        "",
        "## 各设置",
        "",
        "| 设置 | 最少像素簇 | 训练像素 % | 验证像素 % | 总变差距离 % | 最大绝对变化簇 | 变化（百分点） | 最易整批缺席簇 | 整批缺席 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for r in summary:
        lines.append("| {mode} | {rarest_train_lr_cluster} | {train_lr_pct:.3f} | {valid_lr_pct:.3f} | "
                     "{tv_pct:.3f} | {max_abs_shift_cluster} | {signed_shift_pp:+.3f} | "
                     "{most_missed_cluster} | {max_absent_batch_pct:.3f} |".format(**r))
    lines += [
        "",
        "总变差距离为每簇像素占比差的绝对值之和的一半。簇编号从 0 起，含义只在各自配置内有效。不同簇数下的总变差距离不能直接当作模型优劣的排序。",
        "",
        "## 逐簇占比",
        "",
        "网格、像素及覆盖图数分别按训练 / 验证排列。差值为验证减训练。裁块和整批列只对应训练采样。",
        "",
        "| 设置 | 簇 | 14×14 网格 % | LR 像素 % | 有该簇的图数 | 差值（百分点） | 95% 逐簇区间 | 64×64 裁块命中 % | 16 块全缺 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for r in rows:
        lines.append("| {mode} | {cluster} | {train_cells_pct:.3f} / {valid_cells_pct:.3f} | "
                     "{train_lr_pct:.3f} / {valid_lr_pct:.3f} | {train_images} / {valid_images} | "
                     "{valid_minus_train_pp:+.3f} | [{boot_low_pp:+.3f}, {boot_high_pp:+.3f}] | "
                     "{train_crop_hit_pct:.3f} | {train_batch_absent_pct:.3g} |".format(**r))
    lines += [
        "",
        "## 口径与复核",
        "",
        "- 每种设置读取 800 张训练图和 100 张验证图的 LR 路由缓存。训练共 742,035 个网格、139,401,360 个真实 LR 像素，验证共 94,313 个网格、17,718,930 个真实 LR 像素。14×14 网格在右边和底部允许不完整，每格计一次，像素计数排除反射填充。覆盖图数表示至少出现一次。",
        "- 先均匀抽图，再在图内均匀取合法的 64×64 LR 裁块。用网格积分图计算所有起点中命中至少一个该簇像素的比例 q，按图平均。不同簇可在同一裁块出现。独立有放回采样 16 次均未命中的概率为 (1−q)¹⁶。按 5×5 平均池化的实际边界归一化计算门控权重，未使用实测训练日志。",
        f"- 固定聚类中心，分别按整图有放回重采样训练和验证集 {REPS:,} 次，种子 {SEED}。逐簇区间取差值的 2.5% 和 97.5% 分位。另用同批抽样的最大标准化绝对偏差构造 30 个差值的近似同时 95% 区间，临界值 {critical:.3f}。其中 {verify} 个区间排除 0。样本内比例存在差别，不能凭这些差别确认稳定的总体漂移。此分析没有纳入重新拟合聚类中心的波动。",
        "- 单线程复算命令为 `py -3.11 -B tools/x4_coverage.py`。脚本用小型网格穷举核对裁块、池化结果，复查全部 3,600 个标签图与缓存统计。只读取 DIV2K 的路由缓存。",
        "",
        "[汇总](coverage_summary.csv) · [每簇完整统计](coverage.csv) · [逐图明细](coverage_images.csv)"
    ]
    (OUT/"coverage.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    self_test()
    OUT.mkdir(parents=True,exist_ok=True)
    inputs = json.loads((CACHE/"inputs.json").read_text(encoding="utf-8"))
    require(len(inputs)==TRAIN+VALID,"Wrong map count")
    rows,details,samples = [],[],[]
    for name,k in MODES.items():
        a,b,boot = calculate(name,k,inputs)
        rows.extend(a)
        details.extend(b)
        samples.append(boot)
        print(name,"min",min(a,key=lambda r:r["train_lr_pct"]),flush=True)
    summarize(rows,details,np.column_stack(samples))
    export("coverage",rows)
    export("coverage_images",details)


if __name__ == "__main__":
    main()
