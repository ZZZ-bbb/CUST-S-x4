"""CPU-only matched DIV2K comparison of E and F with A-D and the original EMA.
py -3.11 -B tools/x4_jepa_ef_review.py --step 100
py -3.11 -B tools/x4_jepa_ef_review.py --step 500
"""
import sys
sys.dont_write_bytecode=True
import argparse
import csv
import hashlib
import io
import json
from x4_jepa_review import RUN as OLD,IDS,METRICS,SEED,REPS,check,save,conclusion,np

RUN=OLD.parent/"jepa_ef"
OUT=RUN/"analysis"
EMA=OLD.parent/"analysis"/"reference"/"CUST-Small_params_ema.csv"
PAIRS=("E-D","F-E","E-A","F-A","E-EMA","F-EMA","F-D","E-B","F-B","E-C","F-C")


def parse(content,arms,source):
    reader=csv.DictReader(io.StringIO(content.decode("utf-8-sig"),newline=""))
    keys=[(arm+"_" if arm!="EMA" else "")+metric for arm in arms for metric in METRICS]
    names=reader.fieldnames or []
    check(len(names)==len(set(names)) and {"id",*keys}<=set(names),f"缺少指标列或列名重复 {source}")
    data={}
    for row in reader:
        raw=(row["id"] or "").strip()
        check(raw.isascii() and raw.isdigit() and len(raw)<=4,f"无效编号 {raw}")
        key=raw.zfill(4)
        check(key in IDS and key not in data,f"重复或越界编号 {key}")
        try:
            arr=np.array([float(row[k]) for k in keys],dtype=np.float64).reshape(-1,2)
        except (TypeError,ValueError) as exc:
            raise ValueError(f"无效指标 {source} {key}") from exc
        check(np.isfinite(arr).all() and (np.abs(arr[:,1])<=1.00001).all(),f"无效指标 {source} {key}")
        data[key]=arr
    check(len(data)==len(IDS),f"未覆盖完整验证图 {source}，仅有 {len(data)} 张")
    values=np.stack([data[key] for key in IDS])
    return {name:values[:,j,:] for j,name in enumerate(arms)}


def analyze(start,cur,step):
    n=len(IDS)
    index=np.random.default_rng(SEED).integers(0,n,size=(REPS,n))
    detail=[dict(step=step,id=code) for code in IDS]
    summary=[]
    for mode in ["EMA",*"ABCDEF"]:
        row=dict(step=step if mode!="EMA" else 0,arm=mode,n=n)
        for j,key in enumerate(METRICS):
            row[key]=cur[mode][:,j].mean()
            row["initial_"+key]=start[mode][:,j].mean()
            row["max_initial_diff_"+key]=np.abs(start[mode][:,j]-cur["EMA"][:,j]).max()
            for i,d in enumerate(detail):
                d[mode+"_"+key]=cur[mode][i,j]
                if mode!="EMA":
                    d[mode+"0_"+key]=start[mode][i,j]
        summary.append(row)
    pairs=[]
    for pair in (*PAIRS,"E-E0","F-F0"):
        a,b=pair.split("-")
        other=start[b[0]] if b in ("E0","F0") else cur[b]
        diff=cur[a]-other
        row=dict(step=step,comparison=pair,method=a,reference=b,n=n,seed=SEED,reps=REPS)
        for j,key in enumerate(METRICS):
            x=diff[:,j]
            lo,hi=np.percentile(x[index].mean(1),[2.5,97.5])
            row[key+"_delta"]=x.mean()
            row[key+"_ci_low"]=lo
            row[key+"_ci_high"]=hi
            row[key+"_wins"]=int((x>0).sum())
            row[key+"_ties"]=int((x==0).sum())
            row[key+"_losses"]=int((x<0).sum())
            for i,d in enumerate(detail):
                d[f"{a}_minus_{b}_{key}"]=x[i]
        pairs.append(row)
    return summary,pairs,detail


def report(step,summary,pairs,files):
    fmt=f"{step:06d}"
    lookup={r["comparison"]:r for r in pairs}
    dp,ds=[max(r["max_initial_diff_"+metric] for r in summary) for metric in METRICS]
    note=("六路第 0 步均与原始 EMA 的逐图指标完全相同。" if dp==0 and ds==0 else
          f"**起点有差异。** 六路第 0 步相对原始 EMA 的最大绝对差为 {dp:.7g} dB 和 {ds:.7g} SSIM。"
          "跨轮比较需考虑起点影响。")
    lines=[f"# CUST ×4 可见区域监督与教师分辨率 · 第 {step:,} 步","",
           f"将 E、F 与上轮同一步数的 A–D 按 DIV2K 验证编号 0801–0900 逐图配对。{note}","",
           "## 两个主要问题","",
           "- 加入可见区域监督后，"+conclusion(lookup["E-D"]),
           "- 将动量教师的输入从完整 LR 改为原生 HR 后，"+conclusion(lookup["F-E"]),
           "","## 整图指标均值","",
           "| 方案 | PSNR（dB） | SSIM | 对照说明 |","|---|---:|---:|---|"]
    descriptions={"EMA":"原始 CUST-Small EMA 权重","A":"RGB L1 微调","B":"RGB L1 加冻结的 DINOv3 高清特征监督",
                  "C":"在 B 的低清辅助输入上增加 25% 遮挡",
                  "D":"学生输入带遮挡的 LR，动量教师读取完整 LR，只监督遮挡区域",
                  "E":"沿用 D，并对可见区域增加监督","F":"沿用 E，动量教师读取原生 HR，用 16×16 池化对齐网格"}
    for r in summary:
        lines.append(f"| {r['arm']} | {r['psnr']:.6f} | {r['ssim']:.7f} | {descriptions[r['arm']]} |")
    lines+=["","E 和 F 的表征损失为（遮挡区域均值 + 0.5 × 可见区域均值）÷ 1.5，保留 RGB L1。"
            "对比 E 与 D 时，遮挡区域在归一化损失中的相对权重也随之降低。F 与 D 同时改变了监督区域和教师输入。",
            "","## 配对差值","",
            "每项以前者减后者。EMA 指公开原始权重，E0 和 F0 指各自第 0 步。按 PSNR 原始差值统计胜、平、负的图片数。",
            "","| 对比 | ΔPSNR（dB） | 95% 区间（dB） | 胜 / 平 / 负 | ΔSSIM | 95% 区间 |",
            "|---|---:|---:|---:|---:|---:|"]
    for r in pairs:
        lines.append("| {comparison} | {psnr_delta:+.6f} | [{psnr_ci_low:+.6f}, {psnr_ci_high:+.6f}] | "
                     "{psnr_wins} / {psnr_ties} / {psnr_losses} | {ssim_delta:+.7f} | "
                     "[{ssim_ci_low:+.7f}, {ssim_ci_high:+.7f}] |".format(**r))
    lines+=["","## 统计范围","",
            f"以平均逐图 PSNR 差为主，SSIM 差为辅。使用 NumPy 随机种子 {SEED}，按整图有放回配对抽样 "
            f"{REPS:,} 次，每次取 100 个编号。所有对照共用抽样索引，区间取均差的 2.5% 和 97.5% 分位。",
            "",
            "区间只描述这组验证图的抽样波动，未包括训练种子的影响，也未校正多重比较。"
            "跨轮比较使用相同验证图和训练步数，无法由此确认算力预算等同。此处只分析逐图指标，"
            "不能据此认定已达到最终收敛水平、独立测试表现或肉眼可见的改善。",
            "",f"[均值表](summary_{fmt}.csv) · [配对统计](paired_{fmt}.csv) · [逐图差值](per_image_{fmt}.csv)",
            "",f"复算命令为 `py -3.11 -B tools/x4_jepa_ef_review.py --step {step}`。",
            "","| 输入 | SHA-256 |","|---|---|"]
    for path,data in files.items():
        rel=path.relative_to(RUN.parent).as_posix()
        lines.append(f"| [{rel}](../../{rel}) | `{hashlib.sha256(data).hexdigest()}` |")
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step",type=int,choices=(100,500))
    args=p.parse_args()
    available=[i for i in (100,500) if (RUN/f"valid_{i:06d}.csv").is_file()]
    check(available,"尚无 E、F 非零步验证记录")
    step=args.step or max(available)
    files={}
    def read(path,arms):
        files[path]=path.read_bytes()
        return parse(files[path],arms,path)
    ema=read(EMA,["EMA"])
    def read_step(t):
        name=f"valid_{t:06d}.csv"
        return {**ema,**read(OLD/name,"ABCD"),**read(RUN/name,"EF")}
    start,cur=read_step(0),read_step(step)
    cfg_path=RUN/"config.json"
    if cfg_path.exists():
        cfg=json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        for t in (0,step):
            ref=OLD/f"valid_{t:06d}.csv"
            if "reference_digest" in cfg:
                check(hashlib.sha256(files[ref]).hexdigest()==cfg["reference_digest"][str(t)],
                      f"上轮逐图记录已改变 {ref}")
    summary,pairs,detail=analyze(start,cur,step)
    md=report(step,summary,pairs,files)
    OUT.mkdir(exist_ok=True,parents=True)
    for name,rows in [("summary",summary),("paired",pairs),("per_image",detail)]:
        save(OUT/f"{name}_{step:06d}.csv",rows)
    save(OUT/f"review_{step:06d}.md",md)
    if step==max(available):
        save(OUT/"README.md",md)
    for r in pairs:
        print(f"{r['comparison']} {r['psnr_delta']:+.7f} [{r['psnr_ci_low']:+.7f}, {r['psnr_ci_high']:+.7f}]")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError) as exc:
        raise SystemExit(str(exc))
