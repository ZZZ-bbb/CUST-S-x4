"""Paired CPU analysis of CUST G/H on DIV2K x4 validation.
py -3.11 -B tools/x4_jepa_gh_review.py --step 100
py -3.11 -B tools/x4_jepa_gh_review.py --step 500
"""
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import json
from x4_jepa_review import RUN as OLD,IDS,METRICS,SEED,REPS,check,save,conclusion,np
from x4_jepa_ef_review import RUN as EF,EMA,parse

RUN=OLD.parent/"jepa_gh"
OUT=RUN/"analysis"
PAIRS=("G-A","H-G","H-A","G-EMA","H-EMA","G-E","H-E","G-F","H-F","G-D","H-D",
       "G-B","H-B","G-C","H-C")


def analyze(start,cur,step):
    n=len(IDS)
    index=np.random.default_rng(SEED).integers(0,n,size=(REPS,n))
    detail=[dict(step=step,id=code) for code in IDS]
    summary=[]
    for mode in ["EMA",*"ABCDEFGH"]:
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
    for pair in (*PAIRS,"G-G0","H-H0"):
        a,b=pair.split("-")
        other=start[b[0]] if b in ("G0","H0") else cur[b]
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
    note=("八路第 0 步均与原始 EMA 的逐图指标完全相同。" if dp==0 and ds==0 else
          f"**起点有差异。** 八路第 0 步相对原始 EMA 的最大绝对差为 {dp:.7g} dB 和 {ds:.7g} SSIM。"
          "跨轮比较需考虑起点影响。")
    lines=[f"# CUST ×4 频域损失与区域加权 · 第 {step:,} 步","",
           f"将 G、H 与前两轮同一步数的 A–F 按 DIV2K 验证编号 0801–0900 逐图配对。{note}","",
           "## 两个主要问题","",
           "- 在 RGB L1 基础上加入频域损失后，"+conclusion(lookup["G-A"]),
           "- 保留频域损失并按 MEDA 细化幅度给像素误差加权后，"+conclusion(lookup["H-G"]),
           "","## 整图指标均值","",
           "| 方案 | PSNR（dB） | SSIM | 对照说明 |","|---|---:|---:|---|"]
    descriptions={"EMA":"原始 CUST-Small EMA 权重","A":"RGB L1 微调","B":"RGB L1 加冻结的 DINOv3 高清特征监督",
                  "C":"在 B 的低清辅助输入上增加 25% 遮挡",
                  "D":"学生输入带遮挡的 LR，动量教师读取完整 LR，只监督遮挡区域",
                  "E":"沿用 D，并对可见区域增加监督","F":"沿用 E，动量教师读取原生 HR，用 16×16 池化对齐网格",
                  "G":"RGB L1 加 0.05 倍 FFT 损失","H":"沿用 G 的 FFT 损失，对 RGB L1 加区域权重"}
    for r in summary:
        lines.append(f"| {r['arm']} | {r['psnr']:.6f} | {r['ssim']:.7f} | {descriptions[r['arm']]} |")
    lines+=["","G 和 H 的频域项都对 rfft2 输出的实部与虚部计算平均绝对误差，再乘 0.05。",
            "",
            "H 将 64×64 LR 训练裁块划成 256 个 4×4 块。按图、按层用 MEDA 细化前后特征的平均绝对变化除以该层平均变化，"
            "再平均 8 层得分。分数最高的 51 块（约 20%）所对应的 16×16 HR 区域，其像素误差权重是其余区域的 2 倍。"
            "每张训练裁块的权重均值归一到 1，计算权重时停止梯度。选区分数衡量特征变化，不能直接当作重建误差。",
            "",
            "G 与 A 比较频域损失，H 与 G 比较区域加权。H 与 A 同时改变两个因素。G、H 与 E 等路线的差值仅用于横向比较。",
            "","## 配对差值","",
            "每项以前者减后者。EMA 指公开原始权重，G0 和 H0 为训练脚本复用的 A 第 0 步记录。按 PSNR 原始差值统计胜、平、负的图片数。",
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
            "",f"复算命令为 `py -3.11 -B tools/x4_jepa_gh_review.py --step {step}`。",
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
    check(available,"尚无 G、H 非零步验证记录")
    step=args.step or max(available)
    files={}
    def read(path,arms):
        files[path]=path.read_bytes()
        return parse(files[path],arms,path)
    ema=read(EMA,["EMA"])
    def read_step(t):
        name=f"valid_{t:06d}.csv"
        return {**ema,**read(OLD/name,"ABCD"),**read(EF/name,"EF"),**read(RUN/name,"GH")}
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
