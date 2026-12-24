"""Paired CPU analysis of CUST S (frozen SST-XL+ teacher) on DIV2K x4 validation.
py -3.11 -B tools/x4_jepa_s_review.py --step 100
py -3.11 -B tools/x4_jepa_s_review.py --step 500
"""
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import json
from x4_jepa_review import RUN as OLD,IDS,METRICS,SEED,REPS,check,save,conclusion,np
from x4_jepa_ef_review import EMA,parse

GH=OLD.parent/"jepa_gh"
RJ=OLD.parent/"jepa_j"
RUN=OLD.parent/"jepa_s"
OUT=RUN/"analysis"
PAIRS=("S-J","S-G","S-EMA","S-R","S-H","J-G","J-EMA","G-EMA")


def analyze(start,cur,step,modes="GHRJS",comparisons=(*PAIRS,"S-S0")):
    n=len(IDS)
    index=np.random.default_rng(SEED).integers(0,n,size=(REPS,n))
    detail=[dict(step=step,id=code) for code in IDS]
    summary=[]
    for mode in ["EMA",*modes]:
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
    for pair in comparisons:
        a,b=pair.split("-")
        other=start[a] if b==a+"0" else cur[b]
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
    note=("五路第 0 步均与原始 EMA 的逐图指标完全相同。" if dp==0 and ds==0 else
          f"**起点有差异。** 五路第 0 步相对原始 EMA 的最大绝对差为 {dp:.7g} dB 和 {ds:.7g} SSIM。"
          "跨轮比较需考虑起点影响。")
    lines=[f"# CUST ×4 以冻结的 SST-XL+ 为目标编码器 · 第 {step:,} 步","",
           f"将 S 与此前同一步数的 J、G、R、H 按 DIV2K 验证编号 0801–0900 逐图配对。{note}","",
           "## 主要对照","",
           "- 将 J 的动量教师换为冻结的 SST-XL+ 并调整预测头后，"+conclusion(lookup["S-J"]),
           "- 相比只使用 RGB L1 与 FFT 损失的 G，"+conclusion(lookup["S-G"]),
           "- 相比微调前的 CUST-Small 公开权重，"+conclusion(lookup["S-EMA"]),
           "","## 整图指标均值","",
           "| 方案 | PSNR（dB） | SSIM | 对照说明 |","|---|---:|---:|---|"]
    descriptions={"EMA":"原始 CUST-Small EMA 权重",
                  "G":"RGB L1 加 0.05 倍 FFT 损失","H":"沿用 G 的 FFT 损失，对 RGB L1 加区域权重",
                  "R":"G 加动量教师监督，随机遮挡连续窗口","J":"沿用 R，按 MEDA 特征变化选择遮挡窗口",
                  "S":"重放 J 的遮挡坐标，冻结 SST-XL+ ×4 作为教师，预测上采样前的 224 维特征"}
    for r in summary:
        lines.append(f"| {r['arm']} | {r['psnr']:.6f} | {r['ssim']:.7f} | {descriptions[r['arm']]} |")
    lines+=["","S 与 J 均保留 G 的 RGB L1 和 0.05 倍 FFT 损失，另加 0.0005 倍 JEPA 表征损失。"
            "教师读取完整 LR，学生的辅助分支读取遮挡后的 LR，表征损失只计算遮挡区域。"
            "推理时只运行 CUST-Small 学生主干。",
            "",
            "J 用学生在完整 LR 上的 8 层 MEDA 细化幅度选区。各层得分先按图归一化，再跨层平均。"
            "在 16×16 网格中，遮挡均分最高的连续 8×8 窗口，覆盖 25% 的 LR 像素。"
            f"S 直接重放 J 保存的遮挡位置。截至第 {step:,} 步，共使用前 {step*4:,} 个训练裁块的坐标。"
            "这样可以避免两路学生更新后重新选区引入的差异。",
            "",
            "S 与 J 的差值反映更换教师和扩宽预测头输出层的共同效果，不能单独归因于教师。"
            "S 与 G 的差值反映整套辅助监督的影响。S 与 R、H 同时有多处设置不同，仅作横向参考。",
            "","## 配对差值","",
            "每项以前者减后者。EMA 指微调前的 CUST-Small 公开权重，S0 指 S 的第 0 步记录。按 PSNR 原始差值统计胜、平、负的图片数。",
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
            "",f"复算命令为 `py -3.11 -B tools/x4_jepa_s_review.py --step {step}`。",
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
    check(available,"尚无 S 非零步验证记录")
    step=args.step or max(available)
    files={}
    def read(path,arms):
        files[path]=path.read_bytes()
        return parse(files[path],arms,path)
    ema=read(EMA,["EMA"])
    def read_step(t):
        name=f"valid_{t:06d}.csv"
        return {**ema,**read(GH/name,"GH"),**read(RJ/name,"RJ"),**read(RUN/name,"S")}
    start,cur=read_step(0),read_step(step)
    # Include the S configuration with the per-image source hashes when available.
    cfg_path=RUN/"config.json"
    if cfg_path.is_file():
        files[cfg_path]=cfg_path.read_bytes()
        cfg=json.loads(files[cfg_path].decode("utf-8-sig"))
        hashes=cfg.get("reference_digest")
        if isinstance(hashes,dict):
            for t in (0,step):
                expected=hashes.get(str(t))
                if isinstance(expected,str):
                    refs=[RJ/f"valid_{t:06d}.csv",GH/f"valid_{t:06d}.csv"]
                    check(any(hashlib.sha256(files[ref]).hexdigest()==expected for ref in refs),
                          f"对照记录与 S 配置不一致，第 {t} 步")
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
