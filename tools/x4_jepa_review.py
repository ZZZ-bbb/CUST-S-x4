"""Paired CPU review of four CUST arms on DIV2K x4 validation.

py -3.11 -B tools/x4_jepa_review.py
py -3.11 -B tools/x4_jepa_review.py --step 5000
py -3.11 -B tools/x4_jepa_review.py --self-test
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import numpy as np

RUN = Path(__file__).resolve().parents[1]/"runs"/"x4"/"jepa"
OUT = RUN/"analysis"
ARMS = "ABCD"
METRICS = ("psnr","ssim")
IDS = tuple(f"{n:04d}" for n in range(801,901))
FIELDS = tuple(f"{a}_{m}" for a in ARMS for m in METRICS)
PAIRS = (("B","A"),("C","B"),("C","A"),("D","A"),("D","C"))
SEED,REPS = 2304,20000


def check(ok,message):
    if not ok:
        raise ValueError(str(message))


def parse(data,source):
    reader=csv.DictReader(io.StringIO(data.decode("utf-8-sig"),newline=""))
    fields=reader.fieldnames or []
    check(len(fields)==len(set(fields)) and set(("id",*FIELDS))<=set(fields),f"{source} 列名缺失或重复")
    records={}
    for row in reader:
        raw=(row["id"] or "").strip()
        check(raw.isascii() and raw.isdigit() and len(raw)<=4,f"{source} 编号格式错误 {raw}")
        ident=raw.zfill(4)
        check(ident in IDS and ident not in records,f"{source} 编号重复或越界 {ident}")
        try:
            v=np.asarray([float(row[k]) for k in FIELDS],dtype=np.float64).reshape(4,2)
        except (TypeError,ValueError) as exc:
            raise ValueError(f"{source} {ident} 指标无法解析") from exc
        check(np.isfinite(v).all(),f"{source} {ident} 指标含 NaN 或无穷值")
        check((np.abs(v[:,1])<=1.00001).all(),f"{source} {ident} SSIM 超出范围")
        records[ident]=v
    missing=sorted(set(IDS)-set(records))
    check(not missing,f"{source} 缺少 {len(missing)} 个编号 {missing[:5]}")
    return np.stack([records[i] for i in IDS])


def analyze(initial,current,step):
    # Input shape: image x arm x metric. Always resample the same paired images.
    n=len(IDS)
    indices=np.random.default_rng(SEED).integers(0,n,size=(REPS,n))
    summary,paired=[],[]
    images=[{"step":step,"id":ident} for ident in IDS]
    for j,arm in enumerate(ARMS):
        row=dict(step=step,arm=arm,n=n)
        for m,metric in enumerate(METRICS):
            row["initial_"+metric]=initial[:,j,m].mean()
            row[metric]=current[:,j,m].mean()
            for i,item in enumerate(images):
                item[f"{arm}_initial_{metric}"]=initial[i,j,m]
                item[f"{arm}_{metric}"]=current[i,j,m]
        summary.append(row)

    pairs=[(a,a+"0",current[:,j,:]-initial[:,j,:]) for j,a in enumerate(ARMS)]
    pairs.extend((a,b,current[:,ARMS.index(a),:]-current[:,ARMS.index(b),:]) for a,b in PAIRS)
    for a,b,delta in pairs:
        row=dict(step=step,comparison=f"{a}-{b}",method=a,reference=b,n=n,seed=SEED,reps=REPS)
        for m,key in enumerate(METRICS):
            d=delta[:,m]
            low,high=np.percentile(d[indices].mean(axis=1),[2.5,97.5])
            row[key+"_delta"]=d.mean()
            row[key+"_ci_low"]=low
            row[key+"_ci_high"]=high
            row[key+"_wins"]=int((d>0).sum())
            row[key+"_ties"]=int((d==0).sum())
            row[key+"_losses"]=int((d<0).sum())
            for i,item in enumerate(images):
                item[f"{a}_minus_{b}_{key}"]=d[i]
        paired.append(row)
    return summary,paired,images


def conclusion(r):
    d=float(r["psnr_delta"])
    lo,hi=r["psnr_ci_low"],r["psnr_ci_high"]
    direction="区间包含零，差异方向尚不确定"
    if lo>0:
        direction="区间整体高于零"
    elif hi<0:
        direction="区间整体低于零"
    return (f"{r['comparison']} 的平均 PSNR 差为 {d:+.6f} dB，"
            f"95% 区间为 [{lo:+.6f}, {hi:+.6f}]，{direction}。")


def markdown(step,summary,paired,initial,paths,hashes):
    name=f"{step:06d}"
    lookup={r["comparison"]:r for r in paired}
    spread=np.ptp(initial,axis=1).max(axis=0)
    matched=bool(np.all(spread==0))
    note=("第 0 步四路记录逐图完全一致。" if matched else
          f"**第 0 步四路记录有差异。** 同一图跨路最大极差为 {spread[0]:.8g} dB 和 {spread[1]:.8g} SSIM。"
          "跨路差值可能带有起点差异，请结合各路自身变化解释。")
    lines=[f"# CUST ×4 四路复核 · 第 {step:,} 步","",
           f"DIV2K 验证集 0801–0900 共 100 张，逐图按编号配对。{note}各路相对起点的差值都采用自己的第 0 步。","",
           "## 关键对照","",
           "- "+conclusion(lookup["B-A"])+"这组对比衡量增加冻结 DINOv3 高清特征监督后的变化。",
           "- "+conclusion(lookup["C-B"])+"这组对比衡量在同样的特征监督下遮挡低清辅助输入的变化。",
           "- "+conclusion(lookup["D-A"])+"这组对比衡量增加独立动量教师和遮挡预测后的整体变化。",
           "- "+conclusion(lookup["D-C"])+"两路的教师和预测目标都变了，无法单独分离其中一项的贡献。",
           "","## 逐图均值","",
           "| 路线 | 起点 PSNR（dB） | 当前 PSNR（dB） | 起点 SSIM | 当前 SSIM |",
           "|---|---:|---:|---:|---:|"]
    for r in summary:
        lines.append("| {arm} | {initial_psnr:.6f} | {psnr:.6f} | {initial_ssim:.7f} | {ssim:.7f} |".format(**r))
    lines+=["","- A 由 CUST-Small EMA 副本起步，使用 RGB L1。",
            "- B 在 A 上增加冻结 DINOv3 提供的高清特征监督。",
            "- C 沿用 B 的监督，遮挡低清辅助输入的 25%。",
            "- D 使用独立 EMA 教师读取完整低清图，学生从遮挡低清输入预测被遮挡区域的局部表征，同时使用 RGB L1。D 不使用 DINO。",
            "","## 配对差值","",
            "每项均取前者减后者。A0 至 D0 指对应路线的第 0 步。胜、平、负按原始 PSNR 差值的正、零、负计数。",
            "","| 对比 | ΔPSNR（dB） | 95% 区间（dB） | 胜 / 平 / 负 | ΔSSIM | 95% 区间 |",
            "|---|---:|---:|---:|---:|---:|"]
    for r in paired:
        lines.append("| {comparison} | {psnr_delta:+.6f} | [{psnr_ci_low:+.6f}, {psnr_ci_high:+.6f}] | "
                     "{psnr_wins} / {psnr_ties} / {psnr_losses} | {ssim_delta:+.7f} | "
                     "[{ssim_ci_low:+.7f}, {ssim_ci_high:+.7f}] |".format(**r))
    lines+=["","## 解释范围","",
            f"主要指标为逐图 PSNR 差的算术平均，SSIM 为辅助指标。所有对照共用 NumPy 随机种子 {SEED} 生成的 "
            f"{REPS:,} 组配对自助抽样，每组按整图有放回抽 100 个编号，取均差的 2.5% 与 97.5% 分位。",
            "",
            "上述区间反映这组图像的抽样不确定性，未覆盖训练随机性、模型选择或多重比较。"
            "结果仅适用于当前训练步数和 DIV2K 验证数据，不能直接推断独立测试集表现、最终收敛效果或可见画质改善。"
            "复核只读取已有逐图指标，不重新推理，也未核实训练实现、参数量与算力是否相同。",
            "",f"[均值](summary_{name}.csv) · [配对统计](paired_{name}.csv) · [逐图差值](per_image_{name}.csv)",
            "",f"复算命令为 `py -3.11 -B tools/x4_jepa_review.py --step {step}`。",
            "","| 输入 | SHA-256 |","|---|---|"]
    for path,sha in zip(paths,hashes):
        lines.append(f"| [{path.name}](../{path.name}) | `{sha}` |")
    return "\n".join(lines)+"\n"


def save(path,content):
    temp=path.with_suffix(path.suffix+".tmp")
    if isinstance(content,str):
        temp.write_text(content,encoding="utf-8")
    else:
        with temp.open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=list(content[0]))
            writer.writeheader()
            writer.writerows(content)
    temp.replace(path)


def self_test():
    def fake(order,offset):
        f=io.StringIO()
        w=csv.writer(f)
        w.writerow(["id",*FIELDS])
        for i in order:
            values=[]
            for j in range(4):
                values+=[20+i/1024+offset*j/8,.75+offset*j/256]
            w.writerow([IDS[i],*values])
        return f.getvalue().encode("utf-8-sig")
    initial=parse(fake(range(100),0),"synthetic")
    current=parse(fake(reversed(range(100)),1),"synthetic")
    totals,paired,images=analyze(initial,current,10)
    lookup={v["comparison"]:v for v in paired}
    check(len(totals)==4 and len(lookup)==9 and len(images)==100,"counts")
    check(lookup["D-C"]["psnr_ci_low"]==.125 and lookup["C-A"]["psnr_ci_high"]==.25,"interval")
    check(lookup["D-D0"]["ssim_delta"]==3/256 and lookup["A-A0"]["psnr_ties"]==100,"differences")
    check(images[0]["id"]=="0801" and images[0]["B_minus_A_psnr"]==.125,"alignment")
    for invalid in [fake(range(99),0),fake([0]*100,0),fake(range(100),0).replace(b"20.0,",b"nan,",1)]:
        try:
            parse(invalid,"invalid synthetic")
        except ValueError:
            continue
        raise AssertionError("Invalid data accepted")
    print("PASS synthetic alignment, 9 paired comparisons, invalid inputs, exact intervals")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step",type=int,help="Positive training step. Defaults to the largest available step.")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    candidates={int(m[1]):path for path in RUN.glob("valid_*.csv")
                if (m:=re.fullmatch(r"valid_(\d{6,})\.csv",path.name))}
    latest=max(candidates,default=0)
    step=latest if args.step is None else args.step
    check(0 in candidates,"缺少 valid_000000.csv")
    check(step>0 and step in candidates,f"找不到有效的非零训练步 {step}")
    paths=[candidates[0],candidates[step]]
    data=[p.read_bytes() for p in paths]
    initial,current=[parse(b,p.name) for b,p in zip(data,paths)]
    summary,paired,images=analyze(initial,current,step)
    text=markdown(step,summary,paired,initial,paths,[hashlib.sha256(b).hexdigest() for b in data])
    OUT.mkdir(exist_ok=True,parents=True)
    for stem,rows in [("summary",summary),("paired",paired),("per_image",images)]:
        save(OUT/f"{stem}_{step:06d}.csv",rows)
    report=OUT/f"review_{step:06d}.md"
    save(report,text)
    if step==latest:
        save(OUT/"README.md",text)
    print(report)
    for r in paired:
        print(f"{r['comparison']} {r['psnr_delta']:+.7f} [{r['psnr_ci_low']:+.7f}, {r['psnr_ci_high']:+.7f}]")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        raise SystemExit(str(exc))
