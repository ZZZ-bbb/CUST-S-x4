"""Independent paired analysis of DIV2K x4 validation CSVs. No dataset or model reads.

py -3.11 -B tools/x4_paired_analysis.py
"""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import csv
import json
from itertools import combinations
from pathlib import Path
import numpy as np


BASE = Path(__file__).resolve().parents[1] / "runs" / "x4"
OUT = BASE / "analysis"
NAMES = ("baseline", "dense6", "texture6", "dino6", "joint4", "joint6", "joint8", "joint12")
PRIMARY = (("joint6", "dense6"), ("joint6", "texture6"), ("dino6", "dense6"),
           ("joint12", "dense6"), ("dense6", "baseline"))
STEPS = (1000,) + tuple(range(5000, 50001, 5000))
IMAGES = tuple(f"{i:04d}" for i in range(801, 901))
METRICS = ("psnr", "ssim")
REPEATS, SEED = 50000, 20261221


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp, strict=True))


def save(name, records):
    with (OUT / ("paired_" + name + ".csv")).open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def scores(name):
    folder = BASE / name
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["mode"] != name or config["pilot"] or config["scale"] != 4:
        raise ValueError(f"Wrong run {name}")
    info = rows(folder / "validation.csv")
    if tuple(int(r["step"]) for r in info) != STEPS:
        raise ValueError(f"Missing, duplicate or unsorted checkpoints in {name}")
    result = []
    for step, logged in zip(STEPS, info):
        path = folder / f"valid_{step:06}.csv"
        values = rows(path)
        keyed = {r["id"]: [float(r[m]) for m in METRICS] for r in values}
        if len(values) != len(IMAGES) or tuple(sorted(keyed)) != IMAGES:
            raise ValueError(f"Invalid, missing or duplicate IDs in {path}")
        x = np.array([keyed[i] for i in IMAGES], dtype=np.float64)
        reported = [float(logged[m]) for m in METRICS]
        if not np.isfinite(x).all() or not np.allclose(x.mean(0), reported, rtol=0, atol=1e-10):
            raise ValueError(f"Validation mismatch in {path}")
        result.append(x)
    return np.stack(result), config


def compare(a, b, raw, draws):
    # Bootstrap images jointly across checkpoints. The last-three mean keeps n=100.
    diff = raw[a] - raw[b]  # checkpoint x source image x metric
    samples = np.concatenate((diff, diff[-3:].mean(0, keepdims=True)), axis=0)
    wide = samples.transpose(1, 0, 2).reshape(len(IMAGES), -1)
    limits = np.quantile(draws @ wide, [.005, .025, .975, .995], axis=0)
    limits = limits.reshape(4, len(samples), len(METRICS))
    records = []
    for j, step in enumerate((*STEPS, "mean_40k_45k_50k")):
        row = dict(left=a, right=b, step=step, n=len(IMAGES))
        for m, metric in enumerate(METRICS):
            values = samples[j, :, m]
            row.update({
                f"{metric}_mean": values.mean(), f"{metric}_median": np.median(values),
                f"{metric}_low95": limits[1, j, m], f"{metric}_high95": limits[2, j, m],
                f"{metric}_low99": limits[0, j, m], f"{metric}_high99": limits[3, j, m],
                f"{metric}_wins": int((values > 0).sum()), f"{metric}_ties": int((values == 0).sum()),
                f"{metric}_losses": int((values < 0).sum()),
                f"{metric}_win_rate": (values > 0).mean(),
                f"{metric}_oracle_over_right": np.maximum(values, 0).mean(),
            })
        records.append(row)
    final = records[-2].copy()
    for metric in METRICS:
        means = np.array([r[metric + "_mean"] for r in records[:-1]])
        final.update({
            f"{metric}_positive_steps_of_11": int((means > 0).sum()),
            f"{metric}_positive_last_3": int((means[-3:] > 0).sum()),
            f"{metric}_last3_mean": records[-1][metric + "_mean"],
            f"{metric}_last3_low95": records[-1][metric + "_low95"],
            f"{metric}_last3_high95": records[-1][metric + "_high95"],
        })
    return records, final


def interval(row, key, precision):
    def fmt(value):
        return f"{value:+.{precision}f}"
    return (f"{fmt(row[key + '_mean'])} "
            f"[{fmt(row[key + '_low95'])}, {fmt(row[key + '_high95'])}]")


def report(summaries, cfg):
    lines = [
        "# DIV2K ×4 逐图配对复核",
        "",
        f"使用官方验证集 0801–0900，8 个模型，11 个检查点。逐一核验 88 张逐图表的 ID、有限数与原始验证均值。"
        f"所有模型使用训练种子 {cfg['seed']}。分析仅访问运行记录，未使用测试集。",
        "",
        "## 50,000 步的直接比较",
        "",
        "差值为左组减右组，方括号为配对均值的 95% 百分位区间。胜图数只统计严格高于右组的原图。"
        "每个检查点的均值均使用同一批 100 张图，跨步胜出次数只能描述方向稳定性。",
        "",
        "| 左组 − 右组 | ΔY-PSNR（dB） | 胜图数 | ΔY-SSIM | 胜图数 | PSNR 占优步数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in PRIMARY:
        r = summaries[key]
        lines.append(f"| {r['left']} − {r['right']} | {interval(r,'psnr',5)} | {r['psnr_wins']}/100 "
                     f"| {interval(r,'ssim',7)} | {r['ssim_wins']}/100 | {r['psnr_positive_steps_of_11']}/11 |")
    lines += [
        "", "## 稳定性与多次比较", "",
        "对 40k、45k、50k 先逐图求三个检查点的平均差，再对 100 张图抽样。"
        "最后一列给出 50k 单步的 99% 区间，作为仅考虑表内 5 个 PSNR 比较时的 Bonferroni 敏感性分析。"
        "其他模型、检查点和 SSIM 的探索性比较仍有选择偏差。",
        "",
        "| 左组 − 右组 | 末三次平均 ΔPSNR [95% CI] | 末三次占优 | 50k ΔPSNR 的 99% 区间 |",
        "|---|---:|---:|---:|",
    ]
    for key in PRIMARY:
        r = summaries[key]
        lines.append(f"| {r['left']} − {r['right']} | {interval(r,'psnr_last3',5)} "
                     f"| {r['psnr_positive_last_3']}/3 | [{r['psnr_low99']:+.5f}, {r['psnr_high99']:+.5f}] |")
    dense = summaries["dense6", "baseline"]
    joint = summaries["joint6", "dense6"]
    lines += [
        "", "## 对训练决策的含义", "",
        f"- Dense-6 的 PSNR 均值在 {dense['psnr_positive_steps_of_11']}/11 个检查点高于基线。"
        f"50k 的差值对应每图亮度 MSE 几何均值降低 {100*(1-10**(-dense['psnr_mean']/10)):.3f}%。",
        f"- Joint-6 和 Dense-6 参数量相同。即使使用真值逐图在这两份固定输出中选 PSNR 较高的一份，"
        f"相对始终使用 Dense-6 也只多 {joint['psnr_oracle_over_right']:.5f} dB。"
        "这个上限仅约束整图二选一，不能用于估计区域融合或重训的潜力。",
        "- Joint-12 对 Dense-6 的 50k 名义区间落在零以下，但末三次平均区间跨零，"
        "且两组参数量不同。Joint-6 与 Texture-6 的差值也未给出明确方向。",
        "- 现有训练数据固定，无法估计替换训练集的效果。若要检验扩充数据能否改善路由，"
        "可以交叉比较两种训练集和两种模型，保持验证图、优化步数和采样预算一致。"
        "分别报告 Dense-6 本身的变化，以及加入数据前后 Joint-6 相对 Dense-6 的差值变化。"
        "后者可区分共同受益和路由额外受益。若重估聚类中心，须另列对照或固定原中心。",
        "", "## 复现与限制", "",
        f"运行 `py -3.11 -B tools/x4_paired_analysis.py`。抽样种子 {SEED}，每轮按原图 ID "
        f"有放回抽取 100 次，共 {REPEATS:,} 轮。所有模型、指标和检查点共享同一轮抽样权重。"
        "置信区间只衡量图像层面的抽样不确定性，未计入训练随机性或数据分布变化。"
        "原始进度汇总的重采样次数和随机种子不同，区间端点会略有差异。",
        "",
        "[全部 28 组比较](paired_final.csv) · [检查点及末三次平均](paired_steps.csv) · "
        "[50k 逐图差值](paired_images.csv)",
    ]
    (OUT / "paired.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    runs = {n: scores(n) for n in NAMES}
    cfg = runs["baseline"][1]
    for name, (_, config) in runs.items():
        for field in ("seed", "valid_sha256", "train_sha256", "optimizer", "lr", "steps",
                      "patch", "batch", "halvings", "precision", "loss"):
            if cfg[field] != config[field]:
                raise ValueError(f"{field} mismatch for {name}")
    raw = {n: runs[n][0] for n in NAMES}
    n = len(IMAGES)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=REPEATS) / n
    pairs = list(PRIMARY) + [(b, a) for a, b in combinations(NAMES, 2)
                             if (a, b) not in PRIMARY and (b, a) not in PRIMARY]
    summaries, checkpoints, images = {}, [], []
    for a, b in pairs:
        records, final = compare(a, b, raw, draws)
        summaries[a, b] = final
        checkpoints.extend(records)
        for img, (p, s) in zip(IMAGES, raw[a][-1] - raw[b][-1]):
            images.append(dict(left=a, right=b, step=50000, id=img, delta_psnr=p, delta_ssim=s))
    OUT.mkdir(parents=True, exist_ok=True)
    save("final", list(summaries.values()))
    save("steps", checkpoints)
    save("images", images)
    report(summaries, cfg)
    print(f"{len(summaries)} pairs, {len(checkpoints)} comparison rows, {len(images)} image deltas")


if __name__ == "__main__":
    main()
