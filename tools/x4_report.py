"""Offline paired DIV2K ×4 validation report. Requires only Python 3.8+."""
import argparse
import csv
import math
import random
from functools import lru_cache
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "runs" / "x4"
N_IMAGES = 100
CONTROLS = ("texture6", "dense6", "dino6")
METRICS = ("psnr", "ssim")
FIELDS = ("experiment", "step", "status", "n", "psnr", "ssim", "elapsed_sec", "params",
          "n_pairs", "delta_psnr", "psnr_ci_low", "psnr_ci_high",
          "delta_ssim", "ssim_ci_low", "ssim_ci_high")


def read_rows(path, required):
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp, strict=True)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError("表头缺列或文件尚未写完")
        return list(reader)


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError("指标非有限数")
    return value


def load_run(folder):
    """Keep interrupted or duplicate checkpoints out of paired comparisons."""
    records, warnings = {}, []
    try:
        rows = read_rows(folder / "validation.csv", ("step", *METRICS, "elapsed_sec", "params"))
    except (ValueError, OSError, csv.Error) as exc:
        return {}, ["未找到 validation.csv" if isinstance(exc, FileNotFoundError) else str(exc)]
    for i, row in enumerate(rows, 2):
        try:
            step = int(row["step"])
            if step < 0:
                raise ValueError()
        except (ValueError, TypeError):
            warnings.append(f"validation.csv 第 {i} 行步数无效")
            continue
        if step in records:
            records[step] = {"status": "重复步数，跳过"}
            continue
        rec = records[step] = {}
        try:
            elapsed, params = number(row, "elapsed_sec"), int(row["params"])
            if elapsed < 0 or params < 0 or None in row:
                raise ValueError()
            logged = [number(row, key) for key in METRICS]
            rec.update(elapsed_sec=round(elapsed, 3), params=params)
            items = read_rows(folder / f"valid_{step:06d}.csv", ("id", *METRICS))
            rec["n"] = len(items)
            if len(items) != N_IMAGES:
                rec["status"] = f"逐图记录为 {len(items)}/{N_IMAGES} 行"
                continue
            scores = {}
            for item in items:
                key = (item["id"] or "").strip()
                if not key or key in scores or None in item:
                    raise ValueError("原图 ID 缺失或重复，或存在多余列")
                scores[key] = tuple(number(item, m) for m in METRICS)
            means = [math.fsum(v) / N_IMAGES for v in zip(*scores.values())]
            if any(abs(a - b) > 1.01e-4 for a, b in zip(logged, means)):
                rec["status"] = "逐图均值与汇总不符"
                continue
            rec.update(status="完整", psnr=means[0], ssim=means[1], scores=scores)
        except FileNotFoundError:
            rec["status"] = "等待逐图记录"
        except (TypeError, ValueError, OverflowError, OSError, csv.Error) as exc:
            rec["status"] = f"记录无效（{exc}）"
    return records, warnings


@lru_cache(maxsize=1)
def resamplers(n, repeats, seed):
    """Reuse identical image draws across all steps without caching any metrics."""
    rng = random.Random(seed)
    return [itemgetter(*rng.choices(range(n), k=n)) for _ in range(repeats)]


def bootstrap(diffs, repeats, seed):
    """Resample paired image differences jointly for both metrics."""
    n = len(diffs)
    samples = resamplers(n, repeats, seed)

    def quantile(xs, p):
        index = p * (len(xs) - 1)
        k = int(index)
        return xs[k] + (index - k) * (xs[k + 1] - xs[k])

    result = {"n_pairs": n}
    for name, vals in zip(METRICS, zip(*diffs)):
        draws = sorted(sum(draw(vals)) / n for draw in samples)
        result["delta_" + name] = math.fsum(vals) / n
        result[name + "_ci_low"] = quantile(draws, 0.025)
        result[name + "_ci_high"] = quantile(draws, 0.975)
    return result


def differences(scores, reference):
    ids = sorted(scores)
    return ids, [(scores[i][0] - reference[i][0], scores[i][1] - reference[i][1]) for i in ids]


def joint_comparisons(runs, repeats, seed):
    joint = runs.get("joint6", {})
    eligible = {}
    for name in CONTROLS:
        control = runs.get(name, {})
        eligible[name] = {s for s in joint.keys() & control.keys()
                          if "scores" in joint[s] and "scores" in control[s]
                          and joint[s]["scores"].keys() == control[s]["scores"].keys()}
    common = set.intersection(*eligible.values())
    results = []
    for name in CONTROLS:
        step = max(common or eligible[name], default=None)
        row = dict(experiment=name, step=step, status="等待完整同图配对")
        if step is not None:
            ref = runs[name][step]
            _, diffs = differences(joint[step]["scores"], ref["scores"])
            row.update(bootstrap(diffs, repeats, seed))
            row["status"] = "参数量相同" if joint[step]["params"] == ref["params"] else "参数量不同"
        results.append(row)
    return results


def compare(root, names, repeats, seed):
    runs, warnings, summary, details = {}, [], [], []
    for name in names:
        runs[name], notices = load_run(root / name)
        warnings.extend(f"{name} · {msg}" for msg in notices)
    steps = sorted({step for run in runs.values() for step in run})
    for step in steps or [None]:
        base = runs["baseline"].get(step, {}).get("scores")
        for name, run in runs.items():
            rec = dict(run.get(step, {"status": "暂无该步验证记录"}))
            scores = rec.pop("scores", None)
            rec.update(experiment=name, step=step)
            summary.append(rec)
            if not scores or name == "baseline":
                continue
            if not base:
                rec["status"] = "本组完整，等待同步基线"
            elif base.keys() != scores.keys():
                rec["status"] = "原图 ID 与基线不一致"
            else:
                ids, diffs = differences(scores, base)
                rec.update(bootstrap(diffs, repeats, seed))
                rec["status"] = "已配对"
                details.append((name, step, list(zip(ids, diffs))))
    return summary, details, warnings, joint_comparisons(runs, repeats, seed)


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ") if value is not None else "—"


def interval(rec, metric):
    if "n_pairs" not in rec:
        return None
    return (f"{rec['delta_' + metric]:+.6f} [{rec[metric + '_ci_low']:+.6f}, "
            f"{rec[metric + '_ci_high']:+.6f}]")


def markdown(summary, details, warnings, direct, repeats, seed):
    lines = ["# DIV2K ×4 验证进度", "",
             f"每个检查点需有 {N_IMAGES} 张不同原图。按相同步数和原图 ID 配对，正值表示提升。",
             f"区间为按原图有放回抽样 {repeats:,} 次的 95% 百分位置信区间，随机种子为 {seed}。区间仅反映图像抽样波动，未涵盖重复训练差异或多次比较。",
             "空白项表示数据不足或不适用。完整仅指该步验证记录齐全，训练可能仍在继续。", "",
             "## joint6 与三组对照的直接比较", "",
             "差值为 joint6 减各对照。优先使用四组最新共同验证步数。四组尚未齐全时，各行使用该对最新可比步数。区间包含零时，差异方向仍不确定。", "",
             "| 对照 | 步数 | 状态 | ΔPSNR (dB) [95% CI] | ΔSSIM [95% CI] |",
             "|---|---:|---|---:|---:|"]
    for rec in direct:
        values = [rec["experiment"], rec["step"], rec["status"], *(interval(rec, m) for m in METRICS)]
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    lines += ["", "## 各步验证与基线比较", "", "下表及逐图明细的差值为实验组减 baseline。", "",
              "| 步数 | 实验 | 状态 | 张数 | PSNR (dB) | SSIM | ΔPSNR [95% CI] | ΔSSIM [95% CI] | 累计秒 | 参数量 |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for rec in summary:
        values = [rec.get(k) for k in ("step", "experiment", "status", "n")]
        values.extend(f"{rec[m]:.6f}" if m in rec else None for m in METRICS)
        values.extend(interval(rec, m) for m in METRICS)
        values.extend([rec.get("elapsed_sec"), rec.get("params")])
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    if warnings:
        lines.extend(["", "## 读取提示", ""] + ["- " + cell(msg) for msg in warnings])
    for name, step, pairs in details:
        lines += ["", f"<details><summary>{cell(name)} · 第 {step} 步逐图配对差值</summary>", "",
                  "| 原图 ID | ΔPSNR (dB) | ΔSSIM |", "|---|---:|---:|"]
        lines.extend(f"| {cell(i)} | {p:+.6f} | {s:+.6f} |" for i, (p, s) in pairs)
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="汇总 ×4 验证记录与相同步数配对差值")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--experiments", nargs="+", help="实验目录名，可含尚未开始的组。默认扫描所有子目录")
    parser.add_argument("--bootstrap", type=int, default=5000, help="每组重采样次数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap 必须至少为 2")
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    names = args.experiments or [p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    names = ["baseline"] + sorted(set(names) - {"baseline"})
    summary, details, warnings, direct = compare(root, names, args.bootstrap, args.seed)
    for suffix, encoding in [("csv", "utf-8-sig"), ("md", "utf-8")]:
        with NamedTemporaryFile("w", dir=root, encoding=encoding, newline="", delete=False) as fp:
            if suffix == "csv":
                writer = csv.DictWriter(fp, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(summary)
            else:
                fp.write(markdown(summary, details, warnings, direct, args.bootstrap, args.seed))
        Path(fp.name).replace(root / ("summary." + suffix))
    print(f"summary.md + summary.csv: {len(summary)} rows, {len(details)} paired comparisons")


if __name__ == "__main__":
    main()
