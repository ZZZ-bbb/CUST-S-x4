"""One fixed, resumable x4 test comparison after DIV2K model selection.

py -3.11 -B tools/x4_recovery_holdout.py --preflight parent original wide six seven
py -3.11 -B tools/x4_recovery_holdout.py parent original wide six seven

The first command is validation-only, CPU-only, and writes nothing. The second
command freezes the ordered selection before opening any test images. Reuse
that exact invocation to resume. No model is selected from the test scores.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from x4_four_eval import SHA, TEACHER, count, read, reference, setup, stamp, tr
from x4_recovery_eval import BASE, D4, FOLDER, load

OUT = FOLDER / "holdout"
SPLITS = ("train_x4.csv", "valid_x4.csv", "flickr2k_x4_unique.csv", "test.csv")
METRICS = ("psnr", "ssim")
require = tr.require


def candidates(tags):
    """Validate all model and validation hashes before any holdout access."""
    require(len(tags) >= 2 and tags[0] == "parent", "Specify parent first, then one or more candidates")
    require(len(set(t.casefold() for t in tags)) == len(tags), "Duplicate labels")
    require(all(t.isidentifier() and t.casefold() != "holdout" for t in tags), "Invalid label")
    valid_sha = tr.digest(tr.MAN / "valid_x4.csv")
    ref = reference()
    models, metadata = {}, {}
    for tag in tags:
        folder = FOLDER / tag
        file = folder / "summary.json"
        info = read(file)
        path = (BASE / info["file"]).resolve()
        require(path.is_relative_to(BASE.resolve()) and path.is_file(), "Invalid weight path for " + tag)
        require(info["name"] == tag and info["manifest"] == valid_sha and info["n"] == 100,
                "Missing or mismatched validation for " + tag)
        require(info["teacher"] == SHA and tr.digest(path) == info["sha"], "Weight hash differs for " + tag)
        passes = info["passes"]
        require(type(passes) is int and passes in (1, 2, 4, 8), "Invalid pass count for " + tag)
        if tag == "parent":
            require(info["sha"] == SHA == tr.digest(TEACHER) and passes == 1 and info["parameters"] == 296013,
                    "parent must be the original single-pass eight-block model")
        csv = folder / "per_image.csv"
        require(tr.digest(csv) == info["csv_sha"], "Validation CSV changed for " + tag)
        rows = tr.read_csv(csv)
        require([r["id"] for r in rows] == [r["id"] for r in ref], "Invalid validation order")
        for metric in (*METRICS, "delta"):
            mean = math.fsum(float(r[metric]) for r in rows) / len(rows)
            require(abs(mean - info[metric]) < 1e-8, f"{tag} validation {metric} mismatch")
        for a, b in zip(rows, ref):
            require(abs(float(a["psnr"]) - float(b["psnr"]) - float(a["delta"])) < 1e-8,
                    "Validation baseline differs for " + tag)
        model = load(path, "cpu").eval()
        require(count(model) == info["parameters"] == sum(t.numel() for t in model.state_dict().values()),
                "Parameter count differs for " + tag)
        require(all(p.dtype == torch.float32 and p.isfinite().all().item() for p in model.parameters()),
                "Non-FP32 or non-finite weights for " + tag)
        models[tag] = model if passes == 1 else D4(model, passes).eval()
        metadata[tag] = dict(file=info["file"], sha=info["sha"], parameters=info["parameters"],
                             passes=passes, validation_sha=tr.digest(file), validation_csv_sha=info["csv_sha"],
                             validation_psnr=info["psnr"], validation_ssim=info["ssim"])
        print(tag, info["parameters"], "parameters,", passes, "pass(es), DIV2K", info["psnr"], flush=True)
    return models, metadata


@contextmanager
def exclusive(folder):
    """OS releases this writer lock even after an interrupted process."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "writer.lock").open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def freeze(folder, selection):
    path = folder / "selection.json"
    if not path.exists():
        require(not any((folder / f).exists() for f in ("checkpoint.json", "summary.json", "per_image.csv")),
                "Holdout records already exist without their selection")
        tr.atomic_json(path, selection)
    require(read(path) == selection, "The holdout is locked. Use the original labels, order, weights and device.")
    return tr.digest(path)


def disjoint(rows):
    """check_manifest already verifies the physical files and DIV2K hashes."""
    used = {r[k] for r in rows for k in ("hr_sha256", "lr_sha256")}
    require(len(used) == 2 * len(rows), "Duplicate holdout files")
    counts = {}
    for name, n in zip(SPLITS[:-1], (800, 100, 2591)):
        data = tr.read_csv(tr.MAN / name)
        require(len(data) == n, "Unexpected split size " + name)
        require(all(r["split"] == ("valid" if name == "valid_x4.csv" else "train") and
                    r["scale"] == "4" for r in data), "Invalid split " + name)
        require(used.isdisjoint(r[k] for r in data for k in ("lr_sha256", "hr_sha256")),
                "Test file also present in " + name)
        counts[name] = n
    return counts


def compare(rows, tags, sizes):
    def mean(values):
        result = {}
        for tag in tags:
            result[tag] = {k: math.fsum(v[tag][k] for v in values) / len(values) for k in METRICS}
            point, ref = result[tag], result["parent"]
            delta = point["psnr"] - ref["psnr"]
            point.update(delta=delta, ds=point["ssim"]-ref["ssim"],
                         passes_threshold=None if tag == "parent" else delta > -.15)
        return result

    def aggregate(items):
        values = [{t: {k: float(r[t+"_"+k]) for k in METRICS} for t in tags} for r in items]
        return dict(n=len(items), means=mean(values))

    require(len(rows) == sum(sizes.values()), "Incomplete image count")
    groups = {}
    for name, n in sizes.items():
        group = [r for r in rows if r["dataset"] == name]
        require(len(group) == n, "Wrong count for " + name)
        groups[name] = aggregate(group)
    macro = dict(n=len(rows), weighting="dataset", means=mean([g["means"] for g in groups.values()]))
    return dict(groups=groups, macro=macro, pooled=dict(**aggregate(rows), weighting="image"))


def describe(report):
    lines = ["# ×4 压缩模型五套测试集复核", "",
             "模型和前向次数在读取测试图像前确定，随后对每个模型逐图重新推理。以八块模型 parent 为基准。"
             "下表差值均为当前模型减去基准。目标按未舍入的平均 PSNR 差严格大于 −0.15 dB 判断。", "",
             "整图 FP32 推理，关闭 TF32。RGB 限幅并四舍五入至 8 位，去掉 4 个高分辨率边界像素，在 BT.601 Y 上计算 PSNR 和 SSIM。"
             "SSIM 使用 11×11 高斯窗，标准差为 1.5。", "",
             "| 模型 | 参数量 | 前向次数 | DIV2K 验证 PSNR | 权重 SHA256 |", "|---|---:|---:|---:|---|"]
    for name, model in report["models"].items():
        lines.append(f"| {name} | {model['parameters']:,} | {model['passes']} | {model['validation_psnr']:.5f} | {model['sha']} |")
    lines += ["", "五集等权为五个集合均值的算术平均。逐图等权为所有 328 张图像的算术平均，两种口径分别报告。"]
    for label, group in [("五集等权", report["macro"]), ("逐图等权", report["pooled"]), *report["groups"].items()]:
        lines += ["", f"## {label} · {group['n']} 张", "",
                  "| 模型 | PSNR (dB) | Δ PSNR (dB) | SSIM | Δ SSIM | 损失 < 0.15 dB |",
                  "|---|---:|---:|---:|---:|:---:|"]
        for name, v in group["means"].items():
            ok = "基准" if name == "parent" else "是" if v["passes_threshold"] else "否"
            lines.append(f"| {name} | {v['psnr']:.5f} | {v['delta']:+.5f} | {v['ssim']:.6f} | {v['ds']:+.6f} | {ok} |")
    lines += ["", "按文件 SHA256 核验，测试图像与 DIV2K 训练、验证及去重的 Flickr2K 训练清单无相同文件。"
              "文件哈希检查未覆盖重新编码、近似场景或外部预训练来源。", "",
              "[冻结记录](selection.json) · [逐图分数](per_image.csv) · [汇总](summary.json)", ""]
    return "\n".join(lines)


def rows_digest(rows):
    return hashlib.sha256(json.dumps(rows, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def restore(folder, lock_sha, manifest, tags):
    path = folder / "checkpoint.json"
    if not path.exists():
        require(not (folder / "per_image.csv").exists(), "Holdout checkpoint is missing")
        return [], 0.
    state = read(path)
    rows = state["rows"]
    require(state["selection_sha"] == lock_sha and state["rows_sha"] == rows_digest(rows), "Invalid checkpoint")
    require(len(rows) <= len(manifest), "Too many rows")
    for r, m in zip(rows, manifest):
        require((r["dataset"], r["id"]) == (m["dataset"], m["id"]), "Holdout order changed")
        for t in tags:
            for k, d in (("psnr", "delta"), ("ssim", "ds")):
                val = r[t+"_"+k]
                require(math.isfinite(val) and val - r["parent_"+k] == r[t+"_"+d], "Invalid metric")
    return rows, state["seconds"]


@torch.inference_mode()
def run(tags, models, metadata, device):
    from x4_benchmark import SIZE, check_manifest, load_images, tensor, scores
    setup()
    selection = dict(version=1, labels=tags, models=metadata, counts=SIZE, scale=4, device=device,
                     hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                     torch=str(torch.__version__), manifests={f:tr.digest(tr.MAN / f) for f in SPLITS},
                     scoring="FP32, TF32 off, round to RGB uint8, Y PSNR/SSIM, shave 4 HR pixels")
    lock_sha = freeze(OUT, selection)
    final = OUT / "summary.json"
    csv = OUT / "per_image.csv"
    if final.exists():
        done = read(final)
        require(done["selection_sha"] == lock_sha and done["csv_sha"] == tr.digest(csv), "Result changed")
        require(compare(tr.read_csv(csv), tags, SIZE) == {k:done[k] for k in ("groups","macro","pooled")},
                "Summary changed")
        (OUT / "README.md").write_text(describe(done), encoding="utf-8")
        print("Already verified. No test images read.", flush=True)
        return
    print(stamp(), "Selection locked. Checking 656 file hashes...", flush=True)
    manifest = check_manifest()
    split_counts = disjoint(manifest)
    rows, elapsed = restore(OUT, lock_sha, manifest, tags)
    start = time.monotonic()
    def save(stage):
        seconds = round(elapsed + time.monotonic()-start, 2)
        status = dict(stage=stage, updated=stamp(), selection_sha=lock_sha, processed=len(rows),
                      total=len(manifest), seconds=seconds, labels=tags)
        tr.atomic_json(OUT / "checkpoint.json", dict(**status, rows=rows, rows_sha=rows_digest(rows)))
        tr.atomic_json(OUT / "status.json", status)
        if device == "cuda" and OUT == FOLDER / "holdout":
            from x4_four_eval import update
            update(stage='holdout_done' if stage=='complete' else 'holdout', name='holdout',
                   step=len(rows),steps=len(manifest),extra_cfg=None,extra_loss=[],extra_valid=[],
                   point=dict(labels=tags,seconds=seconds))
        print(stamp(), stage, len(rows), "/", len(manifest), rows[-1]["dataset"] if rows else "",
              seconds, "seconds", flush=True)
        return seconds
    save("running")
    for net in models.values():
        net.to(device).eval()
    with ThreadPoolExecutor(max_workers=3 if device == "cuda" else 1) as pool:
        for j in range(len(rows), len(manifest)):
            item = manifest[j]
            low, high = load_images(item)
            inp = tensor(low) if device == "cuda" else torch.from_numpy(low.copy()).permute(2,0,1)[None].float()
            inp = inp / 255.
            out = dict(dataset=item["dataset"], id=item["id"])
            pending = {}
            for name, model in models.items():
                pred = model(inp)
                require(pred.shape == (1, 3, *high.shape[:2]) and pred.isfinite().all().item(), name)
                rgb = pred[0].clamp(0, 1).mul(255.).round().byte().permute(1,2,0).cpu().numpy()
                pending[name] = pool.submit(scores, high, rgb, 4)
            for name in tags:
                p, s = map(float, pending[name].result())
                require(math.isfinite(p) and p > 0 and -1 <= s <= 1, "Nonfinite metric for " + name)
                out[name+"_psnr"], out[name+"_ssim"] = p, s
                out[name+"_delta"], out[name+"_ds"] = p-out["parent_psnr"], s-out["parent_ssim"]
            rows.append(out)
            if len(rows) % 5 == 0 or len(rows) == len(manifest) or item["dataset"] != manifest[j+1]["dataset"]:
                save("running")
    require(tr.digest(OUT / "selection.json") == lock_sha, "Selection changed during evaluation")
    for name, info in metadata.items():
        require(tr.digest(BASE / info["file"]) == info["sha"], "Weight changed for " + name)
        require(tr.digest(FOLDER / name / "summary.json") == info["validation_sha"], "Validation changed")
    require(all(tr.digest(tr.MAN / f) == h for f,h in selection["manifests"].items()), "Manifest changed")
    tr.write_rows(csv, rows)
    result = compare(rows, tags, SIZE)
    require(compare(tr.read_csv(csv), tags, SIZE) == result, "Stored CSV differs")
    summary = dict(**selection, **result, selection_sha=lock_sha, csv_sha=tr.digest(csv),
                   disjoint_counts=split_counts, n=len(rows), seconds=round(elapsed + time.monotonic()-start,2))
    (OUT / "README.md").write_text(describe(summary), encoding="utf-8")
    tr.atomic_json(final, summary)
    save("complete")
    print("Verified", final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", help="Ordered validation labels, starting with parent")
    parser.add_argument("--preflight", action="store_true", help="CPU validation-only checks, no writes or test reads")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    nets, records = candidates(args.tags)
    if args.preflight:
        print("Validation-only checks passed. No holdout access or writes.", flush=True)
    else:
        with exclusive(OUT):
            run(args.tags, nets, records, args.device)
