"""Replay only released CUST EMA and S on the step-500 J/G evaluation regions."""
import json
import sys

sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import cust_windows
import x4_cust_region_probe as probe
from train_x4 import MAN, RUN, atomic_json, digest, get_pair, read_csv, require, write_rows
from x4_cust_dino import MODEL, SHA, network, tensor
from x4_jepa_j_local import AN as J_ANALYSIS, SEED, STEP

OUT = RUN / "jepa_s"
AN = OUT / "analysis"
WEIGHTS = OUT / f"S_{STEP:06d}.pt"
PRIOR = J_ANALYSIS / "regions.csv"
SUBSETS = ("top", "rest", "window", "outside")
CONTROLS = ("J", "G", "EMA")
BOOTSTRAPS = 20000


def inputs():
    valid = read_csv(MAN / "valid_x4.csv")
    old = read_csv(PRIOR)
    summary = json.loads(PRIOR.with_suffix(".json").read_text(encoding="utf-8"))
    original = read_csv(RUN / "analysis" / "reference" / "CUST-Small_params_ema.csv")
    current = read_csv(OUT / f"valid_{STEP:06d}.csv")
    ids = [f"{n:04d}" for n in range(801, 901)]
    require(all([r["id"] for r in rows] == ids for rows in (valid, old, original, current)),
            "wrong image order or incomplete validation")
    require(all(r["dataset"] == "DIV2K" and r["scale"] == "4" and r["split"] == "valid"
                and all(r[k].startswith("valid/DIV2K/") for k in ("hr", "lr")) for r in valid),
            "expected DIV2K validation x4")
    require((summary["step"], summary["seed"], summary["fraction"], summary["n"]) ==
            (STEP, SEED, .20, len(valid)), "different J regional protocol")
    for name in SUBSETS:
        for mode in CONTROLS:
            scores = np.array([float(r[f"{mode}_{name}"]) for r in old])
            require(abs(scores.mean() - summary[name]["psnr"][mode]) < 1e-9,
                    f"inconsistent historical {mode} {name} scores")
    return valid, old, original, current


def regions(raw, i, old):
    # Match x4_jepa_j_local, including the image-specific tie breaker.
    require(raw.shape[:2] == (8, 2) and torch.isfinite(raw).all(), "invalid EMA MEDA maps")
    change = (raw / raw.mean((-1, -2), keepdim=True).clamp_min(1e-10)).mean(0)[1]
    h, w = change.shape
    n = h * w
    count = round(.20 * n)
    tie = np.random.default_rng(SEED + i + 1).random(n)
    order = np.lexsort((tie, -change.flatten().cpu().double().numpy()))
    # Exactly one 8x8 window per complete 16x16 tile. The partial fringe
    # participates in top/rest but is excluded from both window and outside.
    tiles = raw[:, 1].unfold(1, 16, 16).unfold(2, 16, 16).reshape(8, -1, 16, 16)
    score = (tiles / tiles.mean((-1, -2), keepdim=True).clamp_min(1e-10)).mean(0)
    chosen = F.avg_pool2d(score[:, None], 8, 1).flatten(1).argmax(1).cpu().numpy()
    col = np.arange(16)[None, None, :] - chosen[:, None, None] % 9
    line = np.arange(16)[None, :, None] - chosen[:, None, None] // 9
    selected = (col >= 0) & (col < 8) & (line >= 0) & (line < 8)
    grid = np.arange(n).reshape(h, w)[:h//16*16, :w//16*16].reshape(h//16, 16, w//16, 16)
    grid = grid.transpose(0, 2, 1, 3).reshape(-1, 16, 16)
    require(len(chosen) == len(grid) > 0 and np.all(selected.sum((1, 2)) == 64), "window geometry")
    require((n, count, len(grid)) == tuple(int(old[k]) for k in ("eligible", "selected", "tiles")),
            f"J/EMA region counts changed at {old['id']}")
    return dict(top=order[:count], rest=order[count:], window=grid[selected], outside=grid[~selected]), grid


def errors(sr, target, expected, label):
    rgb2y = target.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1) / 255.
    err = ((sr - target) * rgb2y).sum(1, keepdim=True).square()
    actual = float(10 * torch.log10(255**2 / err[:, :, 4:-4, 4:-4].mean()))
    drift = abs(actual - float(expected))
    require(drift < 1e-4, f"{label} full-image PSNR drift {drift}")
    mse = probe.blocks(F.avg_pool2d(err, 4, 4)[0, 0]).flatten().cpu().double().numpy()
    require(np.isfinite(mse).all() and mse.sum() > 0, f"{label} invalid MSE")
    return mse, drift


def paired(rows):
    idx = np.random.default_rng(SEED).integers(0, len(rows), (BOOTSTRAPS, len(rows)))
    result = {}
    for name in SUBSETS:
        values = {k: np.array([r[f"{k}_{name}"] for r in rows]) for k in (*CONTROLS, "S")}
        result[name] = {"psnr": {k: float(v.mean()) for k, v in values.items()}}
        for k in CONTROLS:
            diff = values["S"] - values[k]
            lo, hi = np.quantile(diff[idx].mean(1), [.025, .975])
            result[name]["S-" + k] = dict(mean=float(diff.mean()), low=float(lo), high=float(hi),
                                          wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cust_windows.install()
    valid, old, original, current = inputs()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    require(state["step"] == STEP and state["mode"] == "S", "wrong S export")
    nets = {"EMA": network(), "S": network()}
    nets["S"].load_state_dict(state["params"], strict=True)
    hooks = [b.meda.lth.register_forward_hook(probe.energy_hook) for b in nets["EMA"].feats]
    rows = []
    worst = {"EMA": 0., "S": 0.}
    worst_region = 0.
    try:
        for i, item in enumerate(valid):
            probe.scores.clear()
            lr, hr = get_pair(item, False)
            x, y = tensor(lr) / 255., tensor(hr)
            prior = old[i]
            row = dict(id=item["id"], eligible=int(prior["eligible"]), selected=int(prior["selected"]),
                       tiles=int(prior["tiles"]))
            for mode, net in nets.items():
                sr = net(x).clamp(0, 1).mul(255.).round()
                if mode == "EMA":
                    require(len(probe.scores) == 8, "missing EMA hooks")
                    indices, grid = regions(torch.stack(probe.scores), i, prior)
                expected = original[i]["psnr"] if mode == "EMA" else current[i]["S_psnr"]
                mse, drift = errors(sr, y, expected, f"{mode} {item['id']}")
                worst[mode] = max(worst[mode], drift)
                require(len(mse) == row["eligible"], "MSE grid mismatch")
                if mode == "EMA":
                    row["ema_error_share"] = float(mse[indices["top"]].sum() / mse.sum())
                    row["window_share"] = float(mse[indices["window"]].sum() / mse[grid].sum())
                    for key in ("ema_error_share", "window_share"):
                        require(abs(row[key] - float(prior[key])) < 1e-6, f"{item['id']} region drift {key}")
                for name, selected in indices.items():
                    value = mse[selected].mean()
                    require(value > 0, f"zero MSE {item['id']} {name}")
                    key = f"{mode}_{name}"
                    row[key] = float(10 * np.log10(255**2 / value))
                    if mode == "EMA":
                        gap = abs(row[key] - float(prior[key]))
                        require(gap < 1e-4, f"{item['id']} {key} drift {gap}")
                        worst_region = max(worst_region, gap)
                del sr
            for mode in ("G", "J"):
                for name in SUBSETS:
                    key = f"{mode}_{name}"
                    row[key] = float(prior[key])
            rows.append(row)
            if (i + 1) % 10 == 0:
                print("Fixed regions", i + 1, flush=True)
    finally:
        for handle in hooks:
            handle.remove()
        probe.scores.clear()
    require(digest(MODEL) == SHA, "original CUST changed")
    report = dict(n=len(rows), step=STEP, source="released EMA MEDA changes, fixed for all arms",
                  cached=["J", "G"], replayed=["EMA", "S"], prior_sha256=digest(PRIOR),
                  model_sha256=SHA, student_sha256=digest(WEIGHTS), seed=SEED, fraction=.2,
                  window_fraction=.25, n_bootstrap=BOOTSTRAPS, blocks=sum(r["eligible"] for r in rows),
                  selected=sum(r["selected"] for r in rows), tiles=sum(r["tiles"] for r in rows),
                  max_full_psnr_error=max(worst.values()), max_full_psnr_error_by_model=worst,
                  max_ema_region_psnr_error=worst_region,
                  window_share=float(np.mean([r["window_share"] for r in rows])),
                  error_share=float(np.mean([r["ema_error_share"] for r in rows])), **paired(rows))
    AN.mkdir(parents=True, exist_ok=True)
    write_rows(AN / "regions.csv", rows)
    atomic_json(AN / "regions.json", report)
    print(report["window"], report["top"])


if __name__ == "__main__":
    main()
