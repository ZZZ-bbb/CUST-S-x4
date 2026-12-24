"""Evaluate T, T2 or T3 on fixed DIV2K regions. Replay EMA to recover mask coordinates."""
import json
import sys

sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch

import cust_windows
import x4_cust_region_probe as probe
import x4_jepa_s_local as prior
from train_x4 import MAN, atomic_json, digest, get_pair, read_csv, require, write_rows
from x4_cust_dino import MODEL, SHA, network, tensor
from x4_jepa_s_local import BOOTSTRAPS, SEED, STEP, SUBSETS, errors, regions
from x4_jepa_t_audit import parse_arm, run_dirs


def controls(arm):
    return (*tuple(run_dirs(arm))[1:-1], "EMA", "G")


def inputs(arm="T"):
    runs = run_dirs(arm)
    valid, cached, original, _ = prior.inputs()
    config = json.loads((runs[arm] / "config.json").read_text(encoding="utf-8"))
    require(config["validation_sha"] == digest(MAN / "valid_x4.csv") and config["base_sha"] == SHA,
            f"{arm} manifest or EMA initialization changed")
    current = read_csv(runs[arm] / f"valid_{STEP:06d}.csv")
    ids = [r["id"] for r in valid]
    require([r["id"] for r in current] == ids, f"{arm} validation IDs")
    # Verify each link in the history J -> S -> T -> T2 as applicable.
    source = prior.PRIOR
    known = ["J", "G", "EMA"]
    for mode in reversed(tuple(runs)[1:-2]):
        path = runs[mode] / "analysis" / "regions.csv"
        rows = read_csv(path)
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        require(report["prior_sha256"] == digest(source) and report["model_sha256"] == SHA
                and report["student_sha256"] == digest(runs[mode] / f"{mode}_{STEP:06d}.pt"),
                f"{mode} region provenance")
        require((report["step"], report["seed"], report["fraction"], report["window_fraction"], report["n"])
                == (STEP, SEED, .20, .25, 100), f"different {mode} region protocol")
        require([r["id"] for r in rows] == ids, f"{mode} region IDs")
        for name in SUBSETS:
            for k in (*known, mode):
                key = f"{k}_{name}"
                values = np.array([float(r[key]) for r in rows])
                require(abs(values.mean() - report[name]["psnr"][k]) < 1e-9, f"{mode} cache {key}")
                if k in known:
                    earlier = np.array([float(r[key]) for r in cached])
                    tolerance = 1e-4 if mode == "S" and k == "EMA" else 0
                    require(np.allclose(values, earlier, atol=tolerance, rtol=0), f"{mode} prior {key}")
        known.append(mode)
        source, cached = path, rows
    return valid, cached, original, current, source


def paired(rows, arm="T"):
    references = controls(arm)
    idx = np.random.default_rng(SEED).integers(0, len(rows), (BOOTSTRAPS, len(rows)))
    summary = {}
    for name in SUBSETS:
        values = {k: np.array([r[f"{k}_{name}"] for r in rows]) for k in (*references, arm)}
        summary[name] = {"psnr": {k: float(v.mean()) for k, v in values.items()}}
        for k in references:
            diff = values[arm] - values[k]
            lo, hi = np.quantile(diff[idx].mean(1), [.025, .975])
            summary[name][arm + "-" + k] = dict(mean=float(diff.mean()), low=float(lo), high=float(hi),
                                                 wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
    return summary


def regional_scores(mse, indices, row, mode):
    require(len(mse) == row["eligible"], f"MSE grid mismatch {row['id']}")
    result = {}
    for name, selected in indices.items():
        value = mse[selected].mean()
        require(value > 0, f"zero {mode} MSE {row['id']} {name}")
        result[f"{mode}_{name}"] = float(10 * np.log10(255**2 / value))
    return result


@torch.inference_mode()
def main(arm="T"):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cust_windows.install()
    out = run_dirs(arm)[arm]
    weights = out / f"{arm}_{STEP:06d}.pt"
    references = controls(arm)
    valid, cached, original, current, source = inputs(arm)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    require(state["step"] == STEP and state["mode"] == arm, f"wrong {arm} export")
    selector, student = network(), network()
    student.load_state_dict(state["params"], strict=True)
    hooks = [b.meda.lth.register_forward_hook(probe.energy_hook) for b in selector.feats]
    rows = []
    worst = {"EMA": 0., arm: 0.}
    worst_region = 0.
    try:
        for i, item in enumerate(valid):
            old = cached[i]
            row = dict(id=old["id"], eligible=int(old["eligible"]), selected=int(old["selected"]),
                       tiles=int(old["tiles"]), ema_error_share=float(old["ema_error_share"]),
                       window_share=float(old["window_share"]))
            for k in references:
                for name in SUBSETS:
                    key = f"{k}_{name}"
                    row[key] = float(old[key])

            lr, hr = get_pair(item, False)
            x, y = tensor(lr) / 255., tensor(hr)
            # Recover coordinates solely from the released EMA's LR activations.
            probe.scores.clear()
            sr = selector(x).clamp(0, 1).mul(255.).round()
            require(len(probe.scores) == 8, "missing EMA hooks")
            indices, grid = regions(torch.stack(probe.scores), i, old)
            ema_mse, drift = errors(sr, y, original[i]["psnr"], f"EMA {item['id']}")
            worst["EMA"] = max(worst["EMA"], drift)
            replay = regional_scores(ema_mse, indices, row, "EMA")
            gap = max(abs(row[key] - value) for key, value in replay.items())
            require(gap < 1e-4, f"EMA region PSNR drift {item['id']} {gap}")
            worst_region = max(worst_region, gap)
            top_share = ema_mse[indices["top"]].sum() / ema_mse.sum()
            window_share = ema_mse[indices["window"]].sum() / ema_mse[grid].sum()
            require(abs(top_share - row["ema_error_share"]) < 1e-6
                    and abs(window_share - row["window_share"]) < 1e-6,
                    f"EMA region share drift {item['id']}")
            del sr

            sr = student(x).clamp(0, 1).mul(255.).round()
            mse, drift = errors(sr, y, current[i][arm + "_psnr"], f"{arm} {item['id']}")
            worst[arm] = max(worst[arm], drift)
            row.update(regional_scores(mse, indices, row, arm))
            rows.append(row)
            del sr
            if len(rows) % 10 == 0:
                print(arm, "fixed regions", len(rows), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        probe.scores.clear()
    require(digest(MODEL) == SHA, "original CUST changed")
    result = dict(n=len(rows), step=STEP, source="released EMA MEDA changes, fixed for all arms",
                  cached=list(references), replayed=["EMA", arm], prior_sha256=digest(source),
                  model_sha256=SHA, student_sha256=digest(weights), seed=SEED, fraction=.20,
                  window_fraction=.25, n_bootstrap=BOOTSTRAPS, blocks=sum(r["eligible"] for r in rows),
                  selected=sum(r["selected"] for r in rows), tiles=sum(r["tiles"] for r in rows),
                  max_full_psnr_error=max(worst.values()), max_full_psnr_error_by_model=worst,
                  max_ema_region_psnr_error=worst_region,
                  window_share=float(np.mean([r["window_share"] for r in rows])),
                  error_share=float(np.mean([r["ema_error_share"] for r in rows])), **paired(rows, arm))
    directory = out / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    write_rows(directory / "regions.csv", rows)
    atomic_json(directory / "regions.json", result)
    print(result["window"], result["top"])


if __name__ == "__main__":
    main(parse_arm(__doc__))
