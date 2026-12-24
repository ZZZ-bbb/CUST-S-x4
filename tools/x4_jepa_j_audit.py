"""Audit final R/J checkpoints and training logs on CPU. No training imports."""
import csv
import hashlib
import json
import math
import os
import sys

sys.dont_write_bytecode = True
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from x4_jepa_gh_audit import (ROOT, BASE_SHA, STEPS, check, load, original_ema,
                              check_export, check_optimizer)

OUT = ROOT / "jepa_j"
MODES = ("R", "J")
FIELDS = ("step", "R", "J", "R_aux", "J_aux", "R_fft", "J_fft", "R_share", "J_share")


def reference(last):
    # Only the historical A-D file contains NumPy scalar metrics.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        history = load(ROOT / "jepa" / "last.pt")
    check(history["step"] == last["step"] == STEPS, "both final checkpoints required")
    hashes = {}
    for name in ("g", "mg"):
        a, b = last[name], history[name]
        check(a.dtype == b.dtype == torch.uint8 and a.numel() and torch.equal(a, b),
              f"R/J {name} does not match historical D")
        hashes[name] = hashlib.sha256(a.numpy().tobytes()).hexdigest()
    return hashes, history["head"]["D"], history["loss"][0]["D_aux"]


def verify_tensors(label, tensors, template):
    check(tensors.keys() == template.keys(), f"{label} parameter names")
    for name, value in tensors.items():
        ref = template[name]
        check(value.shape == ref.shape and value.dtype == ref.dtype and torch.isfinite(value).all(),
              f"{label} invalid tensor {name}")


def log_rows(name, expected):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    check(rows and len(rows) == len(expected), f"{name} missing records")
    check(len(reader.fieldnames) == len(set(reader.fieldnames)), f"{name} duplicate columns")
    for i, (row, saved) in enumerate(zip(rows, expected), 1):
        check(row.keys() == saved.keys(), f"{name} row {i} columns")
        for key, value in row.items():
            check(math.isfinite(float(value)) and float(value) == float(saved[key]),
                  f"{name} row {i} field {key} nonfinite or differs from checkpoint")
    return expected


def check_logs(last, first_d_aux):
    losses = log_rows("loss.csv", last["loss"])
    windows = log_rows("windows.csv", last["details"])
    check(set(losses[0]) == set(FIELDS), "unexpected loss fields")
    check([row["step"] for row in losses] == [1, 5, *range(10, STEPS + 1, 10)], "loss schedule")
    check(abs(losses[0]["R_aux"] - first_d_aux) < 1e-5, "initial random target differs from D")
    check(len(windows) == 4 * STEPS, "expected four crops per step")
    for i, row in enumerate(windows, 1):
        a, b = row["random"], row["guided"]
        check(row["crop"] == i and 0 <= a <= 80 and 0 <= b <= 80, f"crop {i} coordinates")
        area = (8 - abs(a // 9 - b // 9)) * (8 - abs(a % 9 - b % 9))
        check(row["overlap"] == area and row["guided_score"] >= row["random_score"],
              f"crop {i} inconsistent MEDA choice")
        for key in ("random_share", "guided_share"):
            check(0 <= row[key] <= 1.000001, f"crop {i} invalid {key}")
    start = 0
    for row in losses:
        stop = 4 * row["step"]
        for mode in MODES:
            check(row[mode] >= 0 and row[mode + "_fft"] >= 0 and -1e-6 <= row[mode + "_aux"] <= 2.000001
                  and 0 <= row[mode + "_share"] <= 1.000001, f"{mode} invalid loss at step {row['step']}")
        # Both windows.csv shares use J's prediction. Only guided_share maps to a loss column.
        guided = np.mean([w["guided_share"] for w in windows[start:stop]])
        check(abs(guided - row["J_share"]) < 1e-6, f"J share mismatch at step {row['step']}")
        start = stop
    return len(losses), len(windows)


def audit():
    base = original_ema()
    last = load(OUT / "last.pt")
    hashes, head, first_d_aux = reference(last)
    check(all(set(last[name]) == set(MODES) for name in ("net", "head", "ema", "opt")), "R/J keys")
    check(sum(p.numel() for p in head.values()) == 89562, "wrong D predictor")
    # The optimizer has two ordered groups, the backbone followed by the D predictor.
    template = {**base, **{"head." + k: v for k, v in head.items()}}
    groups = {}
    for mode in MODES:
        opt = last["opt"][mode]
        check([len(g["params"]) for g in opt["param_groups"]] == [len(base), len(head)],
              f"{mode} optimizer group sizes")
        count = check_optimizer(opt, mode, template)
        export = load(OUT / f"{mode}_{STEPS:06d}.pt")
        changed = check_export(mode, export, last["net"][mode], base)
        teacher = last["ema"][mode]
        verify_tensors(mode + " teacher", teacher, base)
        verify_tensors(mode + " predictor", last["head"][mode], head)
        for other in (base, last["net"][mode]):
            check(any(not torch.equal(teacher[k], other[k]) for k in base if k.startswith("feats.")),
                  f"{mode} teacher stale or identical to student")
        groups[mode] = dict(optimizer_steps=STEPS, optimizer_states=count, export_matches_last=True,
                            changed_tensors=changed, ema_lag=True, head_params=89562)
    nloss, nwin = check_logs(last, first_d_aux)
    return dict(passed=True, device="cpu", step=STEPS, base_sha256=BASE_SHA, original_unchanged=True,
                params=309213, state_tensors=len(base), same_sampling_as_D=True, random_masks_as_D=True,
                rng_state_sha256=hashes, loss_rows=nloss, loss_finite=True, window_rows=nwin, groups=groups)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = audit()
    path = OUT / "analysis" / "audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps(report))
