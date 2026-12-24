"""CPU-only verification of completed G/H runs. Writes just analysis/audit.json."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from x4_cust_ref import CUSTNet


ROOT = Path(__file__).resolve().parents[1] / "runs" / "x4"
OUT = ROOT / "jepa_gh"
BASE = ROOT / "analysis" / "reference" / "cust_small_x4.pth"
BASE_SHA = "0c7f4fe58b6819e2f1e23b8af293d2bde734f9e7327ec6bf5739f16b41cfab29"
STEPS = 500
MODES = ("G", "H")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def original_ema():
    check(hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA, "original CUST SHA-256 changed")
    ema = load(BASE)["params_ema"]
    model = CUSTNet(dim=30, upscaling_factor=4, patch_size=[12, 14, 16, 18] * 2,
                    window_size=8, group_size=10)
    model.load_state_dict(ema, strict=True)
    check(sum(p.numel() for p in model.parameters()) == 309213, "unexpected CUST-Small size")
    # Use the module's parameter order, matching the optimizer's single group.
    return dict(model.named_parameters())


def check_sampling(last):
    # The older checkpoint includes NumPy scalar metrics. Only allow them here.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        history = load(ROOT / "jepa" / "last.pt")
    check(last["step"] == history["step"] == STEPS, "both checkpoints must be at step 500")
    current, original = last["g"], history["g"]
    check(current.dtype == original.dtype == torch.uint8 and current.numel() > 0
          and torch.equal(current, original), "crop RNG state differs from the A-D run")
    return hashlib.sha256(current.numpy().tobytes()).hexdigest()


def check_optimizer(opt, mode, ema):
    ids = [p for group in opt["param_groups"] for p in group["params"]]
    state = opt["state"]
    check(len(ids) == len(set(ids)) == len(ema) and set(ids) == set(state),
          f"{mode} optimizer has missing, duplicate or unexpected parameter states")
    for i, ref in zip(ids, ema.values()):
        check(float(state[i]["step"]) == STEPS, f"{mode} parameter {i} missed an update")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state[i][key]
            check(moment.shape == ref.shape and torch.isfinite(moment).all(),
                  f"{mode} parameter {i} invalid Adam {key}")
    return len(ids)


def check_export(mode, exported, saved, ema):
    check(exported["step"] == STEPS and exported["mode"] == mode, f"{mode} export metadata")
    params = exported["params"]
    check(params.keys() == saved.keys() == ema.keys(), f"{mode} parameter names")
    changed = 0
    for key, ref in ema.items():
        tensor = params[key]
        check(tensor.shape == ref.shape and tensor.dtype == ref.dtype == saved[key].dtype
              and torch.isfinite(tensor).all() and torch.equal(tensor, saved[key]),
              f"{mode} invalid or mismatched exported parameter {key}")
        changed += int(not torch.equal(tensor, ref))
    check(changed > 0, f"{mode} did not change from the original EMA")
    return changed


def check_loss(stream, history):
    reader = csv.DictReader(stream)
    fields = reader.fieldnames or []
    required = {"step", "G", "H", "G_aux", "H_aux", "H_weighted"}
    check(len(fields) == len(set(fields)) and required.issubset(fields), "invalid loss.csv header")
    rows = list(reader)
    check(rows and len(rows) == len(history), "loss.csv empty or incomplete")
    log_steps = [1, 5, *range(10, STEPS + 1, 10)]
    check([int(r["step"]) for r in rows] == log_steps, "missing or unordered loss rows")
    for step, row, expected in zip(log_steps, rows, history):
        check(row.keys() == expected.keys(), f"invalid loss row {step}")
        for name, value in row.items():
            check(math.isfinite(float(value)) and float(value) == float(expected[name]),
                  f"nonfinite or mismatched loss at step {step}, field {name}")
    return len(rows)


def audit():
    ema = original_ema()
    last = load(OUT / "last.pt")
    rng_sha = check_sampling(last)
    check(set(last["net"]) == set(last["opt"]) == set(MODES), "unexpected net or optimizer groups")
    groups = {}
    for mode in MODES:
        count = check_optimizer(last["opt"][mode], mode, ema)
        export = load(OUT / f"{mode}_{STEPS:06d}.pt")
        changed = check_export(mode, export, last["net"][mode], ema)
        groups[mode] = dict(optimizer_steps=STEPS, optimizer_states=count,
                            export_matches_last=True, changed_tensors=changed)
    with (OUT / "loss.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = check_loss(stream, last["loss"])
    return dict(passed=True, device="cpu", step=STEPS, base_sha256=BASE_SHA,
                original_unchanged=True, params=309213, state_tensors=len(ema),
                sampling_state_matches_jepa=True, sampling_state_sha256=rng_sha,
                loss_rows=rows, loss_finite=True, groups=groups)


def main():
    torch.set_num_threads(1)
    report = audit()
    path = OUT / "analysis" / "audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
