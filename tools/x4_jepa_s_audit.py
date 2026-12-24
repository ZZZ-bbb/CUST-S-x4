"""CPU-only final audit for S. Never construct the CUDA teacher or training runner."""
import hashlib
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import x4_sst_encoder as sst
from train_x4 import MAN, atomic_json, digest, read_csv
from x4_jepa_gh_audit import (ROOT, BASE_SHA, STEPS, check, check_export, check_optimizer,
                              load, original_ema)
from x4_jepa_j_audit import verify_tensors

OUT = ROOT / "jepa_s"
JDIR = ROOT / "jepa_j"
GDIR = ROOT / "jepa_gh"
EVAL = (0, 100, STEPS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_sources(cfg):
    previous = read_json(JDIR / "config.json")
    shared = ("steps", "validation", "seed", "batch", "patch", "train", "valid", "scale",
              "params", "aux_weight", "fft_weight", "lr", "head_lr", "optimizer", "precision",
              "schedule", "base_sha", "validation_sha", "train_sha", "mask", "torch", "device")
    check(all(cfg[k] == previous[k] for k in shared), "J/S comparison settings changed")
    check((cfg["steps"], cfg["batch"], cfg["params"], cfg["base_sha"]) ==
          (STEPS, 4, 309213, BASE_SHA), "CUST initialization or budget")
    for split, key in (("train", "train_sha"), ("valid", "validation_sha")):
        check(digest(MAN / f"{split}_x4.csv") == cfg[key], f"{split} manifest changed")
    for step in EVAL:
        expected = [digest(d / f"valid_{step:06d}.csv") for d in (GDIR, JDIR)]
        check(cfg["reference_digest"][str(step)] == expected, f"reference changed at {step}")
    check(cfg["teacher_sha"] == sst.SHA == digest(sst.WEIGHTS), "SST weights changed")
    check(cfg["teacher_rev"] == sst.REV and cfg["hf_rev"] == sst.HF_REV, "teacher revisions")
    check(all(digest(sst.SRC / name) == value for name, value in sst.CHECKS.items()), "SST sources")
    # Read tensor metadata only. Source/weight hashes cover the original bytes.
    teacher = torch.load(sst.WEIGHTS, weights_only=True, map_location="meta")["params_ema"]
    check(sum(t.numel() for t in teacher.values()) == cfg["teacher_params"] == 34888675,
          "SST parameter count")
    check(teacher["proj.weight"].shape == (224, 3, 3, 3) and cfg["teacher_dim"] == sst.DIM == 224,
          "SST projection")


def check_sampling(last, ref, cfg):
    g = last["g"]
    check(g.dtype == ref["g"].dtype == torch.uint8 and g.numel() and torch.equal(g, ref["g"]),
          "final crop RNG differs from J")
    path = JDIR / "windows.csv"
    check(digest(path) == cfg["mask_sha"], "J mask file changed")
    rows = read_csv(path)
    check(len(rows) == len(ref["details"]) == STEPS * cfg["batch"], "J mask count")
    starts = []
    for i, (r, saved) in enumerate(zip(rows, ref["details"]), 1):
        start = int(r["guided"])
        check(int(r["crop"]) == saved["crop"] == i and start == saved["guided"] and 0 <= start <= 80,
              f"J mask index at crop {i}")
        starts.append(start)
    starts = np.array(starts)[:, None, None]
    y, x = np.ogrid[:16, :16]
    dy, dx = y - starts // 9, x - starts % 9
    masks = (dy >= 0) & (dy < 8) & (dx >= 0) & (dx < 8)
    check((masks.sum((1, 2)) == 64).all(), "reconstructed mask area")
    return dict(same_sampling_as_J=True, rng_sha256=hashlib.sha256(g.numpy().tobytes()).hexdigest(),
                mask_sha256=cfg["mask_sha"], mask_records=len(rows), mask_records_match_J=True,
                reconstructed_masks_sha256=hashlib.sha256(masks.tobytes()).hexdigest())


def check_head(last, ref, cfg, base):
    template = dict(ref["head"]["J"])
    template["readout.3.weight"] = torch.empty(sst.DIM, 192)
    template["readout.3.bias"] = torch.empty(sst.DIM)
    head = last["head"]["S"]
    verify_tensors("S predictor", head, template)
    check(sum(t.numel() for t in head.values()) == cfg["head_params"] == 127004, "S predictor size")
    optimizer = last["opt"]["S"]
    groups = optimizer["param_groups"]
    check([len(g["params"]) for g in groups] == [len(base), len(template)], "Adam groups")
    decay = .55 + .45 * math.cos(math.pi * (STEPS - 1) / STEPS)
    for group, key in zip(groups, ("lr", "head_lr")):
        check(math.isclose(group["lr"], cfg[key] * decay, rel_tol=1e-8), f"final {key}")
    params = {**base, **{"head." + k: v for k, v in template.items()}}
    return check_optimizer(optimizer, "S", params)


def check_table(filename, expected, fields):
    rows = read_csv(OUT / filename)
    check(len(rows) == len(expected) > 0, f"{filename} row count")
    for i, (r, saved) in enumerate(zip(rows, expected), 1):
        check(r.keys() == saved.keys() == set(fields), f"{filename} columns")
        for key, value in r.items():
            check(math.isfinite(float(value)) and float(value) == float(saved[key]),
                  f"{filename} row {i} field {key} nonfinite or inconsistent")
    return expected


def check_training(last, ref):
    losses = check_table("loss.csv", last["loss"], ("step", "S", "S_aux", "S_fft", "S_share"))
    check([r["step"] for r in losses] == [1, 5, *range(10, STEPS + 1, 10)], "loss schedule")
    for r in losses:
        check(r["S"] >= 0 and r["S_fft"] >= 0 and -1e-6 <= r["S_aux"] <= 2.000001
              and 0 <= r["S_share"] <= 1.000001, f"loss range at {r['step']}")
    # The prediction targets and output widths differ. No equality test on auxiliary loss.
    first = ref["loss"][0]
    j_log = read_csv(JDIR / "loss.csv")[0]
    check(first["step"] == int(j_log["step"]) == 1, "missing initial J step")
    differences = {}
    for metric, suffix in (("rgb", ""), ("fft", "_fft"), ("share", "_share")):
        expected = first["J" + suffix]
        differences[metric] = abs(losses[0]["S" + suffix] - expected)
        check(float(j_log["J" + suffix]) == expected and differences[metric] < 1e-6,
              f"first batch {metric} differs from J")
    details = last["details"]
    check([r["step"] for r in details] == list(range(1, 21)), "input/target hash log")
    for k in ("x_sha", "target_sha"):
        check(all(re.fullmatch("[0-9a-f]{64}", r[k]) for r in details) and
              len({r[k] for r in details}) == len(details), f"invalid or repeated {k}")
    keys = ("S", "teacher", "student")
    timing = check_table("timings.csv", last["ms"], ("step", *keys))
    check([r["step"] for r in timing] == list(range(1, STEPS + 1)), "timing steps")
    check(all(min(r[k] for k in keys) > 0 and math.isclose(r["S"], r["teacher"] + r["student"],
              rel_tol=1e-5, abs_tol=.002) for r in timing), "invalid elapsed time components")
    medians = {k: float(np.median([r[k] for r in timing[10:]])) for k in keys}
    return dict(loss_rows=len(losses), loss_finite=True, first_batch_matches_J=True,
                first_batch_abs_diff=differences, logged_input_target_hash_pairs=len(details),
                timing_rows=len(timing), median_cuda_ms=medians)


def check_validation(last):
    check(last["valid"] == read_json(OUT / "scores.json") and
          [r["step"] for r in last["valid"]] == list(EVAL), "validation checkpoints")
    ids = [f"{n:04d}" for n in range(801, 901)]
    for result in last["valid"]:
        step = result["step"]
        rows = read_csv(OUT / f"valid_{step:06d}.csv")
        check([r["id"] for r in rows] == ids, f"validation IDs {step}")
        for metric in ("psnr", "ssim"):
            values = np.array([float(r["S_" + metric]) for r in rows])
            check(np.isfinite(values).all() and abs(values.mean() - result["S"][metric]) < 1e-10,
                  f"validation mean {step} {metric}")
            if step == 0:
                ema = read_csv(ROOT / "analysis" / "reference" / "CUST-Small_params_ema.csv")
                check([r["id"] for r in ema] == ids and
                      np.array_equal(values, [float(r[metric]) for r in ema]), "initial EMA scores")


def changes(base, states):
    def vector(state):
        return torch.cat([state[k].detach().double().flatten() for k in base])
    start = vector(base)
    delta = {k: vector(state) - start for k, state in states.items()}
    norms = {k: float(v.norm()) for k, v in delta.items()}
    check(all(math.isfinite(v) and v > 0 for v in norms.values()), "invalid update norm")
    pair = {}
    for a, b in (("S", "J"), ("S", "G"), ("J", "G")):
        dist = float((delta[a] - delta[b]).norm())
        cosine = float(torch.dot(delta[a], delta[b])) / (norms[a] * norms[b])
        pair[f"{a}-{b}"] = dict(l2_distance=dist, update_cosine=cosine)
    return dict(base_l2=float(start.norm()), update_l2=norms,
                relative_update_l2={k: v / float(start.norm()) for k, v in norms.items()}, pairs=pair)


@torch.no_grad()
def audit():
    cfg = read_json(OUT / "config.json")
    check_sources(cfg)
    base = original_ema()
    states, changed, exports = {}, {}, {}
    for k, path in (("S", OUT), ("J", JDIR), ("G", GDIR)):
        checkpoint = load(path / "last.pt")
        check(checkpoint["step"] == STEPS, f"{k} not at final step")
        file = path / f"{k}_{STEPS:06d}.pt"
        states[k] = checkpoint["net"][k]
        changed[k] = check_export(k, load(file), states[k], base)
        exports[k] = digest(file)
        if k == "S":
            last = checkpoint
        elif k == "J":
            ref = checkpoint
    check(all(set(last[k]) == {"S"} for k in ("net", "head", "opt")), "unexpected S groups")
    optimizer_count = check_head(last, ref, cfg, base)
    sampling = check_sampling(last, ref, cfg)
    logs = check_training(last, ref)
    check_validation(last)
    return dict(passed=True, device="cpu", step=STEPS, base_sha256=BASE_SHA, original_unchanged=True,
                teacher_sha256=sst.SHA, teacher_source_hashes_match=True, teacher_params=cfg["teacher_params"],
                student_params=cfg["params"], head_params=cfg["head_params"], optimizer_steps=STEPS,
                optimizer_states=optimizer_count, all_exports_match=True, export_sha256=exports,
                changed_tensors=changed, validation_steps=list(EVAL), parameter_changes=changes(base, states),
                **sampling, **logs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = audit()
    directory = OUT / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "audit.json", report)
    print(json.dumps(report, allow_nan=False))
