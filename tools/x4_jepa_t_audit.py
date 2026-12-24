"""CPU-only audit for the T coefficient series. The default arm is T."""
import argparse
import itertools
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
from train_x4 import atomic_json, digest, read_csv
from x4_jepa_gh_audit import (ROOT, BASE_SHA, STEPS, check, check_export, check_optimizer,
                              load, original_ema)
from x4_jepa_j_audit import verify_tensors
from x4_jepa_s_audit import (EVAL, GDIR, JDIR, OUT as SDIR, check_sampling, check_sources,
                             check_table, read_json)

AUX = {"T": .005, "T2": .01, "T3": .02}


def parse_arm(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--arm", choices=tuple(AUX), default="T")
    return parser.parse_args().arm


def run_dirs(arm):
    """Newest first. The second entry is the primary validation control."""
    series = tuple(AUX)
    names = reversed(series[:series.index(arm) + 1])
    return {**{k: ROOT / ("jepa_" + k.lower()) for k in names},
            "S": SDIR, "J": JDIR, "G": GDIR}


def configs(arm="T"):
    prior = read_json(SDIR / "config.json")
    check(prior["aux_weight"] == .0005, "unexpected S coefficient")
    runs = run_dirs(arm)
    settings = {k: read_json(path / "config.json") for k, path in runs.items() if k in AUX}
    for k, cfg in settings.items():
        check(cfg == dict(prior, aux_weight=AUX[k]), f"{k} differs from the expected coefficient-only change")
    # S's original check also compares against J, whose coefficient is .0005.
    # All file paths, hashes, architecture settings and comparison digests are shared.
    check_sources(prior)
    return settings[arm]


def check_predictor(last, reference, base, cfg, arm="T"):
    head = last["head"][arm]
    verify_tensors(f"{arm} predictor", head, reference["head"]["S"])
    check(sum(v.numel() for v in head.values()) == cfg["head_params"] == 127004 and
          head["readout.3.weight"].shape == (224, 192), "wrong SST target predictor")
    optimizer = last["opt"][arm]
    groups = optimizer["param_groups"]
    check([len(g["params"]) for g in groups] == [len(base), len(head)], "Adam parameter groups")
    factor = .55 + .45 * math.cos(math.pi * (STEPS - 1) / STEPS)
    for group, key in zip(groups, ("lr", "head_lr")):
        check(math.isclose(group["lr"], cfg[key] * factor, rel_tol=1e-8), f"final {key}")
    template = {**base, **{"head." + k: v for k, v in reference["head"]["S"].items()}}
    return check_optimizer(optimizer, arm, template)


def training_records(arm, checkpoints, status, training_check):
    out = run_dirs(arm)[arm]
    last = checkpoints[arm]
    controls = [k for k in checkpoints if k not in (arm, "G", "J")]
    details = last["details"]
    check([r["step"] for r in details] == list(range(1, 21)), "first 20 target records")
    for k in controls:
        check(torch.equal(last["g"], checkpoints[k]["g"]), f"{arm}/{k} final crop RNG")
        check(details == checkpoints[k]["details"], f"{arm}/{k} crop or teacher target hashes")
    for key in ("x_sha", "target_sha"):
        check(len({r[key] for r in details}) == 20 and
              all(re.fullmatch("[0-9a-f]{64}", r[key]) for r in details), key)
    # Pass absolute paths so the shared CSV checker reads this arm's own tables.
    losses = check_table(out / "loss.csv", last["loss"],
                         ("step", arm, arm + "_aux", arm + "_fft", arm + "_share"))
    check(status["loss"] == losses and [r["step"] for r in losses] == [1, 5, *range(10, STEPS+1, 10)],
          f"{arm} loss schedule or status")
    for row in losses:
        check(row[arm] >= 0 and row[arm + "_fft"] >= 0 and -1e-6 <= row[arm + "_aux"] <= 2.000001
              and 0 <= row[arm + "_share"] <= 1.000001, f"loss range at step {row['step']}")
    first = {}
    for mode in (*controls, "J"):
        prior = checkpoints[mode]
        fields = {"rgb": "", "fft": "_fft", "share": "_share"}
        if mode != "J":
            fields["aux"] = "_aux"
        first[mode] = {label: abs(losses[0][arm + suffix] - prior["loss"][0][mode + suffix])
                       for label, suffix in fields.items()}
        check(prior["loss"][0]["step"] == 1 and max(first[mode].values()) < 1e-6,
              f"first batch differs from {mode}")
    keys = (arm, "teacher", "student")
    timing = check_table(out / "timings.csv", last["ms"], ("step", *keys))
    check([r["step"] for r in timing] == list(range(1, STEPS + 1)), "missing timing rows")
    check(all(min(r[k] for k in keys) > 0 and math.isclose(r[arm], r["teacher"] + r["student"],
              rel_tol=1e-5, abs_tol=.002) for r in timing), "CUDA time components")
    medians = {k: float(np.median([r[k] for r in timing[10:]])) for k in keys}
    check(medians == training_check["median_cuda_ms"], "median timing discrepancy")
    return dict(matched_batches=len(details), logged_input_target_hash_pairs=len(details),
                first_batch_abs_diff=first[controls[0]], loss_finite=True, loss_rows=len(losses),
                timing_rows=len(timing), median_cuda_ms=medians,
                **{f"same_sampling_as_{k}": True for k in controls},
                **{f"first_batch_matches_{k}": True for k in first},
                **{f"first_batch_abs_diff_{k}": v for k, v in first.items() if k != controls[0]})


def validation(last, status, seed, arm="T"):
    runs = run_dirs(arm)
    primary = tuple(runs)[1]
    check(last["valid"] == status["valid"] == read_json(runs[arm] / "scores.json") and
          [r["step"] for r in last["valid"]] == list(EVAL), "validation history differs")
    ids = [f"{n:04d}" for n in range(801, 901)]
    draw = np.random.default_rng(seed).integers(0, 100, (20000, 100))
    for stats in last["valid"]:
        step = stats["step"]
        scores = {}
        for k, directory in (*runs.items(), ("EMA", ROOT / "analysis" / "reference")):
            filename = "CUST-Small_params_ema.csv" if k == "EMA" else f"valid_{step:06d}.csv"
            rows = read_csv(directory / filename)
            check([r["id"] for r in rows] == ids, f"{k} validation IDs at {step}")
            prefix = "" if k == "EMA" else k + "_"
            data = np.array([[float(r[prefix + m]) for m in ("psnr", "ssim")] for r in rows])
            check(np.isfinite(data).all(), f"{k} validation values")
            if k != "EMA":
                expected = [stats[k]["psnr"], stats[k]["ssim"]]
                check(np.allclose(data.mean(0), expected, rtol=0, atol=1e-10), f"{k} means at {step}")
            scores[k] = data
        if step == 0:
            check(all(np.array_equal(v, scores["EMA"]) for v in scores.values()), "initial EMA scores")
        for other in scores:
            if other == arm:
                continue
            key = arm if other == primary else arm + other
            gap = scores[arm][:, 0] - scores[other][:, 0]
            lo, hi = np.quantile(gap[draw].mean(1), [.025, .975])
            expected = [stats[key][v] for v in ("delta", "low", "high", "wins")]
            check(np.allclose([gap.mean(), lo, hi, (gap > 0).sum()], expected, rtol=0, atol=1e-10),
                  f"{arm}-{other} paired validation at {step}")


def parameter_changes(base, checkpoints):
    def vector(state):
        return torch.cat([state[k].detach().double().flatten() for k in base])
    start = vector(base)
    delta = {k: vector(c["net"][k]) - start for k, c in checkpoints.items()}
    norms = {k: float(v.norm()) for k, v in delta.items()}
    check(all(math.isfinite(v) and v > 0 for v in norms.values()), "invalid update norm")
    pairs = {}
    for a, b in itertools.combinations(delta, 2):
        distance = float((delta[a] - delta[b]).norm())
        cosine = float(torch.dot(delta[a], delta[b])) / (norms[a] * norms[b])
        pairs[f"{a}-{b}"] = dict(l2_distance=distance, update_cosine=cosine)
    magnitude = float(start.norm())
    return dict(base_l2=magnitude, update_l2=norms,
                relative_update_l2={k: v / magnitude for k, v in norms.items()}, pairs=pairs)


@torch.no_grad()
def audit(arm="T"):
    runs = run_dirs(arm)
    out = runs[arm]
    status = read_json(out / "status.json")
    check(status["stage"] == "complete" and status["step"] == status["steps"] == STEPS,
          f"{arm} must finish training and validation first")
    cfg = configs(arm)
    finished = read_json(out / "check.json")
    flags = ["original_unchanged", "frozen_teacher"]
    flags.extend(f"same_sampling_as_{k}" for k in runs if k not in (arm, "G"))
    check(finished["steps"] == STEPS and finished["matched_batches"] == 20
          and finished["aux_weight"] == cfg["aux_weight"] and finished["mask_replay"] == STEPS * cfg["batch"]
          and all(finished[k] is True for k in flags), f"{arm} final checks")
    base = original_ema()
    checkpoints, changed, exports = {}, {}, {}
    for mode, directory in runs.items():
        state = load(directory / "last.pt")
        check(state["step"] == STEPS, f"{mode} checkpoint step")
        checkpoints[mode] = state
        path = directory / f"{mode}_{STEPS:06d}.pt"
        changed[mode] = check_export(mode, load(path), state["net"][mode], base)
        exports[mode] = digest(path)
    t, s, j = (checkpoints[k] for k in (arm, "S", "J"))
    check(all(set(t[key]) == {arm} for key in ("net", "head", "opt")), f"{arm} groups")
    sampling = check_sampling(t, j, cfg)
    for i, k in enumerate(runs):
        if k in (arm, "J", "G"):
            continue
        old = read_json(runs[k] / "analysis" / "audit.json")
        check(old["passed"] and old["export_sha256"] == {m: exports[m] for m in tuple(runs)[i:]},
              f"{k} reference exports changed")
        check(sampling["reconstructed_masks_sha256"] == old["reconstructed_masks_sha256"],
              f"{k}/{arm} mask records")
    count = check_predictor(t, s, base, cfg, arm)
    records = training_records(arm, checkpoints, status, finished)
    validation(t, status, cfg["seed"], arm)
    return dict(passed=True, device="cpu", step=STEPS, base_sha256=BASE_SHA, original_unchanged=True,
                teacher_sha256=cfg["teacher_sha"], teacher_source_hashes_match=True,
                teacher_params=cfg["teacher_params"], student_params=cfg["params"], head_params=cfg["head_params"],
                aux_weight=cfg["aux_weight"], only_config_change="aux_weight", optimizer_steps=STEPS,
                optimizer_states=count, all_exports_match=True, export_sha256=exports, changed_tensors=changed,
                validation_steps=list(EVAL), parameter_changes=parameter_changes(base, checkpoints),
                **sampling, **records)


if __name__ == "__main__":
    arm = parse_arm(__doc__)
    torch.set_num_threads(1)
    report = audit(arm)
    directory = run_dirs(arm)[arm] / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "audit.json", report)
    print(json.dumps(report, allow_nan=False))
