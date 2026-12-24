"""R/J matched vs swapped context on fixed DIV2K validation LR crops.

CPU by default. Use --device cuda explicitly for accelerated evaluation.
No HR pixels, validation targets, training data or external benchmarks are read.
"""
import argparse
import json
import sys

sys.dont_write_bytecode = True
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from train_x4 import MAN, ROOT, atomic_json, digest, read_csv, write_rows
from train_x4_jepa import ContextPredictor, encode, masked, pooled
from train_x4_jepa_j import guided_forward
from x4_cust_ref import CUSTNet
from x4_jepa_gh_audit import BASE, BASE_SHA, STEPS, check, load
from x4_jepa_j_audit import MODES, OUT


SEED = 2304
REPEATS = 20000
MASKS = ("center", "meda")


def crop(row):
    ident = row["id"]
    expected = f"valid/DIV2K/LR_bicubic/X4/{ident}x4.png"
    check((row["dataset"], row["split"], row["scale"], row["lr"]) ==
          ("DIV2K", "valid", "4", expected), f"invalid LR manifest row {ident}")
    path = ROOT / expected
    check(digest(path) == row["lr_sha256"], f"LR checksum {ident}")
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    check(bgr is not None and bgr.shape[:2] == (int(row["lr_height"]), int(row["lr_width"])),
          f"LR image {ident}")
    top, left = [(n - 64) // 2 for n in bgr.shape[:2]]
    check(min(top, left) >= 0, f"LR crop {ident}")
    rgb = bgr[top:top+64, left:left+64, ::-1].copy()
    return torch.from_numpy(rgb).permute(2, 0, 1)


def module(state, device, predictor=False):
    model = ContextPredictor() if predictor else CUSTNet(
        dim=30, upscaling_factor=4, patch_size=[12, 14, 16, 18] * 2, window_size=8, group_size=10)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def paired_errors(student, head, x, m, target):
    # Roll the raw donor crop FIRST. Both branches use the recipient's mask
    # before encoding. Rolling precomputed predictions would change MEDA locations.
    views = torch.cat((x, x.roll(1, dims=0)))
    masks = torch.cat((m, m))
    z = head(encode(student, masked(views, masks)), masks)
    matched, swapped = z.chunk(2, dim=0)
    def error(pred):
        distance = 1 - F.cosine_similarity(pred, target, dim=-1)
        return (distance * m.flatten(1)).sum(1) / 64
    return torch.stack((error(matched), error(swapped)), dim=1)


def summarize(rows):
    rng = np.random.default_rng(SEED)
    by_image = rng.integers(0, 100, size=(REPEATS, 100))
    by_group = rng.integers(0, 25, size=(REPEATS, 25))
    def interval(values, ids):
        return np.quantile(values[ids].mean(axis=1), [0.025, 0.975]).tolist()
    results = {k: {} for k in MODES}
    for k in MODES:
        for name in MASKS:
            prefix = f"{k}_{name}_"
            a, b = np.array([[r[prefix + "matched"], r[prefix + "swapped"]] for r in rows]).T
            gap = b - a
            check(np.isfinite(gap).all(), f"{prefix}non-finite context scores")
            results[k][name] = dict(
                matched=float(a.mean()), swapped=float(b.mean()), swapped_minus_matched=float(gap.mean()),
                wins=int((gap > 0).sum()), ties=int((gap == 0).sum()),
                paired_bootstrap_95=interval(gap, by_image),
                group_bootstrap_95=interval(gap.reshape(25, 4).mean(axis=1), by_group))
    return results


@torch.inference_mode()
def run(device):
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    manifest = MAN / "valid_x4.csv"
    check(config["validation_sha"] == digest(manifest) and digest(BASE) == config["base_sha"] == BASE_SHA,
          "wrong validation manifest or original EMA")
    valid = read_csv(manifest)
    check([r["id"] for r in valid] == [f"{n:04d}" for n in range(801, 901)], "validation IDs")
    last = load(OUT / "last.pt")
    check(last["step"] == STEPS, "final checkpoint required")
    selector = module(load(BASE)["params_ema"], device)
    models = {k: (module(last["net"][k], device), module(last["head"][k], device, True),
                  module(last["ema"][k], device)) for k in MODES}
    rows = []
    for start in range(0, len(valid), 4):
        batch = valid[start:start+4]
        x = torch.stack([crop(r) for r in batch]).to(device).float() / 255
        # One original-EMA pass fixes the MEDA block for both R and J.
        _, meda, windows = guided_forward(selector, x)
        top = windows.argmax(1).cpu().tolist()
        center = torch.zeros_like(meda)
        center[:, 4:12, 4:12] = True
        check(torch.isfinite(windows).all() and (meda.sum((1, 2)) == 64).all(), "MEDA windows")
        records = [dict(id=r["id"], donor_id=batch[i-1]["id"], quartet=start//4+1,
                        meda_row=top[i]//9, meda_col=top[i]%9) for i, r in enumerate(batch)]
        for k, (student, head, teacher) in models.items():
            # The clean target never changes with the donor or choice of mask.
            target = F.layer_norm(pooled(encode(teacher, x)), (30,))
            for name, m in (("center", center), ("meda", meda)):
                values = paired_errors(student, head, x, m, target).cpu().tolist()
                for record, (a, b) in zip(records, values):
                    prefix = f"{k}_{name}_"
                    record[prefix + "matched"] = a
                    record[prefix + "swapped"] = b
                    record[prefix + "swapped_minus_matched"] = b - a
        rows.extend(records)
        if len(rows) % 20 == 0:
            print("Context", len(rows), "/ 100", flush=True)
    report = dict(
        step=STEPS, device=device, images=len(rows), groups=summarize(rows),
        checkpoint_sha256=digest(OUT / "last.pt"), selector_sha256=BASE_SHA,
        validation_sha256=config["validation_sha"], seed=SEED, bootstrap_replicates=REPEATS,
        crop="64x64 center LR", grid="16x16", block="8x8", center_origin=[4, 4],
        meda="Unmodified public EMA on clean LR, strongest of 81 windows. Zero-based grid coordinates.",
        donor="Previous image in each consecutive quartet, circular. Re-encoded with recipient mask.",
        metric="Mean hidden-token cosine distance to this model's own clean LR momentum target.",
        interpretation="Positive swapped-minus-matched favors true context. Raw errors are not comparable across models.",
        intervals="Percentile 95% paired by image and, to retain donor dependence, by 25 intact quartets.")
    directory = OUT / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    write_rows(directory / "context.csv", rows)
    atomic_json(directory / "context.json", report)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    run(args.device)
