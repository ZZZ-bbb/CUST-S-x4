"""Compare G/H parameter gradients at the unchanged CUST-Small EMA on 20 train batches.

Run from the workspace root with py -3.11 -B tools/x4_jepa_gh_grad.py.
No optimizer, model updates, validation images or evaluation checkpoints are used.
"""
import json
import math
from statistics import median

from train_x4_jepa_gh import (
    BATCH, FFT, FRACTION, MAN, OUT, SEED, SHA, F, atomic_json, cust_windows,
    cv2, digest, frequency, network, prev, read_csv, region_forward, require,
    torch, tr, write_rows,
)


BATCHES = 20
PARAMS = 309_213
DEST = OUT / "analysis"


class TrainReplay(tr.Data):
    """Keep the original Data.sample arithmetic but cache only the images it selects."""

    def __init__(self, rows):
        # Data.__init__ also loads the validation split. Plan the two RNG draws per
        # batch on a separate generator, retaining original manifest indices.
        self.train = rows
        plan = torch.Generator(device=tr.DEVICE).manual_seed(SEED)
        draws = []
        for _ in range(BATCHES):
            draws.append(torch.randint(len(rows), (BATCH,), device=tr.DEVICE, generator=plan))
            torch.rand((2, BATCH), device=tr.DEVICE, generator=plan)
        self.draws = torch.stack(draws).tolist()
        self.expected_state = plan.get_state()
        selected = sorted({idx for batch in self.draws for idx in batch})
        offsets = [[-1, 0, 0] for _ in rows]
        total = 0
        for idx in selected:
            row = rows[idx]
            h, w = int(row["lr_height"]), int(row["lr_width"])
            offsets[idx] = [total, h, w]
            total += h * w
        self.pix = torch.empty((total, 51), dtype=torch.uint8, device=tr.DEVICE)
        for idx in selected:
            offset, h, w = offsets[idx]
            packed = tr.packed((rows[idx], False))  # Validates both train image checksums.
            require(packed.shape == (h * w, 51), "unexpected packed train shape")
            self.pix[offset:offset + h * w].copy_(torch.from_numpy(packed))
        self.index = torch.tensor(offsets, device=tr.DEVICE)
        self.axis = torch.arange(tr.PATCH, device=tr.DEVICE)
        self.mask = None


def first_batch_check(rgb, fft, weighted):
    a = read_csv(prev.OUT / "loss.csv")[0]
    gh = read_csv(OUT / "loss.csv")[0]
    require(int(a["step"]) == int(gh["step"]) == 1, "missing first-step reference")
    reference = {"A": float(a["A"])}
    reference.update({k: float(gh[k]) for k in ("G", "H", "G_aux", "H_aux", "H_weighted")})
    measured = dict(A=rgb, G=rgb, H=rgb, G_aux=fft, H_aux=fft, H_weighted=weighted)
    differences = {k: abs(v - reference[k]) for k, v in measured.items()}
    require(all(v < 1e-6 for v in differences.values()), f"first-batch mismatch: {differences}")
    return dict(reference=reference, observed=measured, abs_error=differences, tolerance=1e-6)


def gradient_stats(net, params, x, y):
    # One forward for all objectives at identical weights, inputs and MEDA scores.
    sr, weights = region_forward(net, x)
    require(not weights.requires_grad and torch.allclose(weights.mean(1), torch.ones_like(weights[:, 0])),
            "MEDA weights must be detached and normalized per crop")
    rgb = F.l1_loss(sr, y)
    fft = frequency(sr, y)  # Includes the 0.05 factor.
    blocks = F.avg_pool2d((sr - y).abs().mean(1, keepdim=True), 16, 16).flatten(1)
    require(torch.allclose(blocks.mean(), rgb), "unaligned HR blocks")
    weighted = (weights * blocks).mean()

    def gradient(loss, keep_graph):
        parts = torch.autograd.grad(loss, params, retain_graph=keep_graph)
        # The forward and backward are FP32. Accumulate dot products in FP64.
        return torch.cat([p.reshape(-1) for p in parts]).double()

    r = gradient(rgb, True)
    f = gradient(fft, True)
    w = gradient(weighted, False)
    g, h = r + f, w + f
    rn, fn, wn, gn, hn = [v.norm() for v in (r, f, w, g, h)]
    dn = (w - r).norm()
    metrics = dict(
        rgb_loss=rgb.detach(), fft_loss=fft.detach(), weighted_rgb_loss=weighted.detach(),
        rgb_norm=rn, fft_norm=fn, weighted_rgb_norm=wn, g_norm=gn, h_norm=hn,
        weighted_delta_norm=dn, fft_over_rgb=fn / rn, cos_rgb_fft=r.dot(f) / (rn * fn),
        weighted_delta_over_g=dn / gn, cos_g_h=g.dot(h) / (gn * hn),
    )
    result = dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
    require(all(math.isfinite(v) for v in result.values()), "nonfinite gradient statistic")
    return result


def main():
    cfg = json.loads((OUT / "config.json").read_text(encoding="utf8"))
    manifest = MAN / "train_x4.csv"
    expected = dict(seed=SEED, batch=BATCH, patch=tr.PATCH, train=800, scale=4, params=PARAMS,
                    precision="fp32", train_sha=digest(manifest), base_sha=SHA,
                    fft_weight=FFT, top_fraction=FRACTION, lr_block=4, ratio=2)
    require(all(cfg[k] == v for k, v in expected.items()), "G/H training settings changed")
    rows = read_csv(manifest)
    require([r["id"] for r in rows] == [f"{i:04d}" for i in range(1, 801)], "train ID order")
    require(all(r["split"] == "train" and r["dataset"] == "DIV2K" and r["scale"] == "4"
                and all(r[k].startswith("train/DIV2K/") for k in ("lr", "hr")) for r in rows),
            "expected only DIV2K x4 training rows")
    tr.BATCH = BATCH
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    sampler = torch.Generator(device=tr.DEVICE).manual_seed(SEED)
    cust_windows.install()
    data = TrainReplay(rows)
    net = network().requires_grad_(True).train()
    params = tuple(net.parameters())
    require(sum(p.numel() for p in params) == PARAMS, "unexpected CUST parameter count")
    initial = torch.cat([p.detach().reshape(-1) for p in params])
    values = []
    for step, ids in enumerate(data.draws, 1):
        x, y, _ = data.sample(sampler)
        metrics = gradient_stats(net, params, x, y)
        if step == 1:
            first = first_batch_check(metrics["rgb_loss"], metrics["fft_loss"], metrics["weighted_rgb_loss"])
            print("First batch verified", first["observed"], flush=True)
        values.append(dict(step=step, train_ids=" ".join(rows[i]["id"] for i in ids), **metrics))
    require(torch.equal(sampler.get_state(), data.expected_state), "sampler sequence changed")
    require(torch.equal(initial, torch.cat([p.detach().reshape(-1) for p in params])),
            "the EMA starting parameters changed")
    medians = {k: median(row[k] for row in values) for k in metrics}
    report = dict(
        **expected, batches=BATCHES, crops=BATCHES * BATCH, fixed_ema=True, optimizer_steps=0,
        sampler_state_verified=True, first_batch=first, median=medians,
        definitions=dict(fft="grad(0.05 * FFTLoss)", g="rgb + fft", h="weighted_rgb + fft",
                         weighted_delta_over_g="norm(weighted_rgb - rgb) / norm(g)",
                         aggregation="median of per-batch scalars at the initial EMA"),
    )
    DEST.mkdir(parents=True, exist_ok=True)
    write_rows(DEST / "grad.csv", values)
    atomic_json(DEST / "grad.json", report)
    print(json.dumps(medians, indent=2), flush=True)


if __name__ == "__main__":
    main()
