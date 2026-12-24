"""Offline full-frame DIV2K x4 routing, using only the official LR images.

py -3.11 -B tools/x4_routes.py --pilot
py -3.11 -B tools/x4_routes.py
py -3.11 -B tools/x4_routes.py --check

The pilot uses official train IDs 1..32 for fitting and 33..48 for checks,
isolated from the production cache. Production fits on all 800 train images.
"""
import os
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "3"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from audit_bicubic import luminance
from sr_data import ROOT, ARCH, SIZES, require, decode

DEST = ROOT / "routes_x4"
RUNS = ROOT.parent / "runs" / "x4"
MODEL = "facebook/dinov2-small"
SIDE = 14
SEED = 11
VERSION = "v1"
MODES = {"joint": slice(None), "texture": slice(384, 390), "dino": slice(0, 384)}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def atomic_npz(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(path)


def inputs(pilot):
    with ExitStack() as stack:
        for split, ids in [("train", range(1, 49 if pilot else 801)), ("valid", range(801, 901))]:
            if pilot and split == "valid":
                break
            archive = ARCH / f"DIV2K_{split}_LR_bicubic_X4.zip"
            folder = ROOT / split / "DIV2K" / "LR_bicubic" / "X4"
            if archive.exists():
                require(archive.stat().st_size == SIZES[split][3], archive)
                zipfile = stack.enter_context(ZipFile(archive))
                log(f"Read {archive.name}")
            else:
                zipfile = None
                log(f"Read {folder}")
            for i in ids:
                name = f"{i:04}x4.png"
                raw = (zipfile.read(f"DIV2K_{split}_LR_bicubic/X4/{name}") if zipfile
                       else (folder / name).read_bytes())
                yield i, raw


def load_model(device):
    from transformers import Dinov2Model
    return Dinov2Model.from_pretrained(MODEL, local_files_only=True).eval().to(device)


def texture(rgb):
    """Six features per 14x14 cell. Match tools/dino_probe.py on full LR."""
    y = luminance(rgb) / 255.
    h, w = y.shape
    def blocks(a):
        return a.reshape(h // SIDE, SIDE, w // SIDE, SIDE).transpose(0, 2, 1, 3).reshape(-1, SIDE**2)
    def mean(a):
        return blocks(a).mean(axis=1)
    dx, dy = np.gradient(y)
    lap = cv2.Laplacian(y, cv2.CV_64F)
    xx, yy, xy = mean(dx * dx), mean(dy * dy), mean(dx * dy)
    mag = xx + yy + 1.e-7
    amp = np.stack([blocks(y).std(1), np.sqrt(mag), np.sqrt(mean(lap**2)),
                    np.sqrt(mean((y - cv2.GaussianBlur(y, (7, 7), 1.5))**2))], 1)
    return np.column_stack([np.log(amp + 1.e-4), (xx - yy)/mag, 2*xy/mag]).astype(np.float32)


@torch.inference_mode()
def features(rgb, model):
    h, w, c = rgb.shape
    require(c == 3 and rgb.dtype == np.uint8, "Expected RGB uint8")
    padded = np.pad(rgb, ((0, -h % SIDE), (0, -w % SIDE), (0, 0)), mode="reflect")
    tex = texture(padded)
    if model is None:
        return tex
    x = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).float() / 255.
    x = (x - torch.tensor([.485, .456, .406])[None, :, None, None]) / torch.tensor(
        [.229, .224, .225])[None, :, None, None]
    tokens = model(x.to(model.device)).last_hidden_state[0, 1:]
    require(tokens.shape == (len(tex), 384), tokens.shape)
    sem = torch.nn.functional.normalize(tokens, dim=-1).cpu().numpy()
    return np.column_stack((sem, tex))


def extract(pilot, device):
    cache = DEST / ("features_" + VERSION)
    cache.mkdir(parents=True, exist_ok=True)
    net, records, hashes, n = None, [], set(), 0
    for i, raw in inputs(pilot):
        digest = hashlib.sha256(raw).hexdigest()
        require(digest not in hashes, f"Duplicate LR image {i:04}")
        hashes.add(digest)
        path = cache / f"{i:04}.npz"
        if path.exists():
            with np.load(path) as saved:
                require(str(saved["sha256"]) == digest, f"Stale feature cache at {path}")
                h, w = map(int, saved["size"])
                f = saved["features"]
        else:
            rgb = decode(raw)
            h, w = rgb.shape[:2]
            if net is None:
                net = load_model(device)
                log(f"Offline {MODEL} commit={getattr(net.config, '_commit_hash', None)}, FP32")
            f = features(rgb, net)
            require(np.isfinite(f).all(), path)
            atomic_npz(path, size=[h, w], features=f, sha256=digest)
        length = ((h+13)//14) * ((w+13)//14)
        require(f.shape == (length, 390) and np.isfinite(f).all(), path)
        records.append(dict(id=f"{i:04}", height=h, width=w, start=n, end=n+length, sha256=digest))
        n += length
        if i == 1 or i % 100 == 0 or pilot and i % 16 == 0:
            log(f"Features {i:04}, {n} tokens")
    return records


def normalize(records, n_train, device):
    """Center and set training RMS to 1 per modality, like dino_probe.py."""
    n = records[-1]["end"]
    train_count = records[n_train-1]["end"]
    x = np.empty((n, 390), np.float32)
    first = np.zeros(390, np.float64)
    second = first.copy()
    for i, row in enumerate(records):
        path = DEST / ("features_" + VERSION) / (row["id"] + ".npz")
        with np.load(path) as archive:
            f = archive["features"]
        x[row["start"]:row["end"]] = f
        if i < n_train:
            y = f.astype(np.float64)
            first += y.sum(0)
            second += (y*y).sum(0)
    mean = first / train_count
    var = second / train_count - mean**2
    scale = np.sqrt(np.r_[np.full(384, var[:384].sum()), 6*var[384:]])
    require((scale > 0).all(), "Zero variance in training set")
    mean, scale = mean.astype("f"), scale.astype("f")
    x -= mean
    x /= scale
    require(np.isfinite(x).all(), "Non-finite input features")
    log(f"Fit tokens={train_count}, held out={n-train_count}, scaling fitted on {n_train} train images")
    return torch.from_numpy(x).to(device), mean, scale, train_count


def initial_centers(x, k):
    """k-means++ initialization on a fixed uniform subset of train tokens."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(x), min(32768, len(x)), replace=False)
    sample = x[torch.as_tensor(idx, device=x.device)]
    centers = [sample[0]]
    distance = torch.full((len(sample),), float("inf"), device=x.device)
    while len(centers) < k:
        delta = sample - centers[-1]
        distance = torch.minimum(distance, (delta*delta).sum(1))
        cdf = np.cumsum(distance.cpu().numpy(), dtype=np.float64)
        require(cdf[-1] > 0, "Too few distinct feature vectors")
        centers.append(sample[np.searchsorted(cdf, rng.random()*cdf[-1])])
    return torch.stack(centers)


def assign(x, centers):
    penalty = (centers**2).sum(1) * .5
    for block in x.split(65536):
        scores = block @ centers.T - penalty
        yield block, scores.argmax(1)


def kmeans(train, k):
    """Lloyd updates over *all* training tokens, never validation tokens."""
    centers = initial_centers(train, k)
    history = []
    for step in range(35):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=train.device)
        for x, nearest in assign(train, centers):
            groups = torch.zeros((len(x), k), device=train.device)
            groups.scatter_(1, nearest[:, None], 1.)
            sums.addmm_(groups.T, x)
            counts += groups.sum(0)
        require(counts.min().item() > 0, f"Empty cluster at step {step+1}")
        new = sums / counts[:, None]
        shift = (new-centers).norm(dim=1).max().item()
        centers = new
        history.append(shift)
        if shift < 1.e-4:
            break
    return centers, history


def expand(ids, h, w):
    cells = ids.reshape((h+13)//14, (w+13)//14)
    return cells.repeat(SIDE, axis=0).repeat(SIDE, axis=1)[:h, :w].copy()


def route_rgb(rgb, prototype, model=None):
    """Predict an arbitrary uint8 RGB LR image using frozen production prototypes.

    Pass the result of load_model("cuda") to reuse the encoder across images.
    The texture variant has no encoder dependency.
    """
    with np.load(prototype) as saved:
        mode = str(saved["method"])
        mean, scale, centers = saved["mean"], saved["scale"], saved["centers"]
    if mode == "texture":
        f = features(rgb, None)
    else:
        if model is None:
            model = load_model("cuda" if torch.cuda.is_available() else "cpu")
        f = features(rgb, model)[:, MODES[mode]]
    f = (f-mean) / scale
    ids = (f @ centers.T - .5*(centers**2).sum(1)).argmax(1).astype("u1")
    return expand(ids, *rgb.shape[:2])


def save_maps(folder, records, n_train, ids, k):
    folder.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, rows in [("train", records[:n_train]), ("valid", records[n_train:])]:
        pixels = np.zeros(k, dtype=np.int64)
        tokens = np.zeros_like(pixels)
        present = np.zeros_like(pixels)
        for row in rows:
            h, w = row["height"], row["width"]
            chunk = ids[row["start"]:row["end"]]
            label = expand(chunk, h, w)
            target = folder / (row["id"] + ".npy")
            tmp = target.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, label)
            check = np.load(tmp)
            require(check.shape == (h, w) and check.dtype == np.uint8 and
                    check.max() < k and np.array_equal(label, check), target)
            tmp.replace(target)
            counts = np.bincount(chunk, minlength=k)
            present += counts > 0
            tokens += counts
            # Partly padded right/bottom cells contribute only real LR pixels.
            pixels += np.bincount(label.ravel(), minlength=k)
        require(pixels.sum() == sum(r["height"]*r["width"] for r in rows), folder)
        stats[split] = dict(images=len(rows), tokens=tokens.tolist(),
                            pixels=pixels.tolist(), images_containing=present.tolist())
    return stats


def check(out, methods, ks, device):
    """Reopen every map and independently check shape, grid alignment and counts.

    Recompute a few train/valid predictions directly from LR PNGs, bypassing
    cached features. This detects model/feature/normalization drift.
    """
    records = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
    require(len(records) == 900, "Expected 900 DIV2K LR images")
    samples = {}
    for i in (1, 799, 801, 900):
        split = "train" if i <= 800 else "valid"
        name = f"{i:04}x4.png"
        archive = ARCH / f"DIV2K_{split}_LR_bicubic_X4.zip"
        if archive.exists():
            with ZipFile(archive) as z:
                raw = z.read(f"DIV2K_{split}_LR_bicubic/X4/{name}")
        else:
            raw = (ROOT / split / "DIV2K" / "LR_bicubic" / "X4" / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == records[i-1]["sha256"], name)
        samples[i] = decode(raw)
    net = load_model(device) if set(methods) - {"texture"} else None
    for k in ks:
        for method in methods:
            name = method + str(k)
            proto = out / (name + ".npz")
            with np.load(proto) as saved:
                require(int(saved["train_images"]) == 800 and
                        int(saved["train_tokens"]) == records[799]["end"], proto)
            stats = json.loads((out / (name + ".json")).read_text(encoding="utf-8"))
            counts = np.zeros((2, k), dtype=np.int64)
            for i, row in enumerate(records, 1):
                h, w = row["height"], row["width"]
                path = out / name / f"{i:04}.npy"
                label = np.load(path)
                require(label.dtype == np.uint8 and label.shape == (h, w) and
                        label.max() < k, path)
                counts[int(i > 800)] += np.bincount(label.ravel(), minlength=k)
                expected = expand(label[::SIDE, ::SIDE], h, w)
                require(np.array_equal(label, expected), f"Misaligned map {path}")
                if i in samples:
                    pred = route_rgb(samples[i], proto, net)
                    require(np.array_equal(pred, label), f"Prototype mismatch {path}")
            for j, split in enumerate(("train", "valid")):
                require(counts[j].tolist() == stats[split]["pixels"], name)
            log(f"PASS {name} 900 grid maps, split histograms, prototype replay on {list(samples)}")


def main():
    global LOG
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--pilot", action="store_true")
    action.add_argument("--check", action="store_true")
    p.add_argument("--methods", nargs="+", choices=list(MODES), default=list(MODES))
    p.add_argument("--ks", type=int, nargs="+", choices=[4, 6, 8, 12], default=[6, 4, 8, 12])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    train_size = 32 if args.pilot else 800
    out = DEST / "pilot48" if args.pilot else DEST
    out.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    LOG = RUNS / ("routes_pilot.log" if args.pilot else "routes_check.log" if args.check else "routes.log")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(2.1 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    log(f"Start {args}, torch={torch.__version__}, numpy={np.__version__}, seed={SEED}")
    if args.check:
        check(out, args.methods, args.ks, args.device)
        log(f"Audit complete in {time.perf_counter()-start:.1f}s")
        return
    records = extract(args.pilot, args.device)
    require(len(records) == (48 if args.pilot else 900), "Missing LR images")
    if args.device == "cuda":
        torch.cuda.empty_cache()
    (out / "inputs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    x, mean, scale, boundary = normalize(records, train_size, args.device)
    for k in args.ks:
        for mode in args.methods:
            name = mode + str(k)
            cols = MODES[mode]
            data = x[:, cols]
            centers, shifts = kmeans(data[:boundary], k)
            labels = torch.cat([idx for _, idx in assign(data, centers)]).byte().cpu().numpy()
            stats = save_maps(out / name, records, train_size, labels, k)
            atomic_npz(out / (name + ".npz"), method=mode, k=k, side=SIDE, seed=SEED,
                       mean=mean[cols], scale=scale[cols], centers=centers.cpu().numpy(),
                       model=MODEL, version=VERSION, train_images=train_size, train_tokens=boundary)
            stats.update(method=mode, k=k, seed=SEED, iterations=len(shifts), max_center_shift=shifts)
            (out / (name + ".json")).write_text(json.dumps(stats, indent=2), encoding="utf-8")
            log(f"{name} complete, {len(shifts)} iterations, train pixels {stats['train']['pixels']}, "
                f"valid pixels {stats['valid']['pixels']}, elapsed {time.perf_counter()-start:.1f}s")
    if args.device == "cuda":
        log(f"Peak GPU reserved {torch.cuda.max_memory_reserved()/2**20:.1f} MiB")
    log(f"Done in {time.perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
