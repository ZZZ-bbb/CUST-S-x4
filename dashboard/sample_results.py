"""Export aligned ×4 DIV2K validation crops from frozen checkpoints.

Run from the project root with py -3.11 -B dashboard/sample_results.py.
All PSNR fields refer to full images, with four border pixels removed.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))

import cv2
import numpy as np
import torch
from audit_bicubic import resize, luminance
from train_x4 import MAN, RUN, MODES, RoutedStudent, digest, get_pair, labels, read_csv, require

OUTPUT = HERE / "dist" / "samples"
VALID = MAN / "valid_x4.csv"
IDS = {f"{i:04d}" for i in range(801, 901)}
# Top left in the original LR. Fixed for all outputs of the same image.
SCENES = [
    ("0886", "金刚鹦鹉", 119, 55),
    ("0826", "彩绘牌楼", 190, 92),
    ("0892", "曲面网架", 58, 177),
    ("0805", "狼眼与毛发", 171, 83),
    ("0821", "彩玻穹顶", 289, 62),
]
W, H = 512, 384
INDEX = OUTPUT / "index.json"


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=".", delete=False) as temp:
        tmp = Path(temp.name)
        temp.write(data)
    try:
        for i in range(10):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                # A browser read may briefly hold the target on Windows.
                if i == 9:
                    raise
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def publishing():
    """Serialize only the index merge, leaving inference and dashboard reads independent."""
    if os.name == "nt":
        deadline = time.monotonic() + 10
        while True:
            try:
                # O_TEMPORARY removes the lock on close, including unexpected process exit.
                fd = os.open(OUTPUT / ".index.lock", os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY)
                break
            except (FileExistsError, PermissionError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
    else:
        import fcntl
        fd = os.open(OUTPUT, os.O_RDONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        yield
    finally:
        os.close(fd)


@publishing()
def publish(updates):
    # Keep every earlier URL and metric, including fields unknown to this script.
    entries = json.loads(INDEX.read_text(encoding="utf-8")) if INDEX.exists() else []
    if entries:
        by_id = {row["id"]: row for row in entries}
        require(len(entries) == len(updates) and by_id.keys() == {r["id"] for r in updates}, INDEX)
        for new in updates:
            row = by_id[new["id"]]
            for key, value in new.items():
                require(row.setdefault(key, value) == value, (row["id"], key, "index conflict"))
    data = json.dumps(entries or updates, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_write(INDEX, data.encode("utf-8"))


def indexed(path):
    rows = read_csv(path)
    by_id = {r["id"]: r for r in rows}
    require(len(rows) == len(IDS) and by_id.keys() == IDS, path)
    return by_id


def load_model(mode, step):
    folder = RUN / mode
    state = torch.load(folder / f"weights_{step:06d}.pt", map_location="cpu", weights_only=True)
    config = state["config"]
    require(state["step"] == step and config["mode"] == mode and not config["pilot"]
            and config["scale"] == 4 and config["valid_sha256"] == digest(VALID), mode)
    net = RoutedStudent(mode).eval().to(memory_format=torch.channels_last)
    net.load_state_dict(state["model"], strict=True)
    return net, indexed(folder / f"valid_{step:06d}.csv")


def verify_psnr(y, image, row):
    diff = y - luminance(image[4:-4, 4:-4])
    measured = float(-10 * np.log10(np.mean(diff ** 2) / 255 ** 2))
    logged = float(row["psnr"])
    # The CPU and GPU may round a few near-halfway values differently.
    require(abs(measured - logged) < 0.002, (row["id"], measured, logged))
    return logged


def save_crop(name, image, x, y):
    crop = image[y:y+H, x:x+W, ::-1].copy()
    require(crop.shape == (H, W, 3) and crop.dtype == np.uint8, name)
    filename = name + ".png"
    ok, data = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    require(ok and np.array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR), crop), name)
    atomic_write(OUTPUT / filename, data.tobytes())
    return "/samples/" + filename


def scenes():
    valid = indexed(VALID)
    for code, title, left, top in SCENES:
        row = valid[code]
        require(row["split"] == "valid" and row["dataset"] == "DIV2K" and row["scale"] == "4"
                and row["hr"] == f"valid/DIV2K/HR/{code}.png"
                and row["lr"] == f"valid/DIV2K/LR_bicubic/X4/{code}x4.png", code)
        lr, hr = get_pair(row, False)
        x, y = left * 4, top * 4
        ref_y = luminance(hr[4:-4, 4:-4])
        tensor = torch.from_numpy(lr.copy()).permute(2, 0, 1)[None].float() / 255
        yield row, title, x, y, lr, hr, ref_y, tensor


def predict(name, mode, model, row, tensor, ref_y, x, y):
    net, records = model
    label = labels(row, mode, net.k, False)
    mask = None if label is None else torch.from_numpy(label)[None]
    pred = net(tensor, mask)
    rgb = pred.mul(255).round().clamp(0, 255).byte()[0].permute(1, 2, 0).numpy()
    code = row["id"]
    require(rgb.shape[:2] == (ref_y.shape[0]+8, ref_y.shape[1]+8), code)
    psnr = verify_psnr(ref_y, rgb, records[code])
    url = save_crop(code + "_" + name, rgb, x, y)
    return {name: url, "psnr" if name == "baseline" else name + "_psnr": psnr}


def add_checkpoints(modes, step):
    existing = {r["id"]: r for r in json.loads(INDEX.read_text(encoding="utf-8"))}
    models = {mode: load_model(mode, step) for mode in modes}
    updates = []
    for row, _, x, y, _, _, ref_y, tensor in scenes():
        code = row["id"]
        require(existing[code]["crop"] == dict(x=x, y=y, width=W, height=H), code)
        entry = {"id": code}
        for mode, model in models.items():
            name = f"{mode}_{step//1000}k"
            entry.update(predict(name, mode, model, row, tensor, ref_y, x, y))
            entry[name + "_step"] = step
        updates.append(entry)
    publish(updates)
    print(f"{', '.join(modes)} step {step}: published {len(updates)*len(models)} verified crops", flush=True)


def export_initial():
    bicubic = indexed(RUN / "bicubic_valid.csv")
    models = {
        "baseline": load_model("baseline", 50000),
        "baseline5k": load_model("baseline", 5000),
        "joint6": load_model("joint6", 5000),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = []
    for row, title, x, y, lr, hr, ref_y, tensor in scenes():
        code = row["id"]
        up = resize(lr, *hr.shape[:2])
        entry = dict(id=code, title=title, step=50000, baseline5k_step=5000, joint6_step=5000,
                     crop=dict(x=x, y=y, width=W, height=H),
                     hr=save_crop(code + "_hr", hr, x, y),
                     bicubic=save_crop(code + "_bicubic", up, x, y),
                     bicubic_psnr=verify_psnr(ref_y, up, bicubic[code]))
        for name, model in models.items():
            mode = "joint6" if name == "joint6" else "baseline"
            entry.update(predict(name, mode, model, row, tensor, ref_y, x, y))
        result.append(entry)
        print(code, f"Y-PSNR {entry['psnr']:.4f} dB", flush=True)
    publish(result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--add", choices=[m for m in (*MODES,"v3joint12") if m != "baseline"],
                        help="Append only this model's final validation samples")
    parser.add_argument("--step",type=int,choices=(5000,50000),default=50000)
    group.add_argument("--fill-5k", action="store_true", help="Append six more models at step 5000")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if args.add:
        add_checkpoints([args.add], args.step)
    elif args.fill_5k:
        add_checkpoints([m for m in MODES if m not in ("baseline", "joint6")], 5000)
    else:
        export_initial()


if __name__ == "__main__":
    main()
