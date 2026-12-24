"""Prepare the five SISR evaluation sets or the optional official DIV2K splits."""
import argparse
import csv
import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "datasets"
ARCH = ROOT / "archives"
MAN = ROOT / "manifests"
SETS = {
    "Set5": (5, "1DnHLNkcpl0wLznwAGW6CcrMMJOZY8ILz", "7b2e93a7967dfb1ff74ed6a5b6da401ab6d0a667981f2e3f6a2b046367bb6b4a"),
    "Set14": (14, "1YC6l1o8qBtkU4LUtBQbOZ5sIM-lZf7YO", "3c2bba35a3c7350d2c2edea168385c94efb67b616f58afe0a72c025bccb286f4"),
    "Urban100": (100, "1UlNulSoyflrEObwu19BBlT7f2_Wxycga", "2aae97abacda61de629b25dcb700f3bafb7c403e6df3cc8b21801527e94d6c9f"),
    "BSD100": (100, "1-Qr2vcE8iXfTta0pm9uvuLrRD84s7Rxd", "0322cde12853cd028d39a97d7f1a70a8b13b34e63ef3d764eee45d936c7cde50"),
    "Manga109": (109, "13NsteslsUnPj6_Z4wKJg9J1i3eXokCyC", "991c9d056f94324d2c1d93e3093bc30684fd42960e018cc29308459e734f5edd"),
}
PAIR_URL = "https://api.kaggle.com/v1/datasets/download/aagamjnn/datasets-set5-set14-bsd100-urban100-manga109"
PAIR_HASH = "39a329cf134fdff365547f6b0055a61574a6349b6ac0bc976cb500abe3e06237"
DIV = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
SIZES = {"train": (3530603713,925390592,427847282,246914039),
         "valid": (448993893,117763600,54513392,31505881)}
SCALES = (2, 3, 4)


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(name, rows):
    MAN.mkdir(parents=True, exist_ok=True)
    target = MAN / (name + ".csv")
    temp = target.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(target)


def fetch(item):
    filename, url, expected_hash, size = item
    dest = ARCH / filename
    ARCH.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    if not dest.exists():
        for attempt in range(4):
            try:
                start = tmp.stat().st_size if tmp.exists() and size else 0
                if size and start == size:
                    break
                hdr = {"Range": f"bytes={start}-"} if start else {}
                with requests.get(url, timeout=(25, 100), stream=True, headers=hdr) as r:
                    r.raise_for_status()
                    if r.status_code == 206:
                        require(r.headers["Content-Range"].startswith(f"bytes {start}-"), url)
                    else:
                        start = 0
                    with tmp.open("ab" if start else "wb") as f:
                        for chunk in r.iter_content(1024*1024):
                            if not f.tell():
                                require(chunk.startswith(b"PK"), f"Expected ZIP from {url}")
                            f.write(chunk)
                require(not size or tmp.stat().st_size == size, filename)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    check = dest if dest.exists() else tmp
    require(not size or check.stat().st_size == size, check)
    sha = digest(check)
    require(not expected_hash or sha == expected_hash, f"SHA256 differs: {check}")
    with ZipFile(check) as z:
        require(z.testzip() is None, f"Bad ZIP: {check}")
    if check == tmp:
        tmp.rename(dest)
    print(filename, "CRC OK", flush=True)
    return dict(archive=filename, bytes=dest.stat().st_size, sha256=sha, url=url)


def decode(data):
    with Image.open(io.BytesIO(data)) as img:
        require(img.format == "PNG", "Unexpected image format")
        return np.array(img.convert("RGB"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, f"Refusing to replace modified image {path}")
    else:
        t = path.with_suffix(".tmp")
        t.write_bytes(data)
        t.rename(path)
    return hashlib.sha256(data).hexdigest()


def row(split, ds, stem, s, hp, lp, hh, lh, hr, lr):
    h, w = hr.shape[:2]
    a, b = lr.shape[:2]
    require((a, b) == (h//s, w//s), (ds, stem, s, (w,h), (b,a)))
    return dict(split=split, dataset=ds, id=stem, scale=s,
                hr=hp.relative_to(ROOT).as_posix(), lr=lp.relative_to(ROOT).as_posix(),
                hr_width=w, hr_height=h, lr_width=b, lr_height=a,
                gt_width=b*s, gt_height=a*s, hr_sha256=hh, lr_sha256=lh)


def testset(ds):
    count = SETS[ds][0]
    prefix = "benchmark/" + ("B100" if ds=="BSD100" else ds)
    folder = ROOT / "test" / ds
    records, compare = [], []
    with ZipFile(ARCH / "benchmark-pairs.zip") as z, ZipFile(ARCH / (ds+".zip")) as source:
        orig = {Path(q).stem.lower().replace("_",""): q for q in source.namelist()
                if q.endswith(".png") and ("/original/" in q or q.count("/")==1)}
        names = sorted(n for n in z.namelist() if n.startswith(prefix+"/HR/") and n.endswith(".png"))
        require(len(orig) == len(names) == count, ds)
        for name in names:
            stem = Path(name).stem
            key = stem.lower().replace("_","")
            require(key.replace("-", "").isalnum(), stem)
            q = orig.pop(key)
            x = decode(source.read(q))
            data = z.read(name)
            image = decode(data)
            h, w = np.minimum(x.shape, image.shape)[:2]
            diff = np.abs(x[:h,:w].astype(np.int16)-image[:h,:w])
            compare.append(dict(dataset=ds, id=stem, swinir=q, pairs=name,
                                source_w=x.shape[1], source_h=x.shape[0],
                                pair_w=image.shape[1], pair_h=image.shape[0],
                                overlap_max_abs=int(diff.max()), overlap_mae=round(float(diff.mean()),6)))
            hp = folder / "HR" / (stem+".png")
            hh = save(hp, data)
            for s in SCALES:
                path = f"{prefix}/LR_bicubic/X{s}/"
                fname = stem + ("_LRBI_" if ds=="Manga109" else "") + f"x{s}.png"
                lr_bytes = z.read(path+fname)
                lr = decode(lr_bytes)
                lp = folder / "LR_bicubic" / f"X{s}" / f"{stem}x{s}.png"
                lh = save(lp, lr_bytes)
                records.append(row("test", ds, stem, s, hp, lp, hh, lh, image, lr))
    print(ds, len(records), "test pairs OK", flush=True)
    return records, compare


def benchmark():
    items = [(d+".zip", f"https://drive.usercontent.google.com/download?id={v[1]}&export=download&confirm=t", v[2], None)
             for d,v in SETS.items()] + [("benchmark-pairs.zip", PAIR_URL, PAIR_HASH, None)]
    with ThreadPoolExecutor(4) as pool:
        table("test_archives", list(pool.map(fetch, items)))
        results = list(pool.map(testset, SETS))
    table("test", [r for rows,_ in results for r in rows])
    table("source_comparison", [r for _,rows in results for r in rows])


def div2k():
    items = []
    for split, sizes in SIZES.items():
        for suffix, size in zip(["HR"]+[f"LR_bicubic_X{s}" for s in SCALES], sizes):
            name = f"DIV2K_{split}_{suffix}.zip"
            items.append((name, DIV+name, None, size))
    with ThreadPoolExecutor(4) as pool:
        table("div2k_archives", list(pool.map(fetch, items)))
    for split, ids in [("train", range(1,801)), ("valid",range(801,901))]:
        from contextlib import ExitStack
        base = f"DIV2K_{split}_"
        folder = ROOT / split / "DIV2K"
        rows = []
        with ExitStack() as stack:
            hr_zip = stack.enter_context(ZipFile(ARCH/(base+"HR.zip")))
            zips = {s:stack.enter_context(ZipFile(ARCH/(base+f"LR_bicubic_X{s}.zip"))) for s in SCALES}
            for i in ids:
                stem = f"{i:04d}"
                hp = folder / "HR" / (stem+".png")
                data = hr_zip.read(base+"HR/"+hp.name)
                image, hh = decode(data), save(hp,data)
                for s in SCALES:
                    lp = folder / "LR_bicubic" / f"X{s}" / f"{stem}x{s}.png"
                    lr_bytes = zips[s].read(base+f"LR_bicubic/X{s}/"+lp.name)
                    lr, lh = decode(lr_bytes), save(lp, lr_bytes)
                    rows.append(row(split,"DIV2K",stem,s,hp,lp,hh,lh,image,lr))
                if i%100 == 0:
                    print("DIV2K", split, stem, flush=True)
        table(split, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", choices=["test", "div2k"])
    opt = p.parse_args()
    (benchmark if opt.data == "test" else div2k)()
