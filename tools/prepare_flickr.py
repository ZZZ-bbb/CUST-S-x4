"""Flickr2K training extension. Uses a resumable HR-only ZIP and local x4 LR."""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import io
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from zipfile import ZipFile

import requests
import numpy as np
from PIL import Image
from audit_bicubic import resize, cv2
from sr_data import ROOT, ARCH, MAN, save, decode, row, require, table

URL = "https://api.kaggle.com/v1/datasets/download/daehoyang/flickr2k"
SIZE = 11652910843
MD5 = "986c1b1ee64d188de8a53ecd919b4da3"  # published by Google Cloud Storage
SHA256 = "be18b6f71db289ed9a867c5d5240329aff91c064cef1d62faf506a131e0aed44"
INDEX = "e306322c2368e9012e30c86242e4151c326ed8b66b2f843eaef4c89b6a0d057c"
REF_URL = "https://api.kaggle.com/v1/datasets/download/hliang001/flickr2k"
REF_SIZE = 21526038535
REF_MD5 = "40e199fcb12673983ff9c24cad31ded8"
TAIL = 1000000
BLOCK = 12 * 1024**2
ZIP = ARCH / "Flickr2K_HR.zip"
PART = ARCH / "Flickr2K_HR.zip.part"
INDEX_FILE = ARCH / "Flickr2K_HR.blocks"
DEST = ROOT / "train" / "Flickr2K"
tls = threading.local()


def log(*fields):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *fields, flush=True)


def transfer(block, url=URL, size=SIZE, md5=MD5):
    start, end = block
    if not hasattr(tls, "session"):
        tls.session, tls.url = requests.Session(), url
    for attempt in range(12):
        try:
            with tls.session.get(tls.url, headers={"Range": f"bytes={start}-{end-1}"},
                                 timeout=(20, 80), stream=True) as res:
                require(res.status_code == 206, f"HTTP {res.status_code}")
                require(res.headers["Content-Range"] == f"bytes {start}-{end-1}/{size}", "Range mismatch")
                require(res.headers["ETag"].strip('"') == md5, "Unexpected source version")
                data = res.content
                require(len(data) == end-start, "Truncated block")
                tls.url = res.url  # reuse the public redirect only in memory
                return data
        except (ValueError, requests.RequestException, KeyError) as exc:
            log("retry", start, attempt+1, type(exc).__name__)
            tls.url = url
            if attempt == 11:
                raise RuntimeError(f"Failed offset {start}. Run again to resume.") from None
            time.sleep(min(30, 2**attempt))


def check_zip(path):
    m, s = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(4*1024**2):
            m.update(buf)
            s.update(buf)
    require(path.stat().st_size == SIZE and m.hexdigest() == MD5 and s.hexdigest() == SHA256,
            "Flickr2K ZIP integrity error")
    table("flickr2k_archives", [dict(archive=ZIP.name, bytes=SIZE, sha256=s.hexdigest(),
                                   md5=MD5, index_sha256=INDEX, url=URL)])
    log("ZIP checked", SIZE, s.hexdigest())


class StreamingZip:
    """Read the central directory from memory while the payload arrives on disk."""
    def __init__(self, f, tail, size=SIZE):
        self.f, self.tail, self.pos = f, tail, 0
        self.size, self.split, self.base = size, size-len(tail), 0

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0,self.pos,self.size)[whence] + offset
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        stop = self.size if n < 0 else min(self.size,self.pos+n)
        data = b""
        if self.pos < self.split:
            self.f.seek(self.pos-self.base)
            count = min(self.split,stop) - self.pos
            data = self.f.read(count)
            require(len(data)==count, "Block not yet available")
            self.pos += count
        if self.pos < stop:
            data += self.tail[self.pos-self.split:stop-self.split]
            self.pos = stop
        return data


def pairs(path, available, abort, tail=None):
    cv2.setNumThreads(1)
    with path.open("rb", buffering=0) as source, ZipFile(StreamingZip(source, tail) if tail else source) as z:
        files = sorted((i.filename.rsplit("/", 1)[-1], i.file_size, i.CRC)
                       for i in z.infolist() if i.filename.endswith(".png"))
        require(len(files) == 2650 and hashlib.sha256(repr(files).encode()).hexdigest() == INDEX,
                "Image index differs from Kaggle and Hugging Face references")
        offsets = [z.getinfo(f"Flickr2K/{i:06}.png").header_offset for i in range(1,2651)]
        offsets.append(z.start_dir)
        require(offsets == sorted(offsets), "Unexpected ZIP order")
        records = []
        for i, end in enumerate(offsets[1:],1):
            while available[0] < end:
                if abort.wait(.3):
                    return
            stem = f"{i:06}"
            hp = DEST / "HR" / (stem + ".png")
            lp = DEST / "LR_bicubic" / "X4" / (stem + "x4.png")
            data = z.read("Flickr2K/" + hp.name)  # ZIP CRC checked on read
            hr = decode(data)
            h, w = (a//4 for a in hr.shape[:2])
            lr = resize(hr[:h*4,:w*4], h, w)
            out = io.BytesIO()
            Image.fromarray(lr).save(out, format="PNG", compress_level=2)
            low = out.getvalue()
            require((decode(low) == lr).all(), lp)
            records.append(row("train", "Flickr2K", stem, 4, hp, lp,
                               save(hp,data), save(lp,low), hr, lr))
            if i % 50 == 0 or i == 1:
                log("pairs", i, "/ 2650")
        return records


def prepare(workers):
    ARCH.mkdir(exist_ok=True, parents=True)
    abort = threading.Event()
    if ZIP.exists():
        check_zip(ZIP)
        return pairs(ZIP, [SIZE], abort)
    PART.touch(exist_ok=True)
    if PART.stat().st_size == SIZE:
        try:
            check_zip(PART)
        except ValueError:
            log("Revalidating downloaded blocks")
        else:
            PART.rename(ZIP)
            return pairs(ZIP, [SIZE], abort)
    tail = transfer((SIZE-TAIL, SIZE))
    require(hashlib.sha256(tail).hexdigest() == "f192951e862a90ef3f5be38be31d81588359038d5aa799aea92ecdc6a0b3b9e1",
            "Unexpected ZIP tail")
    with PART.open("r+b", buffering=0) as f:
        available = [0]
        if INDEX_FILE.exists():
            with INDEX_FILE.open("r+b") as index:
                f.seek(0)
                while line := index.readline():
                    end = min(available[0]+BLOCK, SIZE-TAIL)
                    actual = hashlib.sha256(f.read(end-available[0])).hexdigest()
                    if line != f"{end} {actual}\n".encode():
                        index.truncate(index.tell()-len(line))
                        break
                    available[0] = end
        log("resume", available[0], "/", SIZE)
        f.seek(available[0])
        blocks = [(a,min(a+BLOCK,SIZE-TAIL)) for a in range(available[0],SIZE-TAIL,BLOCK)]
        start, t0 = available[0], time.monotonic()
        with ThreadPoolExecutor(1) as cpu, ThreadPoolExecutor(workers) as pool, INDEX_FILE.open("ab") as index:
            result = cpu.submit(pairs, PART, available, abort, tail)
            try:
                # Bounded prefetch keeps memory below a small fraction of the dataset.
                pending = {}
                for j, (a,b) in enumerate(blocks):
                    while len(pending) < workers*2 and j+len(pending) < len(blocks):
                        k = j+len(pending)
                        pending[k] = pool.submit(transfer, blocks[k])
                    data = pending.pop(j).result()
                    require(f.tell()==a and f.write(data)==b-a, "Disk write failed")
                    index.write(f"{b} {hashlib.sha256(data).hexdigest()}\n".encode())
                    index.flush()
                    available[0] = SIZE if b==SIZE-TAIL else b
                    if j % 4 == 0 or available[0]==SIZE:
                        rate = (b-start)/(time.monotonic()-t0)
                        log(f"{100*b/SIZE:.2f}% {b}/{SIZE} {rate/1e6:.2f} MB/s ETA {(SIZE-b)/rate/60:.1f} min")
                    if result.done():
                        result.result()
                require(f.tell()==SIZE-TAIL and f.write(tail)==TAIL,"Tail write failed")
                available[0] = SIZE
                check_zip(PART)
                records = result.result()
            finally:
                abort.set()
    PART.rename(ZIP)
    return records


def compare_lr(wait_minutes):
    """Only retrieve x4 bicubic members. Never fetch x2, x3 or unknown LR."""
    def fetch(start,end):
        return transfer((start,end), REF_URL, REF_SIZE, REF_MD5)
    reader = StreamingZip(None, fetch(REF_SIZE-3300000, REF_SIZE), REF_SIZE)
    deadline = time.monotonic() + 60*wait_minutes
    result = []
    with ZipFile(reader) as z:
        names = sorted((i.filename.rsplit("/",1)[-1], i.file_size, i.CRC)
                       for i in z.infolist() if "/Flickr2K_HR/" in i.filename)
        require(hashlib.sha256(repr(names).encode()).hexdigest()==INDEX, "Reference HR mismatch")
        members = z.infolist()
        indices = [i for i,m in enumerate(members) if "/Flickr2K_LR_bicubic/X4/" in m.filename]
        base = indices[0]
        require(indices == list(range(base,base+2650)), "Unexpected reference layout")
        for j in range(0,2650,40):
            end = min(2650,j+40)
            last = DEST/"LR_bicubic"/"X4"/f"{end:06}x4.png"
            while not last.is_file() and time.monotonic() < deadline:
                time.sleep(3)
            require(last.is_file(), f"Finish preparing the images first: {last}")
            reader.base = members[base+j].header_offset
            reader.f = io.BytesIO(fetch(reader.base, members[base+end].header_offset))
            for i in range(j,end):
                stem = f"{i+1:06}"
                refname = f"Flickr2K/Flickr2K_LR_bicubic/X4/{stem}x4.png"
                require(members[base+i].filename == refname, "Unexpected image order")
                ref = z.read(refname)
                local = (DEST/"LR_bicubic"/"X4"/f"{stem}x4.png").read_bytes()
                x,y = decode(ref),decode(local)
                require(x.shape==y.shape, stem)
                diff = np.abs(x.astype(np.int16)-y)
                result.append(dict(id=stem, reference=refname, lr_sha256=hashlib.sha256(local).hexdigest(),
                                   reference_sha256=hashlib.sha256(ref).hexdigest(),
                                   changed_values=int(np.count_nonzero(diff)),
                                   max_abs=int(diff.max()), mae=float(diff.mean())))
            if j % 200 == 0 or end==2650:
                log("reference check", end, "max abs", max(r["max_abs"] for r in result))
    table("flickr2k_lr_check", result)
    log("x4 checked", len(result), "different images", sum(r["max_abs"]>0 for r in result))
    require(all(r["max_abs"] == 0 for r in result), "Reference mismatch: see flickr2k_lr_check.csv")


def audit_manifests():
    """Compare indexed hashes, then check repeated LR inputs against their own training targets."""
    def read(name):
        with (MAN/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    local, check = read("flickr2k_x4"),read("flickr2k_lr_check")
    require(len(local)==len(check)==2650, "Incomplete Flickr2K pair or reference index")
    for i,(a,b) in enumerate(zip(local,check),1):
        require(a["id"] == b["id"] == f"{i:06}", "Missing or misaligned ID")
        require(a["scale"] == "4" and a["dataset"] == "Flickr2K" and a["split"] == "train", a)
        require(a["lr_sha256"] == b["lr_sha256"] and int(b["max_abs"]) == 0, a["lr"])
        for axis in ("width","height"):
            require(int(a["hr_"+axis])//4 == int(a["lr_"+axis]) == int(a["gt_"+axis])/4, a["hr"])
    for side,folder in [("hr",DEST/"HR"), ("lr",DEST/"LR_bicubic"/"X4")]:
        paths = set(folder.glob("*.png"))
        require(paths == {ROOT/r[side] for r in local} and len(paths)==2650, folder)
        log(side, len(paths), "files", sum(p.stat().st_size for p in paths), "bytes")
    overlap = []
    for name in ("flickr2k_x4","train_x4","valid_x4","test"):
        if not (MAN/(name+".csv")).is_file():
            log("No manifest for", name)
            continue
        records = [x for x in read(name) if x["scale"]=="4"]
        counts = {"manifest":name+".csv", "records":len(records)}
        for side in ("hr","lr"):
            field = side+"_sha256"
            hashes = {r[field] for r in records}
            counts["unique_"+side] = len(hashes)
            counts["shared_with_flickr2k_"+side] = len(hashes.intersection(r[field] for r in local))
        overlap.append(counts)
        log(counts)
    table("flickr2k_overlap",overlap)
    groups = defaultdict(list)
    for r in local:
        groups[r["lr_sha256"]].append(r)
    comparisons = []
    for sha,group in groups.items():
        if len(group) < 2:
            continue
        targets = {}
        for r in group:
            encoded = (ROOT/r["hr"]).read_bytes()
            require(hashlib.sha256(encoded).hexdigest() == r["hr_sha256"], r["hr"])
            targets[r["id"]] = decode(encoded)[:int(r["gt_height"]),:int(r["gt_width"])]
        for a,b in combinations(targets,2):
            require(targets[a].shape == targets[b].shape, (a,b))
            diff = np.abs(targets[a].astype(np.int16)-targets[b])
            comparisons.append(dict(lr_sha256=sha, group_size=len(group), id_a=a, id_b=b,
                                    gt_width=diff.shape[1], gt_height=diff.shape[0],
                                    changed_pixels=int(np.count_nonzero(diff.any(axis=2))),
                                    max_abs=int(diff.max()), mae=float(diff.mean())))
    if comparisons:
        table("flickr2k_repeated_lr",comparisons)
    log("Repeated LR groups", sum(len(g)>1 for g in groups.values()), "pairwise comparisons", len(comparisons),
        "different GT pairs", sum(item["max_abs"]>0 for item in comparisons))
    require(not any(item["max_abs"] for item in comparisons), "Repeated inputs have distinct targets")
    table("flickr2k_x4_unique", [g[0] for g in groups.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1,9))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-lr", action="store_true", help="Compare local images with a second source")
    mode.add_argument("--audit", action="store_true", help="Summarize hash overlap using local manifests")
    parser.add_argument("--wait-minutes", type=float, default=0, help="Allow time for an active download")
    args = parser.parse_args()
    if args.audit:
        audit_manifests()
        sys.exit(0)
    if args.check_lr:
        compare_lr(args.wait_minutes)
        sys.exit(0)
    rows = prepare(args.workers)
    require(len(rows) == 2650, "incomplete")
    table("flickr2k_x4", rows)
    log("Flickr2K X4 READY", len(rows), "pairs", len({x['hr_sha256'] for x in rows}), "unique HR hashes")
