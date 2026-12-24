"""Read-only DIV2K x4 dashboard. Launch with py -3.11 dashboard/server.py."""
import argparse
import csv
from datetime import datetime
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote


HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
RUN = HERE.parent / "runs" / "x4"
LIVE_STAGES = {"running", "loading", "waiting_for_data"}
STALE_SECONDS = 120
PUBLIC_CONFIG = ("step", "steps", "seed", "batch", "patch", "train", "valid", "scale",
                 "precision", "optimizer", "loss", "lr", "halvings", "gpu", "torch")
MIME = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
    ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp",
    ".json": "application/json; charset=utf-8", ".csv": "text/csv; charset=utf-8",
    ".zip": "application/zip",
}


if os.name == "nt":
    import ctypes
    import ctypes.wintypes as wt
    import msvcrt

    # Windows' default Python open() may prevent atomic replaces by the trainer.
    # Explicitly share READ | WRITE | DELETE. Never create or modify training files.
    _open = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    _open.restype = wt.HANDLE
    _open.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE)

    def reader(path):
        handle = _open(str(path), 0x80000000, 7, None, 3, 0x80, None)
        if handle == wt.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb")
else:
    def reader(path):
        return path.open("rb")


def worker_active(run, lock_name="queue.lock"):
    """A read of the trainer's locked byte fails with EACCES until it exits."""
    try:
        with reader(run / lock_name) as f:
            try:
                if os.name == "nt":
                    f.read(1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except (PermissionError, BlockingIOError):
                return True
    except OSError:
        pass
    return False


def read_text(path, tail=0):
    try:
        with reader(path) as file:
            if tail:
                offset = max(0, file.seek(0, os.SEEK_END) - tail)
                file.seek(offset)
                data = file.read(tail)
                if offset:
                    data = data.partition(b"\n")[2]
            else:
                data = file.read()
        return data.decode("utf-8-sig", "replace")
    except OSError:
        return ""


def metadata(path):
    try:
        data = json.loads(read_text(path), parse_constant=lambda _: None)
        return data if isinstance(data, dict) else {}
    except (ValueError, RecursionError):
        return {}


def number(value, default=None):
    try:
        n = float(value)
        return n if math.isfinite(n) else default
    except (ValueError, TypeError, OverflowError):
        return default


def curve(path, fields):
    points = []
    try:
        for row in csv.DictReader(io.StringIO(read_text(path))):
            values = [number(row.get(key)) for key in fields]
            if None not in values and values[0].is_integer() and values[0] >= 0:
                values[0] = int(values[0])
                points.append(values)
    except csv.Error:
        pass
    return points


def local_time(value):
    try:
        return datetime.fromisoformat(value).astimezone()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def model_status(run, name, target):
    folder = run / name
    status = metadata(folder / "status.json")
    config = metadata(folder / "config.json")
    train = curve(folder / "train.csv", ("step", "loss", "lr", "elapsed_sec"))
    valid = curve(folder / "validation.csv", ("step", "psnr", "ssim", "elapsed_sec"))
    # On resume, files from the interrupted attempt may still be ahead of the checkpoint.
    last = train[-1] if train else [0, 0, 0, 0]
    step = int(number(status.get("step"), last[0]))
    updated = local_time(status.get("time"))
    return dict(name=name, stage=status.get("stage") or "pending", step=step,
                target=int(number(status.get("target"), number(config.get("steps"), target))),
                params=int(number(config.get("params"), 0)),
                config={key: config[key] for key in PUBLIC_CONFIG if key in config},
                elapsed_sec=number(status.get("elapsed_sec"), last[3]),
                updated=updated.isoformat() if updated else None,
                train=[r for r in train if r[0] <= step],
                validation=[r for r in valid if r[0] <= step])


def estimate(q, models):
    if q["stage"] == "complete":
        return 0
    if q["stage"] != "running" or q["stale"] or q["pause_requested"]:
        return None
    rates = {m["name"]: m["elapsed_sec"] / m["step"] for m in models
             if m["step"] > 0 and m["elapsed_sec"] > 0}
    if not rates or any(m["target"] <= 0 for m in models):
        return None
    default = statistics.median(rates.values())
    return round(sum(max(0, m["target"]-m["step"]) * rates.get(m["name"], default)
                     for m in models))


def queue_data(run):
    """Append listed V3 arms, keeping the original ordering, targets and history."""
    original = metadata(run / "queue.json")
    names = original.get("models")
    if not isinstance(names, list):
        # Recover legacy history without picking up unlisted V3 directories.
        names = sorted(p.parent.name for p in run.glob("*/status.json")
                       if not p.parent.name.startswith("v3"))
    target = int(number(original.get("steps_per_arm"), 0))
    v3 = (run / "v3_queue.json").is_file()
    q = metadata(run / "v3_queue.json") if v3 else original
    q["stage"] = q.get("stage") or "unknown"
    added = q.get("models") if v3 else []
    if not isinstance(added, list):
        added = []
    targets = {}
    for group, limit in ((names, target), (added, int(number(q.get("steps_per_arm"), target)))):
        for name in group:
            if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name):
                targets.setdefault(name, limit)
    q["models"] = list(targets)
    prefix = "v3_" if v3 else ""
    q["worker_active"] = worker_active(run, prefix + "queue.lock")
    q["pause_requested"] = (run / ("V3_PAUSE" if v3 else "PAUSE")).is_file()
    models = [model_status(run, n, limit) for n, limit in targets.items()]
    return q, models, prefix


def four_run_lines(run):
    """Append a compact view of the four-block run to the legacy log viewer."""
    folder = run / "four"
    if not folder.is_dir() or folder.resolve() != folder:
        return []
    live = metadata(folder / "live.json")
    tag = live.get("name", "")
    if not isinstance(tag, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,44}", tag):
        return []
    file = folder / (tag + ".log")
    if file.resolve() != file:
        return []
    entries = []
    for line in read_text(file, tail=46080).splitlines():
        match = re.match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d) (.*)$", line)
        if not match:
            continue
        ts, body = match.groups()
        found = re.search(r"\b(training|tuning|tune_validation|paired_validation|paired_complete|long_complete|tuned) (\d+)\b", body)
        step = found[2] if found else ""
        fields = dict(re.findall(r"'([a-z_]+)': ([-+.eE0-9]+)", body))
        measures = []
        for field, label in (("plain_fit", "普通重建"), ("jepa_fit", "JEPA 重建"), ("jepa_aux", "表征损失"),
                             ("fit", "重建"), ("aux", "辅助损失"), ("psnr", "PSNR"), ("ssim", "SSIM")):
            x = number(fields.get(field))
            if x is not None:
                measures.append(f"{label} {x:.6f}")
        if found:
            text = f"step {step} / {live.get('steps', '')} · {found[1]}"
            if fields.get("completed"):
                text += f" · 验证 {fields['completed']} / {fields.get('total', '')}"
        elif "psnr" in fields and re.match(r"^(?:plain|jepa|ema)_\d+ ", body):
            text = body.split()[0] + " · DIV2K 验证"
        else:
            continue
        entries.append(f"{ts} CUST-4 {tag} {text}" + (" · " + " · ".join(measures) if measures else ""))
    if live.get("stage") in ("replica_paused", "paused"):
        entries.append(f"{live.get('updated','')} CUST-4 {tag} step {live.get('step',0)} 训练已暂停，检查点已保存。")
    return entries[-60:]


def snapshot(run):
    now = datetime.now().astimezone()
    q, models, prefix = queue_data(run)
    # queue.json changes at arm boundaries only. Active model status is the heartbeat.
    active = next((m for m in models if m["name"] == q.get("active")), None)
    times = [local_time(q.get("time")), local_time(active["updated"]) if active else None]
    last = max((t for t in times if t), default=None)
    age = max(0, int((now - last).total_seconds())) if last else None
    q["age_sec"] = age
    q["stale"] = False
    warning = ""
    if q["stage"] in LIVE_STAGES:
        if not q["worker_active"]:
            warning = "队列仍显示运行中，但训练进程已不再持有锁。请检查训练日志。"
        elif age is None or age > STALE_SECONDS:
            warning = "训练状态超过两分钟未更新，进度可能已停滞。"
        q["stale"] = bool(warning)
        if q["pause_requested"] and not warning:
            warning = "已请求暂停，正在等待训练保存检查点。"
    elif q["stage"] == "failed":
        warning = q.get("error") or "训练失败，请查看日志。"
    elif q["stage"] == "unknown":
        warning = "暂时无法读取队列状态。"
        q["stale"] = True
    q["warning"] = warning
    log = read_text(run / (prefix + "train.log"), tail=65536).splitlines()
    if q["stage"] == "failed" or q["stale"]:
        log.extend(read_text(run / (prefix + "train.err"), tail=16384).splitlines()[-40:])
    log.extend(four_run_lines(run))
    verify = metadata(run / "verification.json")
    bicubic = {key: number(verify.get("mean_" + key)) for key in ("psnr", "ssim")}
    return dict(timestamp=now.isoformat(timespec="seconds"), queue=q, models=models,
                log=log[-100:], bicubic=bicubic, eta_sec=estimate(q, models))


def gpu_reading():
    fields = "name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
    cmd = ["nvidia-smi", "--id=0", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(cmd, check=True, timeout=3, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        row = next(csv.reader(result.stdout.decode("utf-8", "replace").splitlines(),
                              skipinitialspace=True))
        if len(row) == 6:
            keys = ("used_mb", "total_mb", "util_pct", "temp_c", "power_w")
            return dict(name=row[0], **dict(zip(keys, map(number, row[1:]))))
    except (OSError, subprocess.SubprocessError, StopIteration, csv.Error):
        pass
    return None


class Status:
    def __init__(self, run):
        self.run = run
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.gpu = None
        self.cached = None
        self.due = 0

    def poll_gpu(self):
        while not self.stop.is_set():
            start = time.monotonic()
            self.gpu = gpu_reading()
            self.stop.wait(max(0, 5 - (time.monotonic() - start)))

    def read(self):
        with self.lock:
            if self.cached is None or time.monotonic() >= self.due:
                try:
                    self.cached = snapshot(self.run)
                except (OSError, ValueError, TypeError, ArithmeticError):
                    if not self.cached:
                        raise
                    self.cached["queue"].update(stale=True, warning="读取失败，正在显示上次状态。")
                    self.cached["eta_sec"] = None
                self.due = time.monotonic() + 1
            return json.dumps(dict(self.cached, gpu=self.gpu), ensure_ascii=False,
                              allow_nan=False, separators=(",", ":")).encode("utf-8")


def static_path(dist, url):
    """Only fixed assets and local sample files, with no directory listings."""
    if url in ("/", "/index.html", "/app.js", "/style.css", "/favicon.svg"):
        root = dist.resolve()
        target = root / (url[1:] or "index.html")
    elif url.startswith("/samples/"):
        segments = url[len("/samples/"):].split("/")
        if any(not re.fullmatch(r"[\w-][\w. -]*", segment) or segment.endswith((".", " "))
               for segment in segments):
            return None
        root = dist.resolve() / "samples"
        target = root.joinpath(*segments)
        allowed = target.suffix.lower() in {".png", ".jpg", ".webp", ".json"}
        if url in ("/samples/compact/CUST-296K-x4.zip", "/samples/four/CUST-181K-x4.zip",
                   "/samples/four/CUST-181K-x4-DIV2K.zip", "/samples/four/div2k_results.csv",
                   "/samples/four/summary.csv", "/samples/four/per_image.csv",
                   "/samples/sub200/CUST-Sub200-x4.zip", "/samples/sub200/per_image.csv",
                   "/samples/sub200/fps.csv"):
            allowed = True
        if root.resolve() != root or not allowed:
            return None
    else:
        return None
    # A symlink/junction must not turn an allowed URL into an arbitrary file read.
    if target.is_reserved() or target.resolve() != target or not target.is_file():
        return None
    return target


class Handler(BaseHTTPRequestHandler):
    server_version = "SRLab"

    def send_bytes(self, body, mime, download=False):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="DIV2K-x4.csv"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        try:
            host = self.headers.get("Host", "").lower().split(":")[0]
            if host not in ("localhost", "127.0.0.1"):
                return self.send_error(403)
            url = unquote(self.path.split("?", 1)[0], errors="strict")
            if url == "/api/status":
                return self.send_bytes(self.server.state.read(), MIME[".json"])
            if url == "/api/summary.csv":
                run = self.server.state.run
                path = run / "v3_summary.csv"
                # Before the first combined export, the original report remains available.
                if not (run / "v3_queue.json").is_file() or not path.is_file():
                    path = run / "summary.csv"
                if path.is_symlink() or not path.is_file():
                    return self.send_error(404)
                with reader(path) as f:
                    body = f.read()
                return self.send_bytes(body, MIME[".csv"], download=True)
            path = static_path(self.server.dist, url)
            if path is None:
                return self.send_error(404)
            self.send_bytes(path.read_bytes(), MIME[path.suffix.lower()])
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (UnicodeError, FileNotFoundError, RuntimeError):
            self.send_error(404)
        except (OSError, ValueError, TypeError, ArithmeticError):
            self.send_error(503)

    do_HEAD = do_GET

    def log_request(self, code="-", size="-"):
        # Avoid hours of per-poll log entries.
        pass


def make_server(port, run=RUN, dist=DIST):
    http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    http.dist = dist
    http.state = Status(run)
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server(args.port) as server:
        poller = threading.Thread(target=server.state.poll_gpu, daemon=True)
        poller.start()
        print(f"Dashboard http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.state.stop.set()
            poller.join(4)


if __name__ == "__main__":
    main()
