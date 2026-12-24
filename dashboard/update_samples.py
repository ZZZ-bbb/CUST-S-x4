"""Publish new x4 dashboard samples once, or poll every 30 seconds with --watch.

Run after sample_results.py has created the original five-scene index.
The resident watcher uses only the Python standard library. Each newly
completed model gets its own short-lived, CPU-only rendering process.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from server import DIST, HERE, RUN, metadata, read_text, worker_active


SAMPLES = DIST / "samples"
MODELS = ("joint6", "texture6", "dino6", "dense6", "joint4", "joint8", "joint12")


def outstanding():
    entries = json.loads(read_text(SAMPLES / "index.json"))
    if len(entries) != 5 or len({e["id"] for e in entries}) != 5:
        raise ValueError("Run sample_results.py to build the five-scene index first")
    pending = []
    for mode in MODELS:
        key = mode + "_50k"
        for row in entries:
            filename = f"{row['id']}_{key}.png"
            if (row.get(key) != "/samples/" + filename or row.get(key + "_step") != 50000
                    or not math.isfinite(row.get(key + "_psnr", math.nan))
                    or not (SAMPLES / filename).is_file()):
                pending.append(mode)
                break
    return pending


def ready(mode):
    folder = RUN / mode
    return (folder / "weights_050000.pt").is_file() and (folder / "valid_050000.csv").is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Poll until the queue exits or all crops exist")
    args = parser.parse_args()
    while True:
        # Observe the queue first so a final checkpoint published on exit is never missed.
        active = args.watch and worker_active(RUN)
        pending = outstanding()
        failed = []
        for mode in pending:
            if not ready(mode):
                continue
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "Exporting", mode, flush=True)
            flags = (subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
                     if os.name == "nt" else 0)
            cmd = [sys.executable, "-B", str(HERE / "sample_results.py"), "--add", mode]
            if subprocess.run(cmd, creationflags=flags, stdin=subprocess.DEVNULL).returncode:
                failed.append(mode)
        pending = outstanding()
        if not pending or not active:
            stage = metadata(RUN / "queue.json").get("stage", "unknown")
            print("Queue:", stage, "Remaining:", ", ".join(pending) or "none", flush=True)
            return int(bool(failed) or (stage == "complete" and bool(pending)))
        if failed:
            print("Will retry:", ", ".join(failed), flush=True)
        time.sleep(30)


def run_once():
    # The lock is private to the dashboard. Reopening the launcher while an
    # export is pending must not start a second CPU rendering process.
    with (HERE / "samples.lock").open("a+b") as keep:
        try:
            if os.name == "nt":
                import msvcrt
                keep.seek(0)
                msvcrt.locking(keep.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(keep, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (PermissionError, BlockingIOError):
            return 0
        (HERE / "samples.pid").write_text(str(os.getpid()), encoding="ascii")
        return main()


if __name__ == "__main__":
    raise SystemExit(run_once())
