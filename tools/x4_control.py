"""Inspect, pause or resume the isolated DIV2K queue on this Windows host."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"runs"/"x4"


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def busy():
    import msvcrt
    with (RUN/"queue.lock").open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return True
        msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        return False


def show():
    q=read(RUN/"queue.json")
    print("Worker active:",busy()," | Pause requested:",(RUN/"PAUSE").exists())
    print("Queue:",q.get("stage","not started")," | current:",q.get("active","-"),
          "| milestone:",q.get("until","-"),"| updated:",q.get("time","-"))
    if q.get("missing"):
        print("Missing:",q["missing"])
    if q.get("error"):
        print(q["error"])
    print("model        step       loss   last validation (step / Y-PSNR / Y-SSIM)")
    for mode in q.get("models",[]):
        info=read(RUN/mode/"status.json")
        v=info.get("last_validation")
        desc=(f"{v['step']} / {float(v['psnr']):.4f} / {float(v['ssim']):.6f}" if v else "-")
        loss=info.get("loss")
        print(f"{mode:10} {info.get('step',0):>6}  {('-' if loss is None else format(loss,'.6f')):>10}   {desc}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("status","pause","resume"),nargs="?",default="status")
    args=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    flag=RUN/"PAUSE"
    if args.action=="pause":
        flag.touch()
        print("Pause requested. Waiting for a safe checkpoint.")
        for i in range(120):
            if not busy():
                break
            time.sleep(1)
    if args.action=="resume":
        if busy():
            raise SystemExit("Queue is already running or finishing the pending pause.")
        if flag.exists():
            if flag.stat().st_size:
                raise SystemExit("PAUSE is not an empty flag")
            flag.unlink()
        with (RUN/"train.log").open("ab") as log,(RUN/"train.err").open("ab") as err:
            child=subprocess.Popen([sys.executable,"-u","tools/run_x4.py"],cwd=ROOT,
                     creationflags=subprocess.CREATE_NO_WINDOW,stdout=log,stderr=err,stdin=subprocess.DEVNULL)
        (RUN/"train.pid").write_text(str(child.pid),encoding="ascii")
        print("Started worker",child.pid)
        time.sleep(4)
    show()
