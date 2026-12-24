"""A separate resumable queue for the V3 trial. Source groups stay read-only."""
import contextlib, csv, json, os, traceback, msvcrt
from train_x4 import (RUN, ROOT, MODES, Data, atomic_json, now, train, require, torch, cv2)
from x4_report import compare, FIELDS

NEW=("v3joint12",)
N=50000

def report():
    summary,_,warnings,_=compare(RUN, ["baseline"]+sorted(set(MODES+NEW)-{"baseline"}),5000,42)
    temp=RUN/"v3_summary.tmp"
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    temp.replace(RUN/"v3_summary.csv")
    if warnings: print("report:",warnings,flush=True)

def state(stage,**kw):
    atomic_json(RUN/"v3_queue.json",dict(pid=os.getpid(),time=now(),stage=stage,
        models=NEW,steps_per_arm=N,milestones=[1000,5000,N],**kw))

def main():
    with (RUN/"v3_queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        with (RUN/"v3_train.log").open("a",encoding="utf8",buffering=1) as log, \
            (RUN/"v3_train.err").open("a",encoding="utf8",buffering=1) as err, \
            contextlib.redirect_stdout(log),contextlib.redirect_stderr(err):
            try:
                require(json.loads((RUN/"queue.json").read_text())["stage"]=="complete","original queue is active")
                torch.set_num_threads(3)
                cv2.setNumThreads(1)
                for mode in NEW:
                    p=json.loads((ROOT/"routes_x4"/(mode+".json")).read_text())
                    require(p["version"]=="v3s16_grid14" and p["train"]["images"]==800 and p["valid"]["images"]==100,"routes")
                if (RUN/"V3_PAUSE").exists():return state("paused")
                state("loading",active=NEW[0],until=N)
                data=Data(False)
                for mode in NEW:
                    cfg=json.loads((RUN/mode[2:]/"config.json").read_text())
                    require(cfg["steps"]==N and cfg["seed"]==2304 and cfg["batch"]==16,"v2 config")
                    state("running",active=mode,until=N)
                    complete=train(mode,data,N,pause_name="V3_PAUSE",report_callback=report)
                    if not complete:return state("paused",active=mode)
                    new=json.loads((RUN/mode/"config.json").read_text())
                    require(all(new[k]==v for k,v in cfg.items() if k not in ("mode","route_sha256")),"V2 mismatch")
                    require(new["route_sha256"]!=cfg["route_sha256"],"routes unchanged")
                report()
                state("complete")
                print(now(),"DINOv3 run complete")
            except BaseException as exc:
                state("failed",error=str(exc))
                traceback.print_exc()
                raise
if __name__=="__main__":
    main()
