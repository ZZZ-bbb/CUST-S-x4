"""Sequential x4 trial queue. Run from E drive project root using py -3.11."""
from pathlib import Path
import argparse
import json
import os
import time
import traceback
import sys
from train_x4 import (RUN,ROOT,MAN,MODES,Data,atomic_json,now,train,require,torch,cv2,read_csv)

SCHEDULE=(1000,5000,50000)


def state(stage,**kw):
    atomic_json(RUN/"queue.json",dict(pid=os.getpid(),time=now(),stage=stage,models=MODES,
                                     steps_per_arm=SCHEDULE[-1],milestones=SCHEDULE,**kw))


def lock():
    # OS-managed advisory lock. A killed worker releases the lock automatically.
    import msvcrt
    f=(RUN/"queue.lock").open("a+b")
    f.seek(0)
    try:
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        f.close()
        raise SystemExit("Another queue already owns the GPU job")
    return f


def saved(mode):
    f=RUN/mode/"status.json"
    last=RUN/mode/"last.pt"
    if not f.exists() or not last.exists():
        return 0
    status=json.loads(f.read_text(encoding="utf8"))
    if status["stage"]=="complete":
        return status["step"]
    # When training is interrupted the latest logged step may not be checkpointed.
    return torch.load(last,map_location="cpu",weights_only=True)["step"]


def queue():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"Need BF16 GPU")
    todo=[(limit,arm) for limit in SCHEDULE for arm in MODES if saved(arm)<limit]
    if not todo:
        state("complete")
        return
    files=[MAN/f"{x}_x4.csv" for x in ("train","valid")]+[MAN/"div2k_x4_archives.csv"]
    files.extend(ROOT/"routes_x4"/(m+".json") for m in MODES if m not in ("baseline","dense6"))
    wait=time.time()
    while not all(f.is_file() for f in files):
        if (RUN/"PAUSE").exists():
            state("paused")
            return
        missing=[f.name for f in files if not f.is_file()]
        state("waiting_for_data",missing=missing)
        require(time.time()-wait<4*3600,"Preparation timeout. Check prepare.err and routes.log.")
        time.sleep(10)
    if (RUN/"PAUSE").exists():
        state("paused")
        return
    state("loading")
    data=Data(False)
    for limit,mode in todo:
        if (RUN/"PAUSE").exists():
            state("paused")
            return
        state("running",active=mode,until=limit)
        print(now(),"arm",mode,"until",limit,flush=True)
        train(mode,data,SCHEDULE[-1],limit)
        if (RUN/"PAUSE").exists():
            state("paused",active=mode)
            return
        require(saved(mode)>=limit,"checkpoint missing")
    state("complete")
    print(now(),"All arms complete",flush=True)


if __name__=="__main__":
    RUN.mkdir(parents=True,exist_ok=True)
    with lock():
        try:
            queue()
        except BaseException as e:
            state("failed",error=str(e))
            traceback.print_exc()
            sys.exit(1)
