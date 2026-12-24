"""Resumable parallel HTTP ranges, official archives only. No test inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from contextlib import ExitStack
import time
import os
import requests
from sr_data import ARCH, DIV, ROOT, SIZES, fetch, table, save, row, require, decode

BLOCK=4*1024**2
PARTS=ARCH/"div2k_segments"
NAMES = ["HR","LR_bicubic_X2","LR_bicubic_X3","LR_bicubic_X4"]


def transfer(task):
    name,start,end,total=task
    chunk=PARTS/name/f"{start:012d}"
    if chunk.exists() and chunk.stat().st_size==end-start:
        return
    chunk.parent.mkdir(exist_ok=True,parents=True)
    for attempt in range(8):
        try:
            with requests.get(DIV+name,headers={"Range": f"bytes={start}-{end-1}"},timeout=(15,45),stream=True) as r:
                r.raise_for_status()
                require(r.status_code==206 and r.headers["Content-Range"]==f"bytes {start}-{end-1}/{total}",name)
                buf=r.content
                require(len(buf)==end-start,name)
            temp=chunk.with_suffix(".tmp")
            temp.write_bytes(buf)
            temp.replace(chunk)
            return
        except (requests.RequestException,ValueError,KeyError) as e:
            if attempt==7:
                raise
            print("retry",name,start,attempt+1,str(e)[:100],flush=True)
            time.sleep(min(15,2**attempt))


def archive(key):
    split,idx=key
    size=SIZES[split][idx]
    name=f"DIV2K_{split}_{NAMES[idx]}.zip"
    dest=ARCH/name
    if not dest.exists():
        tmp=dest.with_suffix(".part")
        start=tmp.stat().st_size if tmp.exists() else 0
        require(start<=size,tmp)
        tasks=[(name,i,min(i+BLOCK,size),size) for i in range(start,size,BLOCK)]
        print("download",name,start,size,flush=True)
        with ThreadPoolExecutor(8) as pool,tmp.open("ab") as f:
            for step,_ in enumerate(pool.map(transfer,tasks)):
                _,a,b,_ = tasks[step]
                p=PARTS/name/f"{a:012d}"
                require(f.tell()==a and p.stat().st_size==b-a,name)
                f.write(p.read_bytes())
                f.flush()
                p.unlink()
                if step%16==0 or b==size:
                    print(time.strftime("%H:%M:%S"),name,f"{100*b/size:.1f}%",flush=True)
        require(tmp.stat().st_size==size,name)
    return fetch((name,DIV+name,None,size))


def unpack(split):
    base=f"DIV2K_{split}_"
    folder=ROOT/split/"DIV2K"
    ids=range(1,801) if split=="train" else range(801,901)
    rows=[]
    with ExitStack() as ctx:
        hz,lz=[ctx.enter_context(ZipFile(ARCH/(base+s+".zip"))) for s in ("HR","LR_bicubic_X4")]
        for i in ids:
            stem=f"{i:04d}"
            hp=folder/"HR"/(stem+".png")
            lp=folder/"LR_bicubic"/"X4"/(stem+"x4.png")
            data=hz.read(base+"HR/"+hp.name)
            low=lz.read(base+"LR_bicubic/X4/"+lp.name)
            rows.append(row(split,"DIV2K",stem,4,hp,lp,save(hp,data),save(lp,low),decode(data),decode(low)))
            if i%100==0:
                print("verified",split,i,flush=True)
    table(split+"_x4",rows)
    return rows


if __name__=="__main__":
    ARCH.mkdir(exist_ok=True,parents=True)
    bundles=[]
    for split,idx in [("train",3),("valid",3),("valid",0),("train",0)]:
        bundles.append(archive((split,idx)))
        if idx==0:
            rows=unpack(split)
            if split=="valid":
                valid={r["hr_sha256"] for r in rows}
            else:
                require(not valid.intersection(r["hr_sha256"] for r in rows),"train/valid duplicate")
    table("div2k_x4_archives",bundles)
    print("DIV2K X4 READY",flush=True)
