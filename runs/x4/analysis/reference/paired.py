"""Paired image bootstrap. Compare released checkpoints with the fixed 50k step."""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if [r["id"] for r in rows] != [f"{i:04d}" for i in range(801,901)]:
        raise ValueError(path)
    return np.array([[float(r["psnr"]),float(r["ssim"])] for r in rows])


def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__=="__main__":
    indices=np.random.default_rng(42026).integers(0,100,(10000,100))
    refs=("CUST-Small_params","CUST-Small_params_ema","RLFN","IMDN","PLKSR-tiny")
    measures,detail=[],[]
    for local in ("dense6","joint12","baseline"):
        x=read(HERE.parents[1]/local/"valid_050000.csv")
        for reference in refs:
            y=read(HERE/(reference+".csv"))
            delta=y-x
            ci=np.percentile(delta[indices].mean(1),[2.5,97.5],axis=0)
            summary=dict(reference=reference,local=local,step=50000,n=len(delta))
            for col,key in enumerate(("psnr","ssim")):
                summary[key+"_reference"]=y[:,col].mean()
                summary[key+"_local"]=x[:,col].mean()
                summary[key+"_gap"]=delta[:,col].mean()
                summary[key+"_gap_low"]=ci[0,col]
                summary[key+"_gap_high"]=ci[1,col]
                summary[key+"_n_higher"]=int((delta[:,col]>0).sum())
            measures.append(summary)
            detail.extend(dict(reference=reference,local=local,id=f"{i:04d}",psnr_gap=p,ssim_gap=s)
                          for i,(p,s) in enumerate(delta,801))
    write("paired_summary.csv",measures)
    write("paired_images.csv",detail)
