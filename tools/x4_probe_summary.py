"""Paired image inference from experiment logs. Seeds share a training origin."""
import csv
from pathlib import Path
import numpy as np
BASE = Path(__file__).resolve().parents[1]/"runs"/"x4"
OUT = BASE/"analysis"
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        r=list(csv.DictReader(f))
    assert sorted(i["id"] for i in r)==[f'{x:04d}' for x in range(801,901)]
    return sorted(r,key=lambda x:x["id"])
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:print(*row.values())
def ci(diff):
    rng=np.random.default_rng(20261221)
    bs=np.mean(diff[rng.integers(0,100,(20000,100))],axis=1)
    return dict(delta=round(diff.mean(),7),lower=round(np.quantile(bs,.025),7),
                upper=round(np.quantile(bs,.975),7),wins=int((diff>0).sum()))
def main():
    res=[]
    for mode in ['joint6','dino6','texture6','joint4','joint8','joint12']:
        r=read(BASE/mode/'diagnosis_050000'/'by_image.csv')
        for col in ['gain_over_disabled','gain_over_flipped']:
            res.append(dict(model=mode,control=col,**ci(np.array([float(i[col]) for i in r]))))
    save(OUT/'ablation.csv',res)
    records=[]
    for mode in ['div','div_hard','flickr','flickr_hard']:
        details=[read(OUT/'data_probe'/f'{mode}_{seed}.csv') for seed in [913,1731]]
        arr=np.array([[[float(i[k]) for i in r] for r in details] for k in ['psnr','ssim']])
        if mode=='div': base=arr.copy()
        for k,met in enumerate(['psnr','ssim']):
            diff=arr[k]-base[k]
            records.append(dict(mode=mode,metric=met,mean=round(arr[k].mean(),7),
                                delta_913=round(diff[0].mean(),7),delta_1731=round(diff[1].mean(),7),
                                **ci(diff.mean(0))))
    save(OUT/'data_probe'/'paired.csv',records)
    ref=OUT/'reference'
    a=read(BASE/'dense6'/'valid_050000.csv')
    comps=[]
    for name in ('RLFN','IMDN','PLKSR-tiny','CUST-Small_params_ema','CUST-Small_params'):
        p=ref/(name+'.csv')
        if not p.exists():continue
        b=read(p)
        for metric in ['psnr','ssim']:
            diff=np.array([float(v[metric])-float(u[metric]) for u,v in zip(a,b)])
            comps.append(dict(model=name,metric=metric,**ci(diff)))
    if comps:save(OUT/'reference_deltas.csv',comps)
if __name__=='__main__':
    main()
