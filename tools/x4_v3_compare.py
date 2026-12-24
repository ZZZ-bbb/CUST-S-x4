"""Audit the controlled DINOv3 substitution on the original DIV2K validation split."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE=Path(__file__).resolve().parents[1]
RUN=BASE/"runs"/"x4"
ROUTES=BASE/"datasets"/"routes_x4"
OUT=RUN/"analysis"/"dinov3"
A,B="v3joint12","joint12"
def read(path):
    with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def load_metrics(model,step):
    rows=read(RUN/model/f"valid_{step:06d}.csv")
    assert [r["id"] for r in rows]==[f"{i:04}" for i in range(801,901)]
    a=np.asarray([[float(z["psnr"]),float(z["ssim"])] for z in rows])
    means=next(r for r in read(RUN/model/"validation.csv") if int(r["step"])==step)
    assert np.isfinite(a).all() and np.max(abs(a.mean(0)-np.array([float(means[k]) for k in ("psnr","ssim")])))<1e-8
    return a
def matched():
    a,b=[json.loads((RUN/m/"config.json").read_text()) for m in [A,B]]
    differences={k for k in a if a[k]!=b[k]}
    assert differences=={"mode","route_sha256"} and a["params"]==363984 and a["seed"]==2304
    return a,b
def partitions(cfg):
    hashes=[hashlib.sha256(),hashlib.sha256()]
    cm=np.zeros((2,12,12),dtype=np.int64)
    recs=json.loads((ROUTES/"inputs.json").read_text(encoding="utf8"))
    assert len(recs)==900
    for i,r in enumerate(recs,1):
        assert r["id"]==f"{i:04d}"
        codes=[]
        for j,model in enumerate((A,B)):
            m=np.load(ROUTES/model/(r["id"]+".npy"))
            assert m.shape==(r["height"],r["width"]) and m.max()<12 and m.dtype==np.uint8
            hashes[j].update(m.tobytes())
            cells=m[::14,::14]
            assert np.array_equal(cells.repeat(14,0).repeat(14,1)[:len(m),:m.shape[1]],m)
            codes.append(cells.flatten().astype(int))
        cm[int(i>800)] += np.bincount(12*codes[0]+codes[1],minlength=144).reshape(12,12)
    for j in range(2):assert hashes[j].hexdigest()==cfg[j]["route_sha256"]
    # Derive label correspondence only on training cells, transfer unchanged to validation.
    mapping=linear_sum_assignment(cm[0],maximize=True)
    stats=[]
    for split,counts in zip(["train","valid"],cm):
        p=counts/counts.sum()
        pa,pb=p.sum(1),p.sum(0)
        ent=lambda x: -np.sum(x*np.log(x))
        ij=p>0
        mi=(p[ij]*np.log(p[ij]/np.outer(pa,pb)[ij])).sum()
        stats.append(dict(split=split,tokens=int(counts.sum()),matching_fraction=p[mapping].sum(),
                          normalized_mutual_info=2*mi/(ent(pa)+ent(pb))))
    assert stats[0]["tokens"]==742035 and stats[1]["tokens"]==94313
    write(OUT/"grid_comparison.csv",stats)
    np.savez(OUT/"confusion.npz",train=cm[0],valid=cm[1],v3_to_v2=mapping[1])
    print(stats)
def compare():
    OUT.mkdir(parents=True,exist_ok=True)
    configs=matched()
    partitions(configs)
    checks=[int(r["step"]) for r in read(RUN/A/"validation.csv")]
    assert checks==([1000]+list(range(5000,50001,5000)))[:len(checks)]
    indices=np.random.default_rng(2304).integers(0,100,(20000,100))
    result,raw=[],[]
    for ref in [B,"dense6","baseline"]:
        stack=[]
        for step in checks:
            a,b=load_metrics(A,step),load_metrics(ref,step)
            diff=a-b
            stack.append(diff)
            item=dict(step=step,model=A,reference=ref,v3_psnr=a[:,0].mean(),ref_psnr=b[:,0].mean(),
                      v3_ssim=a[:,1].mean(),ref_ssim=b[:,1].mean())
            for j,metric in enumerate(("psnr","ssim")):
                t=diff[:,j]
                lo,hi=np.percentile(t[indices].mean(1),[2.5,97.5])
                item.update({metric+"_delta":t.mean(),metric+"_low":lo,metric+"_high":hi,
                             metric+"_wins":int((t>0).sum()),metric+"_ties":int((t==0).sum())})
            result.append(item)
            for j,(p,s) in enumerate(diff):
                raw.append(dict(step=step,model=A,reference=ref,id=f"{801+j:04}",psnr_delta=p,ssim_delta=s))
        print(result[-1])
        if len(checks)>=3:
            t=np.stack(stack[-3:]).mean(0)[:,0]
            print("Last 3 avg",ref,t.mean(),np.percentile(t[indices].mean(1),[2.5,97.5]))
    write(OUT/"paired.csv",result)
    write(OUT/"by_image.csv",raw)
if __name__=="__main__":compare()
