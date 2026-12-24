"""Read-only check of HR/LR pairs and a local bicubic reference on 8-bit RGB."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby
from statistics import mean
import csv
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from sr_data import ROOT, MAN, SETS, SCALES, decode, digest, require, table


@lru_cache(maxsize=128)
def resize_matrix(n, m):
    # Half-pixel centers, Keys kernel a=-0.5, antialias and symmetric extension.
    f = min(1., m/n)
    mid = (np.arange(m)+.5)*(n/m)-.5
    start = np.floor(mid - 2/f).astype(int)
    j = start[:,None]+np.arange(int(np.ceil(4/f))+2)[None,:]
    u = f*np.abs(mid[:,None]-j)
    w = np.where(u<=1, 1.5*u**3-2.5*u**2+1,
                 np.where(u<2, -.5*u**3+2.5*u**2-4*u+2, 0))
    w /= w.sum(axis=1, keepdims=True)
    j %= 2*n
    j = np.minimum(j, 2*n-1-j)
    i = np.broadcast_to(np.arange(m)[:,None],j.shape)
    mat = csr_matrix((w.ravel(), (i.ravel(),j.ravel())), shape=(m,n))
    mat.eliminate_zeros()
    return mat


def resize(x,h,w):
    # Round and clamp after each separable pass, as for a uint8 pipeline.
    for m in (h,w):
        a,b,c = x.shape
        y = (resize_matrix(a,m) @ x.reshape(a,-1)).reshape(m,b,c)
        x = np.floor(np.clip(y+.5,0,255)).astype(np.uint8).transpose(1,0,2)
    return x


def luminance(x):
    return 16. + (65.481*x[:,:,0]+128.553*x[:,:,1]+24.966*x[:,:,2])/255.


def scores(ref, pred, s):
    x,y = [luminance(q[s:-s,s:-s]) for q in (ref,pred)]
    psnr = -10*np.log10(np.mean((x-y)**2)/255**2)
    def g(t):
        return cv2.GaussianBlur(t,(11,11),1.5)[5:-5,5:-5]
    a,b = g(x),g(y)
    c1,c2 = (.01*255)**2,(.03*255)**2
    ssim = ((2*a*b+c1)/(a*a+b*b+c1))*((2*(g(x*y)-a*b)+c2)/(g(x*x)+g(y*y)-a*a-b*b+c2))
    return psnr,ssim.mean()


def evaluate(group):
    hp, records = group
    require(digest(ROOT/hp)==records[0]["hr_sha256"],hp)
    hr = decode((ROOT/hp).read_bytes())
    out = []
    for r in records:
        lp = ROOT/r["lr"]
        require(digest(lp)==r["lr_sha256"], lp)
        lr = decode(lp.read_bytes())
        a,b = lr.shape[:2]
        s = int(r["scale"])
        h,w = a*s,b*s
        gt = hr[:h,:w]
        delta = np.abs(resize(gt,a,b).astype(np.int16)-lr)
        psnr,ssim = scores(gt,resize(lr,h,w),s)
        out.append(dict(dataset=r["dataset"],id=r["id"],scale=s,
                        lr_mae=float(delta.mean()),lr_max_abs=int(delta.max()),
                        y_psnr=float(psnr),y_ssim=float(ssim)))
    return out


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with (MAN/"test.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    batches = [(hp,list(rs)) for hp,rs in groupby(rows,key=lambda r:r["hr"])]
    require(len(batches)==328 and len({r["lr"] for r in rows})==984, "Count mismatch")
    with ThreadPoolExecutor(4) as pool:
        metrics = [item for group in pool.map(evaluate,batches) for item in group]
    table("bicubic_per_image", metrics)
    summary = []
    for d,(count,*_) in SETS.items():
        for s in SCALES:
            rs = [r for r in metrics if r["dataset"]==d and r["scale"]==s]
            require(len(rs)==count,d)
            item = dict(dataset=d,scale=s,n=count,
                        worst_lr_mae=round(max(r["lr_mae"] for r in rs),6),
                        worst_lr_max_abs=max(r["lr_max_abs"] for r in rs),
                        y_psnr=round(mean(r["y_psnr"] for r in rs),4),
                        y_ssim=round(mean(r["y_ssim"] for r in rs),6))
            summary.append(item)
            print(item,flush=True)
    table("bicubic_summary",summary)
