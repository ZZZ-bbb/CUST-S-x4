"""Small pipeline check from the previous 32/16 internal split. No benchmark data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
from scipy.cluster.vq import kmeans2, vq
from dino_probe import dino, examples, TRAIN, TOTAL, B, G, NS
from sr_data import ROOT

P=ROOT/"pilot"/"x4"

if __name__=="__main__":
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:
        batch=list(pool.map(examples,range(1,TOTAL+1)))
    lr,tex,_,_=[np.stack(b) for b in zip(*batch)]
    sem=dino(lr)
    tex=tex.reshape(-1,6)
    tex=(tex-tex[:NS].mean(0))/tex[:NS].std(0)/np.sqrt(6)
    sem=sem-sem[:NS].mean(0)
    sem=sem/np.sqrt((sem[:NS]**2).sum(1).mean())
    for name,features in [("joint6",np.column_stack([sem,tex])),("texture6",tex),("dino6",sem)]:
        c,_=kmeans2(features[:NS],6,minit="++",iter=35,seed=11,missing="raise")
        label=vq(features,c)[0].reshape(TOTAL,G,G)
        out=P/name
        out.mkdir(exist_ok=True,parents=True)
        for i,m in enumerate(label,1):
            np.save(out/f"{i:04d}.npy",m.repeat(14,0).repeat(14,1).astype(np.uint8))
    for i,x in enumerate(lr,1):
        hr=cv2.imread(str(ROOT/"pilot"/"DIV2K_train_HR"/f"{i:04d}.png"))
        a,b=[(k-672)//2 for k in hr.shape[:2]]
        crop=hr[a:a+672,b:b+672,::-1]
        np.save(P/f"{i:04d}_lr.npy", x)
        np.save(P/f"{i:04d}_hr.npy", crop)
    print("Smoke data ready, 32 fit + 16 holdout. Pilot only.")
