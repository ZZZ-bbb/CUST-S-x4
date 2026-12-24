"""Verify the RGB crop alignment, input pipeline, checkpoint replay and reference metrics."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import cv2
import csv
from train_x4 import (RUN,MAN,read_csv, write_rows,get_pair,metrics,Data,SEED,RoutedStudent,
                      PATCH,BATCH,atomic_json)
from audit_bicubic import resize,scores


def check_image(row):
    lr,hr=get_pair(row,False)
    h,w=lr.shape[:2]
    diff=np.abs(resize(hr,h,w).astype(np.int16)-lr)
    pred=resize(lr,4*h,4*w)
    p,s=scores(hr,pred,4)
    return dict(id=row["id"],max_abs=int(diff.max()),mae=float(diff.mean()),psnr=float(p),ssim=float(s))


def pipeline():
    data=Data(True)
    data.set_mode("joint6",6)
    g=torch.Generator(device="cuda").manual_seed(SEED)
    state=g.get_state()
    batch=data.sample(g)
    g.set_state(state)
    ids=torch.randint(32,(BATCH,),device="cuda",generator=g)
    uy,ux=torch.rand((2,BATCH),device="cuda",generator=g)
    for j in range(BATCH):
        i=ids[j].item()
        y,x=(int(u[j].item()*(168-PATCH+1)) for u in (uy,ux))
        lr,hr=get_pair(data.train[i],True)
        for arr,img,scale in [(batch[0],lr,1),(batch[1],hr,4)]:
            crop=img[y*scale:(y+PATCH)*scale,x*scale:(x+PATCH)*scale]
            np.testing.assert_array_equal((arr[j]*255).round().byte().permute(1,2,0).cpu().numpy(),crop)
        ref=np.load(MAN.parent/"pilot"/"x4"/"joint6"/f"{i+1:04}.npy")
        np.testing.assert_array_equal(batch[2][j].cpu().numpy(),ref[y:y+PATCH,x:x+PATCH])
    torch.backends.cudnn.allow_tf32=False
    mode="joint6"
    folder=RUN/"pilot"/mode
    ck=torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
    model=RoutedStudent(mode)
    model.load_state_dict(ck["model"])
    model=model.to(device="cuda",memory_format=torch.channels_last).eval()
    rows=read_csv(folder/f"valid_{ck['step']:06}.csv")
    err=[]
    with torch.no_grad():
        for (x,gt),mask,r in zip(data.vpairs,data.vmask,rows):
            y=(model(x.float()/255,mask)*255).round().clamp(0,255)
            ps=metrics(gt,y).cpu().numpy()
            np.testing.assert_allclose(ps,[float(r["psnr"]),float(r["ssim"])],atol=1e-5)
            ref=scores(*(im[0].permute(1,2,0).byte().cpu().numpy() for im in (gt,y)),4)
            err.append(np.abs(ps-ref))
    diff=np.max(err,axis=0)
    assert diff[0]<0.0001 and diff[1]<0.0001, diff
    return dict(crops_checked=BATCH,replayed_validation=len(err),
                max_cpu_gpu_psnr_difference=float(diff[0]),max_cpu_gpu_ssim_difference=float(diff[1]))


if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    info=pipeline()
    print(info,flush=True)
    valid=read_csv(MAN/"valid_x4.csv")
    assert len(valid)==100
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(check_image,valid))
    write_rows(RUN/"bicubic_valid.csv",rows)
    info.update(valid_images=len(rows),max_delta_lr=max(r["max_abs"] for r in rows),
                mean_psnr=float(np.mean([r["psnr"] for r in rows])),
                mean_ssim=float(np.mean([r["ssim"] for r in rows])))
    atomic_json(RUN/"verification.json",info)
    print(info,flush=True)
