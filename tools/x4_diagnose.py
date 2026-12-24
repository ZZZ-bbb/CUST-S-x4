"""Post-hoc checks of a routed x4 checkpoint on DIV2K valid only."""
import argparse
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from train_x4 import RUN,MAN,read_csv,write_rows,atomic_json,get_pair,labels,RoutedStudent,require


def y_sse(pred,gt):
    out=(255*pred).round().clamp_(0,255)
    coeff=out.new_tensor([65.481,128.553,24.966]).view(1,3,1,1)
    diff=((out-gt)*coeff).sum(1)/(255*255)
    return diff.square()[:,4:-4,4:-4]


@torch.inference_mode()
def run(mode,step):
    folder=RUN/mode
    ck=torch.load(folder/f"weights_{step:06d}.pt",map_location="cpu",weights_only=True)
    require(ck["config"]["mode"]==mode and not ck["config"]["pilot"] and ck["step"]==step,mode)
    model=RoutedStudent(mode)
    require(model.k>0 and not model.dense,mode)
    model.load_state_dict(ck["model"])
    model=model.to(device="cuda",memory_format=torch.channels_last).eval()
    records=read_csv(MAN/"valid_x4.csv")
    reference={r["id"]:float(r["psnr"]) for r in read_csv(folder/f"valid_{step:06d}.csv")}
    require(sorted(reference)==[f"{i:04}" for i in range(801,901)] and len(records)==100,"Expected validation set")
    images=[]
    clusters=[]
    for r in records:
        low,high=get_pair(r,False)
        x,y=[torch.from_numpy(z.copy()).to("cuda").permute(2,0,1)[None].float() for z in [low,high]]
        x=x/255
        mask=torch.from_numpy(labels(r,mode,model.k,False)).to("cuda")[None]
        features=model.body(model.stem(x))
        base=model.head[0](features)
        low=F.relu(model.down(features))
        side=F.interpolate(x,scale_factor=4,mode="bilinear",align_corners=False)
        def restore(select):
            if select is None:
                return side+F.pixel_shuffle(base,4)
            q=(select[:,None]==model.codes).to(low.dtype)
            q=F.avg_pool2d(q,5,1,2,count_include_pad=False)
            h,w=select.shape[-2:]
            filtered=(low.reshape(1,model.k,8,h,w)*q[:,:,None]).reshape_as(low)
            return side+F.pixel_shuffle(base+model.up(filtered),4)
        # Flip across both spatial dimensions, preserving each expert's pixel count.
        tests=[mask,None,mask.flip((1,2))]
        errors=torch.cat([y_sse(restore(m),y) for m in tests],dim=0)
        db=(-10*errors.mean((1,2)).log10()).cpu().tolist()
        require(abs(db[0]-reference[r["id"]])<0.00015,(r["id"],db[0],reference[r["id"]]))
        images.append(dict(id=r["id"],routed_db=db[0],without_heads_db=db[1],flipped_mask_db=db[2],
                           gain_over_disabled=db[0]-db[1],gain_over_flipped=db[0]-db[2]))
        expanded=mask[0].repeat_interleave(4,0).repeat_interleave(4,1)[4:-4,4:-4].flatten().long()
        score=torch.zeros((3,model.k),device="cuda",dtype=torch.float64)
        score.scatter_add_(1,expanded.expand(3,-1),errors.reshape(3,-1).double())
        totals=score.cpu().numpy()
        counts=torch.bincount(expanded,minlength=model.k).cpu().numpy()
        for j,n in enumerate(counts):
            if n:
                clusters.append(dict(id=r["id"],cluster=j,hr_pixels=int(n),routed_sse=totals[0,j],
                                     disabled_sse=totals[1,j],flipped_sse=totals[2,j],
                                     saved_sse=totals[1,j]-totals[0,j]))
    path=folder/f"diagnosis_{step:06d}"
    path.mkdir(exist_ok=True,parents=True)
    write_rows(path/"by_image.csv",images)
    write_rows(path/"by_cluster.csv",clusters)
    summary={k:float(np.mean([i[k] for i in images])) for k in images[0] if k!="id"}
    summary.update(step=step,mode=mode,n=len(images))
    atomic_json(path/"metrics.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    p=argparse.ArgumentParser()
    p.add_argument("--mode",default="joint6")
    p.add_argument("--step",type=int,default=1000)
    args=p.parse_args()
    run(args.mode,args.step)
