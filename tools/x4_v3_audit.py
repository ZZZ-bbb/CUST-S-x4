"""Replay V3 from the LR alone, compare spatial changes on the fixed texture partition."""
from pathlib import Path
from x4_v3_restore import restore
import torch
import numpy as np
import cv2
from train_x4 import RUN,ROOT,MAN,require,read_csv,write_rows,atomic_json,get_pair,labels,RoutedStudent,metrics
from audit_bicubic import scores

OUT=RUN/"analysis"/"dinov3"
MODE="v3joint12"
@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    records=read_csv(MAN/"valid_x4.csv")
    reference=read_csv(RUN/MODE/"valid_050000.csv")
    require([r["id"] for r in reference]==[r["id"] for r in records]==[f"{i:04d}" for i in range(801,901)],"data")
    weights=torch.load(RUN/MODE/"weights_050000.pt",weights_only=True,map_location="cpu")
    old=torch.load(RUN/"joint12"/"last.pt",weights_only=True,map_location="cpu")
    new=torch.load(RUN/MODE/"last.pt",weights_only=True,map_location="cpu")
    require(old["step"]==new["step"]==weights["step"]==50000 and torch.equal(old["generator"],new["generator"]),"sampling mismatch")
    net=RoutedStudent(MODE).eval()
    net.load_state_dict(weights["model"])
    net=net.to(device="cuda",memory_format=torch.channels_last)
    pairs=[]
    v2={(r["id"],int(r["cluster"])):r for r in read_csv(RUN/"analysis"/"region_sse.csv")}
    for r,ref in zip(records,reference):
        low,high=get_pair(r,False)
        route=labels(r,MODE,12,False)
        if r["id"]=="0801":
            # Inference receives LR only. Read GT and cached labels for verification only.
            out,m=restore(low)
            require(np.array_equal(m,route),"inference vs cached route")
            cv2.imencode(".png",out[:,:,::-1])[1].tofile(str(OUT/"0801_v3joint12.png"))
            values=np.asarray(scores(high,out,4))
            expected=np.array([float(ref[k]) for k in ("psnr","ssim")])
            require(np.max(abs(values-expected))<.0002,"independent metrics")
            atomic_json(OUT/"replay.json",dict(id=r["id"],cached_label_match=True,sampling_state_match=True,
                expected=expected.tolist(),independent=values.tolist()))
        x=torch.from_numpy(low.copy()).cuda().permute(2,0,1)[None].float()/255.
        y=torch.from_numpy(high.copy()).cuda().permute(2,0,1)[None].float()
        pred=net(x,torch.from_numpy(route).cuda()[None]).mul(255).round().clamp_(0,255)
        err=((pred-y)*pred.new_tensor([65.481,128.553,24.966]).view(1,3,1,1)).sum(1)/255
        # Remove one LR cell on each side, equivalent to 4 HR border pixels.
        sse=torch.nn.functional.avg_pool2d(err.square(),4,4,divisor_override=1)[0,1:-1,1:-1].cpu().numpy()
        val=10*np.log10(sse.size*16*255**2/sse.sum(dtype=np.float64))
        require(abs(val-float(ref["psnr"]))<.00015,r["id"])
        mask=labels(r,"texture6",6,False)[1:-1,1:-1]
        for k in np.unique(mask):
            v=v2[(r["id"],int(k))]
            require(int(v["n_pixels"])==16*(mask==k).sum(),"same spatial support")
            pairs.append(dict(id=r["id"],cluster=int(k),n=int(v["n_pixels"]),sse_v2=float(v["joint12"]),
                              sse_v3=sse[mask==k].sum(dtype=np.float64),sse_dense=float(v["dense6"])))
    write_rows(OUT/"regional_images.csv",pairs)
    summary=[]
    for name,ids in [("high",[1,3]),("medium",[0,5]),("low",[2,4])]:
        rows=[r for r in pairs if r["cluster"] in ids]
        v2,v3,dense=[sum(r[k] for r in rows) for k in ("sse_v2","sse_v3","sse_dense")]
        summary.append(dict(gradient=name,hr_pixels=sum(r["n"] for r in rows),
                      v3_minus_v2_db=10*np.log10(v2/v3),v3_minus_dense_db=10*np.log10(dense/v3)))
    print(summary)
    write_rows(OUT/"regional.csv",summary)
if __name__=="__main__":
    main()
