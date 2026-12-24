"""Shared masks for all methods and an optimistic, non-deployable patch selection bound."""
from train_x4 import (RUN, MAN, get_rows, get_pair, labels, read_csv, write_rows, require,
                      digest, torch, cv2, np, RoutedStudent, F, MODES)
OUT=RUN/"analysis"
def db(err0,err1):
    return 10*np.log10(err0/err1)

@torch.inference_mode()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    nets,refs={},{}
    for name in MODES:
        folder=RUN/name
        checkpoint=torch.load(folder/"weights_050000.pt",weights_only=True,map_location="cpu")
        c=checkpoint["config"]
        require(c["valid_sha256"]==digest(MAN/"valid_x4.csv") and c["mode"]==name and checkpoint["step"]==50000,name)
        net=RoutedStudent(name)
        net.load_state_dict(checkpoint["model"])
        nets[name]=net.to(device="cuda",memory_format=torch.channels_last).eval()
        refs[name]={r["id"]:float(r["psnr"]) for r in read_csv(folder/"valid_050000.csv")}
    pixels,per_cluster,patch_stats=[],[],[]
    indices={key:i for i,key in enumerate(MODES)}
    for r in get_rows(False)[1]:
        lr,hr=get_pair(r,False)
        h,w=hr.shape[:2]
        x,y=[torch.from_numpy(t.copy()).to(device="cuda").permute(2,0,1)[None].float() for t in (lr,hr)]
        x=x/255
        coeff=x.new_tensor([65.481,128.553,24.966]).view(1,3,1,1)
        label=labels(r,"texture6",6,False)
        blocks=label[::14,::14].ravel()
        require(np.array_equal(label,label[::14,::14].repeat(14,0).repeat(14,1)[:lr.shape[0],:lr.shape[1]]),"nonconstant mask")
        def sums(a):
            return F.avg_pool2d(F.pad(a,(4,4+(-w)%56,4,4+(-h)%56)),56,stride=56,divisor_override=1).flatten()
        area=sums(torch.ones((1,1,h-8,w-8),device='cuda')).cpu().numpy().astype('float64')
        require(sum(area)==(h-8)*(w-8),"border")
        blocks=blocks[area>0]
        scores=[]
        for name,net in nets.items():
            mask=labels(r,name,net.k,False)
            if mask is not None:
                mask=torch.from_numpy(mask).to("cuda")[None]
            out=(net(x,mask)*255).round().clamp_(0,255)
            sq=(((out-y)*coeff).sum(1,keepdim=True)/255).square()[:,:,4:-4,4:-4]
            scores.append(sums(sq))
        err=torch.stack(scores).cpu().numpy().astype('float64')[:,area>0]
        area=area[area>0]
        for i,name in enumerate(MODES):
            val=db(area.sum()*255**2,err[i].sum())
            require(abs(val-refs[name][r["id"]])<.00015,(name,r["id"],val))
        for k in range(6):
            mask=blocks==k
            if not mask.any():continue
            per_cluster.append(dict(id=r["id"],cluster=k,n_pixels=int(area[mask].sum()),**{
                name:err[i,mask].sum() for i,name in enumerate(MODES)}))
        dense,joint=err[indices["dense6"]],err[indices["joint6"]]
        patch_stats.append(dict(id=r["id"],n_blocks=len(area),
          oracle_joint_dense=db(dense.sum(),np.minimum(joint,dense).sum()),
          oracle_all=db(dense.sum(),err.min(0).sum()),
          joint_wins=int((joint<dense).sum()),dense_wins=int((joint>dense).sum())))
    write_rows(OUT/"region_sse.csv",per_cluster)
    write_rows(OUT/"region_oracle.csv",patch_stats)
    for group,ids in [(str(i),[i]) for i in range(6)]+[("high",[1,3]),("low",[2,4]),("other",[0,5])]:
        part=[v for v in per_cluster if v["cluster"] in ids]
        n=sum(p["n_pixels"] for p in part)
        agg={name:sum(p[name] for p in part) for name in MODES}
        row=dict(group=group,images=len(set(p["id"] for p in part)),hr_pixels=n,
            pixel_share=n/sum(p["n_pixels"] for p in per_cluster),
            dense_sse_share=agg["dense6"]/sum(p["dense6"] for p in per_cluster),
            dense_pixel_rmse=np.sqrt(agg["dense6"]/n),
            **{name+"_vs_dense_db":db(agg["dense6"],err) for name,err in agg.items()})
        pixels.append(row)
        print(group,*(round(row[c],6) for c in ["pixel_share","dense_sse_share","dense_pixel_rmse","joint6_vs_dense_db","texture6_vs_dense_db","dino6_vs_dense_db"]),flush=True)
    write_rows(OUT/"regions.csv",pixels)
    print("oracle",*(np.mean([v[k] for v in patch_stats]) for k in ["oracle_joint_dense","oracle_all"]),flush=True)
    print("valid blocks",sum(v["n_blocks"] for v in patch_stats))
if __name__=="__main__":
    main()
