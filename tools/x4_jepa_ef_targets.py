"""After E/F: does the 16x16 HR mean preserve distinctions from upsampled LR?
This is a fixed-teacher representation diagnostic only, not a new training arm.
"""
import train_x4_jepa_ef as run
from train_x4_jepa_ef import (OUT,tr,F,torch,np,cv2,require,network,encode,write_rows,atomic_json)
from x4_cust_dino import tensor

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run.cust_windows.install()
    base=run.original_state()
    state=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
    require(base['step']==state['step']==500,'final checkpoint required')
    for name in ('g','mg'):
        require(torch.equal(base[name],state[name]),'generators not aligned')
    for k in 'EF':
        weight=torch.load(OUT/f'{k}_000500.pt',map_location='cpu',weights_only=True)
        require(weight['step']==500 and weight['mode']==k and
                all(torch.equal(v,weight['params'][a]) for a,v in state['net'][k].items()),'export mismatch')
    teacher=network().eval()
    teacher.load_state_dict(state['ema']['F'],strict=True)
    _,valid=tr.get_rows(False)
    rows=[]
    for j in range(0,100,2):
        xs=[];ys=[]
        for r in valid[j:j+2]:
            x,y=tr.get_pair(r,False)
            i,b=[(v-64)//2 for v in x.shape[:2]]
            xs.append(tensor(x[i:i+64,b:b+64])/255.)
            ys.append(tensor(y[4*i:4*i+256,4*b:4*b+256])/255.)
        bic=F.interpolate(torch.cat(xs),scale_factor=4,mode='bicubic',align_corners=False).clamp(0,1)
        z,proxy=encode(teacher,torch.cat(ys+[bic])).chunk(2)
        d=z-proxy
        # Projection onto blockwise constants: replicate each mean to its block.
        # Squared Frobenius energy ratio equals the ratio of the two mean squares.
        ref=d.square().mean((1,2,3))
        stats={}
        for side in (2,4,8,16):
            dz=F.avg_pool2d(d,side,side)
            stats['retained_'+str(side)]=dz.square().mean((1,2,3))/ref
        def actual(z):
            return F.layer_norm(F.avg_pool2d(z,16).flatten(2).transpose(1,2),(30,))
        stats['true_vs_bicubic']=1-F.cosine_similarity(actual(z),actual(proxy),dim=-1).mean(1)
        stats['true_vs_other']=1-F.cosine_similarity(actual(z),actual(z.flip(0)),dim=-1).mean(1)
        vals=torch.stack(list(stats.values()),1).cpu().double().numpy()
        require(np.isfinite(vals).all() and (np.diff(vals[:,:4],axis=1)<=1e-5).all() and
                (vals[:,0]<=1.00001).all(),'pool energy')
        for k,v in enumerate(vals):
            rows.append(dict(id=valid[j+k]['id'],**dict(zip(stats,v))))
        if (j+2)%20==0:print('F teacher',j+2,flush=True)
    out=OUT/'analysis'
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out/'teacher.csv',rows)
    summary={}
    for key in stats:
        data=np.array([r[key] for r in rows])
        summary[key]=dict(mean=float(data.mean()),median=float(np.median(data)),q25=float(np.percentile(data,25)),q75=float(np.percentile(data,75)))
    meta=dict(model='F EMA before pool and LayerNorm',comparison='true HR vs bicubic upsample of LR, align_corners=False, clamp [0,1]',
              n=100,crops='center LR 64x64 / HR 256x256',per_image=summary,sampling_match_D=True,exports_match=True)
    atomic_json(out/'teacher.json',meta)
    print(summary,flush=True)
if __name__=='__main__':main()
