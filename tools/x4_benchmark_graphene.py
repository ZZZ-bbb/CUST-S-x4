"""Evaluate the authors' Graphene-light x4 EMA on the locked five-set test manifest."""
import sys,time,json
from pathlib import Path
from x4_benchmark import (torch,cv2,np,OUT,SIZE,require,check_manifest,load_images,scores,tensor,
                          metrics,write_rows,atomic_json,digest)
SRC=OUT/'graphene'
REV='a39752466e6244b9f80a6abd33d7297795baa9b7'
CHECK={
    'models/build.py':'2aa1f651315228ed8c425de23941b6ae202b3d75e82613b5b78aa32622736bac',
    'models/graphene.py':'351e78c8a4676fe8126574ae9fd0fcf7b040e023878efd8ab773f794fc86d180',
    'configs/graphene-lightweight_x4.json':'906629ef7dcf4a8c2173be3476f7ec513b8b1267930f81507a31eca7ba93093f',
    'graphene-lightweight_x4.pth':'1785a0fe77376b7699593deef0ab8a0fa02961a86ed57dd6c987836f3546ee44'
}


def flip_pad(x,window):
    # Same boundary extension as tools/images.py in the reference repository.
    h,w=x.shape[-2:]
    require(min(h,w)>=window,'inputs smaller than a window')
    if h%window:x=torch.cat((x,x.flip(-2)),dim=-2)[...,:h+(-h)%window,:]
    if w%window:x=torch.cat((x,x.flip(-1)),dim=-1)[...,:w+(-w)%window]
    return x


@torch.inference_mode()
def main():
    start=time.monotonic()
    require(all(digest(SRC/k)==v for k,v in CHECK.items()),'Graphene release')
    sys.path.insert(0,str(SRC))
    from models import build
    require(Path(build.__file__).resolve()==SRC/'models/build.py','model module')
    cfg=build.read_config(SRC/'configs/graphene-lightweight_x4.json')
    require(cfg['inference']['padding']=='flip' and cfg['model']['upscale']==4,'inference mode')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net=build.build_model(cfg,SRC/'graphene-lightweight_x4.pth').cuda().eval()
    params=sum(p.numel() for p in net.parameters())
    print('params',params,flush=True)
    rows=check_manifest()
    values=[]
    checks=[]
    for name,n in SIZE.items():
        subset=[row for row in rows if row['dataset']==name]
        for i,row in enumerate(subset,1):
            lr,gt=load_images(row)
            x=torch.from_numpy(lr.copy()).permute(2,0,1).float().div_(255.)[None].cuda()
            out=net(flip_pad(x,cfg['model']['window_size']))
            out=out[...,:gt.shape[0],:gt.shape[1]].float().clamp(0,1)
            rgb=np.round(out[0].permute(1,2,0).cpu().numpy()*255.).astype('uint8')
            require(gt.shape==rgb.shape and torch.isfinite(out).all(),'SR')
            p,s=scores(gt,rgb,4)
            values.append(dict(dataset=name,id=row['id'],psnr=float(p),ssim=float(s)))
            if i in (1,n):
                a,b=metrics(tensor(gt),tensor(rgb)).tolist()
                require(abs(p-a)<.0001 and abs(s-b)<.0002,'independent metrics')
                checks.append(dict(dataset=name,id=row['id'],abs_psnr=abs(p-a),abs_ssim=abs(s-b)))
            if i%20==0 or i==n:
                print(name,i,'/',n,'total',len(values),'time',round(time.monotonic()-start,1),flush=True)
        write_rows(OUT/'graphene_light.csv',values)
        print(name,np.mean([[r['psnr'],r['ssim']] for r in values[-n:]],axis=0),flush=True)
    require(len(values)==328 and len(checks)==10,'coverage')
    audit=dict(params=params,sha=CHECK,rev=REV,rows=len(values),per_image_sha=digest(OUT/'graphene_light.csv'),
               checks=checks,seconds=round(time.monotonic()-start,2),peak_bytes=torch.cuda.max_memory_allocated())
    atomic_json(OUT/'graphene_check.json',audit)
    print('verified',len(values),flush=True)

if __name__=='__main__':main()
