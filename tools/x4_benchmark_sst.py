"""Single-pass SST-XL+ x4 on the same 328 RGB pairs. No fitting or seed selection."""
import time
from pathlib import Path
import numpy as np
import torch
from x4_benchmark import OUT, SIZE, check_manifest, load_images, scores, tensor, metrics
from x4_recovery_holdout import disjoint, exclusive
from x4_four_eval import read, stamp, tr
from x4_sub200 import setup
import x4_sst_encoder as sst

DEST=OUT/'sst_xl_plus'

@torch.inference_mode()
def run():
    setup()
    torch.cuda.set_per_process_memory_fraction(.29)
    manifest=check_manifest()
    meta=read(OUT/'config.json')
    assert meta['split']['test_sha']==tr.digest(tr.MAN/'test.csv')
    assert all(min(int(r[k]) for k in ('lr_height','lr_width'))>48 for r in manifest)
    net=sst.load_teacher()
    n=sum(p.numel() for p in net.parameters())
    assert n==34888675 and not net.training
    cfg=dict(model='SST-XL+',params=n,sha256=sst.SHA,source=sst.REV,weights=sst.HF_REV,
             files=sst.CHECKS,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
             dtype='FP32 with BF16 attention, PyTorch memory-efficient SDPA',tf32=False,
             manifest=meta['split']['test_sha'],counts=SIZE,train=disjoint(manifest),
             code={f:tr.digest(Path(__file__).with_name(f)) for f in
                   ('x4_benchmark_sst.py','x4_sst_encoder.py','audit_bicubic.py','x4_benchmark.py')},
             ensemble=False,scale=4,protocol='One full LR image, model reflection padding. RGB rounded to uint8, BT.601 Y with four HR pixels cropped at each edge.')
    def ensure(path,doc):
        if not path.exists():tr.atomic_json(path,doc)
        assert read(path)==doc
    ensure(DEST/'selection.json',cfg)
    csv=DEST/'per_image.csv'
    resume=DEST/'resume.json'
    vals=read(resume) if resume.exists() else []
    assert len(vals)<=len(manifest)
    for x,r in zip(vals,manifest):assert (x['dataset'],x['id'])==(r['dataset'],r['id'])
    print(stamp(),'SST-XL+',n,'resume',len(vals),flush=True)
    start=time.monotonic()
    for r in manifest[len(vals):]:
        lr,gt=load_images(r)
        img=torch.from_numpy(lr.copy()).permute(2,0,1).float().div_(255.)[None].cuda()
        pred=net(img)
        assert pred.dtype==torch.float32 and pred.shape==(1,3,*gt.shape[:2]) and torch.isfinite(pred).all()
        rgb=pred[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
        p,s=map(float,scores(gt,rgb,4))
        assert np.isfinite([p,s]).all() and 0<s<=1 and p>0
        entry=dict(dataset=r['dataset'],id=r['id'],psnr=p,ssim=s)
        j=sum(q['dataset']==r['dataset'] for q in vals)
        if j==0 or j==SIZE[r['dataset']]-1:
            yp,ys=metrics(tensor(gt),tensor(rgb)).tolist()
            entry.update(abs_psnr_error=abs(p-yp),abs_ssim_error=abs(s-ys))
            assert abs(p-yp)<.0001 and abs(s-ys)<.0002
        vals.append(entry)
        if not len(vals)%10 or j+1==SIZE[r['dataset']] or len(vals)==1:
            tr.atomic_json(resume,vals)
            print(stamp(),r['dataset'],len(vals),'seconds',round(time.monotonic()-start,2),
                  'peak MiB',round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
    assert len(vals)==328 and sum('abs_psnr_error' in q for q in vals)==10
    rows=[{k:r[k] for k in ('dataset','id','psnr','ssim')} for r in vals]
    if csv.exists():assert tr.read_csv(csv)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:tr.write_rows(csv,rows)
    stats={ds:{k:float(np.mean([v[k] for v in rows if v['dataset']==ds])) for k in ('psnr','ssim')} for ds in SIZE}
    ensure(DEST/'results.json',dict(**cfg,per_image_sha=tr.digest(csv),scores=stats,
        checks=[r for r in vals if 'abs_psnr_error' in r]))
    print(stamp(),stats,flush=True)

if __name__=='__main__':
    with exclusive(DEST):run()
