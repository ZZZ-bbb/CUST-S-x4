"""One official MAN-tiny x4 checkpoint. Full-frame, no self-ensemble."""
import io
import time
import zipfile
from urllib.request import urlopen

import numpy as np
import torch
from x4_benchmark import OUT, SIZE, check_manifest, load_images, scores, tensor, metrics
from x4_recovery_holdout import disjoint, exclusive
from x4_four_eval import read, tr, stamp
from x4_sub200 import setup

DEST=OUT/'man_tiny'
REV='9cd43d94fe5500cb64c40cd22c08f4dc5f17de01'
MAN_SRC='https://raw.githubusercontent.com/icandle/MAN/'+REV+'/archs/MAN_arch.py'
MAN_ZIP='https://drive.usercontent.google.com/download?id=1L889ytnLz8M8MAMVJB8gCv8WddvX5-Oy&export=download&confirm=t'
ARCH='55f6d55960ee94190c4c93ae159b5f7e77a46a801da76927138f5e334757d5f8'
ZIP='9793c73568b7f8bbf2c2a859b94c377d73cfd98fe5fdf5e440f27defd16234cb'
WEIGHTS='f60011de02edbcc7bbc6ba2d076cf94ccc5af4b8f742619b09e6fb41c4735eb8'

def artifact(path,url,sha):
    if not path.exists():
        with urlopen(url,timeout=60) as r:
            data=r.read(4000000)
        import hashlib
        if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Download hash mismatch')
        path.write_bytes(data)
    if tr.digest(path)!=sha:raise ValueError('Unexpected artifact '+str(path))
    return path

def model():
    import hashlib
    f=artifact(DEST/'MAN_arch.py',MAN_SRC,ARCH)
    with zipfile.ZipFile(artifact(DEST/'MAN-tiny.zip',MAN_ZIP,ZIP)) as z:
        p=z.read('MAN-Tiny-x4.pth')
    if hashlib.sha256(p).hexdigest()!=WEIGHTS:raise ValueError('Unexpected x4 checkpoint')
    code=f.read_text(encoding='utf-8').replace('from basicsr.utils.registry import ARCH_REGISTRY','')
    code=code.replace('@ARCH_REGISTRY.register()','')
    ns={'__name__':'man_x4'}
    exec(compile(code,str(f),'exec'),ns)
    net=ns['MAN'](n_resblocks=5,n_resgroups=1,n_feats=48,scale=4)
    w=torch.load(io.BytesIO(p),weights_only=True,map_location='cpu')
    torch.nn.Module.load_state_dict(net,w,strict=True)
    assert all(torch.equal(v,w[k]) for k,v in net.state_dict().items())
    assert sum(p.numel() for p in net.parameters())==150024
    return net.eval().requires_grad_(False)

@torch.inference_mode()
def run():
    setup()
    manifest=check_manifest()
    net=model().cuda()
    config=dict(name='MAN-tiny',scale=4,params=150024,source=REV,arch_sha=ARCH,sha256=WEIGHTS,
        manifest=tr.digest(tr.MAN/'test.csv'),train=disjoint(manifest),dtype='FP32',tf32=False,
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),ensemble=False,
        protocol='Full single image, 8-bit RGB, Y with 4 HR pixels shaved',counts=SIZE)
    assert config['manifest']==read(OUT/'config.json')['split']['test_sha']
    rec=DEST/'results.json'
    csv=DEST/'per_image.csv'
    if rec.exists():
        prev=read(rec)
        assert prev['per_image_sha']==tr.digest(csv) and all(prev[k]==v for k,v in config.items())
        print(prev['scores'])
        return
    start=time.monotonic()
    rows=[]
    checks=[]
    for entry in manifest:
        lr,gt=load_images(entry)
        x=torch.from_numpy(lr.copy()).permute(2,0,1).float().div_(255.)[None].cuda()
        out=net(x)
        assert out.shape==(1,3,*gt.shape[:2]) and out.isfinite().all()
        rgb=out[0].clamp(0,1).mul(255.).round().byte().permute(1,2,0).cpu().numpy()
        p,s=map(float,scores(gt,rgb,4))
        assert np.isfinite([p,s]).all() and 0<s<=1 and p>0
        name=entry['dataset']
        rows.append(dict(dataset=name,id=entry['id'],psnr=p,ssim=s))
        j=sum(r['dataset']==name for r in rows)
        if j==1 or j==SIZE[name]:
            yp,ys=metrics(tensor(gt),tensor(rgb)).tolist()
            assert abs(yp-p)<.0001 and abs(ys-s)<.0002
            checks.append(dict(dataset=name,id=entry['id'],abs_psnr_error=abs(p-yp),abs_ssim_error=abs(s-ys)))
            print(stamp(),name,j,len(rows),'seconds',round(time.monotonic()-start,2),flush=True)
    assert len(rows)==328 and len(checks)==10
    tr.write_rows(csv,rows)
    stats={ds:{k:float(np.mean([v[k] for v in rows if v['dataset']==ds])) for k in ('psnr','ssim')} for ds in SIZE}
    tr.atomic_json(rec,dict(**config,checks=checks,scores=stats,per_image_sha=tr.digest(csv)))
    print(stats)

if __name__=='__main__':
    with exclusive(DEST):run()
