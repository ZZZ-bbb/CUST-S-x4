"""Re-run the unpacked inference package on exactly one locked image per test set."""
import os
from pathlib import Path
import sys
import tempfile
import subprocess
import zipfile
import numpy as np
import torch
from x4_four_eval import ROOT, read, tr, setup
from x4_four import load_four


@torch.inference_mode()
def verify():
    setup()
    cfg=read(ROOT/'evaluation_lock.json')
    report=read(ROOT/'locked_test/verified.json')
    assert report['lock_sha']==tr.digest(ROOT/'evaluation_lock.json')
    assert report['csv_sha']==tr.digest(ROOT/'locked_test/per_image.csv')
    package=ROOT/'CUST-181K-x4.zip'
    audit=read(ROOT/'CUST-181K-x4-audit.json')
    assert tr.digest(package)==audit['zip_sha']
    label=cfg['selection']
    file=ROOT/cfg['models'][label]['path']
    assert tr.digest(file)==tr.digest(ROOT/'four_x4.pt')==audit['sha']==cfg['models'][label]['sha']
    model=load_four(file,'cuda')
    from x4_benchmark import check_manifest,load_images,tensor,scores,decode,SIZE
    rows=check_manifest()
    data=tr.read_csv(ROOT/'locked_test/per_image.csv')
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    env['PYTHONDONTWRITEBYTECODE']='1'
    info=dict(sha=audit['sha'],zip_sha=audit['zip_sha'],device=torch.cuda.get_device_name(),datasets={})
    with tempfile.TemporaryDirectory(prefix='cust_replay_') as folder:
        root=Path(folder)
        with zipfile.ZipFile(package) as z:
            assert set(z.namelist())==set(audit['files']) and z.testzip() is None
            assert all(Path(f).name==f for f in z.namelist())
            z.extractall(root)
        assert all(tr.digest(root/f)==h for f,h in audit['files'].items())
        for ds in SIZE:
            idx=next(i for i,r in enumerate(rows) if r['dataset']==ds)
            row=rows[idx]
            metric=data[idx]
            assert metric['dataset']==ds and metric['id']==row['id']
            lr,hr=load_images(row)
            pred=model(tensor(lr)/255.).clamp(0,1).mul(255).round().byte()
            rgb=pred[0].permute(1,2,0).cpu().numpy()
            src=(tr.ROOT/row['lr']).resolve()
            dst=root/(ds+'.png')
            args=[sys.executable,'-B','x4_four.py',str(src),dst.name,'--device','cuda']
            subprocess.run(args,cwd=root,env=env,check=True,timeout=120)
            actual=decode(dst.read_bytes())
            assert actual.shape==hr.shape==rgb.shape
            err=np.abs(actual.astype(np.int16)-rgb)
            assert not err.any(),(ds,err.max(),err.mean())
            p,s=scores(hr,actual,4)
            assert abs(p-float(metric[label+'_psnr']))<1.e-5
            assert abs(s-float(metric[label+'_ssim']))<1.e-6
            info['datasets'][ds]=dict(id=row['id'],exact=True,max_error=int(err.max()),psnr=p,ssim=s,
                                     shape=list(actual.shape),sha=tr.digest(dst))
            print(ds,row['id'],p,s,'exact match',flush=True)
    tr.atomic_json(ROOT/'package_replay.json',info)


if __name__=='__main__':verify()
