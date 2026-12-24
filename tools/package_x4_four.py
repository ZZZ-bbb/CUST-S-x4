"""Create and test an offline, inference-only CUST four-block ZIP."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
import cv2
import numpy as np
import torch

import x4_four
import x4_compact
import x4_compact_affine as affine
import x4_compact_fast as fast
import x4_compact_basis as basis
from x4_four_eval import ROOT,read,count,setup,PARAMS,tr
from package_x4_compact import standalone

HERE=Path(__file__).resolve().parent
PACKAGE='CUST-181K-x4'
HEADER='import torch\nfrom torch import nn\nfrom torch.nn import functional as F\n'


def source(*pieces):
    return '\n\n'.join(inspect.getsource(p).strip() if not isinstance(p,str) else p.strip() for p in pieces)+'\n'


def files():
    restore=inspect.getsource(x4_compact.restore).replace('loader=load','loader')
    inference=(HERE/'x4_four.py').read_text(encoding='utf-8')
    inference=inference[:inference.index('def from_eight(')]+inference[inference.index('def load_four('):]
    return {'x4_four.py':inference,
            'x4_cust_ref.py':standalone('x4_cust_ref.py'),
            'cust_windows.py':standalone('cust_windows.py'),
            'x4_compact.py':source(HEADER,'from pathlib import Path\nimport cv2\nimport numpy as np\nimport cust_windows',
                                    x4_compact.count,x4_compact.setup,restore),
            'x4_compact_fast.py':source(HEADER,'from x4_cust_ref import CUSTAttention',fast.Centered,fast.JointAttention,fast.Consistency),
            'x4_compact_affine.py':source(HEADER,affine.ReducedLayerNorm,affine.PositionAndFeatures,affine.reduce_local),
            'x4_compact_basis.py':source(HEADER,'import math',basis.BasisAttention),
            'x4_compact_share.py':(HERE/'x4_compact_share.py').read_text(encoding='utf8'),
            'requirements.txt':'torch>=2.5\nnumpy>=1.24\nopencv-python>=4.8\n'}


def instructions(info):
    return f"""# CUST-181K ×4

4 个独立主块，181,353 个 FP32 参数。输入为 8 位 RGB 低清图，输出为宽高各 4 倍的 8 位 RGB PNG。推理包含一次固定的低清域限幅回投。教师与训练预测器均已移除。原 [CUST](https://github.com/jwgdmkj/CUST) 的 MIT 许可保留在 x4_cust_ref.py 中。

## 运行

解压后进入本目录，在含 PyTorch、NumPy、OpenCV 的 Python 环境中执行下列命令。输出文件名须为新的 PNG 文件，程序不会覆盖原图。

```powershell
python x4_four.py input.png output.png --device cpu
python x4_four.py input.png output_gpu.png --device cuda
```

亦可通过 Python 加载。外部传入张量形状为 N×3×H×W，颜色顺序 RGB，浮点范围 [0, 1]。H 和 W 至少为 41。命令行自动给极小图像补边并将输出裁回目标大小。

```python
import torch
from x4_four import setup, load_four
setup()
model = load_four('four_x4.pt', 'cpu')
with torch.inference_mode():
    out = model(torch.rand(1, 3, 64, 64)).clamp(0, 1)
print(out.shape)
```

## 权重记录

- 实验编号为 {info['name']}。
- 权重文件 SHA256 为 `{info['sha']}`。
- 选型依据为 DIV2K 验证集 100 张整图的平均亮度 PSNR。
- 设备验证环境为 Python 3.11、PyTorch 2.5.0、Windows，测量时不启用 TF32。
"""


def test(archive,weight):
    setup()
    model=x4_four.load_four(weight)
    assert count(model)==PARAMS
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    env['CUDA_VISIBLE_DEVICES']='-1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    records=[]
    with tempfile.TemporaryDirectory(prefix='cust_four_') as folder:
        root=Path(folder)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and all('/' not in k and '\\' not in k for k in z.namelist())
            z.extractall(root)
        assert tr.digest(root/'four_x4.pt')==tr.digest(weight)
        for h,w in [(75,89),(19,31)]:
            rng=np.random.default_rng(937)
            image=rng.integers(0,256,(h,w,3),dtype=np.uint8)
            img=root/f'in_{h}.png'
            img.write_bytes(cv2.imencode('.png',image)[1].tobytes())
            dst=root/f'pack_{h}.png'
            ref=root/f'ref_{h}.png'
            x4_compact.restore(weight,img,ref,'cpu',loader=x4_four.load_four)
            args=[sys.executable,'-B','x4_four.py',img.name,dst.name,'--device','cpu']
            subprocess.run(args,cwd=root,env=env,check=True,timeout=60)
            a,b=(cv2.imdecode(np.frombuffer(p.read_bytes(),dtype=np.uint8),1) for p in (dst,ref))
            assert a.shape==(4*h,4*w,3) and np.array_equal(a,b)
            if h==19:
                original=tr.digest(dst)
                check=subprocess.run(args,cwd=root,env=env,timeout=60,capture_output=True)
                assert check.returncode!=0 and original==tr.digest(dst) and b'Choose a new' in check.stderr
            records.append(dict(shape=[h,w],pixel_match=True,output_sha=tr.digest(dst)))
    return records


def build(smoke=False,validation=False,recovery=None):
    if smoke:
        path=ROOT/'prune/cut_1278.pt'
        name='smoke'
        dest=ROOT/'pack_check'
    elif recovery is not None:
        assert recovery.isidentifier()
        data=read(ROOT/'recovery_scores'/recovery/'summary.json')
        assert data['n']==100 and data['passes']==1 and data['parameters']==PARAMS
        assert data['manifest']==tr.digest(tr.MAN/'valid_x4.csv')
        path=ROOT.parent/data['file']
        assert path.resolve().is_relative_to(ROOT.resolve()) and tr.digest(path)==data['sha']
        name=path.parent.name+'/'+path.name
        dest=ROOT/'recovery_packages'/recovery
        dest.mkdir(parents=True,exist_ok=True)
    elif validation:
        from x4_four_benchmark import record
        name='ridge01'
        srcname='ridge01/ema_008000.pt'
        item=record(srcname)
        assert item['parameters']==181353 and read(ROOT/name/'status.json')['stage']=='long_complete'
        path=ROOT/srcname
        dest=ROOT/'validation_export'
    else:
        lock=read(ROOT/'evaluation_lock.json')
        record=read(ROOT/'locked_test/verified.json')
        assert record['lock_sha']==tr.digest(ROOT/'evaluation_lock.json')
        name=lock['selection']
        entry=lock['models'][name]
        path=ROOT/entry['path']
        assert tr.digest(path)==entry['sha']
        dest=ROOT
    dest.mkdir(exist_ok=True)
    folder=dest/PACKAGE
    folder.mkdir(exist_ok=True)
    src=files()
    meta=dict(name=name,sha=tr.digest(path))
    src['README.md']=instructions(meta)
    if recovery:
        src['README.md']+=f"\n该四块权重使用单次推理，在 DIV2K 验证集 100 张整图上得到 Y-PSNR {data['psnr']:.5f} dB 和 Y-SSIM {data['ssim']:.6f}。训练没有采用 JEPA。\n"
    for filename,body in src.items():
        (folder/filename).write_text(body,encoding='utf-8')
    shutil.copyfile(path,folder/'four_x4.pt')
    files_all=sorted([*src.keys(),'four_x4.pt'])
    assert set(f.name for f in folder.iterdir())==set(files_all)
    fingerprints={key:tr.digest(folder/key) for key in files_all}
    archive=dest/(PACKAGE+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for file in files_all:
            entry=zipfile.ZipInfo(file,date_time=(2026,12,22,0,0,0))
            entry.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(entry,(folder/file).read_bytes())
    results=test(archive,path)
    audit=dict(**meta,parameters=PARAMS,bytes=path.stat().st_size,zip_bytes=archive.stat().st_size,
               tests=results,files=fingerprints,zip_sha=tr.digest(archive))
    tr.atomic_json(dest/(PACKAGE+'-audit.json'),audit)
    print('Checked',archive,results,flush=True)
    if not smoke:
        shutil.copyfile(path,dest/'four_x4.pt')
        assert tr.digest(dest/'four_x4.pt')==meta['sha']
        if recovery:return
        out=x4_compact.BASE/'dashboard/dist/samples/four'
        out.mkdir(exist_ok=True)
        key='CUST-181K-x4-DIV2K.zip' if validation else archive.name
        shutil.copyfile(archive,out/key)
        assert tr.digest(out/key)==audit['zip_sha']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--validation',action='store_true',help='Export the completed unmasked ridge01 run, without benchmark selection')
    p.add_argument('--recovery',help='Package an independently verified four-block validation candidate')
    a=p.parse_args()
    assert sum(map(bool,(a.smoke,a.validation,a.recovery)))<=1
    build(a.smoke,a.validation,a.recovery)
