"""Export a standalone six-block lite-head ZIP with independent CPU CLI checks."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import hashlib
import cv2
import numpy as np
import torch
from x4_depth_package import source
from x4_compact import restore,setup,count
from train_x4 import digest,atomic_json
from x4_litehead import LITE_ROOT,load_lite,PARAMS,RANK,TRUNK


def contents():
    files=source()
    # Retain only the feature-building functions from the depth source.
    d=files['x4_depth_model.py']
    files['x4_depth_model.py']=d[:d.index('def load_depth(')]
    code=Path(__file__).with_name('x4_litehead.py').read_text(encoding='utf8')
    code=code[:code.index('def export_lite(')]+code[code.index('def load_lite('):]
    code=code.replace("LITE_ROOT=Path(__file__).resolve().parents[1]/'runs/x4/litehead'",
                      "LITE_ROOT=Path(__file__).resolve().parent")
    code=code.replace("default=LITE_ROOT/'initial.pt'","default=LITE_ROOT/'lite_x4.pt'")
    files['x4_litehead.py']=code
    return files


def notes(meta):
    return f"""# CUST ×4 六块轻量重建头

本模型包含 6 个独立主块，共 {meta['params']:,} 个 FP32 参数。主干有 {TRUNK:,} 个参数。重建头有 {PARAMS-TRUNK:,} 个参数，由 3×3 卷积、{RANK} 通道 PReLU、1×1 卷积和 PixelShuffle(4) 构成。模型一次前向生成 RGB，长宽各放大 4 倍，包含一次限幅回投。仅需压缩包中的一份权重。

- 原八块对应的主块序号为 {'、'.join(map(str,meta['keep']))}。
- 窗口边长为 {'、'.join(map(str,meta['windows']))}。
- 输入图像基底插值模式为 {meta['mode']}。
- 权重来源为 `{meta['path']}`。
- 权重 SHA256 为 `{meta['sha']}`。
- 原 [CUST](https://github.com/jwgdmkj/CUST) 的 MIT 许可见 x4_cust_ref.py。

## 用法

准备 PyTorch、OpenCV 和 NumPy 环境，详见 requirements.txt。在解压目录下任意选择一条命令运行。默认使用 CPU，输出需要使用不存在的 PNG 文件名。

```powershell
python x4_litehead.py input.png output.png --device cpu
python x4_litehead.py input.png output_gpu.png --device cuda
```

输入按 8 位 RGB 处理，图像透明通道会被忽略。任一输入尺寸小于 41 个像素时，命令行接口自动补边并裁回对应尺寸。使用 Python 接口时，输入应为 RGB 浮点张量，数值在 [0,1] 内，长宽均不小于 41。

```python
import torch
from x4_litehead import setup, load_lite
setup()
model = load_lite('lite_x4.pt', 'cpu')
with torch.inference_mode():
    x = torch.rand(1,3,64,64)
    image = model(x).clamp(0,1)
print(image.shape)
```
"""


def verify(archive,path,sha,hashes):
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    env['PYTHONDONTWRITEBYTECODE']='1'
    report=[]
    with tempfile.TemporaryDirectory(dir=archive.parent,prefix='check_') as folder:
        root=Path(folder)
        with zipfile.ZipFile(archive) as z:
            assert not z.testzip() and set(z.namelist())==set(hashes)
            assert all(name==Path(name).name for name in z.namelist())
            z.extractall(root)
        assert digest(root/'lite_x4.pt')==sha and all(digest(root/name)==h for name,h in hashes.items())
        for h,w in ((65,77),(19,31)):
            arr=np.random.default_rng(2305).integers(0,256,(h,w,3),dtype=np.uint8)
            image=root/f'input{h}.png'
            image.write_bytes(cv2.imencode('.png',arr)[1].tobytes())
            reference=root/f'ref{h}.png'
            actual=root/f'out{h}.png'
            restore(path,image,reference,'cpu',loader=load_lite)
            cmd=[sys.executable,'-B','x4_litehead.py',image.name,actual.name,'--device','cpu']
            subprocess.run(cmd,env=env,cwd=root,timeout=120,check=True)
            a,b=(cv2.imdecode(np.frombuffer(f.read_bytes(),dtype=np.uint8),1) for f in (reference,actual))
            assert a.shape==b.shape==(4*h,4*w,3) and np.array_equal(a,b)
            report.append(dict(lr=[h,w],exact=True,output_sha=digest(actual)))
    return report


def pack(model):
    path=Path(model).resolve()
    assert path.is_relative_to(LITE_ROOT.resolve()) and path.suffix=='.pt'
    data=torch.load(path,map_location='cpu',weights_only=True)
    net=load_lite(path)
    assert count(net)==PARAMS and len(net.core.feats)==6
    assert not data['info'].get('smoke')
    name=path.relative_to(LITE_ROOT).as_posix()
    meta=dict(params=PARAMS,keep=data['keep'],windows=data['windows'],mode=data['mode'],
              sha=digest(path),path=name)
    root=LITE_ROOT/'packages'
    root.mkdir(exist_ok=True,parents=True)
    archive=root/('CUST-181K-LiteHead-x4-'+name[:-3].replace('/','-')+'.zip')
    parts={name:body.encode('utf8') for name,body in contents().items()}
    parts['README.md']=notes(meta).encode('utf8')
    parts['lite_x4.pt']=path.read_bytes()
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in parts.items()}
    temp=archive.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for key in sorted(parts):
            item=zipfile.ZipInfo(key,date_time=(2026,12,22,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,parts[key])
    tests=verify(temp,path,meta['sha'],hashes)
    temp.replace(archive)
    report=dict(**meta,archive=archive.name,zip_sha=digest(archive),zip_bytes=archive.stat().st_size,
                weight_bytes=path.stat().st_size,checks=tests,files=hashes)
    atomic_json(archive.with_suffix('.json'),report)
    print('Verified',archive,report['zip_sha'],flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',nargs='+',default=['initial.pt'],help='Paths relative to runs/x4/litehead')
    a=p.parse_args()
    setup()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for key in a.weights:pack(LITE_ROOT/key)
