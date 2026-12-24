"""Build a self-contained ZIP and compare its CPU outputs to the in-project model."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np
import torch

from package_x4_four import files
from x4_compact import restore,setup
from x4_depth_eval import inspect,selected
from x4_depth_model import DEPTH_ROOT,load_depth
import train_x4 as tr


def source():
    src=files()
    del src['x4_four.py']
    text=Path(__file__).with_name('x4_depth_model.py').read_text(encoding='utf8')
    text=text[:text.index('def from_eight(')]+text[text.index('def load_depth('):]
    text='\n'.join(line for line in text.splitlines() if not line.startswith('DEPTH_ROOT='))+'\n'
    src['x4_depth_model.py']=text
    return src


def pack(model):
    setup()
    info=inspect(model)
    raw=torch.load(model,map_location='cpu',weights_only=True)
    assert not raw['info'].get('smoke')
    n=info['params']
    depth=len(info['keep'])
    label='CUST-'+str(n//1000)+'K-x4-'+info['path'][:-3].replace('/','-')
    root=DEPTH_ROOT/'packages'
    root.mkdir(exist_ok=True)
    archive=root/(label+'.zip')
    src=source()
    src['README.md']=f"""# CUST ×4

此模型含 {depth} 个独立主块和 {n:,} 个 FP32 参数。每个主块只运行一次。输出图像的宽、高各为输入的四倍，包含一次固定幅度限制的回投校正。

- 原八块网络的保留层为 {'、'.join(map(str,info['keep']))}。
- 各层窗口大小为 {'、'.join(map(str,info['windows']))}。
- 模型文件 SHA256 为 `{info['sha']}`。
- 权重来源为 `{info['path']}`。
- 保留 [CUST](https://github.com/jwgdmkj/CUST) 的 MIT 许可，见 x4_cust_ref.py。

安装 requirements.txt 列明的包后，在解压目录中执行以下任一命令。请选择新的 PNG 输出路径，程序不会覆盖输入文件。

```powershell
python x4_depth_model.py depth_x4.pt input.png result.png --device cuda
python x4_depth_model.py depth_x4.pt input.png result_cpu.png --device cpu
```

也可用 Python 加载。输入为 N×3×H×W 的 RGB 浮点张量，数值范围为 [0, 1]。若宽或高不足 41，使用命令行接口可自动补边。

```python
import torch
from x4_depth_model import setup, load_depth
setup()
net = load_depth('depth_x4.pt', 'cpu')
with torch.inference_mode():
    rgb = net(torch.rand(1, 3, 64, 64)).clamp(0, 1)
print(rgb.shape)
```
"""
    parts={k:v.encode('utf8') for k,v in src.items()}
    parts['depth_x4.pt']=model.read_bytes()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k in sorted(parts):
            assert k==Path(k).name
            item=zipfile.ZipInfo(k,date_time=(2026,12,22,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,parts[k])
    checks=[]
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    with tempfile.TemporaryDirectory(dir=root,prefix='verify_') as workdir:
        temp=Path(workdir)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and set(z.namelist())==set(parts)
            z.extractall(temp)
        assert tr.digest(temp/'depth_x4.pt')==info['sha']
        for h,w in ((65,77),(19,31)):
            image=np.random.default_rng(2859).integers(0,256,(h,w,3),dtype=np.uint8)
            input_file=temp/f'in{h}.png'
            ref=temp/f'ref{h}.png'
            out=temp/f'out{h}.png'
            input_file.write_bytes(cv2.imencode('.png',image)[1].tobytes())
            restore(model,input_file,ref,'cpu',loader=load_depth)
            subprocess.run([sys.executable,'-B','x4_depth_model.py','depth_x4.pt',input_file.name,out.name,'--device','cpu'],
                           cwd=temp,env=env,check=True,timeout=120)
            stored,baseline=[cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR) for p in (out,ref)]
            assert stored.shape==(4*h,4*w,3) and np.array_equal(stored,baseline)
            checks.append(dict(lr=[h,w],exact=True,output_sha=tr.digest(out)))
    report=dict(**info,archive=archive.name,zip_sha=tr.digest(archive),zip_bytes=archive.stat().st_size,
                weight_bytes=model.stat().st_size,checks=checks)
    tr.atomic_json(archive.with_suffix('.json'),report)
    print('Verified',archive,report['zip_sha'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',nargs='+',help='Checkpoint paths relative to runs/x4/depth_alt')
    p.add_argument('--depths',nargs='+',type=int,choices=[6,7],default=[6,7])
    a=p.parse_args()
    paths=[DEPTH_ROOT/s for s in a.weights] if a.weights else selected(a.depths)
    for path in paths:pack(path)
