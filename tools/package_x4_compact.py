"""Assemble a stand-alone compact inference folder with no training or evaluation dependency."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import zipfile
import json
import subprocess
import tempfile

import cv2
import torch
import numpy as np

from x4_compact import OUT,setup
from x4_compact_fast import load_deploy
from train_x4 import atomic_json,digest

HERE=Path(__file__).resolve().parent


def standalone(filename):
    text=(HERE/filename).read_text(encoding='utf8')
    if filename=='x4_cust_ref.py':
        text=text.split('@torch.inference_mode()\ndef main():')[0]
    elif filename=='cust_windows.py':
        text=text.split('if __name__')[0]
    elif filename=='x4_compact.py':
        text=text.split('@torch.no_grad()\ndef initial():')[0]
        text=text[:text.index('def from_ema():')]+text[text.index('def load('):]
        text=text.replace("BASE = Path(__file__).resolve().parents[1]","BASE = Path(__file__).resolve().parent")
    elif filename=='x4_compact_fast.py':
        text=text.split("if __name__")[0]
        text=text[:text.index('def export(')]+text[text.index('class Consistency('):]
        text=text.replace("Run to export a compact checkpoint, or use","Use")
    return text.rstrip()+'\n'


def build(path,folder):
    setup()
    model=load_deploy(path)
    folder.mkdir(exist_ok=True,parents=True)
    nparams=sum(t.numel() for t in model.parameters())
    assert sum(t.numel() for t in model.state_dict().values())==nparams<300000
    conf=torch.load(path,map_location='cpu',weights_only=True)
    assert conf['count']==nparams
    architecture='每层局部注意力窗口的边长依次为 '+ '、'.join(str(n) for n in conf['sizes'])+'。'
    if conf.get('ranks'):
        architecture+='局部注意力使用低秩投影，保留全通道位置分支。'
    if conf.get('half_code_correction'):
        architecture+='推理时包含一步低清域反投影，残差限幅为半个 8 位灰度级。'
    shutil.copyfile(path,folder/'compact_x4.pt')
    source=['x4_compact.py','x4_compact_fast.py','x4_compact_basis.py','x4_compact_share.py','x4_compact_affine.py','cust_windows.py','x4_cust_ref.py','compact_sr.py']
    files=['compact_x4.pt',*source,'README.md','requirements.txt']
    for name in source:
        (folder/name).write_text(standalone(name),encoding='utf8')
    (folder/'requirements.txt').write_text('torch>=2.5\nnumpy>=1.24\nopencv-python>=4.8\n',encoding='utf8')
    (folder/'README.md').write_text(f"""# CUST ×4 轻量化推理包

本项目基于 [CUST-Small](https://github.com/jwgdmkj/CUST) 改造。模型包含 {nparams:,} 个独立 FP32 参数，输入为低清 RGB，输出长宽均为输入的四倍。只需一个模型文件，无需原 CUST 权重、教师或训练数据。原 CUST 的 MIT 许可保留在 x4_cust_ref.py。

{architecture}

## 推理

建议使用 Python 3.11。准备带 CUDA 的 PyTorch 运行环境后，安装 requirements.txt 中列出的依赖。在解压目录执行以下命令。

```powershell
py -3.11 -B compact_sr.py input.png output.png --device cuda
```

只有 CPU 时将最后的 cuda 改为 cpu。可传绝对路径。输出必须是尚不存在的 PNG 文件。图像按 8 位三通道读取，透明度通道会被忽略。任意一边不足 41 个像素时先复制边缘，输出裁回匹配的尺寸。默认整张处理，无切块或自集成。超大图片可能超出显存。

## 适用范围

针对经典双三次降采样 ×4。真实拍摄图像可能有散焦、噪声与压缩伪影，未在这些退化条件下验证。不应将重建得到的纹理视为原始观测。GPU 浮点差异可能改变聚类归属，逐像素输出会有细小变化。

模型 SHA-256 为 `{digest(path)}`。
""",encoding='utf8')
    # Re-run CLI in a clean temporary folder, independent of project imports.
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        test=Path(tmp)
        for name in files:shutil.copyfile(folder/name,test/name)
        delta=[]
        for i,(h,w) in enumerate([(57,83),(34,38)]):
            src=np.random.default_rng(2304+i).integers(0,256,(h,w,3),dtype=np.uint8)
            cv2.imencode('.png',src)[1].tofile(test/'low.png')
            subprocess.run([sys.executable,'-B','compact_sr.py','low.png',f'sr{i}.png','--device','cpu'],
                           cwd=test,check=True)
            pred=cv2.imread(str(test/f'sr{i}.png'))
            assert pred.shape==(4*h,4*w,3)
            with torch.inference_mode():
                x=torch.from_numpy(src[:,:,::-1].copy()).permute(2,0,1).float()[None]/255.
                if min(h,w)<41:x=torch.nn.functional.pad(x,(0,max(0,41-w),0,max(0,41-h)),mode='replicate')
                direct=model(x)[0,:,:h*4,:w*4].clamp(0,1).mul(255).round().byte().permute(1,2,0).numpy()[:,:,::-1]
                delta.append(int(np.max(np.abs(pred.astype(int)-direct.astype(int)))))
        assert max(delta)==0
    files_hash={f:digest(folder/f) for f in files}
    archive=folder.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(folder/f,folder.name+'/'+f)
    with zipfile.ZipFile(archive,'r') as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(folder.name+'/'+f)).hexdigest()==v for f,v in files_hash.items())
    atomic_json(folder.parent/(folder.name+'_audit.json'),dict(files=files_hash,zip_sha=digest(archive),
                byte_max_errors=delta,parameters=nparams,zip_bytes=archive.stat().st_size))
    print('verified',archive,digest(archive),delta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weight')
    p.add_argument('--name',default='CUST-296K-x4')
    a=p.parse_args()
    build(OUT/a.weight,OUT/a.name)
