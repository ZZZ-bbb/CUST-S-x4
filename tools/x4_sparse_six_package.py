"""Build an offline inference ZIP for a six-block fixed-support checkpoint."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np
import torch

from x4_compact import restore
from x4_depth_package import source
from x4_depth_model import setup,load_depth
from x4_sparse_six import ROOT,PARAMS,DENSE,MASK_BYTES,PRUNED,read_sparse,load_sparse,load_expanded


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files(archive_info):
    docs=source()
    text=Path(__file__).with_name('x4_sparse_six.py').read_text(encoding='utf8')
    text=text.replace("ROOT=Path(__file__).resolve().parents[1]/'runs/x4/sparse_six'","ROOT=Path(__file__).resolve().parent")
    docs['x4_sparse_six.py']=text
    docs['inference.py']="""import argparse
from pathlib import Path
from x4_compact import restore
from x4_sparse_six import load_expanded

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('destination')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    file=Path(__file__).with_name('sparse_x4.pt')
    restore(file,args.source,args.destination,args.device,loader=load_expanded)
"""
    docs['README.md']=f"""# 六主块稀疏 CUST ×4

模型总共有 {DENSE:,} 个稠密位置。剪除 {PRUNED:,} 个位置，保留 {PARAMS:,} 个独立 FP32 系数和 {MASK_BYTES:,} 字节的位掩码。掩码记录每一项是否存在。保留层来自八块模型的第 {'、'.join(map(str,archive_info['keep']))} 块。

推理脚本在载入时按位掩码展开成六主块稠密网络。每次推理均执行六组稠密模块，运算量按 {DENSE:,} 个稠密位置对应的模型计算。减少存储系数的比例不能直接当作提速比例。

在解压目录安装 requirements.txt 列出的依赖。输入为 8 位 RGB 图像，输出为宽高分别放大四倍的 PNG 文件。使用新的输出路径，程序不会覆盖旧文件。

```powershell
python inference.py input.png output.png --device cpu
python inference.py input.png output_gpu.png --device cuda
```

若需在同一进程内逐帧推理，可复用已展开的模型。张量形状为 N×3×H×W，颜色顺序 RGB，值域 [0,1]。宽高均至少为 41，极小图片可直接使用上面的命令行接口。

```python
import torch
from x4_sparse_six import setup, load_expanded
setup()
net = load_expanded('sparse_x4.pt', 'cpu')
with torch.inference_mode():
    out = net(torch.rand(1, 3, 64, 64)).clamp(0, 1)
print(out.shape)
```

若已有兼容 load_depth 的代码，可将权重展开到新文件。

```powershell
python x4_sparse_six.py sparse_x4.pt expanded.pt
```

- 稀疏文件 SHA256 为 `{archive_info['weight_sha']}`。
- 掩码 SHA256 为 `{archive_info['mask_sha']}`。
- 原 [CUST](https://github.com/jwgdmkj/CUST) 的 MIT 许可保留在 x4_cust_ref.py 中。
"""
    return {k:v.encode('utf8') for k,v in docs.items()}


def pack(weight):
    setup()
    weight=weight.resolve()
    assert weight.is_relative_to(ROOT.resolve()) and weight.suffix=='.pt'
    obj=read_sparse(weight)
    assert obj['nonzero']==PARAMS
    name=weight.relative_to(ROOT.resolve()).as_posix()[:-3].replace('/','_')
    folder=ROOT/'packages'
    folder.mkdir(exist_ok=True)
    archive=folder/('CUST-sparse-six-x4-'+name+'.zip')
    model=load_sparse(weight)
    index_bytes=sum(v.numel()*v.element_size() for v in model.buffers())
    meta=dict(keep=obj['keep'],windows=obj['windows'],weight_sha=sha(weight),params=PARAMS,
              nonzero=obj['nonzero'],dense_positions=DENSE,pruned=PRUNED,mask_bytes=MASK_BYTES,
              mask_sha=obj['mask_sha'],training_index_bytes=index_bytes,value_bytes=PARAMS*4,
              weight_bytes=weight.stat().st_size,source=weight.relative_to(ROOT.resolve()).as_posix())
    parts=files(meta)
    parts['sparse_x4.pt']=weight.read_bytes()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k in sorted(parts):
            assert k==Path(k).name
            entry=zipfile.ZipInfo(k,date_time=(2026,12,22,0,0,0))
            entry.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(entry,parts[k])
    checks=[]
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    with tempfile.TemporaryDirectory(dir=folder,prefix='check_') as work:
        temp=Path(work)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and set(z.namelist())==set(parts)
            assert [k for k in z.namelist() if k.endswith('.pt')]==['sparse_x4.pt']
            z.extractall(temp)
        assert sha(temp/'sparse_x4.pt')==meta['weight_sha']
        subprocess.run([sys.executable,'-B','x4_sparse_six.py','sparse_x4.pt','expanded.pt'],
                       cwd=temp,env=env,check=True,timeout=120)
        dense=load_depth(temp/'expanded.pt')
        ref=load_expanded(weight)
        assert all(torch.equal(v,ref.state_dict()[k]) for k,v in dense.state_dict().items())
        assert sum(int(torch.count_nonzero(v)) for v in dense.parameters())==PARAMS
        for h,w in ((65,77),(19,31)):
            img=np.random.default_rng(749).integers(0,256,(h,w,3),dtype=np.uint8)
            src=temp/f'in_{h}.png'
            src.write_bytes(cv2.imencode('.png',img)[1].tobytes())
            dst=temp/f'out_{h}.png'
            original=temp/f'project_{h}.png'
            restore(weight,src,original,'cpu',loader=load_sparse)
            subprocess.run([sys.executable,'-B','inference.py',src.name,dst.name,'--device','cpu'],
                           cwd=temp,env=env,check=True,timeout=120)
            r,y=[cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR) for p in (dst,original)]
            assert r.shape==y.shape==(4*h,4*w,3) and np.array_equal(r,y)
            checks.append(dict(input=[h,w],pixel_match=True,output_sha=sha(dst)))
    assert sha(weight)==meta['weight_sha']
    audit=dict(**meta,archive=archive.name,zip_sha=sha(archive),zip_bytes=archive.stat().st_size,
               expanded_state_exact=True,checks=checks)
    archive.with_suffix('.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print('Verified',archive,audit['zip_bytes'],audit['zip_sha'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',nargs='+',default=['init_011000.pt'],help='Paths relative to runs/x4/sparse_six')
    args=p.parse_args()
    for rel in args.weights:pack(ROOT/rel)
