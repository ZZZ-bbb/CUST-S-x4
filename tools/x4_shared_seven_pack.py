"""Make a shared-centroid CUST candidate from trained six/seven-block weights only."""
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

from x4_shared_seven import SIZE,BITS,ARCHIVE_VERSION,load_shared,load_expanded,expand,unpack
from x4_depth_model import DEPTH_ROOT,load_depth,param_count,setup
from x4_depth_package import source
from x4_compact import restore

ROOT=DEPTH_ROOT.parent/'shared_seven'
LIMIT_FLOATS=181353
LIMIT_BYTES=766934


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partition(x):
    """1-D Lloyd steps with high-rate density initialization and nonempty bins."""
    raw=x.reshape(-1).numpy()
    order=np.argsort(raw,kind='stable')
    y=raw[order].astype(np.float64)
    total=len(y)
    acc=np.r_[0.,np.cumsum(y)]
    j=np.arange(SIZE+1,dtype=np.int64)
    rank=np.arange(total)
    best=None
    for width,power in [(4,.65),(8,.60),(8,.70),(16,.64)]:
        spacing=y[np.minimum(rank+width,total-1)]-y[np.maximum(rank-width,0)]
        mass=np.r_[0.,np.cumsum(np.maximum(spacing,1.e-18)**power)]
        edges=np.searchsorted(mass,np.linspace(0.,mass[-1],SIZE+1))
        for _ in range(130):
            # The monotone projection forces each code to have at least one user.
            edges=np.maximum.accumulate(np.clip(edges-j,0,total-SIZE))+j
            centers=np.diff(acc[edges])/np.diff(edges)
            mids=(centers[1:]+centers[:-1])*.5
            new=np.r_[0,np.searchsorted(y,mids,side='left'),total]
            if np.array_equal(new,edges):break
            edges=new
        edges=np.maximum.accumulate(np.clip(edges-j,0,total-SIZE))+j
        centers=(np.diff(acc[edges])/np.diff(edges)).astype(np.float32)
        ids=np.repeat(np.arange(SIZE,dtype=np.int64),np.diff(edges))
        error=float(np.square(y-centers[ids]).sum())
        if best is None or error<best[0]:
            restored=np.empty_like(ids)
            restored[order]=ids
            best=(error,centers,restored)
    error,codes,labels=best
    assert np.unique(labels).size==SIZE and np.unique(codes).size==SIZE
    assert np.array_equal(codes[labels][order],np.sort(codes[labels]))
    return codes,labels,dict(values=total,rmse=(error/total)**.5,
        squared_relative_error=error/float((y*y).sum()),normalized_rmse=(error/float((y*y).sum()))**.5)


def compress(weight,dest):
    weight=weight.resolve()
    assert weight.is_relative_to(DEPTH_ROOT.resolve()) and weight.suffix=='.pt'
    assert dest.resolve().is_relative_to(ROOT.resolve())
    dest.mkdir(exist_ok=True,parents=True)
    orig=sha(weight)
    net=load_depth(weight)
    obj=torch.load(weight,map_location='cpu',weights_only=True)
    keep=obj['keep']
    dense=param_count(len(keep))
    params=net.core.state_dict()
    assert sum(v.numel() for v in params.values())==dense
    candidates={k:partition(v) for k,v in params.items() if k.endswith('.mid_conv.weight') or k in ('upconv1.weight','upconv2.weight')}
    # Minimize the number of compressed tensors under both file and scalar
    # budgets. Break equal-size ties using relative distortion of the weights.
    names=[]
    q=0
    for name in sorted(candidates,key=lambda k:(-params[k].numel(),candidates[k][2]['squared_relative_error'])):
        names.append(name)
        q+=params[name].numel()
        nf=dense-q+SIZE*len(names)
        packed_bytes=q+(q+7)//8
        if nf<=LIMIT_FLOATS and nf*4+packed_bytes<LIMIT_BYTES:break
    assert nf<=LIMIT_FLOATS and nf*4+packed_bytes<LIMIT_BYTES
    values=np.concatenate([candidates[k][0] if k in names else p.view(-1).numpy() for k,p in params.items()])
    ids=np.concatenate([candidates[k][1] for k in params if k in names])
    idx=np.r_[ids.astype(np.uint8),np.packbits((ids>>8).astype(np.uint8),bitorder='little')]
    assert len(values)==nf and values.dtype==np.float32 and len(idx)==packed_bytes
    assert np.array_equal(unpack(idx,q).numpy(),ids)
    path=dest/'shared.npz'
    np.savez_compressed(path,header=np.array([ARCHIVE_VERSION,SIZE,BITS,*keep],np.int32),
                        names=np.array(names),values=values,indices=idx)
    assert path.stat().st_size<LIMIT_BYTES
    out=dest/'expanded.pt'
    expand(path,out)
    decoded=load_depth(out)
    direct=load_shared(path)
    optimized=load_expanded(path)
    assert sum(t.numel() for t in direct.parameters() if t.requires_grad)==nf
    assert sum(z.numel() for z in direct.buffers())==q
    assert sum(t.numel() for t in decoded.parameters())==dense
    state=decoded.core.state_dict()
    for k,p in params.items():
        val=state[k]
        if k in names:
            table,indices,_=candidates[k]
            assert np.array_equal(val.numpy().reshape(-1),table[indices])
        else:assert torch.equal(p,val)
    assert all(torch.equal(z,state[k]) for k,z in optimized.core.state_dict().items())
    with torch.no_grad():
        x=torch.rand(2,3,64,64,generator=torch.Generator().manual_seed(4887))
        expected=decoded(x)
        assert torch.equal(expected,direct(x)) and torch.equal(expected,optimized(x))
    assert sha(weight)==orig
    report=dict(source=weight.relative_to(DEPTH_ROOT).as_posix(),source_sha=orig,source_bytes=weight.stat().st_size,
                keep=keep,windows=obj['windows'],depth=len(keep),dense_positions=dense,
                independent_fp32=nf,unshared_fp32=dense-q,codebook_fp32=len(names)*SIZE,fp32_bytes=nf*4,
                index_count=q,index_bits=BITS,index_bytes=packed_bytes,raw_values_plus_maps=nf*4+packed_bytes,
                maps_as_int64_bytes_in_shared_mode=8*q,shared_layers=names,per_tensor_centroids=SIZE,
                compressed_details={k:candidates[k][2] for k in names},shared_bytes=path.stat().st_size,
                shared_sha=sha(path),expanded_sha=sha(out),expanded_bytes=out.stat().st_size,
                exact_expansion=True,independent_index_unpack=True,synthetic_forward_equal=True,
                method='Weight-only per-tensor 1D k-means, 512 FP32 scalar centroids each, fixed 9-bit assignment map. No image-driven calibration or training. Single-pass dense inference after decoding retains original compute and position count.')
    (dest/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Verified',out,'sha',report['expanded_sha'],'FP32',nf,'indices',q,packed_bytes,'bytes',report['shared_bytes'],flush=True)
    return report


def paths(src,dst):
    weight=Path(src)
    if not weight.is_absolute():
        weight=weight if weight.exists() else DEPTH_ROOT/weight
    dest=Path(dst)
    if not dest.is_absolute():
        dest=dest if dest.resolve().is_relative_to(ROOT.resolve()) else ROOT/dest
    return weight.resolve(),dest.resolve()


def package(dest,report):
    assert dest.resolve().is_relative_to(ROOT.resolve())
    file=dest/'shared.npz'
    expanded=dest/'expanded.pt'
    assert sha(file)==report['shared_sha'] and sha(expanded)==report['expanded_sha']
    docs=source()
    docs['x4_shared_seven.py']=Path(__file__).with_name('x4_shared_seven.py').read_text(encoding='utf8')
    docs['README.md']=f"""# CUST ×4 · 标量权重共享

此版本运行 {report['depth']} 个主块。仅对 {len(report['shared_layers'])} 个卷积权重张量做逐层一维 K 均值，每层使用独立的 512 项 FP32 码本。共保留 {report['independent_fp32']:,} 个独立浮点系数，其中 {report['unshared_fp32']:,} 个为原始权重，{report['codebook_fp32']:,} 个为码字。另有 {report['index_count']:,} 个固定索引，逐项占 9 位，打包共 {report['index_bytes']:,} 字节。

未压缩的 FP32 系数与位索引合计 {report['raw_values_plus_maps']:,} 字节。经过无损压缩的 shared.npz 文件为 {report['shared_bytes']:,} 字节。默认在载入时展开为 {report['dense_positions']:,} 个稠密位置，推理计算量仍对应 {report['depth']} 个主块。降低独立浮点系数数量不代表同等比例的运行时间或显存节省。

## 使用

安装 requirements.txt 列明的依赖，在解压目录内执行。输入为 8 位 RGB 图像，输出 PNG 的宽度和高度均为原图的四倍。请使用新的输出文件名。

```powershell
python x4_shared_seven.py input.png output.png --device cpu
python x4_shared_seven.py input.png output_gpu.png --device cuda
python x4_shared_seven.py --expand expanded.pt
```

在 Python 中使用时，load_expanded 在载入后复用稠密权重，load_shared 保留可训练码本和固定整数索引。模型输入为 RGB 浮点张量，形状 N×3×H×W，范围为 [0,1]，H 和 W 均至少为 41。微小图片可通过上述命令行接口自动补边。

```python
import torch
from x4_shared_seven import load_expanded, load_shared, setup
setup()
net = load_expanded('shared.npz', 'cpu')
with torch.inference_mode():
    sr = net(torch.rand(1, 3, 64, 64))
shared = load_shared('shared.npz', 'cpu')
print(sum(p.numel() for p in shared.parameters()))
```

- 源权重的 SHA256 为 `{report['source_sha']}`。
- 共享参数文件 SHA256 为 `{report['shared_sha']}`。
- 原 [CUST](https://github.com/jwgdmkj/CUST) 的 MIT 许可见 x4_cust_ref.py。
"""
    packed={k:v.encode('utf8') for k,v in docs.items()}
    packed[file.name]=file.read_bytes()
    label=f"CUST-{report['depth']}block-{report['independent_fp32']}-shared-x4"
    archive=dest/(label+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k in sorted(packed):
            assert Path(k).name==k
            e=zipfile.ZipInfo(k,date_time=(2026,12,22,0,0,0))
            e.compress_type=zipfile.ZIP_STORED if k.endswith('npz') else zipfile.ZIP_DEFLATED
            z.writestr(e,packed[k])
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    checks=[]
    with tempfile.TemporaryDirectory(dir=dest,prefix='check_') as folder:
        tmp=Path(folder)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and all(Path(k).name==k and not k.endswith('.pt') for k in z.namelist())
            z.extractall(tmp)
        assert sha(tmp/'shared.npz')==report['shared_sha']
        subprocess.run([sys.executable,'-B','x4_shared_seven.py','--expand','expanded.pt'],
                       cwd=tmp,env=env,check=True,timeout=90)
        expected=load_depth(expanded).state_dict()
        got=load_depth(tmp/'expanded.pt').state_dict()
        assert set(got)==set(expected) and all(torch.equal(got[k],v) for k,v in expected.items())
        for h,w in ((65,77),(19,31)):
            sample=np.random.default_rng(1142).integers(0,256,(h,w,3),dtype=np.uint8)
            src=tmp/f'in_{h}.png'
            src.write_bytes(cv2.imencode('.png',sample)[1].tobytes())
            out=tmp/f'out_{h}.png'
            ref=tmp/f'ref_{h}.png'
            restore(file,src,ref,'cpu',loader=load_shared)
            subprocess.run([sys.executable,'-B','x4_shared_seven.py',src.name,out.name,'--device','cpu'],
                           cwd=tmp,env=env,check=True,timeout=90)
            a,b=[cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR) for p in (ref,out)]
            assert a.shape==b.shape==(h*4,w*4,3) and np.array_equal(a,b)
            checks.append(dict(lr=[h,w],exact=True,output_sha=sha(out)))
    direct=load_shared(file).train()
    x=torch.rand(2,3,64,64,generator=torch.Generator().manual_seed(79))
    sr=direct(x)
    (sr-torch.nn.functional.interpolate(x,scale_factor=4.,mode='bicubic',align_corners=False)).square().mean().backward()
    gradients={k:torch.count_nonzero(p.grad).item() for k,p in direct.named_parameters() if k.endswith('.centroids')}
    assert len(gradients)==len(report['shared_layers']) and all(n>0 for n in gradients.values())
    report.update(archive=archive.name,archive_bytes=archive.stat().st_size,archive_sha=sha(archive),
                  packaged_tensors_identical=True,packaged_checks=checks,nonzero_centroid_gradients=gradients)
    (dest/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Verified',archive,report['archive_bytes'],report['archive_sha'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='seven01/ema_002400.pt')
    parser.add_argument('--dest',default='.')
    parser.add_argument('--package-only',action='store_true',help='Reuse existing shared.npz, expanded.pt and audit.json.')
    args=parser.parse_args()
    setup()
    torch.set_num_interop_threads(1)
    weight,dest=paths(args.source,args.dest)
    result=json.loads((dest/'audit.json').read_text(encoding='utf8')) if args.package_only else compress(weight,dest)
    package(dest,result)
