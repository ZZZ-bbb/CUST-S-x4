"""CPU-only, per-output-channel 8-bit weight storage for CUST six/seven-block checkpoints.

The deployment model runs in FP32. This is file compression only. Quantizer
parameters are chosen from the weights alone, with no training or image data.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
import argparse
import hashlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np
import torch

from x4_depth_model import DEPTH_ROOT, load_depth, param_count, setup
from x4_depth_package import source
from x4_compact import restore

ROOT=DEPTH_ROOT/'storage'
VERSION='cust-channel-int8-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blob(obj):
    stream=io.BytesIO()
    torch.save(obj,stream)
    return stream.getvalue()


def decode(packed):
    """Decode output-channel affine codes and reassemble a normal FP32 checkpoint."""
    if packed['storage_format']!='cust-channel-int8-v1':
        raise ValueError('Unknown storage format')
    quant,scales,zeros,exact=(packed[k] for k in ('codes','scale','zero','vectors'))
    assert quant.dtype==zeros.dtype==torch.int8 and scales.dtype==exact.dtype==torch.float32
    assert torch.isfinite(scales).all() and (scales>0).all() and torch.isfinite(exact).all()
    assert len(scales)==len(zeros)
    q=s=v=0
    state={}
    for name,shape in packed['layout']:
        assert name not in state and len(shape) in (1,2,4)
        n=1
        for k in shape:
            assert type(k) is int and k>0
            n*=k
        if len(shape)==1:
            value=exact[v:v+n].clone()
            v+=n
        else:
            rows=shape[0]
            signed=quant[q:q+n].view(rows,-1).float()-zeros[s:s+rows,None].float()
            value=signed*scales[s:s+rows,None]
            q+=n
            s+=rows
        state[name]=value.reshape(shape).contiguous()
    assert q==len(quant) and s==len(scales) and v==len(exact)
    assert q+v==packed['header']['count']
    return dict(packed['header'],params=state)


def offline():
    parser=argparse.ArgumentParser(description='Decode an INT8 storage file for FP32 inference.')
    parser.add_argument('--input',default='weights_int8.pt')
    parser.add_argument('--output',default='decoded.pt')
    args=parser.parse_args()
    data=torch.load(args.input,map_location='cpu',weights_only=True)
    with torch.inference_mode():
        state=decode(data)
        with Path(args.output).open('xb') as out:
            out.write(blob(state))
    print('Decoded',state['count'],'FP32 parameters to',args.output)


def distortion(delta,cin):
    # Penalize independent coefficient errors, coherent errors across each
    # kernel, and the all-channel DC response of a flat input. Purely a
    # weight-space score, unrelated to any validation or test metric.
    spatial=delta.reshape(*delta.shape[:-1],cin,-1).sum(-1)
    return delta.square().sum(-1)+spatial.square().sum(-1)+delta.sum(-1).square()


def per_channel(weight):
    """Search affine clipping ranges, then retain one (scale,zero) per row."""
    assert weight.dtype==torch.float32 and weight.ndim in (2,4)
    w=weight.flatten(1)
    cin=weight.size(1)
    lo=w.amin(1).clamp(max=0)
    hi=w.amax(1).clamp(min=0)
    # Include ordinary symmetric max-abs quantization as a candidate.
    ratio=torch.linspace(.990,1.150,81)[:,None]
    span=(hi-lo).clamp_min(1.e-28)
    scales=span[None,:]*ratio/255
    zero=(-128-lo[None,:]/scales).round().clamp(-128,127)
    sym=w.abs().amax(1).clamp_min(1.e-28)/127
    scales=torch.cat((scales,sym[None,:]),dim=0)
    zero=torch.cat((zero,torch.zeros_like(sym)[None,:]),dim=0)
    index=torch.arange(len(w))
    score=torch.full((len(w),),float('inf'))
    s=sym.clone()
    z=torch.zeros_like(s)
    for a,b in zip(scales.split(16),zero.split(16)):
        code=(torch.round(w[None,:,:]/a[:,:,None])+b[:,:,None]).clamp(-128,127)
        restored=(code-b[:,:,None])*a[:,:,None]
        loss=distortion(restored-w,cin)
        best,choice=loss.min(dim=0)
        use=best<score
        s=torch.where(use,a[choice,index],s)
        z=torch.where(use,b[choice,index],z)
        score=torch.minimum(score,best)
    # For fixed integer codes, the weighted least-squares scale has a closed
    # form. Re-round to the refined scale and accept only strict improvements.
    for _ in range(3):
        c=((w/s[:,None]).round()+z[:,None]).clamp(-128,127)-z[:,None]
        wc=(w*c).sum(-1)
        wc+=((w.reshape(len(w),cin,-1).sum(-1))*(c.reshape(len(w),cin,-1).sum(-1))).sum(-1)
        wc+=w.sum(-1)*c.sum(-1)
        trial=wc/distortion(c,cin).clamp_min(1)
        trial=torch.where(trial>0,trial,s)
        q=((w/trial[:,None]).round()+z[:,None]).clamp(-128,127)
        cost=distortion((q-z[:,None])*trial[:,None]-w,cin)
        s=torch.where(cost<score,trial,s)
        score=torch.minimum(score,cost)
    q=((w/s[:,None]).round()+z[:,None]).clamp(-128,127).to(torch.int8)
    assert (s>0).all() and torch.isfinite(s).all()
    return q.flatten(),s,z.to(torch.int8)


def encode(obj,sha):
    header={k:obj[k] for k in ('format','keep','windows','count')}
    header['info']=dict(source_sha=sha,storage=VERSION,inference='fp32')
    groups={k:[] for k in ('codes','scale','zero','vectors')}
    layout=[]
    for name,p in obj['params'].items():
        assert torch.isfinite(p).all() and p.dtype==torch.float32
        layout.append((name,list(p.shape)))
        if p.ndim==1:
            groups['vectors'].append(p.flatten())
        else:
            codes,scale,zero=per_channel(p)
            for k,t in zip(('codes','scale','zero'),(codes,scale,zero)):
                groups[k].append(t)
    return dict(storage_format=VERSION,header=header,layout=layout,
                **{k:torch.cat(values) for k,values in groups.items()})


def check_formula(packed,obj,original):
    q=s=0
    total_sq=0.
    max_err=0.
    for k,w in original['params'].items():
        value=obj['params'][k]
        assert value.shape==w.shape and value.dtype==torch.float32 and value.isfinite().all()
        if w.ndim==1:
            assert torch.equal(w,value)
        else:
            size=w.numel()
            n=len(w)
            a=packed['codes'][q:q+size].numpy().reshape(n,-1).astype(np.float32)
            b=packed['zero'][s:s+n].numpy().astype(np.float32).reshape(n,1)
            scale=packed['scale'][s:s+n].numpy().reshape(n,1)
            assert np.array_equal(((a-b)*scale).reshape(w.shape),value.numpy())
            assert np.array_equal((np.rint(w.numpy().reshape(n,-1)/scale)+b).clip(-128,127),a)
            q+=size
            s+=n
        delta=w.double()-value.double()
        total_sq+=float(delta.square().sum())
        max_err=max(max_err,float(delta.abs().max()))
    assert q==len(packed['codes']) and s==len(packed['scale'])
    return dict(max_abs_weight_error=max_err,rms_weight_error=(total_sq/original['count'])**.5,
                numpy_affine_match=True,all_vectors_exact=True)


def offline_files(packed,sha,packed_blob):
    parts=source()
    parts['decode.py']='import argparse, io, torch\nfrom pathlib import Path\n\n'+'\n\n'.join(
        inspect.getsource(f) for f in (blob,decode,offline))+"\nif __name__=='__main__':offline()\n"
    h=packed['header']
    parts['README.md']=f"""# CUST ×4 · INT8 权重存储

本模型含 {len(h['keep'])} 个主块和 {h['count']:,} 个参数。文件中 {len(packed['codes']):,} 个矩阵和卷积权重以 INT8 保存，按输出通道分别记录 FP32 比例和 INT8 零点。其余 {len(packed['vectors']):,} 个一维参数保留 FP32。部署前解码为 FP32，模型参数量和推理运算量均保持不变。文件压缩不代表推理加速。

解压后在当前目录执行。输出文件应为尚未创建的文件。重新运行推理时可复用已解码的 decoded.pt。

```powershell
python -m pip install -r requirements.txt
python decode.py
python x4_depth_model.py decoded.pt input.png output.png --device cpu
```

使用 CUDA 时可将最后一个参数改为 cuda。输入为 8 位 RGB 图片，输出宽高各放大四倍。保留层为 {'、'.join(map(str,h['keep']))}。

- 原始 FP32 权重的 SHA256 为 `{sha}`。
- 包内 INT8 文件 SHA256 为 `{hashlib.sha256(packed_blob).hexdigest()}`。
- 保留原 [CUST](https://github.com/jwgdmkj/CUST) 的 MIT 许可，见 x4_cust_ref.py。
"""
    return {**{k:v.encode('utf8') for k,v in parts.items()},'weights_int8.pt':packed_blob}


def verify_archive(folder,archive,packed_file,decoded_file,expected):
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    checks=[]
    with tempfile.TemporaryDirectory(dir=folder,prefix='selfcheck_') as d:
        temp=Path(d)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and all(Path(name).name==name for name in z.namelist())
            assert [f for f in z.namelist() if f.endswith('.pt')]==['weights_int8.pt']
            z.extractall(temp)
        assert digest(temp/'weights_int8.pt')==digest(packed_file)
        subprocess.run([sys.executable,'-B','decode.py'],check=True,cwd=temp,env=env,timeout=120)
        actual=torch.load(temp/'decoded.pt',map_location='cpu',weights_only=True)
        assert set(actual)==set(expected)
        for k,v in expected.items():
            if k!='params':assert v==actual[k]
        assert set(actual['params'])==set(expected['params'])
        for name,x in expected['params'].items():
            y=actual['params'][name]
            assert x.dtype==y.dtype and x.shape==y.shape and torch.equal(x,y),name
        assert digest(temp/'decoded.pt')==digest(decoded_file)
        for h,w in ((64,77),(19,31)):
            png=np.random.default_rng(451).integers(0,256,(h,w,3),dtype=np.uint8)
            src=temp/f'in{h}.png'
            src.write_bytes(cv2.imencode('.png',png)[1].tobytes())
            ref=temp/f'ref{h}.png'
            out=temp/f'out{h}.png'
            restore(decoded_file,src,ref,'cpu',loader=load_depth)
            subprocess.run([sys.executable,'-B','x4_depth_model.py','decoded.pt',src.name,out.name,'--device','cpu'],
                           check=True,cwd=temp,env=env,timeout=120)
            a,b=[cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR) for p in (ref,out)]
            assert a.shape==b.shape==(4*h,4*w,3) and np.array_equal(a,b)
            checks.append(dict(input=[h,w],exact=True,output_sha=digest(out)))
    return dict(files_byte_identical=True,exact_tensors=len(expected['params']),pixel_checks=checks)


@torch.inference_mode()
def main(name):
    setup()
    torch.set_num_interop_threads(1)
    model=(DEPTH_ROOT/name).resolve()
    assert model.is_relative_to(DEPTH_ROOT.resolve()) and not model.is_relative_to(ROOT.resolve())
    assert model.is_file() and model.suffix=='.pt'
    path=model.relative_to(DEPTH_ROOT.resolve()).as_posix()
    assert '..' not in path
    src_sha=digest(model)
    obj=torch.load(model,map_location='cpu',weights_only=True)
    assert not obj['info'].get('smoke')
    original=load_depth(model,'cpu')
    assert obj['count']==param_count(len(obj['keep']))==sum(p.numel() for p in original.parameters())
    name=path[:-3].replace('/','_')
    folder=ROOT/name
    folder.mkdir(exist_ok=True,parents=True)
    packed_file=folder/'weights_int8.pt'
    decoded_file=folder/'decoded.pt'
    archive=folder/('CUST-'+str(obj['count']//1000)+'K-x4-'+name+'-INT8-storage.zip')
    packed=encode(obj,src_sha)
    packed_blob=blob(packed)
    packed_file.write_bytes(packed_blob)
    decoded=decode(torch.load(packed_file,map_location='cpu',weights_only=True))
    formula=check_formula(packed,decoded,obj)
    decoded_file.write_bytes(blob(decoded))
    restored=load_depth(decoded_file,'cpu')
    assert sum(t.numel() for t in restored.parameters())==obj['count']
    assert all(torch.equal(t,decoded['params'][k]) for k,t in restored.core.state_dict().items())
    files=offline_files(packed,src_sha,packed_blob)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k in sorted(files):
            assert k==Path(k).name
            f=zipfile.ZipInfo(k,date_time=(2026,12,22,0,0,0))
            f.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(f,files[k])
    verification=verify_archive(folder,archive,packed_file,decoded_file,decoded)
    assert digest(model)==src_sha
    report=dict(source=path,source_sha=src_sha,source_bytes=model.stat().st_size,count=obj['count'],
                depth=len(obj['keep']),keep=obj['keep'],windows=obj['windows'],format=VERSION,
                int8_weights=len(packed['codes']),fp32_vectors=len(packed['vectors']),
                channels=len(packed['scale']),int8_file=packed_file.name,int8_bytes=packed_file.stat().st_size,
                int8_sha=digest(packed_file),decoded=decoded_file.name,decoded_bytes=decoded_file.stat().st_size,
                decoded_sha=digest(decoded_file),archive=archive.name,archive_bytes=archive.stat().st_size,
                archive_sha=digest(archive),selfcheck=verification,formula_check=formula,
                protocol='Output-channel affine INT8 storage for every matrix and convolution, signed integer zero points, FP32 scales and vectors. Weight-only scale search minimizes a quadratic error including the DC response. Decoded FP32 inference. No change to parameter count or operations. Synthetic CPU round-trip checks only.')
    report['int8_fraction_saved']=1-report['int8_bytes']/report['source_bytes']
    (folder/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('Verified',decoded_file,report['decoded_sha'],flush=True)
    print('Bytes: FP32',report['source_bytes'],'INT8',report['int8_bytes'],'ZIP',report['archive_bytes'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='seven01/ema_002400.pt',help='Path relative to runs/x4/depth_alt')
    main(p.parse_args().source)
