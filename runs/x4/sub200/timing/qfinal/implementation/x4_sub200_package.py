"""Build a standalone x4 inference ZIP. Verify the extracted artifact, without the project on PYTHONPATH."""
import argparse,hashlib,os,sys,tempfile,subprocess,shutil,json,zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import Fast,load
from x4_four_eval import tr
from package_x4_compact import standalone
from x4_sub200_speed import sources

HERE=Path(__file__).parent
TITLE='CUST-Sub200-x4'

def instructions(n,layers,sha):
    code=chr(96)*3
    return f"""# CUST ×4 单图超分辨率

本包基于 [CUST-Small](https://github.com/jwgdmkj/CUST) 改造，保留原项目的 MIT 许可，见 x4_cust_ref.py。包含 {layers} 个主块、{n:,} 个 FP32 参数，权重独立保存在 model.pt。可脱离训练代码、参考模型和数据集使用。输出宽高分别放大四倍。

## 环境与调用

实测环境为 Windows、Python 3.11、带 CUDA 12.4 的 PyTorch 2.5.0、NumPy 和 OpenCV。加速推理还需要 NVIDIA 驱动和 NVRTC 动态库，可由 CUDA Toolkit 或 PyTorch 的 CUDA 依赖提供。先安装与本机驱动匹配的 PyTorch，再用 requirements.txt 检查其余依赖。

解压后进入本目录执行。输入图像按 8 位三通道读取，透明度会被忽略。输出文件请用尚不存在的 PNG 路径。

{code}powershell
py -3.11 -B inference.py input.png output.png --device cuda
py -3.11 -B inference.py --device cuda --benchmark --rounds 15
py -3.11 -B inference.py input.png torch.png --device cuda --mode torch
py -3.11 -B inference.py --device cuda --mode torch --benchmark --rounds 15
py -3.11 -B inference.py input.png cpu.png --device cpu
{code}

## 推理范围

默认 CUDA 使用 fast 模式并在第一次使用时即时编译。同一分辨率的窗口索引会缓存。测速使用已在显存中的单张 RGB 图，预热后用 CUDA 事件计算每轮平均耗时并取多轮中位数。输出 720p 对应输入 320×180，输出 1080p 对应 480×270。计时包含单次前向和有界反投影，不含编译、数据传输、图片编解码与文件读写。

CPU 默认使用 PyTorch 实现。CUDA 环境若没有 NVRTC，可指定 --mode torch。两种实现共享权重，浮点归约次序可能影响离散聚类分配，像素和指标可能有差别。交付的主测试结果按 fast 模式测量。

训练任务为标准双三次 ×4。任意一边小于 41 像素时，程序先复制边缘补齐，完成推理后再裁回对应大小。采用整图推理，超大图可能超出可用显存。加速实现要求补齐后低分辨率面积小于一千万像素。真实噪声或压缩退化需单独验证。

模型 SHA-256 为 {sha}。
"""

@torch.inference_mode()
def extracted_test(archive,path,devices):
    results=[]
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        dst=Path(tmp)/TITLE
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        env=os.environ.copy()
        env.pop('PYTHONPATH',None)
        env['PYTHONNOUSERSITE']='1'
        env['PYTHONUTF8']='1'
        env['PYTHONDONTWRITEBYTECODE']='1'
        row=tr.get_rows(False)[0][0]
        assert row['split']=='train'
        natural=tr.get_pair(row,False)[0][32:105,22:115].copy()
        rng=np.random.default_rng(4461)
        inputs=[rng.integers(0,256,(19,31,3),dtype=np.uint8),natural]
        cases=[(dev,'fast' if dev=='cuda' else 'torch') for dev in devices]
        if 'cuda' in devices:cases.append(('cuda','torch'))
        for dev,mode in cases:
            direct=load(path,dev)
            if mode=='fast':direct=Fast(direct)
            for i,src in enumerate(inputs):
                h,w=src.shape[:2]
                x=torch.from_numpy(src).to(dev).permute(2,0,1)[None].float().div_(255.)
                if min(h,w)<41:
                    x=F.pad(x,(0,max(41-w,0),0,max(41-h,0)),mode='replicate')
                y=direct(x)[0,:,:h*4,:w*4].clamp(0,1).mul(255.).round().byte().permute(1,2,0).cpu().numpy()
                fn=f'原图_{dev}_{mode}_{i}.png'
                out=f'结果_{dev}_{mode}_{i}.png'
                cv2.imencode('.png',src[:,:,::-1])[1].tofile(dst/fn)
                args=[sys.executable,'-B','inference.py',fn,out,'--device',dev,'--mode',mode]
                subprocess.run(args,env=env,check=True,cwd=dst,timeout=100)
                actual=cv2.imdecode(np.fromfile(dst/out,dtype=np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
                assert actual.shape==y.shape==(h*4,w*4,3)
                delta=int(np.max(np.abs(y.astype(int)-actual.astype(int))))
                results.append(dict(device=dev,mode=mode,h=h,w=w,byte_max_error=delta,file=tr.digest(dst/out)))
                assert delta==0,results
    return results

def package(name,path,cpu=False):
    setup()
    assert name.isidentifier()
    folder=ROOT/'release'/name/TITLE
    folder.mkdir(exist_ok=True,parents=True)
    net=load(path)
    n=check(net)
    assert n<200000
    sha=tr.digest(path)
    dep=['x4_compact.py','x4_compact_fast.py','x4_cust_ref.py','cust_windows.py','x4_compact_basis.py','x4_compact_share.py','x4_compact_affine.py']
    files=['model.pt','README.md','inference.py','requirements.txt','manifest.json',*dep,*sources(path)]
    shutil.copyfile(path,folder/'model.pt')
    for fn in dep:(folder/fn).write_text(standalone(fn),encoding='utf8')
    for fn in sources(path):shutil.copyfile(HERE/fn,folder/fn)
    shutil.copyfile(HERE/'x4_sub200_infer.py',folder/'inference.py')
    (folder/'README.md').write_text(instructions(n,len(net.spec['layers']),sha),encoding='utf8')
    (folder/'requirements.txt').write_text('torch>=2.5\nnumpy>=1.24\nopencv-python>=4.8\n',encoding='utf8')
    tr.atomic_json(folder/'manifest.json',dict(sha256=sha,parameters=n,spec=net.spec,model_code=sources(path),
        torch=str(torch.__version__),precision='FP32',tf32=False))
    hashes={fn:tr.digest(folder/fn) for fn in files}
    assert all(hashes[k]==v for k,v in sources(path).items()) and hashes['model.pt']==sha
    zip_path=folder.with_suffix('.zip')
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(folder/f,TITLE+'/'+f)
    with zipfile.ZipFile(zip_path) as z:
        assert set(z.namelist())=={TITLE+'/'+f for f in files}
        assert all(hashlib.sha256(z.read(TITLE+'/'+f)).hexdigest()==v for f,v in hashes.items())
    checks=extracted_test(zip_path,path,['cpu'] if cpu else ['cpu','cuda'])
    tr.atomic_json(folder.parent/'package.json',dict(name=name,zip=zip_path.name,zip_sha=tr.digest(zip_path),
        size_bytes=zip_path.stat().st_size,checks=checks,source_sha=sha,params=n,files=hashes))
    print('Package verified',zip_path,n,checks,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    package(a.name,ROOT/a.model,a.cpu)
