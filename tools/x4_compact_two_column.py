"""Finite two-column PV test for CUST-296K, separate from the published inference code.

The batched CUDA implementation specializes the two-column example from section
2 of https://github.com/izulin/thinmatmul to an even N and d=24. NVRTC and the
CUDA driver are only needed for the experiment, not for ordinary inference.
"""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from x4_compact import OUT, setup
from x4_compact_fast import load_deploy
from train_x4 import atomic_json, digest, get_pair, get_rows, read_csv, write_rows
from x4_benchmark import scores, tensor


SOURCE=Path(__file__).with_name('x4_pair_pv.cu')
RESULT=OUT/'two_column'


def simultaneous(m,a,b):
    """Return m @ a and m.T @ b for many corresponding vector pairs."""
    products=m[...,None]*(a[:,None,:,:]+b[:,:,None,:])
    left=products.sum(2)-m.sum(2)[...,None]*b
    right=products.sum(1)-m.sum(1)[...,None]*a
    return left,right


def reference(p,v):
    n=p.shape[-1]
    assert p.shape==(len(v),n,n) and v.shape[1]==n and n%2==0 and v.shape[2]%2==0
    s=n//2
    x,y=v[:,:s,::2],v[:,:s,1::2]
    u,w=v[:,s:,::2],v[:,s:,1::2]
    pieces=[]
    for matrix in p.chunk(2,dim=1):
        a=matrix[:,:,:s]
        t=matrix[:,:,s:].transpose(1,2)
        ax,atw=simultaneous(a,x,w)
        ty,bu=simultaneous(t,y,u)
        combo1,combo2=simultaneous(a+t,y,w)
        pieces.append(torch.stack([ax+bu,(combo1-ty)+(combo2-atw)],dim=-1).flatten(2))
    return torch.cat(pieces,dim=1)


def cpu_check():
    torch.manual_seed(329)
    checks=[]
    for n in (2,6,10,32,50,64,128):
        for d in (2,24):
            x=torch.randn(3,n,n,dtype=torch.float64)
            v=torch.randn(3,n,d,dtype=torch.float64)
            for kind,p in [('normal',x),('attention',x.softmax(2)),('identity',torch.eye(n,dtype=x.dtype).repeat(3,1,1))]:
                err=float((reference(p,v)-p@v).abs().max())
                assert err<1e-10
                checks.append(dict(n=n,d=d,kind=kind,err=err))
    print('Two-column FP64 reference',len(checks),max(k['err'] for k in checks),flush=True)
    return checks


def compile_ptx(cc):
    """Use the CUDA Toolkit's runtime compiler without requiring a host C++ toolchain."""
    if os.name=='nt':
        folder=Path(os.environ['CUDA_PATH'])/'bin'
        libpath=next(folder.glob('nvrtc64_*_0.dll'))
        lib=ct.WinDLL(str(libpath))
    else:
        lib=ct.CDLL('libnvrtc.so.12')
    ptr=ct.c_void_p
    src=SOURCE.read_bytes()
    prog=ptr()
    opts=[b'--std=c++14',('--gpu-architecture=compute_'+cc).encode()]
    assert lib.nvrtcCreateProgram(ct.byref(prog),src,b'pair_pv.cu',0,None,None)==0
    try:
        err=lib.nvrtcCompileProgram(prog,len(opts),(ct.c_char_p*len(opts))(*opts))
        logsize=ct.c_size_t()
        lib.nvrtcGetProgramLogSize(prog,ct.byref(logsize))
        log=ct.create_string_buffer(logsize.value)
        lib.nvrtcGetProgramLog(prog,log)
        if err:
            raise RuntimeError(log.value.decode(errors='replace'))
        size=ct.c_size_t()
        assert lib.nvrtcGetPTXSize(prog,ct.byref(size))==0
        ptx=ct.create_string_buffer(size.value)
        assert lib.nvrtcGetPTX(prog,ptx)==0
        assert b'pair_finish' in ptx.value and b'pair_terms' in ptx.value
        print('NVRTC compiled kernel bytes',size.value,flush=True)
        return ptx
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


class Circuit:
    def __init__(self):
        torch.cuda.init()
        self.device=torch.device('cuda',torch.cuda.current_device())
        # Force the lazy PyTorch runtime to bind its primary CUDA context
        # before calling the driver in the same thread.
        self.context_anchor=torch.empty(1,device=self.device)
        cap=''.join(map(str,torch.cuda.get_device_capability()))
        self.ptx=compile_ptx(cap)
        self.lib=ct.WinDLL('nvcuda.dll') if os.name=='nt' else ct.CDLL('libcuda.so.1')
        self.module=ct.c_void_p()
        self.check(self.lib.cuModuleLoadData(ct.byref(self.module),self.ptx))
        self.terms,self.finish=ct.c_void_p(),ct.c_void_p()
        for f,name in [(self.terms,b'pair_terms'),(self.finish,b'pair_finish')]:
            self.check(self.lib.cuModuleGetFunction(ct.byref(f),self.module,name))

    def check(self,code):
        if code:
            err=ct.c_char_p()
            self.lib.cuGetErrorString(code,ct.byref(err))
            raise RuntimeError('CUDA driver '+str(code)+' '+str(err.value))

    def operation(self,p,v):
        b,n,d=v.shape
        assert p.shape==(b,n,n) and n%2==0 and n>0 and d==24 and b>0 and b*2<=65535
        assert p.device==v.device==self.device and p.dtype==v.dtype==torch.float32
        assert p.is_contiguous() and v.is_contiguous() and v.data_ptr()%8==0
        s=n//2
        nt=(s+31)//32
        assert max(b*n*n,b*2*2*nt*s*13,b*n*d)<2**31
        tmp=torch.empty((2*b,2,nt,s,13,2),dtype=p.dtype,device=p.device)
        out=torch.empty_like(v)
        def make_args(a,b,c):
            values=[ct.c_void_p(x.data_ptr()) for x in (a,b,c)]+[ct.c_int(s)]
            pointers=(ct.c_void_p*4)(*(ct.addressof(x) for x in values))
            return values,pointers
        first=make_args(p,v,tmp)
        last=make_args(tmp,v,out)
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        def execute():
            # Preserve tensor storage and argument lifetimes across asynchronous launches.
            _=(p,v,tmp)
            self.check(self.lib.cuLaunchKernel(self.terms,nt,nt,b*2,32,8,1,0,stream,first[1],None))
            self.check(self.lib.cuLaunchKernel(self.finish,(s+15)//16,b*2,1,208,1,1,0,stream,last[1],None))
            return out
        return execute,tmp.numel()*tmp.element_size()

    def close(self):
        torch.cuda.synchronize()
        self.check(self.lib.cuModuleUnload(self.module))


@torch.inference_mode()
def gpu_check(kernel):
    torch.manual_seed(601)
    records=[]
    for n in [2,6,30,64,66,130,400,484,576,676]:
        x=torch.randn(2,n,n,device='cuda')
        v=torch.randn(2,n,24,device='cuda')
        for kind,p in [('signed',x),('softmax',x.softmax(-1)),('identity',torch.eye(n,device='cuda').repeat(2,1,1))]:
            fn,workspace=kernel.operation(p,v)
            actual=fn().clone()
            expected=(p.double()@v.double()).float()
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=2e-4 if kind=='signed' else 1e-5)
            assert torch.equal(actual,fn())
            records.append(dict(n=n,kind=kind,max_abs=float((actual-expected).abs().max()),workspace=workspace))
    print('Two-column CUDA',len(records),max(k['max_abs'] for k in records),flush=True)
    return records


def validate(compile_only=False):
    setup()
    RESULT.mkdir(parents=True,exist_ok=True)
    ref=cpu_check()
    if compile_only:
        compile_ptx('86')
        return
    kernel=Circuit()
    try:tests=gpu_check(kernel)
    finally:kernel.close()
    atomic_json(RESULT/'checks.json',dict(cpu=ref,cuda=tests,source_sha=digest(SOURCE)))


def timings(functions,inner,rounds=9):
    # CUDA Events, warmed, alternating order. Return raw observations as well as medians.
    rng=np.random.default_rng(3090)
    records={name:[] for name in functions}
    peaks={name:0. for name in functions}
    for f in functions.values():
        for _ in range(3):f()
    torch.cuda.synchronize()
    for _ in range(rounds):
        for name in rng.permutation(list(functions)):
            fn=functions[name]
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            a,b=[torch.cuda.Event(enable_timing=True) for i in range(2)]
            a.record()
            for _ in range(inner):fn()
            b.record()
            b.synchronize()
            records[name].append(a.elapsed_time(b)/inner)
            peaks[name]=max(peaks[name],(torch.cuda.max_memory_allocated()-before)/2**20)
    return {k:dict(ms=float(np.median(x)),observations=x,extra_mib=peaks[k]) for k,x in records.items()}


def dense_prob(q,k,scale):
    return ((q@k.transpose(-2,-1))*scale).softmax(-1)


def get_inputs(net,x):
    """Collect real Q,K,V from 64 evenly spaced windows of the first four MEDA layers."""
    data={}
    original=F.scaled_dot_product_attention
    def inspect(q,k,v,**options):
        n=q.shape[-2]
        if n not in data:
            assert q.shape==k.shape==v.shape and q.shape[1:]==(1,n,24) and len(q)>=64
            idx=torch.linspace(0,len(q)-1,64,device=q.device).round().long()
            data[n]=(*(a.index_select(0,idx)[:,0].contiguous() for a in [q,k,v]),options['scale'])
        return original(q,k,v,**options)
    with patch.object(F,'scaled_dot_product_attention',inspect):
        net(x)
    assert sorted(data)==[400,484,576,676]
    return data


def compare_pv(kernel,q,k,v,scale):
    p=dense_prob(q,k,scale)
    b,n,d=v.shape
    assert n%2==0 and d==24
    result=torch.empty_like(v)
    dense=lambda:torch.bmm(p,v,out=result)
    pair,bytes_tmp=kernel.operation(p,v)
    base=(p.double()@v.double()).float()
    approx=pair()
    torch.testing.assert_close(approx,base,rtol=1e-4,atol=1e-5)
    error=(approx-base).abs()
    dense_error=(dense()-base).abs()
    comp=timings({'dense':dense,'pair':pair},12)
    # Algebraic products count the ideal loop bounds. Pad tile edges only in CUDA.
    side=n//2
    dense_products=n*n*d
    pair_products=6*(side**2+2*side)*(d//2)
    tile_side=32*math.ceil(side/32)
    # Inner products execute on every tile lane even when zero-padded.
    padded_products=6*(tile_side**2+2*side)*(d//2)
    return dict(n=n,windows=b,channels=d,scale=scale,temporary_bytes=bytes_tmp,
                dense_products=dense_products,pair_products=pair_products,padded_products=padded_products,
                dense_max_abs=float(dense_error.max()),pair_max_abs=float(error.max()),pair_mean_abs=float(error.mean()),
                timings=comp,ratio=comp['pair']['ms']/comp['dense']['ms'])


def implementation(kernel,mode,original):
    if mode=='fused':return original
    def modified(q,k,v,**options):
        assert q.shape==v.shape==k.shape and q.shape[1]==1 and q.shape[-1]==24
        assert set(options)=={'scale'}
        p=dense_prob(q[:,0],k[:,0],options['scale'])
        values=v[:,0].contiguous()
        if mode=='dense':return (p@values)[:,None]
        assert mode=='pair'
        fn,_=kernel.operation(p,values)
        return fn()[:,None]
    return modified


@torch.inference_mode()
def experiments(kernel,net,rows):
    x=tensor(get_pair(rows[0],False)[0])/255.
    blocks=get_inputs(net,x)
    pv=[]
    for n,inputs in blocks.items():
        row=compare_pv(kernel,*inputs)
        pv.append(row)
        print('PV',n,row['ratio'],row['pair_max_abs'],flush=True)
    del blocks
    modes=['fused','dense','pair']
    invoke={name:implementation(kernel,name,F.scaled_dot_product_attention) for name in modes}
    def forward(net,x,name):
        with patch.object(F,'scaled_dot_product_attention',invoke[name]):
            return net(x)
    speed={}
    for h,w in [(180,320),(270,480)]:
        y0=(x.shape[-2]-h)//2
        x0=(x.shape[-1]-w)//2
        crop=x[:,:,y0:y0+h,x0:x0+w].contiguous()
        assert crop.shape[-2:]==(h,w)
        functions={name:lambda k=name: forward(net,crop,k) for name in modes}
        stats=timings(functions,2,9)
        speed[f'{h}x{w}']=stats
        print('Network',h,w,{k:v['ms'] for k,v in stats.items()},flush=True)
    # No training or selection. Score the first five images of DIV2K validation.
    official={v['id']:v for v in read_csv(OUT/'locked_valid/per_image.csv')}
    scores_by_image=[]
    for row in rows[:5]:
        low,hr=get_pair(row,False)
        inp=tensor(low)/255.
        outputs={}
        for name in modes:
            pred=forward(net,inp,name)
            assert torch.isfinite(pred).all()
            outputs[name]=pred[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
        metrics={name:scores(hr,pic,4) for name,pic in outputs.items()}
        orig=official[row['id']]
        assert abs(metrics['fused'][0]-float(orig['psnr']))<1e-4
        for name in modes:
            off=outputs[name].astype('int16')-outputs['fused'].astype('int16')
            scores_by_image.append(dict(id=row['id'],mode=name,psnr=metrics[name][0],ssim=metrics[name][1],
                delta=metrics[name][0]-metrics['fused'][0],frac_changed=float(np.mean(off!=0)),max_level=int(np.abs(off).max())))
        print(row['id'],{k:v[0] for k,v in metrics.items()},flush=True)
    return pv,speed,scores_by_image


def measure():
    setup()
    checks=json.loads((RESULT/'checks.json').read_text(encoding='utf8'))
    assert checks['source_sha']==digest(SOURCE) and len(checks['cuda'])==30
    path=OUT/'compact_x4.pt'
    locked=json.loads((OUT/'locked_valid/verified.json').read_text(encoding='utf8'))
    assert digest(path)==locked['config']['model_sha']
    kernel=Circuit()
    try:
        net=load_deploy(path,'cuda')
        pv,speed,images=experiments(kernel,net,get_rows(False)[1])
    finally:
        kernel.close()
    write_rows(RESULT/'validation.csv',images)
    values=dict(sha=digest(path),cuda_sha=digest(SOURCE),python_sha=digest(Path(__file__)),rounds=9,
                fp32=True,tf32=False,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                source='DIV2K valid 0801, 64 evenly spaced windows per size',pv=pv,network=speed,validation=images)
    atomic_json(RESULT/'report.json',values)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compile-only',action='store_true')
    p.add_argument('--measure',action='store_true')
    args=p.parse_args()
    if args.measure:measure()
    else:validate(args.compile_only)
