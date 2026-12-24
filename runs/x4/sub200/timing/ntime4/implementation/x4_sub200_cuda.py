"""Runtime compilation of fused FP32 kernels. No compiler plug-in or host C++ build."""
from pathlib import Path
import ctypes as ct
from functools import lru_cache
import sys
import os
import torch

SOURCE=Path(__file__).with_name('x4_sub200.cu')
ptr=ct.c_void_p

def compile_ptx(arch):
    if os.name=='nt':
        folders=[Path(torch.__file__).resolve().parent/'lib']
        if 'CUDA_PATH' in os.environ:folders.insert(0,Path(os.environ['CUDA_PATH'])/'bin')
        libs=[v for d in folders for v in d.glob('nvrtc64_*.dll') if not 'builtins' in v.name]
        if not libs:raise RuntimeError('CUDA Toolkit with NVRTC not found')
        nv=ct.WinDLL(str(libs[0]))
    else:
        candidates=['libnvrtc.so.12','libnvrtc.so.13','libnvrtc.so.11.2','libnvrtc.so']
        nv=None
        for name in candidates:
            try:nv=ct.CDLL(name);break
            except OSError:pass
        if nv is None:raise RuntimeError('CUDA Toolkit with NVRTC not found')
    h=ptr()
    opts=[b'--std=c++14',('--gpu-architecture=compute_'+arch).encode()]
    if nv.nvrtcCreateProgram(ct.byref(h),SOURCE.read_bytes(),SOURCE.name.encode(),0,None,None):
        raise RuntimeError('NVRTC program creation failed')
    try:
        ret=nv.nvrtcCompileProgram(h,len(opts),(ct.c_char_p*len(opts))(*opts))
        size=ct.c_size_t()
        nv.nvrtcGetProgramLogSize(h,ct.byref(size))
        log=ct.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(h,log)
        if ret:raise RuntimeError(log.value.decode(errors='replace'))
        if nv.nvrtcGetPTXSize(h,ct.byref(size)):raise RuntimeError('No PTX')
        ptx=ct.create_string_buffer(size.value)
        if nv.nvrtcGetPTX(h,ptx):raise RuntimeError('PTX export failed')
        return ptx
    finally:nv.nvrtcDestroyProgram(ct.byref(h))

class Kernels:
    def __init__(self,device):
        self.device=device
        with torch.cuda.device(device):
            self.anchor=torch.empty(1,device=device)
            arch=''.join(map(str,torch.cuda.get_device_capability()))
            self.driver=ct.WinDLL('nvcuda.dll') if os.name=='nt' else ct.CDLL('libcuda.so.1')
            self.module=ptr()
            code=compile_ptx(arch)
            self.check(self.driver.cuModuleLoadData(ct.byref(self.module),code))
            self.functions={}
    def check(self,ret):
        if ret:
            msg=ct.c_char_p()
            self.driver.cuGetErrorString(ret,ct.byref(msg))
            raise RuntimeError(f'CUDA {ret} {msg.value}')
    def __call__(self,name,threads,*inputs,block=256):
        if name not in self.functions:
            f=ptr()
            self.check(self.driver.cuModuleGetFunction(ct.byref(f),self.module,name.encode()))
            self.functions[name]=f
        grid=(threads+block-1)//block
        assert grid>0 and threads<2**31
        values=[]
        for v in inputs:
            if type(v)==int:values.append(ct.c_int(v));continue
            assert v.device==self.device and v.is_contiguous() and v.dtype in (torch.float32,torch.int32,torch.int64)
            values.append(ptr(v.data_ptr()))
        args=(ptr*len(values))(*(ct.addressof(v) for v in values))
        stream=ptr(torch.cuda.current_stream(self.device).cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[name],grid,1,1,block,1,1,0,stream,args,None))

@lru_cache(maxsize=4)
def kernels(device):
    return Kernels(device)

if __name__=='__main__':
    print('PTX bytes',len(compile_ptx(sys.argv[1] if len(sys.argv)>1 else '86')))
