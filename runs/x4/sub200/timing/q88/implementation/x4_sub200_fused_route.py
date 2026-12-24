"""Single-pass group projection for repeated zero-halo routes, in FP32."""
from functools import lru_cache
from pathlib import Path
import importlib.util
import torch
from x4_sub200_fast import project
from x4_sub200_routes_fast import RoutedFast

SOURCE=Path(__file__).with_name('x4_sub200_route_attn.cu')

@lru_cache(maxsize=4)
def extension(device):
    # Load a private compiler instance so a second model can continue to use
    # the common CUST kernels. No process-wide state or files are changed.
    spec=importlib.util.spec_from_file_location('_route_runtime',SOURCE.with_name('x4_sub200_cuda.py'))
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.SOURCE=SOURCE
    return runtime.Kernels(device)

def apply(code,cu,kind,norm,skip,attn,path):
    ids,rows,where=path
    length=rows.numel()
    n=norm.shape[0]
    assert length%4096==0 and ids.numel()==where.numel()==length
    assert norm.shape==skip.shape==(n,30)
    assert rows.dtype==where.dtype==ids.dtype==torch.int32
    assert attn.qvg.weight.shape==(89,29) and attn.qvg.bias.shape==(89,)
    assert attn.proj.weight.shape==(30,30) and attn.proj.bias.shape==(30,)
    assert norm.dtype==skip.dtype==attn.qvg.weight.dtype==attn.qvg.bias.dtype==attn.proj.weight.dtype==attn.proj.bias.dtype==torch.float32
    head=norm,rows,ids,attn.qvg.weight,attn.qvg.bias
    res=torch.empty_like(skip)
    result=norm.new_empty((n,29))
    if kind=='all':
        code('route_all',256*(length//64),*head,res,attn.proj.weight,attn.proj.bias,skip,where,result)
    else:
        assert kind=='attn'
        y=norm.new_empty((length,30))
        code('route_attn',256*(length//64),*head,y)
        z=project(y,attn.proj)
        cu('cluster_res',32*length,skip,z,where,res,result,length)
    return res,result

class FusedRoutes(RoutedFast):
    def __init__(self,net,exact_assign=False,kind='all'):
        super().__init__(net,exact_assign)
        assert kind in ('all','attn') and self.net.spec['flank']==0
        self.kind=kind
    def routed(self,cu,x,b,h,w,path):
        res=x.new_empty((h*w,30))
        norm=x.new_empty((h*w,30))
        pe=b.pe
        cu('pos_norm',32*h*w,x,pe.weight,pe.bias,b.norm1.norm.weight,b.norm1.norm.bias,res,norm,h,w)
        if path is None:path=self.regroup(cu,norm,h,w)
        skip,f=apply(extension(x.device),cu,self.kind,norm,res,b.attn,path)
        return self.ffn(cu,skip,f,b.ffn,h,w),path
