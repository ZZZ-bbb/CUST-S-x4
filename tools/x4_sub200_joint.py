"""CUDA projections for CUST groups with zero or sixteen extra keys per side.
The identical operator supports both the original eight-block network (halo 16)
and the student (halo 0). Only integer grouping metadata can be reused within
a forward pass. No model-dependent activations or weights are cached.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import torch

SOURCE=Path(__file__).with_name('x4_sub200_joint.cu')

@lru_cache(maxsize=8)
def extension(device,filename=SOURCE):
    spec=importlib.util.spec_from_file_location('_joint_runtime',SOURCE.with_name('x4_sub200_cuda.py'))
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.SOURCE=filename
    return runtime.Kernels(device)

def feed_forward(cu,skip,z,layer,h,w):
    """Project one group of 64 positions at a time, including activation and bias."""
    from x4_sub200_fast import tiled
    n=h*w
    a,b=layer.fc1,layer.fc2
    c=a.out_features
    assert c in (48,60) and z.shape==(n,29) and skip.shape==(n,30)
    assert a.weight.shape==(c,29) and a.bias.shape==(c,)
    assert b.weight.shape==(30,c) and b.bias.shape==(30,)
    assert z.dtype==skip.dtype==a.weight.dtype==a.bias.dtype==b.weight.dtype==b.bias.dtype==torch.float32
    ff=extension(z.device,SOURCE.with_name('x4_sub200_ffn.cu'))
    threads=256*((n+63)//64)
    y=z.new_empty((n,c))
    ff('lift_'+str(c)+'_64',threads,z,a.weight,a.bias,y,n)
    u=tiled(cu,y,layer.dwconv.depthwise_conv,h,w,5)
    out=torch.empty_like(skip)
    ff('reduce_'+str(c)+'_64',threads,u,b.weight,b.bias,skip,out,n)
    return out

def regroup(cu,norm,h,w,exact):
    from x4_sub200_fast import layout
    loc,inv=layout(h,w,norm.device)
    length=loc.numel()
    if exact:
        grouped=norm.index_select(0,loc).view(-1,4096,30)
        means=grouped.view(-1,64,64,30).mean(2)
    else:
        grouped=norm.new_empty((length//4096,4096,30))
        means=norm.new_empty((length//4096,64,30))
        cu('regroup',256*(length//64),norm,loc,grouped,means,length)
    scores=torch.bmm(grouped,means.transpose(1,2))
    if exact:
        labels=scores.argmax(-1)
        ids,index=labels.sort(1)
        ids=ids.int()
    else:
        labels=scores.new_empty(scores.shape[:2],dtype=torch.int32)
        cu('argmax64',32*length,scores,labels,length)
        ids,index=labels.sort(1)
    rows=loc.view(-1,4096).gather(1,index).flatten()
    where=inv.view(-1,4096).gather(1,index).flatten()
    return ids,rows,where

def apply(norm,res,attn,path):
    ids,rows,where=path
    length=rows.numel()
    n=norm.shape[0]
    assert attn.flank in (0,16) and length%4096==0 and ids.numel()==where.numel()==length
    assert norm.shape==res.shape==(n,30) and attn.scale==30**(-.5)
    assert rows.dtype==where.dtype==ids.dtype==torch.int32
    assert attn.qvg.weight.shape==(89,29) and attn.qvg.bias.shape==(89,)
    assert attn.proj.weight.shape==(30,30) and attn.proj.bias.shape==(30,)
    assert norm.dtype==res.dtype==attn.qvg.weight.dtype==attn.qvg.bias.dtype==attn.proj.weight.dtype==attn.proj.bias.dtype==torch.float32
    code=extension(norm.device)
    out=torch.empty_like(res)
    result=norm.new_empty((n,29))
    code('cluster'+str(attn.flank),256*(length//64),norm,rows,ids,attn.qvg.weight,attn.qvg.bias,
        out,attn.proj.weight,attn.proj.bias,res,where,result)
    return out,result

def block(cu,x,b,h,w,path,exact=False):
    res=x.new_empty((h*w,30))
    norm=x.new_empty((h*w,30))
    pe=b.pe
    cu('pos_norm',32*h*w,x,pe.weight,pe.bias,b.norm1.norm.weight,b.norm1.norm.bias,res,norm,h,w)
    if path is None:path=regroup(cu,norm,h,w,exact)
    else:assert b.attn.flank in (0,16)
    skip,f=apply(norm,res,b.attn,path)
    return skip,f,path

def windows(cu,qkv,y,length,size):
    assert qkv.dtype==y.dtype==torch.float32
    assert length%size==0 and qkv.numel()==3*length*24 and y.numel()==length*24
    if size==128 or size==256:
        fn='special_128_16_128' if size==128 else 'special_256_8_128'
        extension(qkv.device)(fn,length//64*256,qkv,y,length)
    else:
        cu('win64',(length//size)*((size+63)//64)*256,qkv,y,length,size)
