"""6/7 block CUST with 512 shared FP32 centroids per selected convolution."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from x4_depth_model import build,FORMAT,windows_for,param_count,setup

SIZE=512
BITS=9
ARCHIVE_VERSION=1


def split_parent(core,name):
    parent,which=name.rsplit('.',1) if '.' in name else ('',name)
    return core.get_submodule(parent),which


class SharedConv(nn.Module):
    def __init__(self,conv,centroids,indices):
        super().__init__()
        self.centroids=nn.Parameter(centroids.clone())
        self.bias=conv.bias
        self.shape=tuple(conv.weight.shape)
        self.register_buffer('index',indices.long().contiguous())
        self.stride=conv.stride
        self.padding=conv.padding
        self.dilation=conv.dilation
        self.groups=conv.groups
        assert self.index.numel()==conv.weight.numel() and self.centroids.numel()==SIZE
        assert self.index.min()>=0 and self.index.max()<SIZE
        assert torch.bincount(self.index,minlength=SIZE).min()>0

    @property
    def weight(self):
        return self.centroids.index_select(0,self.index).view(self.shape)

    def forward(self,x):
        return nn.functional.conv2d(x,self.weight,self.bias,self.stride,self.padding,self.dilation,self.groups)


def unpack(pack,n):
    """Signed-free 9-bit indices: N low bytes followed by packed high bits."""
    assert pack.dtype==np.uint8 and pack.ndim==1 and len(pack)==n+(n+7)//8
    high=np.unpackbits(pack[n:],bitorder='little')
    assert not high[n:].any()
    return torch.from_numpy(pack[:n].astype(np.int64)+(high[:n].astype(np.int64)<<8))


def read(path):
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)=={'header','values','indices','names'}
        header=f['header'].tolist()
        assert header[:3]==[ARCHIVE_VERSION,SIZE,BITS]
        keep=header[3:]
        windows_for(keep)
        names=f['names'].tolist()
        assert len(names)==len(set(names))
        values=torch.from_numpy(f['values'])
        assert values.ndim==1 and values.dtype==torch.float32 and torch.isfinite(values).all()
        assert len(values)<=181353
        n=param_count(len(keep))-len(values)+len(names)*SIZE
        ids=unpack(f['indices'],n)
    return keep,names,values,ids


def reconstruct(path,share):
    keep,names,values,ids=read(path)
    net=build(keep)
    spec=[(k,t.shape,t.numel()) for k,t in net.core.state_dict().items()]
    q=v=0
    state={}
    specs={}
    for name,shape,n in spec:
        if name in names:
            assert name.endswith('.weight') and len(shape)==4 and n>SIZE
            codebook=values[v:v+SIZE]
            ix=ids[q:q+n]
            state[name]=codebook.index_select(0,ix).view(shape)
            specs[name]=(codebook,ix)
            q+=n
            v+=SIZE
        else:
            state[name]=values[v:v+n].view(shape)
            v+=n
    assert set(specs)==set(names) and q==len(ids) and v==len(values)
    net.core.load_state_dict(state,strict=True)
    if share:
        for k,(centres,index) in specs.items():
            layer,key=split_parent(net.core,k[:-7])
            original=getattr(layer,key)
            assert isinstance(original,nn.Conv2d)
            setattr(layer,key,SharedConv(original,centres,index))
    expected=len(values) if share else param_count(len(keep))
    assert sum(t.numel() for t in net.parameters())==expected
    assert all(not t.dtype.is_floating_point for t in net.buffers())
    return net.eval()


def load_shared(path,device='cpu'):
    """Fixed integer position maps and independently trainable scalar centroids."""
    return reconstruct(path,True).to(device)


def load_expanded(path,device='cpu'):
    """Decode the maps once for ordinary, dense FP32 inference."""
    return reconstruct(path,False).to(device)


def expand(path,destination):
    keep,names,values,ids=read(path)
    net=load_expanded(path)
    data=dict(format=FORMAT,keep=keep,windows=list(windows_for(keep)),count=param_count(len(keep)),
              params=net.core.state_dict(),info=dict(shared_float_count=len(values),index_count=len(ids),
              index_bits=BITS,centroids_per_layer=SIZE,shared_layers=names))
    assert Path(path).resolve()!=Path(destination).resolve()
    torch.save(data,destination)


if __name__=='__main__':
    import argparse
    from x4_compact import restore
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',nargs='?')
    p.add_argument('destination',nargs='?')
    p.add_argument('--model',default=Path(__file__).with_name('shared.npz'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--expand',help='Export an ordinary dense FP32 checkpoint')
    a=p.parse_args()
    if a.expand:
        if Path(a.expand).exists():raise FileExistsError(a.expand)
        expand(a.model,a.expand)
    else:
        if not (a.source and a.destination):p.error('Specify input and output images or --expand new.pt')
        restore(a.model,a.source,a.destination,a.device,loader=load_expanded)
