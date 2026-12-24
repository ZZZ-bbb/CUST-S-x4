"""Trainable six-block CUST with an immutable, explicitly stored sparsity pattern.

Every retained weight/bias is an independent scalar. Pruned entries have no
optimizer state and are identically zero for every forward pass. This format
reduces learned coefficients, not the number of dense arithmetic positions.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from x4_depth_model import build, windows_for, load_depth, FORMAT as DENSE_FORMAT, setup

ROOT=Path(__file__).resolve().parents[1]/'runs/x4/sparse_six'
VERSION='cust-six-sparse-x4-v1'
DENSE=238683
PARAMS=181353
PRUNED=DENSE-PARAMS
MASK_BYTES=(DENSE+7)//8


class FixedScatter(nn.Module):
    """One persistent trainable vector, one runtime-only index for its entries."""
    def __init__(self,mask):
        super().__init__()
        self.shape=tuple(mask.shape)
        self.size=mask.numel()
        ix=torch.nonzero(mask.flatten(),as_tuple=False).flatten().contiguous()
        assert 0<ix.numel()<self.size
        self.register_buffer('index',ix,persistent=False)

    def forward(self,v):
        return v.new_zeros(self.size).scatter(0,self.index,v).view(self.shape)

    def right_inverse(self,weight):
        return weight.reshape(-1).index_select(0,self.index)


def layout(core):
    return [(name,tuple(p.shape),p.numel()) for name,p in core.named_parameters()]


def pack_mask(bits):
    assert bits.numel()==DENSE and bits.dtype==torch.bool
    assert int(bits.sum())==PARAMS
    packed=np.packbits(bits.detach().cpu().reshape(-1).numpy(),bitorder='little')
    assert packed.size==MASK_BYTES
    return torch.from_numpy(packed)


def unpack_mask(mask):
    assert mask.dtype==torch.uint8 and mask.shape==(MASK_BYTES,)
    bits=np.unpackbits(mask.detach().cpu().numpy(),bitorder='little')
    assert not bits[DENSE:].any() and int(bits.sum())==PARAMS
    return torch.from_numpy(bits[:DENSE].astype(np.bool_))


def mask_id(mask):
    return hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest()


def check_sparse(net):
    assert len(net.core.feats)==6 and tuple(q.patch_size for q in net.core.feats)==windows_for(net.sparse_keep)
    assert sum(p.numel() for p in net.parameters())==PARAMS
    assert sum(p.numel() for p in net.state_dict().values())==PARAMS
    assert sum(n for _,_,n in net.sparse_layout)==DENSE
    assert all(b.dtype==torch.int64 for b in net.buffers())


def attach(net,bits):
    """Convert a standard load_depth model to fixed-support parameters, on CPU."""
    spec=layout(net.core)
    assert sum(n for _,_,n in spec)==DENSE and bits.numel()==DENSE
    assert bits.dtype==torch.bool and int(bits.sum())==PARAMS
    assert bits.device.type=='cpu' and all(t.device.type=='cpu' for t in net.parameters())
    net.sparse_layout=spec
    pos=0
    for name,shape,n in spec:
        active=bits[pos:pos+n].reshape(shape)
        pos+=n
        if bool(active.all()):continue
        layer,which=name.rsplit('.',1)
        module=net.core.get_submodule(layer)
        parametrize.register_parametrization(module,which,FixedScatter(active),unsafe=True)
    net.sparse_mask_sha=mask_id(pack_mask(bits))
    check_sparse(net)
    return net


@torch.no_grad()
def from_dense(net,keep,masks):
    """Use ordered masks keyed by the original core state_dict parameter names."""
    spec=layout(net.core)
    assert set(masks)=={name for name,_,_ in spec}
    assert all(tuple(masks[name].shape)==shape for name,shape,_ in spec)
    bits=torch.cat([masks[name].flatten() for name,_,_ in spec])
    net.sparse_keep=tuple(keep)
    return attach(net,bits)


@torch.no_grad()
def parts(net):
    check_sparse(net)
    values=[]
    masks=[]
    for name,shape,n in net.sparse_layout:
        layer,which=name.rsplit('.',1)
        module=net.core.get_submodule(layer)
        if parametrize.is_parametrized(module,which):
            p=module.parametrizations[which]
            assert len(p)==1 and isinstance(p[0],FixedScatter)
            live=p.original
            bits=torch.zeros(n,device=live.device,dtype=torch.bool)
            bits.index_fill_(0,p[0].index,True)
        else:
            live=getattr(module,which)
            assert tuple(live.shape)==shape
            bits=torch.ones(n,device=live.device,dtype=torch.bool)
        values.append(live.detach().reshape(-1))
        masks.append(bits)
    values=torch.cat(values).to(device='cpu',dtype=torch.float32)
    mask=pack_mask(torch.cat(masks))
    assert mask_id(mask)==net.sparse_mask_sha
    assert values.numel()==PARAMS and torch.isfinite(values).all()
    return values,mask


def write(path,obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+'.partial')
    torch.save(obj,temp)
    temp.replace(path)


def export_sparse(net,path,**metadata):
    """Save only the actual FP32 values and one packed global bit mask."""
    values,mask=parts(net)
    keep=list(net.sparse_keep)
    info=json.loads(json.dumps(metadata,allow_nan=False))
    write(path,dict(format=VERSION,keep=keep,windows=list(windows_for(keep)),
                    count=PARAMS,dense_positions=DENSE,mask_sha=net.sparse_mask_sha,
                    nonzero=int(torch.count_nonzero(values)),values=values,mask=mask,info=info))


def read_sparse(path):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert obj['format']==VERSION and obj['count']==PARAMS and obj['dense_positions']==DENSE
    assert len(obj['keep'])==6 and tuple(obj['windows'])==windows_for(obj['keep'])
    assert obj['mask_sha']==mask_id(obj['mask'])
    v=obj['values']
    assert v.shape==(PARAMS,) and v.dtype==torch.float32 and torch.isfinite(v).all()
    assert int(torch.count_nonzero(v))==obj['nonzero']
    return obj


def dense_state(net,values,mask):
    bits=unpack_mask(mask)
    all_weights=torch.zeros(DENSE,dtype=torch.float32)
    all_weights[bits]=values
    state={}
    pos=0
    for name,shape,n in layout(net.core):
        state[name]=all_weights[pos:pos+n].reshape(shape)
        pos+=n
    assert pos==DENSE
    return state,bits


def load_sparse(path,device='cpu'):
    """Load a fixed-mask network. Call .train() to fine-tune its 181,353 values."""
    obj=read_sparse(path)
    net=build(obj['keep'])
    state,bits=dense_state(net,obj['values'],obj['mask'])
    net.core.load_state_dict(state,strict=True)
    net.sparse_keep=tuple(obj['keep'])
    net=attach(net,bits)
    assert net.sparse_mask_sha==obj['mask_sha']
    return net.to(device).eval()


def load_expanded(path,device='cpu'):
    """Load a sparse archive directly into six dense stages for deployment."""
    obj=read_sparse(path)
    net=build(obj['keep'])
    state,_=dense_state(net,obj['values'],obj['mask'])
    net.core.load_state_dict(state,strict=True)
    return net.to(device).eval()


def save_expanded(values,mask,keep,path,metadata):
    state,_=dense_state(build(keep),values,mask)
    info=json.loads(json.dumps(metadata,allow_nan=False))
    info.update(mask_sha=mask_id(mask),retained=PARAMS,pruned=PRUNED,mask_bytes=MASK_BYTES,
                nonzero=int(torch.count_nonzero(values)))
    write(path,dict(format=DENSE_FORMAT,keep=list(keep),windows=list(windows_for(keep)),
                    params=state,count=DENSE,info=info))


def export_dense(net,path,**metadata):
    """Materialize 238,683 entries including 57,330 zeros for load_depth."""
    values,mask=parts(net)
    save_expanded(values,mask,net.sparse_keep,path,metadata)


def expand_sparse(source,destination):
    assert Path(source).resolve()!=Path(destination).resolve()
    obj=read_sparse(source)
    save_expanded(obj['values'],obj['mask'],obj['keep'],destination,obj['info'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('destination')
    a=p.parse_args()
    expand_sparse(a.source,a.destination)
    print('Expanded',a.destination,PARAMS,'coefficients',DENSE,'positions',MASK_BYTES,'mask bytes')
