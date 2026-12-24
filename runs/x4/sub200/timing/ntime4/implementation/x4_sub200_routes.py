"""Share cluster assignments inside an image while reprojecting each layer.

Only the integer sorting indices and the corresponding cluster labels are
reused. Feature maps, projections and attention scores remain layer-specific.
All routing state belongs to a single forward call.
"""
import types
import torch
from torch import nn
from torch.nn import functional as F

def plan(spec):
    keys=spec['routes']
    m=len(spec['layers'])
    assert len(keys)==m and spec['flank']==0 and spec['group']==8
    for j,(idx,branch) in enumerate(zip(keys,spec['branches']),1):
        if branch[0]!='A':
            assert idx==0
            continue
        assert type(idx)==int and 1<=idx<=j and keys[idx-1]==idx
    return keys

def apply_cluster(x,b,path):
    u=x+b.pe(x)
    a=b.attn
    normalized=b.norm1(u)
    batch,c,h,w=normalized.shape
    direct=batch==1 and not torch.is_grad_enabled() and 32<min(h,w) and h*w<10_000_000
    if not direct or path is None:
        grouped,pad_h,pad_w=a.window_group_partition(normalized)
        _,ng,gs,ws,_=grouped.shape
        n=batch*ng
        assert a.flank in (0,16) and gs==ws==64 and c==30
    if path is None:
        with torch.no_grad():
            means=grouped.detach().mean(dim=3)
            affinities=torch.einsum('b g w p c, b g k c -> b g w p k',grouped,means)
            raw=affinities.argmax(-1).reshape(n,4096)
            ids,index=raw.sort(1)
        masks={}
        if direct:
            # Compose the padding, permutation and crop of the cluster indices
            # once. Subsequent layers only visit a pixel in the required order.
            from x4_sub200_fast import layout
            loc,_=layout(h,w,normalized.device)
            src=loc.view(n,4096).gather(1,index).flatten()
            serial=torch.arange(index.numel(),device=index.device).view_as(index)
            back=torch.empty_like(index).scatter_(1,index,serial)
            reverse=a.window_group_reverse(back.reshape(1,n,64,64,1),normalized.shape,(pad_h,pad_w))
            path=masks,ids,src,reverse.flatten()
        else:path=masks,ids,index
    if direct:
        masks,ids,src,reverse=path
        n=ids.shape[0]
        seq=normalized.permute(0,2,3,1).reshape(-1,c).index_select(0,src).view(n,4096,c)
    else:
        masks,ids,index=path
        take=index.unsqueeze(-1).expand(-1,-1,c)
        seq=grouped.reshape(n,4096,c).gather(1,take)
    features=seq[...,:29]
    q,v,g=a.qvg(features).split((29,c,c),-1)
    # Cache a label mask per span, never attention or layer features.
    # The original sort of 4096 elements is shared. Local support can differ.
    extra=a.flank
    span=64+2*extra
    if extra not in masks:
        row=ids.reshape(n,64,64)
        if extra:
            kv_id=F.pad(ids,(extra,extra),value=-1).unfold(1,span,64)
            masks[extra]=row.unsqueeze(-1)!=kv_id.unsqueeze(-2)
        else:masks[extra]=row.unsqueeze(-2)!=row.unsqueeze(-1)
    bad=masks[extra]
    if extra:
        keys=F.pad(features,(0,0,extra,extra)).unfold(1,span,64).transpose(-1,-2)
        values=F.pad(v,(0,0,extra,extra)).unfold(1,span,64).transpose(-1,-2)
    else:
        keys=features.contiguous().reshape(n,64,64,29)
        values=v.contiguous().reshape(n,64,64,c)
    scores=(q.reshape(n,64,64,29)@keys.transpose(-2,-1))*a.scale
    z=scores.masked_fill_(bad,-10000.).softmax(-1)@values
    z=a.proj(z.reshape(n,4096,c)*a.act(g))
    if direct:
        out=z.flatten(0,1).index_select(0,reverse).view(1,h,w,c)
        y=u+out.permute(0,3,1,2)
    else:
        out=torch.empty_like(z).scatter_(1,take,z).reshape(batch,ng,gs,ws,c)
        y=u+a.window_group_reverse(out,normalized.shape,(pad_h,pad_w))
    f=b.ffn(b.norm2(y).flatten(2).transpose(1,2),y.shape[-2:])
    return y+f.transpose(1,2).reshape_as(y),path

def stages(self,x):
    tracks={}
    for j,(b,at) in enumerate(zip(self,self.route_ids),1):
        if at==0:z=b.cust(x)
        else:
            z,path=apply_cluster(x,b.cust,None if j==at else tracks[at])
            if at in self.route_ids[j:]:tracks[at]=path
            else:tracks.pop(at,None)
            del path
        x=b.mid_conv(b.meda(z,b.patch_size))+x
    return x

def install(net):
    net.core.feats.route_ids=plan(net.spec)
    if 'halos' in net.spec:
        halos=net.spec['halos']
        assert len(halos)==len(net.core.feats)
        for block,at,h in zip(net.core.feats,net.core.feats.route_ids,halos):
            assert type(h)==int and h in (0,16)
            if at:block.cust.attn.flank=h
            else:assert h==0
    net.core.feats.forward=types.MethodType(stages,net.core.feats)
    return net
