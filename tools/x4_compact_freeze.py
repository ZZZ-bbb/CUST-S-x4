"""Freeze validation-selected settings into an independent, directly loadable checkpoint."""
import argparse
from pathlib import Path
import torch

from train_x4 import digest
from x4_compact import setup, OUT,count,PATCHES
from x4_compact_fast import load_deploy, save_deploy, DEPLOY_SIZE
from x4_compact_probe import apply, fold, projection, read_model
from x4_compact_windows import inverse_temperature


def configure(net,a,bake):
    if getattr(a,'group',None) is not None:
        for b in net.feats:b.cust.attn.group_size=a.group
    if getattr(a,'flank',None) is not None:
        for b in net.feats:b.cust.attn.flank=a.flank
    if a.sizes is None:
        (fold if bake else apply)(net,a.offset,a.meda,a.cust)
    else:
        assert not a.offset
        (fold if bake else apply)(net,0,a.meda,a.cust)
        for b,size,base in zip(net.feats,a.sizes,PATCHES):
            b.patch_size=size
            if a.match_temp:
                ratio=inverse_temperature(size,base)
                if bake:
                    b.meda.attn.qkv.weight[30:60].mul_(ratio)
                else:
                    b.meda.attn.scale*=ratio
    if getattr(a,'relative_temp',1.)!=1:
        for block in net.feats:
            attention=block.meda.attn
            assert hasattr(attention,'extra')
            if bake:attention.qkv.weight[30:30+attention.rank_q].mul_(a.relative_temp)
            else:attention.scale*=a.relative_temp
    return net


@torch.no_grad()
def main(a):
    setup()
    src=OUT/a.source
    dst=OUT/a.output
    assert not dst.exists(), 'Choose an unused output path'
    core=read_model(a.source).eval()
    if hasattr(core.feats[0].meda.attn,'rank_q'):
        assert not a.match_temp and a.meda==1
    meta=dict(source_sha256=digest(src),source=a.source,meda=a.meda,cluster=a.cust,
              match_temperature=a.match_temp,relative_temp=a.relative_temp)
    x=torch.rand(1,3,72,91,dtype=torch.float64)
    # Compare explicit temperature changes with weight-space equivalents.
    explicit=read_model(a.source).double().eval()
    configure(explicit,a,False)
    y=explicit(x)
    equivalent=configure(read_model(a.source).double().eval(),a,True)
    delta=(equivalent(x)-y).abs().max().item()
    assert delta<1e-8
    configure(core,a,True)
    if a.reduction!='none':
        from x4_compact_affine import affine
        affine(core,a.reduction)
        delta=max(delta,(affine(equivalent,a.reduction)(x)-y).abs().max().item())
        assert delta<1e-8
    if a.reuse!='regular':
        from x4_compact_share import sharing
        sharing(core,a.reuse)
        x64=x
        err64=(sharing(equivalent,a.reuse)(x64)-y).abs().max().item()
        assert err64<1e-8
        delta=max(delta,err64)
    save_deploy(core,dst,offset=a.offset,extra=meta,project=a.project,sizes=a.sizes,reuse=a.reuse,
                reduction=a.reduction,group=core.feats[0].cust.attn.group_size)
    loaded=load_deploy(dst)
    x=x.float()
    ref=core(x)
    if a.project:ref=projection(ref,x,.5)
    err=(loaded(x)-ref).abs().max().item()
    assert err==0 and count(loaded)==count(core)<300000
    print('params',count(loaded),'FP64 fold error',delta,'reload diff',err,'sha',digest(dst))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--source',default='v2_init.pt')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--group',type=int,choices=range(7,11))
    p.add_argument('--flank',type=int,choices=range(0,65))
    p.add_argument('--sizes',type=int,nargs=8)
    p.add_argument('--match-temp',action='store_true')
    p.add_argument('--reuse',choices=['regular','reuse','stream'],default='regular')
    p.add_argument('--reduction',choices=['none','all','cluster','local'],default='none')
    p.add_argument('--meda',type=float,default=1.)
    p.add_argument('--relative-temp',type=float,default=1.)
    p.add_argument('--cust',type=float,default=1.)
    p.add_argument('--project',action='store_true')
    args=p.parse_args()
    if args.match_temp and not args.sizes:p.error('--match-temp requires --sizes')
    main(args)
