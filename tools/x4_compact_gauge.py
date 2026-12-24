"""Reduce redundant coordinates of low-rank MEDA attention ahead of deployment."""
import argparse
import copy
from pathlib import Path
import math
import torch
from x4_compact import OUT, setup, count, PATCHES
from x4_compact_fast import load_deploy, save_deploy, FactorAttention,ranks_of
from x4_compact_basis import BasisAttention,basis_size
from x4_compact_spectrum import read,compress
from train_x4 import digest,atomic_json


def pivot(m):
    rest=m.clone()
    chosen=[]
    for _ in range(m.shape[0]):
        j=int(rest.square().sum(0).argmax())
        assert j not in chosen
        chosen.append(j)
        u=rest[:,j]/rest[:,j].norm()
        rest-=u[:,None]*(u@rest)[None]
    return chosen+[i for i in range(30) if i not in chosen]


def joint_pivot(t,d,starts=16):
    """Select r common coordinates with stable interpolation on both sides.
    Swapping a selected and an unselected column multiplies an absolute minor
    determinant by the corresponding absolute interpolation coefficient.
    """
    r=t.shape[0]
    assert t.shape==d.T.shape==(r,30)
    rng=torch.Generator().manual_seed(2304+r)
    seeds=[pivot(t),pivot(d.T)]+[torch.randperm(30,generator=rng).tolist() for _ in range(starts)]
    best=float('inf')
    for order in seeds:
        for _ in range(38):
            i,j=order[:r],order[r:]
            u=torch.linalg.solve(t[:,i],t[:,j])
            v=torch.linalg.solve(d[i].T,d[j].T)
            # Prefer modest coefficients even if another minor has slightly larger volume.
            loss=max(u.abs().max(),v.abs().max()).item()+.03*(u.norm()+v.norm()).item()
            if loss<best:
                best=loss
                chosen=order.copy()
            ratios=(u*v).abs()
            if ratios.max()<=1+1e-8:break
            x,y=divmod(int(ratios.argmax()),30-r)
            order[x],order[y+r]=order[y+r],order[x]
    assert math.isfinite(best)
    return chosen


@torch.no_grad()
def reduce_layer(base,order=None):
    assert isinstance(base,FactorAttention)
    r=base.rank_q
    assert r==base.rank_v<30
    h,a,b,v=base.qkv.weight.double().cpu().split([30,r,r,r])
    d=base.expand.weight.double().cpu()
    # Express the low-rank queries through the 30 channels already needed by PE.
    t=torch.linalg.solve(h.T,a.T).T
    if order is None:order=joint_pivot(t,d)
    i,j=order[:r],order[r:]
    ct=t[:,i]
    cd=d[i]
    eq=torch.linalg.solve(ct,t[:,j])
    ev=torch.linalg.solve(cd.T,d[j].T).T
    knew=ct.T@b
    vnew=cd@v
    result=BasisAttention(copy.deepcopy(base),r)
    result.qkv.weight.copy_(torch.cat((h[order],knew,vnew)))
    result.extra.weight.copy_(eq)
    result.expand.weight.copy_(ev)
    # Channel order is entirely folded into existing coefficients. No lookup at inference.
    for old,new in [(base.pe,result.pe),(base.gate,result.gate)]:
        new.weight.copy_(old.weight[order])
        new.bias.copy_(old.bias[order])
    result.proj.weight.copy_(base.proj.weight[:,order])
    merged=(h[i]+eq@h[j]).T@knew
    back=torch.cat((vnew,ev@vnew))
    assert torch.allclose(merged,a.T@b,atol=1e-8,rtol=1e-8)
    assert torch.allclose(back,(d@v)[order],atol=1e-8,rtol=1e-8)
    info=dict(rank=r,order=order,peak_q=float(eq.abs().max()),peak_v=float(ev.abs().max()),
              cond_q=float(torch.linalg.cond(ct)),cond_v=float(torch.linalg.cond(cd)),
              qk_error=float((merged-a.T@b).abs().max()),v_error=float((back-(d@v)[order]).abs().max()))
    return result,info


@torch.no_grad()
def reduce_net(net,orders=None):
    reports=[]
    ranks=ranks_of(net)
    for j,b in enumerate(net.feats):
        b.meda.attn,info=reduce_layer(b.meda.attn,None if orders is None else orders[j])
        reports.append(info)
    assert count(net)==basis_size(ranks)
    return net.eval(),reports


@torch.no_grad()
def prepare(a):
    setup()
    path=OUT/a.output
    assert not path.exists()
    if a.source:
        initial=load_deploy(OUT/a.source)
        ranks=ranks_of(initial)
        assert ranks and all(q==v for q,v in ranks)
        stats_sha=None
        src=a.source
    else:
        model,stats,meta=read(a.calibration)
        plan=a.ranks or [a.rank]*8
        ranks=[[r,r] for r in plan]
        assert all(1<=r<30 for r in plan)
        initial=compress(model.double(),stats,ranks).eval()
        stats_sha=meta['stats_sha']
        src=meta['args']['weight']
    for b,p in zip(initial.feats,PATCHES):
        b.patch_size=p+a.offset
        if a.multiplier!=1.:
            r=b.meda.attn.rank_q
            b.meda.attn.qkv.weight[30+r:30+2*r].mul_(a.multiplier)
    initial.double()
    core,records=reduce_net(copy.deepcopy(initial))
    checks=[]
    for h,w in [(80,80),(62,99)]:
        x=torch.rand(1,3,h,w,dtype=torch.float64)
        err=float((initial(x)-core(x)).abs().max())
        assert err<1e-8,err
        checks.append(dict(shape=list(x.shape),max_error=err))
    # Original 30-D positional weight, key projection and value projection share a single GEMM.
    info=dict(source=src,source_sha256=digest(OUT/src),calibration=a.calibration if not a.source else None,
              stats=stats_sha,multiplier=a.multiplier)
    save_deploy(core.float(),path,offset=a.offset,extra=info)
    restored=load_deploy(path)
    assert count(restored)==count(core)==sum(t.numel() for t in restored.state_dict().values())<300000
    assert not list(restored.buffers())
    assert torch.equal(restored(x.float()),core(x.float()))
    report=dict(args=vars(a),sha=digest(path),before=count(initial),after=count(core),layers=records,fp64=checks)
    atomic_json(path.with_suffix('.json'),report)
    print('Verified',count(initial),'to',count(core),'fp64',max(t['max_error'] for t in checks),
          'max coefficient',max(max(t['peak_q'],t['peak_v']) for t in records),digest(path),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--calibration',default='spec02')
    p.add_argument('--source',default=None)
    p.add_argument('--rank',default=20,type=int)
    p.add_argument('--ranks',nargs=8,type=int)
    p.add_argument('--offset',default=8,type=int)
    p.add_argument('--multiplier',default=1.,type=float)
    prepare(p.parse_args())
