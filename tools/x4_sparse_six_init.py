"""Pure CPU one-shot structured-budget, unstructured coefficient pruning.

No training or image files are used. Fixed synthetic inputs estimate the local
second moment of each eligible layer. For each output row use the inverse
regularized activation covariance diagonal to rank coefficients; compensate
remaining weights in closed form. No gradients or optimizer steps during pruning.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F
from x4_depth_model import DEPTH_ROOT,load_depth,setup
from x4_sparse_six import (ROOT,DENSE,PARAMS,PRUNED,MASK_BYTES,from_dense,check_sparse,
                           load_sparse,export_sparse,export_dense,expand_sparse,read_sparse)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fraction(k):
    # Prune no biases, normalization, image input/output, gates, Q/K/V,
    # low-rank bases or adaptive local correction layers. Prefer redundancy
    # in pixel-shuffle reconstruction and depthwise spatial kernels.
    if k=='upconv1.weight':return .385
    if k=='upconv2.weight':return .405
    if k.endswith('.mid_conv.weight'):return .265
    if k.endswith('.ffn.fc1.weight'):return .210
    if k.endswith('.ffn.fc2.weight'):return .220
    if k.endswith('.ffn.dwconv.depthwise_conv.weight'):return .370
    if k.endswith('.attn.proj.weight'):return .190
    if k.endswith('.pe.weight'):return .350
    return 0.


def targets(params):
    raw={k:fraction(k)*p.numel() for k,p in params.items() if fraction(k)}
    factor=PRUNED/sum(raw.values())
    counts={k:int(factor*x) for k,x in raw.items()}
    rest=PRUNED-sum(counts.values())
    for k in sorted(raw,key=lambda k:factor*raw[k]-counts[k],reverse=True)[:rest]:
        counts[k]+=1
    assert sum(counts.values())==PRUNED
    return counts


def synthetic(seed=1997):
    g=torch.Generator().manual_seed(seed)
    x=torch.linspace(-1,1,64)[None,None,None,:]
    y=x.transpose(-1,-2)
    def random(size,channels=1):
        f=torch.randn((8,channels,size,size),generator=g)
        return F.interpolate(f,size=(64,64),mode='bicubic',align_corners=False)
    structure=random(3)*.12+random(7)*.08+random(16)*.05+random(48)*.03
    edges=(random(4)>0).float()-.5
    texture=(x*torch.arange(1,9).view(8,1,1,1)*4+9*y).sin()
    return (.5+structure+edges*.18+texture*.08+random(3,3)*.08+random(64,3)*.008).clamp(0,1)


@torch.no_grad()
def moments(model,counts):
    stats={}
    gen=torch.Generator().manual_seed(3107)
    def hook(k):
        def collect(layer,inputs):
            x=inputs[0]
            w=layer.weight
            if w.ndim==2:
                v=x[...,:w.shape[1]].reshape(-1,w.shape[1])
                v=v[torch.randint(len(v),(1024,),generator=gen)][None]
            else:
                assert layer.groups in (1,len(w)) and layer.stride==(1,1)
                p=layer.padding[0]
                b,c,h,s=x.shape
                side=layer.kernel_size[0]
                idx=torch.randint(h*s,(b,512),generator=gen)
                tile=F.pad(x,(p,p,p,p)).unfold(2,side,1).unfold(3,side,1)
                view=tile.permute(0,2,3,1,4,5)
                v=view[torch.arange(b)[:,None],idx//s,idx%s]
                v=v.reshape(b*512,layer.groups,-1).transpose(0,1)
            v=v.double()
            a=v.sum(1)
            b=v.transpose(1,2)@v
            if k not in stats:stats[k]=[a,b,v.shape[1]]
            else:
                stats[k][0].add_(a)
                stats[k][1].add_(b)
                stats[k][2]+=v.shape[1]
        return collect
    handles=[]
    try:
        for k in counts:
            mod=model.core.get_submodule(k.rsplit('.',1)[0])
            handles.append(mod.register_forward_pre_hook(hook(k)))
        for x in synthetic().split(2):
            out=model(x)
            assert out.isfinite().all()
    finally:
        for h in handles:h.remove()
    assert set(stats)==set(counts),set(counts)-set(stats)
    return stats


@torch.no_grad()
def prune(layer,amount,stat,damping=.025):
    raw=layer.weight
    w=raw.flatten(1).double()
    m,h,n=stat
    mean=m/n
    h=h/n
    if layer.bias is not None:
        assert layer.bias.shape==(len(w),)
        h=h-mean[:,:,None]*mean[:,None,:]
    diag=h.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-10)
    h=h+torch.eye(h.shape[-1],dtype=h.dtype)[None]*diag[:,None,None]*damping
    inv=torch.cholesky_inverse(torch.linalg.cholesky(h))
    damage=w.square()/inv.diagonal(dim1=1,dim2=2).clamp_min(1.e-20)
    assert damage.shape==w.shape
    # Prevent pruning entire channels, even for low-energy rows.
    cap=min(w.size(1)-1,max(1,int((1.55*amount/len(w))+.99)))
    order=damage.argsort(dim=1,stable=True)
    damage.scatter_(1,order[:,cap:],float('inf'))
    idx=damage.reshape(-1).argsort(stable=True)[:amount]
    assert damage.reshape(-1)[idx].isfinite().all()
    live=torch.ones_like(w,dtype=torch.bool)
    live.reshape(-1)[idx]=False
    assert live.any(1).all()
    new=w.clone()
    new[~live]=0
    for j in range(len(w)):
        row=live[j]
        if bool(row.all()):continue
        matrix=h[j%len(h)]
        kept=matrix[row]
        rhs=kept[:,~row]@w[j,~row]
        delta=torch.linalg.solve(kept[:,row],rhs)
        scale=(1.5*w[j,~row].norm()/delta.norm().clamp_min(1.e-20)).clamp(max=1.)
        new[j,row]+=delta*scale
    if layer.bias is not None:
        shift=((w-new)*mean).sum(1).float()
        layer.bias.add_(shift)
    raw.copy_(new.float().reshape_as(raw))
    assert raw.isfinite().all() and int((raw==0).sum())==amount
    return live.reshape_as(raw)


@torch.no_grad()
def initialize(source,tag):
    started=time.monotonic()
    source=source.resolve()
    assert source.is_relative_to(DEPTH_ROOT.resolve())
    root=ROOT
    root.mkdir(exist_ok=True,parents=True)
    base=sha(source)
    obj=torch.load(source,map_location='cpu',weights_only=True)
    keep=obj['keep']
    net=load_depth(source)
    assert len(keep)==6 and sum(p.numel() for p in net.parameters())==DENSE
    params=dict(net.core.named_parameters())
    counts=targets(params)
    print('Pruning',len(counts),'of',len(params),'tensors',flush=True)
    stats=moments(net,counts)
    masks={k:torch.ones_like(t,dtype=torch.bool) for k,t in params.items()}
    results=[]
    for k,amount in counts.items():
        mod=net.core.get_submodule(k.rsplit('.',1)[0])
        masks[k]=prune(mod,amount,stats[k])
        results.append(dict(name=k,removed=amount,size=params[k].numel(),rate=amount/params[k].numel()))
    sparse=from_dense(net,keep,masks)
    assert all(t.requires_grad for t in sparse.parameters())
    f=root/('init_'+tag+'.pt')
    g=root/('dense_'+tag+'.pt')
    export_sparse(sparse,f,source_sha=base,initialization='activation_second_moment',synthetic_seed=1997)
    expand_sparse(f,g)
    archive=read_sparse(f)
    assert archive['nonzero']==PARAMS
    assert sha(source)==base
    idx=sum(t.numel() for t in sparse.buffers())
    report=dict(source=source.relative_to(DEPTH_ROOT).as_posix(),source_sha=base,keep=keep,
                dense_positions=DENSE,removed=PRUNED,params=PARAMS,nonzero=archive['nonzero'],
                support_sha=archive['mask_sha'],mask_bytes=MASK_BYTES,active_index_count=idx,
                runtime_index_bytes=idx*8,value_bytes=PARAMS*4,
                init=f.name,init_sha=sha(f),init_bytes=f.stat().st_size,dense=g.name,dense_sha=sha(g),
                pruned_layers=results,seconds=round(time.monotonic()-started,3),
                protocol='Heuristic family budgets. Per coefficient squared weight over the matching diagonal of the inverse damped activation second moment; for biased layers centered moments. Closed-form residual correction on fixed support. Eight synthetic 64x64 probes only. All original block windows retained. Deployment can materialize standard dense weights.')
    (root/('init_'+tag+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Initialized',f,archive['nonzero'],'mask bytes',MASK_BYTES,'seconds',report['seconds'],flush=True)
    return f,g,report


def check(f,g,report):
    test=ROOT/'checks'
    test.mkdir(exist_ok=True)
    model=load_sparse(f).train()
    dense=load_depth(g).train()
    check_sparse(model)
    x=synthetic(7431)[:2]
    target=F.interpolate(x,scale_factor=4.,mode='bicubic',align_corners=False)
    # Compare outputs AND every retained gradient with its coordinate in a
    # standalone dense model. No optimizer or weight update is performed.
    sr=model(x)
    (sr-target).square().mean().backward()
    out=dense(x)
    (out-target).square().mean().backward()
    assert torch.equal(sr,out),float((sr-out).abs().max())
    grads=0
    count=0
    for name,t in dense.core.named_parameters():
        layer,key=name.rsplit('.',1)
        mod=model.core.get_submodule(layer)
        expected=t.grad
        if hasattr(mod,'parametrizations') and key in mod.parametrizations:
            par=mod.parametrizations[key]
            live=par.original
            expected=t.grad.reshape(-1).index_select(0,par[0].index)
        else:live=getattr(mod,key)
        assert live.grad is not None and live.grad.isfinite().all(),name
        assert torch.equal(live.grad,expected),name
        count+=live.grad.numel()
        grads+=int(torch.count_nonzero(live.grad))
    assert count==PARAMS and grads>.95*count
    b=test/'roundtrip.pt'
    p=test/'expanded.pt'
    export_sparse(model,b,roundtrip=True)
    export_dense(model,p,roundtrip=True)
    reloaded=load_sparse(b)
    with torch.no_grad():
        assert torch.equal(reloaded(x),sr)
        assert torch.equal(load_depth(p)(x),out)
    assert reloaded.sparse_mask_sha==model.sparse_mask_sha
    saved=read_sparse(f)
    other=read_sparse(b)
    for key in ('values','mask'):assert torch.equal(saved[key],other[key])
    checks=dict(sparse_dense_exact=True,all_gradients_exact=True,finite_gradients=count,
                nonzero_gradients=grads,exact_sparse_reload=True,exact_expanded_reload=True,
                input_shape=list(x.shape),source_sha=report['source_sha'],weights_updated=False)
    f.with_suffix('.check.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print('Synthetic check',checks,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='six01/ema_011000.pt')
    p.add_argument('--tag',default='011000')
    args=p.parse_args()
    assert args.tag.isalnum()
    setup()
    torch.set_num_interop_threads(1)
    check(*initialize(DEPTH_ROOT/args.source,args.tag))
