"""Allocate the spare parameter budget to selected convolution directions.

Only Flickr2K training crops enter the calibration. For each convolution layer
measure the per-crop gradient wrt a temporary dense 3x3 kernel, then project
out directions accessible by adjusting the existing CP output coefficients.
Use alternating Rayleigh quotients to choose a rank-one input/spatial product.
Zero new mixing columns leave the initial effective kernels unchanged.
"""
import argparse,copy
from pathlib import Path
import torch
from torch import nn
from x4_four_eval import tr,stamp,read
from x4_sub200 import CenterConv,ROOT,check,setup,export
from x4_sub200_hybrid import load,build
from x4_sub200_transition import expanded
from x4_sub200_variants import training_only

NEIGHBORS=[0,1,2,3,5,6,7,8]
D=30*len(NEIGHBORS)
UNIT=30+9+30

def get_directions(cov,current,n):
    # cov[a,x,b,y] indexed by input channel and off-centre tap.
    assert cov.shape==(D,D) and current.shape[1]==D
    candidates=[]
    for _ in range(n):
        q=torch.linalg.qr(current.T,mode='reduced').Q
        project=torch.eye(D,dtype=cov.dtype)-q@q.T
        residual=project@cov@project
        residual=(residual+residual.T)*.5
        _,vec=torch.linalg.eigh(residual)
        c=residual.reshape(30,8,30,8)
        best=None
        for seed in vec[:,-4:].T:
            axis=torch.linalg.svd(seed.reshape(30,8),full_matrices=False).Vh[0]
            previous=-1.
            for k in range(25):
                mat=torch.einsum('axby,x,y->ab',c,axis,axis)
                ch=torch.linalg.eigh(mat).eigenvectors[:,-1]
                mat=torch.einsum('axby,a,b->xy',c,ch,ch)
                val,rot=torch.linalg.eigh(mat)
                axis=rot[:,-1]
                gain=float(val[-1])
                if abs(gain-previous)<1.e-10:break
                previous=gain
            if best is None or gain>best[0]:best=gain,ch,axis
        gain,ch,axis=best
        new=(ch[:,None]*axis).flatten()
        novelty=float(torch.norm(project@new))
        assert gain>0 and .25<novelty<=1.00001
        candidates.append((gain,novelty,ch,axis))
        current=torch.cat([current,new[None]])
    return candidates

def grad_stats(src,images,truth,indices):
    model=copy.deepcopy(src).requires_grad_(False)
    edited=[]
    for i in indices:
        before=model.core.feats[i].mid_conv
        w,b=expanded(before)
        dense=nn.Conv2d(30,30,3,padding=1).requires_grad_(False)
        dense.weight.copy_(w)
        dense.bias.copy_(b)
        dense.weight.requires_grad_(True)
        model.core.feats[i].mid_conv=dense
        edited.append(dense.weight)
    assert sum(p.requires_grad for p in model.parameters())==len(edited)
    results=[torch.zeros(D,D,dtype=torch.float64) for _ in edited]
    for j,(low,high) in enumerate(zip(images,truth)):
        sr=model(low[None])[0]
        d=(sr-high)[:,8:-8,8:-8]
        err=(d[0]*.299+d[1]*.587+d[2]*.114).square().mean()
        loss=(err+.1*d.square().mean()+1.e-7).log()
        g=torch.autograd.grad(loss,edited)
        for item,total in zip(g,results):
            matrix=item.detach().flatten(2)[:,:,NEIGHBORS].flatten(1).double()
            matrix=matrix/torch.linalg.vector_norm(matrix).clamp_min(1.e-12)
            total.addmm_(matrix.T,matrix,alpha=1./len(images))
        if (j+1)%16==0:print(stamp(),'calibration',j+1,flush=True)
    for cov in results:assert abs(float(cov.trace())-1.)<1.e-6
    return results

def verify(path):
    folder=path.parent
    cfg=read(folder/'config.json')
    assert cfg['operation']=='grow' and cfg['calibration']['dataset']=='Flickr2K'
    assert tr.digest(ROOT/cfg['init'])==cfg['source']
    bank=ROOT/'bank1'
    doc=read(bank/'cache.json')
    assert tr.digest(bank/'cache.json')==cfg['calibration']['cache']
    assert tr.digest(bank/'training.csv')==doc['locations']
    assert doc['config']['source']==tr.digest(tr.MAN/'flickr2k_x4_unique.csv')
    rows=tr.read_csv(bank/'training.csv')
    ix=cfg['calibration']['indices']
    assert len(ix)==cfg['calibration']['n']==len(set(ix))
    assert all(rows[i]['dataset']=='Flickr2K' for i in ix)
    raw=torch.load(path,map_location='cpu',weights_only=True)
    assert raw['info']['setup']==tr.digest(folder/'config.json') and raw['info']['source']==cfg['source']
    src=load(ROOT/cfg['init'])
    out=load(path)
    assert src.spec==cfg['before'] and out.spec==cfg['spec']
    assert check(out)==cfg['parameters']==check(src)+sum(cfg['add'])*UNIT<200000
    spec=copy.deepcopy(src.spec)
    dst=out.state_dict()
    assert set(src.state_dict())==set(dst)
    # All old parameters are exact. Every appended output column is zero.
    for key,x in src.state_dict().items():
        y=dst[key]
        if x.shape==y.shape:assert torch.equal(x,y)
        else:
            i=int(key.split('.')[2])
            diff=cfg['add'][i]
            axis=1 if key.endswith('mid_conv.mix.weight') else 0
            assert diff>0 and y.size(axis)==x.size(axis)+diff
            assert torch.equal(y.narrow(axis,0,x.size(axis)),x)
            extra=y.narrow(axis,x.size(axis),diff)
            if axis==1:assert not extra.count_nonzero()
            else:
                assert extra.count_nonzero()>0
                if key.endswith('mid_conv.space.weight'):assert not extra[...,1,1].count_nonzero()
    max_kernel=0.
    for i,inc in enumerate(cfg['add']):
        if inc:
            spec['layers'][i][2]+=inc
            spec['layers'][i][3]+=inc
            a,ab=expanded(src.core.feats[i].mid_conv)
            b,bb=expanded(out.core.feats[i].mid_conv)
            assert torch.equal(ab,bb)
            max_kernel=max(max_kernel,float((a-b).abs().max()))
    assert max_kernel<1.e-5 and spec==out.spec
    return dict(sha=tr.digest(path),source=cfg['source'],parameters=check(out),max_kernel_error=max_kernel,
                old_weights_exact=True,new_mixing_zero=True,calibration=len(ix))

def run(a):
    setup()
    torch.set_num_threads(a.threads)
    torch.manual_seed(88417)
    assert a.name.isidentifier() and (ROOT/a.init).resolve().is_relative_to(ROOT.resolve())
    result=ROOT/a.name
    assert not result.exists() and 4<=a.n<=512 and a.side in (64,80,96)
    src=load(ROOT/a.init)
    assert src.spec['middle']=='center' and src.spec['transient']
    count=(199999-check(src))//UNIT
    positions=[i for i,b in enumerate(src.core.feats) if isinstance(b.mid_conv,CenterConv)]
    assert len(positions)<=count<=4*len(positions)
    x,y,idx=training_only(a.n,a.side,'cpu')
    assert read(ROOT/'bank1'/'cache.json')['sha']==tr.digest(ROOT/'bank1'/'df2k.npy')
    stats=grad_stats(src,x,y,positions)
    capacity={}
    minimum=count//len(positions)
    for i,cov in zip(positions,stats):
        layer=src.core.feats[i].mid_conv
        A=layer.reduce.weight.detach().flatten(1).double()
        W=layer.space.weight.detach().flatten(1)[:,NEIGHBORS].double()
        existing=(A[:,:,None]*W[:,None,:]).flatten(1)
        capacity[i]=get_directions(cov,existing,minimum+1)
    new=copy.deepcopy(src.spec)
    add=[0 for _ in new['layers']]
    order=sorted(positions,key=lambda i:-capacity[i][minimum][0])
    extra=count%len(positions)
    for i in positions:
        add[i]=minimum+int(i in order[:extra])
        new['layers'][i][2]+=add[i]
        new['layers'][i][3]+=add[i]
    out=build(new)
    assert check(out)==check(src)+count*UNIT<200000
    data=out.state_dict()
    for k,v in src.state_dict().items():data[k][tuple(slice(s) for s in v.shape)].copy_(v)
    details=[]
    with torch.no_grad():
        for i in positions:
            layer=out.core.feats[i].mid_conv
            m=layer.reduce.out_channels-add[i]
            A=layer.reduce.weight.flatten(1)
            W=layer.space.weight.flatten(1)
            B=layer.mix.weight.flatten(1)
            B[:,m:].zero_()
            W[m:].zero_()
            a_norm=A[:m].norm(dim=1).median()
            w_norm=W[:m,NEIGHBORS].norm(dim=1).median()
            for j,(gain,novelty,u,v) in enumerate(capacity[i][:add[i]],m):
                A[j].copy_(u.float()*a_norm)
                W[j,NEIGHBORS]=v.float()*w_norm
                details.append(dict(layer=i+1,index=j,energy=gain,independent=novelty))
        before=src(x[:2])
        after=out(x[:2])
        rms=float((before-after).square().mean().sqrt())
        assert rms<.001
    # Verify that at least the initially-zero coefficients receive gradients.
    out.zero_grad(set_to_none=True)
    (out(x[:2])-y[:2]).square().mean().backward()
    for i in positions:
        g=out.core.feats[i].mid_conv.mix.weight.grad.flatten(1)[:,-add[i]:]
        assert g.isfinite().all() and (g.norm(dim=0)>0).all()
    result.mkdir()
    cfg=dict(operation='grow',init=a.init,source=tr.digest(ROOT/a.init),parameters=check(out),
             spec=new,before=src.spec,add=add,code=tr.digest(Path(__file__)),directions=details,
             calibration=dict(dataset='Flickr2K',n=a.n,side=a.side,cache=tr.digest(ROOT/'bank1'/'cache.json'),indices=idx))
    tr.atomic_json(result/'config.json',cfg)
    path=result/'initial.pt'
    export(out,path,setup=tr.digest(result/'config.json'),source=cfg['source'])
    audit=verify(path)
    audit.update(initial_rms=rms,trainable=True)
    tr.atomic_json(result/'check.json',audit)
    print(stamp(),a.name,add,audit,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('init')
    p.add_argument('--n',type=int,default=96)
    p.add_argument('--side',type=int,default=64)
    p.add_argument('--threads',type=int,default=3)
    run(p.parse_args())
