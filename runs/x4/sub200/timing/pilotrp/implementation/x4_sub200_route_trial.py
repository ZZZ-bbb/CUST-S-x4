"""Train-only diagnostics for sharing the discrete routing between CUST layers."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
import argparse,copy,time
from pathlib import Path
import torch
from x4_four_eval import tr,stamp
from x4_sub200 import setup,check,ROOT
from x4_sub200_hybrid import load
from x4_sub200_routes import install,plan
from x4_sub200_variants import training_only

def variants(active):
    def route(nodes):
        return [max(k for k in nodes if k<=i) if i in active else 0 for i in range(1,9)]
    yield 'separate',route(active)
    for idx in active[1:]:
        yield 'skip'+str(idx),route([k for k in active if k!=idx])
    for n in (2,3,4,7,8):
        if n<=len(active):yield 'group'+str(n),route(active[::n])
    for nodes in ([1,2,4,7],[1,3,5,8],[1,2,3,8],[1,2,5],[1,3,7],[1,4,7],[1,2],[1,3],[1,4]):
        if all(k in active for k in nodes):yield 'retain'+''.join(map(str,nodes)),route(nodes)

def trials(a):
    setup()
    torch.set_num_threads(a.threads)
    net=load(ROOT/a.model)
    assert len(net.core.feats)==8 and net.spec['flank']==0
    active=[i for i,b in enumerate(net.core.feats,1) if hasattr(b.cust,'attn')]
    x,gt,sample=training_only(a.n,64,'cpu')
    def rgb(m,x):return torch.cat([m(t) for t in x.split(3)])
    def score(pred):
        err=(pred.clamp(0,1)-gt)[...,12:-12,12:-12]
        return -10*torch.log10((.299*err[:,0]+.587*err[:,1]+.114*err[:,2]).square().mean((1,2)))
    folder=ROOT/'probe'/a.name
    folder.mkdir(parents=True,exist_ok=False)
    tr.atomic_json(folder/'selection.json',dict(samples=sample,weights=a.model,sha=tr.digest(ROOT/a.model),
        code=tr.digest(Path(__file__).with_name('x4_sub200_routes.py')),description='Flickr2K training only, 64 LR pixels, 12 HR boundary omitted, floating RGB, full-range luminance.'))
    with torch.no_grad():
        begin=time.monotonic()
        ref=rgb(net,x)
        base=score(ref)
        table=[]
        for name,pattern in variants(active):
            m=copy.deepcopy(net)
            m.spec['routes']=pattern
            install(m)
            assert check(m)==check(net)<200000
            y=rgb(m,x)
            if name=='separate':torch.testing.assert_close(y,ref,atol=1.e-6,rtol=1.e-6)
            gain=score(y)-base
            row=dict(name=name,routing=''.join(map(str,pattern)),reused=len(active)-len(set(pattern)-{0}),
                     mean=float(gain.mean()),median=float(gain.median()),p10=float(gain.quantile(.1)),
                     improved=int((gain>0).sum()),n=len(sample),rms=float((y-ref).square().mean().sqrt()))
            table.append(row)
            tr.write_rows(folder/'summary.csv',table)
            print(stamp(),name,row['routing'],round(row['mean'],5),round(time.monotonic()-begin,1),flush=True)
    for pattern in (table[0]['routing'],table[-1]['routing']):
        net.spec['routes']=list(map(int,pattern))
        install(net).train().requires_grad_(True)
        net.zero_grad(set_to_none=True)
        err=net(x[:2])-gt[:2]
        err.abs().mean().backward()
        assert all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters())
    print('forward and backward passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--n',type=int,default=48)
    p.add_argument('--threads',type=int,default=3)
    trials(p.parse_args())
