"""Compare CUDA implementations, original vs deployed students, and representative GEMMs."""
import argparse
import copy
import time
import numpy as np
import torch
from x4_compact import OUT, setup, from_ema, load, count, compact
from x4_compact_fast import deploy, load_deploy, mode, export
from train_x4 import atomic_json, digest

def bench(fn,inner=5,rounds=7):
    for _ in range(min(inner,5)):fn()
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times=[]
    for _ in range(rounds):
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for i in range(inner):fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)/inner)
    return dict(ms=float(np.median(times)),observations=times,extra_mib=(torch.cuda.max_memory_allocated()-base)/2**20)


@torch.no_grad()
def kernel():
    # Same 30-D projection applied to 10,240 vectors. Split into batches of
    # five or use one ordinary GEMM. This does NOT implement Pathway's circuit.
    w=torch.randn(30,30,device='cuda')
    x=torch.randn(10240,30,device='cuda')
    item_a=lambda: x@w.T
    groups=x.view(-1,5,30)
    ws=w.T[None].expand(len(groups),-1,-1)
    item_b=lambda: torch.bmm(groups,ws).reshape(-1,30)
    maxerr=(item_a()-item_b()).abs().max().item()
    assert maxerr<1e-4
    out={'shape':[10240,30,30],'columns':5,'one_gemm':bench(item_a,200,11),'batch_gemm':bench(item_b,200,11),'max_abs':maxerr}
    # One 64 x 128 attention neighborhood per group, 30 features.
    qry=torch.randn(128,64,30,device='cuda')
    key=torch.randn(128,128,30,device='cuda')
    q,k=[torch.randn(30,30,device='cuda')*.15 for _ in range(2)]
    combined=q.T@k
    f1=lambda:(qry@q.T)@(key@k.T).transpose(1,2)
    f2=lambda:(qry@combined)@key.transpose(1,2)
    out['scores']={'shape':[128,64,128,30],'two_projections':bench(f1,60,11),'combined':bench(f2,60,11),
                   'max_abs':(f1()-f2()).abs().max().item()}
    print('kernel',out['one_gemm']['ms'],out['batch_gemm']['ms'],out['scores']['two_projections']['ms'],out['scores']['combined']['ms'],flush=True)
    return out


@torch.inference_mode()
def attention_kernel():
    """Measure conventional torch.bmm on the actual MEDA shapes. No custom algorithm."""
    result={}
    for side in (20,22,24,26):
        n=side**2
        b=64
        # Rank-16 synthetic data is padded to 30 channels with zeros for an
        # independent implementation check. Timing uses dense, nonzero inputs.
        u=torch.randn(b,n,30,device='cuda')
        v=torch.randn_like(u)
        p=(u@v.transpose(1,2)*30**(-.5)).softmax(-1)
        queries=u[...,:16].contiguous()
        keys=v[...,:16].contiguous()
        pad=torch.nn.functional.pad
        diff_q=(queries@keys.transpose(1,2)-pad(queries,(0,14))@pad(keys,(0,14)).transpose(1,2)).abs().max()
        diff_v=(p@keys-(p@pad(keys,(0,14)))[...,:16]).abs().max()
        assert max(diff_q.item(),diff_v.item())<1e-4
        trial=dict(side=side,n=n,batch=b,max_q_error=diff_q.item(),max_v_error=diff_v.item())
        for r in [30,24,16]:
            q=u[...,:r].contiguous()
            k=v[...,:r].contiguous()
            trial[str(r)]=dict(qk=bench(lambda:q@k.transpose(-1,-2),8,9),
                               pv=bench(lambda:p@k,8,9),
                               attention=bench(lambda:((q@k.transpose(-1,-2))*30**(-.5)).softmax(-1)@k,5,9))
        result[str(side)]=trial
        print('MEDA',n,{r:[round(trial[str(r)][op]['ms'],4) for op in ['qk','pv','attention']] for r in [30,24,16]},flush=True)
    return result


@torch.no_grad()
def check():
    orig=from_ema().double()
    reduced=deploy(compact(copy.deepcopy(orig)))
    report=[]
    for shape in [(1,3,51,64),(1,3,97,85)]:
        x=torch.rand(*shape,dtype=torch.float64)
        a=orig(x)
        for style in ['packed','local','sdpa']:
            b=mode(reduced,style)(x)
            err=(a-b).abs().max().item()
            assert err<1e-8
            report.append(dict(shape=shape,style=style,max_error=err))
    return report


@torch.inference_mode()
def latency(models,shapes,rounds):
    result={}
    for h,w in shapes:
        image=torch.rand(1,3,h,w,device='cuda')
        for m in models.values():m(image)
        torch.cuda.synchronize()
        data={k:[] for k in models}
        rng=np.random.default_rng(2304)
        for _ in range(rounds):
            for name in rng.permutation(list(models.keys())):
                model=models[name]
                data[name].append(bench(lambda:model(image),inner=3 if h<256 else 2,rounds=1))
        stats={}
        for key,values in data.items():
            times=[v['ms'] for v in values]
            stats[key]=dict(ms=float(np.median(times)),observations=times,extra_mib=max(v['extra_mib'] for v in values))
        result[str(h)+'x'+str(w)]=stats
        print('latency',h,w,{k:round(r['ms'],3) for k,r in stats.items()},flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model')
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--out',default='speed.json')
    a=p.parse_args()
    setup()
    measured=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),tf32=False,dtype='fp32',batch=1,rounds=a.rounds)
    measured['fp64']=check()
    measured['kernel']=kernel()
    measured['attention_kernel']=attention_kernel()
    models={'EMA':from_ema().cuda()}
    if a.model:
        models['deploy']=load_deploy(OUT/a.model,'cuda')
        measured['sha']=digest(OUT/a.model)
        sizes=[(64,64),(180,320),(192,320),(240,320),(270,480),(320,480),(360,640)]
    else:
        models['direct']=load(OUT/'converted.pt','cuda')
        for kind in ['packed','local','sdpa']:
            models[kind]=deploy(load(OUT/'converted.pt'),kind).cuda()
        models['larger']=deploy(load(OUT/'converted.pt'),'sdpa',8).cuda()
        sizes=[(64,64),(192,320),(320,480)]
    measured['params']={k:count(v) for k,v in models.items()}
    measured['network']=latency(models,sizes,a.rounds)
    atomic_json(OUT/a.out,measured)
