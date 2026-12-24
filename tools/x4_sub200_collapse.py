"""Fit one seven-block network from a stronger eight-block checkpoint on training data.

In each proposed pair, keep the first importance grouping and both attentions,
then regress ONE trainable dense 3x3 convolution on the sum of both residuals.
All remaining dense convolutions are counted in full, even when they originate
from CP kernels. Each separate layer sees its actual input in the reference
trajectory with the shared integer labels installed. Nothing from validation
or the five benchmarks is involved in this CPU search.
"""
import argparse,copy,time
from itertools import combinations
from pathlib import Path
from x4_sub200_retarget import paired
from x4_sub200_branches import full_refit,apply
from x4_sub200 import ROOT,export,check,setup
from x4_sub200_hybrid import build,load,NoFFN
from x4_sub200_windows import retarget
from x4_four_eval import tr,stamp,read
import torch
from torch import nn

ARCH='r4t/ema_018000.pt'
ROUTES='11111177'

def positions(skip):
    assert 2<=skip<=6
    return [i for i in range(1,9) if i!=skip]

def count_cases(before):
    assert before.spec['branches']==['AA']*8
    assert before.spec['no_lth']==[4,7,8]
    assert not before.spec.get('no_window_ffn')
    for skip in range(2,7):
        order=positions(skip)
        lth=[i for i in order if i not in before.spec['no_lth']]
        for name,ffcount,keep in [('a',0,2),('b',1,4),('c',1,2),('d',2,4)]:
            for ff in combinations(order,ffcount):
                for excluded in combinations(lth,len(lth)-keep):
                    yield dict(kind=name,skip=skip,ffn=''.join(map(str,ff)),removed=''.join(map(str,excluded)))

def option(opt,layer):
    # Original layer indices are retained in the search log.
    return int(opt['skip'])==layer+1,str(layer) in opt['ffn'],str(layer) in opt['removed']

def fit(src,cases,inputs,lam):
    pre={i:[] for i in range(1,9)}
    res={i:[] for i in range(1,9)}
    hooks=[]
    for j,b in enumerate(src.core.feats,1):
        def before(_m,args,idx=j):pre[idx].append(args[0].detach().clone())
        def after(_m,args,out,idx=j):res[idx].append(out.detach().clone())
        hooks.append(b.meda.register_forward_pre_hook(before))
        hooks.append(b.mid_conv.register_forward_hook(after))
    try:apply(src.core.encode,inputs,b=4)
    finally:
        for h in hooks:h.remove()
    fits={}
    for j,b in enumerate(src.core.feats,1):
        acts=torch.cat(pre.pop(j))
        target=torch.cat(res.pop(j))
        assert len(acts)==len(target)==len(inputs)
        modes=sorted({option(o,j) for o in cases if j!=o['skip']})
        for ff,removed in sorted({m[1:] for m in modes}):
            branch=copy.deepcopy(b.meda)
            if ff:
                branch.ffn=NoFFN()
                branch.norm2=nn.Identity()
            if removed:
                assert check(branch.lth)>0
                branch.lth=nn.Identity()
            local=apply(lambda u:branch(u,b.patch_size),acts,b=4)
            for merge in (False,True):
                if (merge,ff,removed) not in modes:continue
                k=(j,merge,ff,removed)
                if not merge and not ff and not removed:
                    # Retain exactly the source convolution when possible.
                    from x4_sub200_transition import expanded
                    weight,bias=expanded(b.mid_conv)
                    layer=nn.Conv2d(30,30,3,padding=1)
                    layer.weight.copy_(weight)
                    layer.bias.copy_(bias)
                    fits[k]=layer.eval().requires_grad_(False)
                else:
                    goal=target if not merge else target+torch.cat(res[j+1])
                    fits[k]=full_refit(local,goal,b.mid_conv,lam)
        print(stamp(),'fitted',j,'choices',len(fits),flush=True)
    return fits

def compact(src,opt,fits):
    order=positions(opt['skip'])
    spec=copy.deepcopy(src.spec)
    spec['layers']=[[48,48,30,30] for _ in order]
    for name in ['windows','overlap','partition','branches']:
        spec[name]=[spec[name][i-1] for i in order]
    spec['routes']=[order.index(src.spec['routes'][i-1])+1 for i in order]
    assert spec['routes']==[1,1,1,1,1,6,6]
    spec['no_window_ffn']=[p for p,i in enumerate(order,1) if str(i) in opt['ffn']]
    spec['no_lth']=[p for p,i in enumerate(order,1) if i in src.spec['no_lth'] or str(i) in opt['removed']]
    result=build(spec).requires_grad_(False)
    result.core.to_feat.load_state_dict(src.core.to_feat.state_dict())
    result.core.head.load_state_dict(src.core.head.state_dict())
    for b,j in zip(result.core.feats,order):
        old=src.core.feats[j-1]
        b.cust.load_state_dict(old.cust.state_dict())
        state=old.meda.state_dict()
        b.meda.load_state_dict({k:state[k] for k in b.meda.state_dict()})
        b.mid_conv.load_state_dict(fits[(j,*option(opt,j))].state_dict())
    assert check(result)=={'a':199575,'b':198735,'c':195465,'d':194625}[opt['kind']]
    return result

@torch.no_grad()
def run(a):
    setup()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    raw=load(ROOT/ARCH)
    source=retarget(raw,None,routes=ROUTES).requires_grad_(False)
    assert not source.spec.get('halos')
    cases=list(count_cases(source))
    low,high,data=paired(a.fit,a.diagnostic,64,a.seed)
    assert len(set(data['source_ids']))==len(low)==a.fit+a.diagnostic
    assert all(1<=v<=800 for v in data['source_ids'])
    base=ROOT/'probe'/a.name
    base.mkdir(exist_ok=a.resume)
    cfg=dict(source=tr.digest(ROOT/ARCH),init=ARCH,sample=data,lam=a.lam,seed=a.seed,code=tr.digest(Path(__file__)),
             routes=ROUTES,cases=cases,side=64,diagnostic=a.diagnostic)
    if a.resume:assert read(base/'protocol.json')==cfg
    else:tr.atomic_json(base/'protocol.json',cfg)
    print(stamp(),len(cases),'cases',flush=True)
    fits=fit(source,cases,low[:a.fit],a.lam)
    test=low[a.fit:]
    def score(net):
        output=apply(net,test,b=4).clamp(0,1)
        d=(output-high)[...,12:-12,12:-12]
        y=d[:,0]*.299+d[:,1]*.587+d[:,2]*.114
        return -10.*y.square().mean((1,2)).log10()
    baseline=score(source)
    trials=tr.read_csv(base/'trials.csv') if a.resume else []
    for i,row in enumerate(trials):
        for key in ['skip','n','wins','index']:row[key]=int(row[key])
        for key in ['mean','p90','max','psnr']:row[key]=float(row[key])
        assert row['index']==i and all(row[k]==v for k,v in cases[i].items())
    start=time.monotonic()
    for i,opt in enumerate(cases[len(trials):],len(trials)):
        model=compact(source,opt,fits)
        score_i=score(model)
        loss=baseline-score_i
        assert loss.isfinite().all()
        trials.append(dict(index=i,**opt,n=check(model),mean=float(loss.mean()),p90=float(loss.quantile(.9)),
            max=float(loss.max()),wins=int((loss<0).sum()),psnr=float(score_i.mean())))
        if (i+1)%6==0 or i==len(cases)-1:
            tr.write_rows(base/'trials.csv',trials)
            best=min(trials,key=lambda r:r['mean'])
            print(stamp(),len(trials),'of',len(cases),round(time.monotonic()-start,1),'s',
                best['kind'],best['skip'],best['ffn'],best['removed'],round(best['mean'],5),flush=True)
    result={}
    for family in sorted(set(r['kind'] for r in trials)):
        block=[r for r in trials if r['kind']==family]
        assert block and len({r['n'] for r in block})==1
        win=min(block,key=lambda v:(v['mean'],v['p90']))
        choice=cases[win['index']]
        model=compact(source,choice,fits)
        folder=ROOT/(a.name+family)
        folder.mkdir(exist_ok=a.resume)
        meta=dict(operation='collapse',init=ARCH,source=cfg['source'],parameters=check(model),spec=model.spec,
            source_routes=ROUTES,order=positions(choice['skip']),placement=choice,sample=data,selection=a.name,
            trial_sha=tr.digest(base/'trials.csv'),code=cfg['code'],lam=a.lam)
        path=folder/'initial.pt'
        if not path.exists():
            tr.atomic_json(folder/'config.json',meta)
            export(model,path,source=cfg['source'],calibration=tr.digest(folder/'config.json'))
        assert read(folder/'config.json')==meta
        loaded=load(path)
        assert all(torch.equal(t,loaded.state_dict()[k]) for k,t in model.state_dict().items())
        assert abs(float((baseline-score(loaded)).mean())-win['mean'])<1.e-6
        record=dict(**win,source=cfg['source'],sha=tr.digest(path),path=path.relative_to(ROOT).as_posix(),
                    train_reference=float(baseline.mean()))
        result[family]=record
        tr.atomic_json(folder/'check.json',record)
        print(stamp(),'selected',family,choice,win['mean'],flush=True)
    tr.atomic_json(base/'summary.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--fit',type=int,default=144)
    p.add_argument('--diagnostic',type=int,default=40)
    p.add_argument('--seed',type=int,default=54869)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--lam',type=float,default=.002)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    assert a.name.isidentifier()
    run(a)
