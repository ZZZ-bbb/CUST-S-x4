"""Choose where to remove FFNs and LTH, using training data alone.

All candidates at a given budget have the same number of full 3x3
convolutions. Refit each admissible replacement on one training split and
rank joint placements on a disjoint set of source images from DIV2K train.
Neither split overlaps the validation or benchmark inputs.
"""
import argparse,copy,time
from itertools import combinations
from pathlib import Path
from x4_sub200_retarget import paired
from x4_sub200_branches import apply,full_refit
from x4_sub200_fold import H,R3,make
from x4_sub200 import export,ROOT,check,setup
from x4_sub200_hybrid import load,NoFFN
from x4_four_eval import tr,stamp
import torch
from torch import nn

def menu(src,mode):
    ffn=[i for i,x in enumerate(src.spec['branches'],1) if x[1]=='A']
    lth=[i for i in ffn if i not in src.spec['no_lth']]
    def all_forms(tag,f,l,route):
        for local in combinations(ffn,f):
            ff=''.join(map(str,local))
            for short in combinations(lth,l):
                off=''.join(map(str,short))
                yield dict(family=tag,ffn=ff,lth=off,route=route)
    if mode=='seven':
        yield from all_forms('seventwo25',2,2,'11115055')
    else:
        yield from all_forms('fulla3',7,2,'11115555')
        # Keep the final FFN and one other, with four LTH removed.
        for choice in all_forms('fulla2',6,4,'11115555'):
            if '8' not in choice['ffn']:yield choice

def settings(option,i):
    return str(i) in option['ffn'],str(i) in option['lth']

def fit_all(src,low,options,n,reg):
    active=[i for i in range(1,9) if any(any(settings(opt,i)) for opt in options)]
    banks={i:([],[]) for i in active}
    hooks=[]
    for i in active:
        b=src.core.feats[i-1]
        def before(_m,args,idx=i):banks[idx][0].append(args[0].detach().clone())
        def after(_m,args,out,idx=i):banks[idx][1].append(out.detach().clone())
        hooks.append(b.meda.register_forward_pre_hook(before))
        hooks.append(b.mid_conv.register_forward_hook(after))
    try:apply(src.core.encode,low[:n],b=4)
    finally:
        for h in hooks:h.remove()
    fits={}
    for i in active:
        b=src.core.feats[i-1]
        pre,target=map(torch.cat,banks.pop(i))
        assert len(pre)==len(target)==n
        for ff,lth in sorted({settings(opt,i) for opt in options}):
            if not ff and not lth:continue
            m=copy.deepcopy(b.meda)
            if ff:m.ffn=NoFFN();m.norm2=nn.Identity()
            if lth:m.lth=nn.Identity()
            z=apply(lambda v:m(v,b.patch_size),pre,b=4)
            fits[(i,ff,lth)]=full_refit(z,target,b.mid_conv,reg)
        print(stamp(),'fit layer',i,'cumulative',len(fits),flush=True)
    return fits

def run_one(src,options,fits):
    net=make(src,options['ffn'],options['lth'],'',options['route'])
    for i,b in enumerate(net.core.feats,1):
        ff,lth=settings(options,i)
        if ff or lth:b.mid_conv=fits[(i,ff,lth)]
    return net

@torch.no_grad()
def run(a):
    setup()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    key=H if a.mode=='seven' else R3
    src=load(ROOT/key).requires_grad_(False)
    options=list(menu(src,a.mode))
    n=a.fit
    low,high,data=paired(n,a.diagnostic,a.side,a.seed)
    assert len(set(data['source_ids']))==len(low)==n+a.diagnostic
    assert all(1<=x<=800 for x in data['source_ids'])
    out=ROOT/'probe'/a.name
    out.mkdir(exist_ok=a.resume)
    cfg=dict(init=key,source=tr.digest(ROOT/key),sample=data,seed=a.seed,mode=a.mode,
             code=tr.digest(Path(__file__)),regularization=a.reg,cases=options)
    if a.resume:
        from x4_four_eval import read
        assert read(out/'protocol.json')==cfg
    else:tr.atomic_json(out/'protocol.json',cfg)
    print(stamp(),'candidates',len(options),flush=True)
    fits=fit_all(src,low,options,n,a.reg)
    def score(net):
        y=apply(net,low[n:],b=4).clamp(0,1)
        e=(y-high)[...,12:-12,12:-12]
        v=e[:,0]*.299+e[:,1]*.587+e[:,2]*.114
        return -10.*torch.log10(v.square().mean((1,2)))
    base=score(src)
    started=time.monotonic()
    trials=tr.read_csv(out/'trials.csv') if a.resume else []
    for idx,info in enumerate(trials):
        assert all(info[k]==v for k,v in options[idx].items())
        for k in ('n','wins','index'):info[k]=int(info[k])
        for k in ('mean','max','p90','psnr'):info[k]=float(info[k])
    for idx,opt in enumerate(options[len(trials):],len(trials)):
        net=run_one(src,opt,fits)
        psnr=score(net)
        d=base-psnr
        assert d.isfinite().all()
        trials.append(dict(index=idx,**opt,n=check(net),mean=float(d.mean()),max=float(d.max()),
            p90=float(torch.quantile(d,.90)),psnr=float(psnr.mean()),wins=int((d<0).sum())))
        if len(trials)%5==0 or len(trials)==len(options):
            tr.write_rows(out/'trials.csv',trials)
            best=min(trials,key=lambda r:r['mean'])
            print(stamp(),len(trials),'of',len(options),'seconds',round(time.monotonic()-started,1),
                'best',best['ffn'],best['lth'],round(best['mean'],5),flush=True)
    assert len(trials)==len(options)
    winners={}
    for tag in sorted(set(z['family'] for z in trials)):
        cand=sorted((z for z in trials if z['family']==tag),key=lambda r:(r['mean'],r['p90']))
        assert len(set(z['n'] for z in cand))==1
        best=cand[0]
        opt=options[best['index']]
        net=run_one(src,opt,fits)
        folder=ROOT/(a.name+tag)
        folder.mkdir(exist_ok=False)
        config=dict(operation='fold',init=key,source=tr.digest(ROOT/key),spec=net.spec,parameters=check(net),
            sample=data,args=vars(a),placement=opt,selection=a.name,trial_sha=tr.digest(out/'trials.csv'),
            code=tr.digest(Path(__file__)))
        tr.atomic_json(folder/'config.json',config)
        model=folder/'initial.pt'
        export(net,model,source=config['source'],calibration=tr.digest(folder/'config.json'))
        replay=load(model)
        assert all(torch.equal(z,replay.state_dict()[k]) for k,z in net.state_dict().items())
        assert abs(float((base-score(replay)).mean())-best['mean'])<1.e-6
        item=dict(**best,path=str(model.relative_to(ROOT).as_posix()),sha=tr.digest(model),
            source=config['source'],source_train_psnr=float(base.mean()))
        winners[tag]=item
        tr.atomic_json(folder/'check.json',item)
        print(stamp(),'export',tag,best['ffn'],best['lth'],best['mean'],flush=True)
    tr.atomic_json(out/'summary.json',winners)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('mode',choices=['seven','eight'])
    p.add_argument('--fit',type=int,default=144)
    p.add_argument('--diagnostic',type=int,default=40)
    p.add_argument('--side',type=int,default=64)
    p.add_argument('--reg',type=float,default=.002)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=54869)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    assert args.name.isidentifier()
    run(args)
