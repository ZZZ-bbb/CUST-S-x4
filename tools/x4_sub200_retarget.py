"""Transfer the fitted 8-level model into a network with asymmetric branches, on CPU."""
from x4_sub200_branches import full_refit,expanded,apply,setup,tr,teacher,stamp,ROOT,count
import argparse,time,copy
import numpy as np
import torch
from torch import nn
from x4_sub200 import export,CenterConv
from x4_sub200_hybrid import build,load
from x4_sub200_head import bank

def resized(src,actions,dense,dropped,windows,overlap,flank,no_window_ffn=()):
    spec=copy.deepcopy(src.spec)
    n=len(src.core.feats)
    assert len(actions)==n and len(src.spec['windows'])==n
    assert len(set(dense))==len(dense) and all(1<=t<=n for t in dense)
    spec['branches']=actions
    spec['windows']=[windows[t%len(windows)] for t in range(n)]
    spec['overlap']=[overlap[t%len(overlap)] for t in range(n)]
    spec['flank']=flank
    spec['no_lth']=sorted(set(dropped)|set(spec.get('no_lth',[])))
    if no_window_ffn:
        assert set(no_window_ffn)<=set(dense)
        spec['no_window_ffn']=sorted(set(no_window_ffn))
    for i in dense:
        spec['layers'][i-1][2:]=[30,30]
    net=build(spec).requires_grad_(False)
    before=src.state_dict()
    after=net.state_dict()
    for key,val in after.items():
        if key in before:
            val.copy_(before[key])
        else:
            assert key.split('.')[3]=='mid_conv' and int(key.split('.')[2])+1 in dense
    for i in dense:
        old=src.core.feats[i-1].mid_conv
        layer=net.core.feats[i-1].mid_conv
        layer.weight.copy_(expanded(old).reshape_as(layer.weight))
        layer.bias.copy_(old.center.bias if isinstance(old,CenterConv) else old.bias)
    return net

def paired(n,check,side,seed):
    # Take only one patch per source image, with disjoint images for the diagnostics.
    raw,cfg=bank()
    rng=np.random.default_rng(seed)
    groups={}
    for i,entry in enumerate(cfg['positions']):groups.setdefault(int(entry[1]),[]).append(i)
    ids=rng.choice(sorted(groups),n+check,replace=False)
    loc=[int(rng.choice(groups[t])) for t in ids]
    start=(96-side)//2
    imgs=torch.tensor(raw[loc,start:start+side,start:start+side,:]).float()/255.
    lr=imgs[...,:3].permute(0,3,1,2).contiguous()
    hr=imgs[n:,:,:,3:].reshape(check,side,side,4,4,3).permute(0,5,1,3,2,4).reshape(check,3,side*4,side*4)
    return lr,hr,dict(bank=cfg['sha'],patches=loc,source_ids=ids.tolist(),diagnostic=check,fit=n,side=side)

@torch.no_grad()
def run(a, *, run_dir=None):
    setup()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    folder=ROOT/a.name if run_dir is None else run_dir
    assert folder.resolve().is_relative_to(ROOT.resolve())
    assert a.name.isidentifier()
    folder.mkdir(exist_ok=False)
    start=time.monotonic()
    src=load(ROOT/a.source).requires_grad_(False)
    modes=a.actions.split(',')
    student=resized(src,modes,a.dense,a.no_lth,a.windows,a.overlap,a.flank,a.no_window_ffn)
    if a.transient:student.spec['transient']=True
    n=a.fit
    print(stamp(),'CPU retarget',count(student),student.spec,flush=True)
    assert count(student)<200000
    lr,hr,sample=paired(n,a.check,a.side,a.seed)
    cfg=dict(args=vars(a),source=tr.digest(ROOT/a.source),init=a.source,parameters=count(student),spec=student.spec,sample=sample)
    tr.atomic_json(folder/'config.json',cfg)
    z=apply(src.core.to_feat,lr)
    u=z
    rows=[]
    for i,(old,new) in enumerate(zip(src.core.feats,student.core.feats),1):
        goal=apply(old,z)
        if i in a.dense:
            x=z[:n]
            y=goal[:n]-x
            if a.mix>0 and i>1:
                ref=apply(old,u[:n])
                y=torch.cat([y,(goal[:n]*a.mix+ref*(1-a.mix))-u[:n]])
                x=torch.cat([x,u[:n]])
            hidden=apply(lambda t:new.meda(new.cust(t),new.patch_size),x)
            new.mid_conv=full_refit(hidden,y,old.mid_conv,a.penalty)
            del x,y,hidden
        def distance(pred):
            return float(((pred-goal[n:]).square().mean()/goal[n:].square().mean()).sqrt())
        one=apply(new,z[n:])
        u=apply(new,u)
        row=dict(layer=i,mode=modes[i-1],params=count(new),direct=distance(one),combined=distance(u[n:]),seconds=round(time.monotonic()-start,1))
        rows.append(row)
        tr.atomic_json(folder/'blocks.json',rows)
        print(stamp(),row,flush=True)
        z=goal
    dest=folder/'initial.pt'
    export(student,dest,source=cfg['source'],calibration=tr.digest(folder/'config.json'))
    replay=load(dest)
    assert torch.equal(student(lr[:2]),replay(lr[:2]))
    def quality(m):
        error=(apply(m,lr[n:]).clamp(0,1)-hr)[...,12:-12,12:-12]
        y=.299*error[:,0]+.587*error[:,1]+.114*error[:,2]
        return -10*y.square().mean((1,2)).log10()
    ref=quality(teacher('cpu'))
    original=quality(src)
    actual=quality(replay)
    out=dict(loss=float((ref-actual).mean()),change=float((original-actual).mean()),reference=float(ref.mean()),
        before=float(original.mean()),after=float(actual.mean()),n=a.check,params=count(replay),sha=tr.digest(dest),
        source=cfg['source'],dataset='DIV2K training patches only, diagnostics disjoint from calibration')
    tr.atomic_json(folder/'train_check.json',out)
    print(stamp(),out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('source')
    p.add_argument('--actions',required=True)
    p.add_argument('--transient',action='store_true')
    p.add_argument('--dense',type=int,nargs='+',default=[])
    p.add_argument('--no-lth',type=int,nargs='+',default=[])
    p.add_argument('--no-window-ffn',type=int,nargs='+',default=[])
    p.add_argument('--windows',type=int,nargs='+',default=[16])
    p.add_argument('--overlap',type=int,nargs='+',default=[1,0])
    p.add_argument('--flank',type=int,default=0)
    p.add_argument('--fit',type=int,default=112)
    p.add_argument('--check',type=int,default=48)
    p.add_argument('--seed',type=int,default=73534)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--side',type=int,default=64)
    p.add_argument('--penalty',type=float,default=.002)
    p.add_argument('--mix',type=float,default=.40)
    run(p.parse_args())
