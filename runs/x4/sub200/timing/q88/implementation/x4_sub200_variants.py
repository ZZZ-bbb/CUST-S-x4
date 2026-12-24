"""Change spatial windows without changing the active parameter count. Development uses training pairs only."""
import argparse
from pathlib import Path
import time
import copy
import torch
import numpy as np
from x4_sub200 import ROOT,load,export,build,setup,check
from x4_four_eval import teacher,read,tr,SHA,stamp

DIALS={
 'original':(16,[]),
 'f8':(8,[]),
 'f0':(0,[]),
 'w18':(0,[16,18,18,20]),
 'w16':(0,[14,16,16,18]),
 'w14':(0,[12,14,14,16]),
 'w13':(0,[12,12,14,14]),
 'w12':(0,[12]),
 'w11':(0,[10,12,12,10]),
 'w10':(0,[10]),
 'w8':(0,[8]),
 'w16flat':(0,[16]),
 'w14flat':(0,[14]),
 'w12end':(0,[12,12,12,12,12,14,16,16]),
 'w11alt':(0,[11,11,12,12]),
 'grid16':(0,[16]),
 'grid18':(0,[18,16]),
 'grid15':(0,[16,15,16,16,15,16,16]),
 'grid12':(0,[12]),
 'grid14':(0,[14,16]),
 'tight16':(0,[16]),
 'tight18':(0,[16,18,16,16]),
 'f16':(16,[]),
 'even18':(0,[18]),
 'even20':(0,[20]),
 'mix20':(0,[16,20]),
 'mix20r':(0,[20,16]),
 'grid20':(0,[20]),
 'wide':(0,[20,22,24,26,24,26]),
 'wide16':(16,[20,22,24,26,24,26]),
}

def variant(net,dial):
    spec=copy.deepcopy(net.spec)
    d,w=DIALS[dial]
    if dial=='original':return net
    if w:spec['windows']=[w[i%len(w)] for i in range(len(spec['windows']))]
    spec['flank']=d
    if dial.startswith('grid'):spec['overlap']=[0]*len(spec['layers'])
    if dial.startswith('tight'):spec['overlap']=[1]*len(spec['layers'])
    m=build(spec)
    m.load_state_dict(net.state_dict())
    assert check(m)==check(net)
    return m.to(next(net.parameters()).device)

def publish_model(name,key,dial):
    setup()
    source=ROOT/key
    net=variant(load(source),dial)
    assert name.isidentifier()
    folder=ROOT/name
    folder.mkdir(exist_ok=True)
    dest=folder/'initial.pt'
    cfg=dict(name=name,source=key,sha=tr.digest(source),dial=dial,spec=net.spec,params=check(net))
    if dest.exists():
        assert read(folder/'variant.json')==cfg
    else:
        export(net,dest,variant=dial,init_sha=cfg['sha'])
        tr.atomic_json(folder/'variant.json',cfg)
    print(name,net.spec,check(net),tr.digest(dest))

def training_only(n,side,device):
    folder=ROOT/'bank1'
    pairs=tr.read_csv(folder/'training.csv')
    cfg=read(folder/'cache.json')
    assert tr.digest(folder/'training.csv')==cfg['locations']
    x=np.load(folder/'df2k.npy',mmap_mode='c')
    scores=np.array([float(q['score']) for q in pairs])
    idx=np.flatnonzero((np.arange(len(pairs))>=4*800)&(scores>np.quantile(scores,.75)))
    gen=np.random.default_rng(25418)
    idx=gen.choice(idx,n,replace=False)
    assert all(pairs[i]['dataset']=='Flickr2K' for i in idx)
    y=(96-side)//2
    selected=x[idx,y:y+side,y:y+side]
    batch=torch.tensor(selected,device=device).float().div_(255.)
    low=batch[...,:3].permute(0,3,1,2).contiguous()
    high=batch[...,3:].reshape(n,side,side,4,4,3).permute(0,5,1,3,2,4).reshape(n,3,side*4,side*4)
    return low,high,idx.tolist()

@torch.no_grad()
def during_training(a):
    setup()
    torch.set_num_threads(a.threads)
    x,gt,idx=training_only(a.n,a.side,a.device)
    def f(net):
        sr=torch.cat([net(t) for t in x.split(4 if a.device=='cuda' else 2)]).clamp(0,1)
        d=(sr-gt)[...,12:-12,12:-12]
        return -10*torch.log10((d[:,0]*.299+d[:,1]*.587+d[:,2]*.114).square().mean((1,2)))
    base=f(teacher(a.device))
    out=ROOT/(a.name+'.csv')
    tr.atomic_json(ROOT/(a.name+'_tiles.json'),dict(idx=idx,teacher=SHA,side=a.side,models={k:tr.digest(ROOT/k) for k in a.models},labels=a.dials))
    observed=[]
    for key in a.models:
        net=load(ROOT/key,a.device)
        original=f(net)
        start=time.monotonic()
        for dial in a.dials:
            model=variant(net,dial)
            score=f(model) if dial!='original' else original
            delta=score-original
            row=dict(model=key,tag=dial,loss=float((base-score).mean()),change=float(delta.mean()),parent=float(base.mean()),score=float(score.mean()),n=a.n,
                rms=float(delta.square().mean().sqrt()),seconds=round(time.monotonic()-start,1))
            observed.append(row)
            tr.write_rows(out,observed)
            print(stamp(),key,dial,round(row['loss'],5),round(row['change'],5),row['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--save',choices=DIALS)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--threads',default=4,type=int)
    p.add_argument('--side',default=96,type=int)
    p.add_argument('--n',default=32,type=int)
    p.add_argument('--dials',nargs='+',default=list(DIALS),choices=DIALS)
    a=p.parse_args()
    if a.save:
        assert len(a.models)==1
        publish_model(a.name,a.models[0],a.save)
    else:during_training(a)
