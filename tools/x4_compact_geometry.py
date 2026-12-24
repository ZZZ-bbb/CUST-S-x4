"""Single pass tests of window overlap, key subsampling and spatial position coupling."""
import argparse
import math
import types
import time
import json
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from x4_compact import OUT, count, setup, PATCHES
from train_x4 import get_rows, write_rows, atomic_json, metrics, digest
from train_x4_compact import PUB,stamp
from x4_compact_probe import projection,read_model
from x4_compact_ablate import get_pairs
from x4_compact_windows import meda_flops,saved_flops,BUDGETS
from cust_windows import divide,reverse


@lru_cache(None)
def keys(p,n,shift,device):
    y,x=np.indices((p,p))
    mask=(x+y+shift)%n!=0
    return torch.tensor(np.flatnonzero(mask),device=device)


def patch_attention(att,x,rate,index):
    n,s,c=x.shape
    p=math.isqrt(s)
    q,k,v=att.qkv(x).chunk(3,-1)
    if rate:
        keep=keys(p,rate,index%rate,x.device)
        k=k.index_select(1,keep)
        v=v.index_select(1,keep)
    pe=att.pe(q.transpose(1,2).reshape(n,c,p,p)).flatten(2).transpose(1,2)
    scores=(q@k.transpose(-1,-2))*att.scale
    y=(scores.softmax(-1)@v+pe)*att.act(att.gate(x))
    return att.proj(y)


def meda_forward(self,x,ps):
    b,c,h,w=x.shape
    stride=ps-self.overlap
    x=self.lth(x)
    def split(z):
        return divide(z,stride,ps)[0].reshape(-1,c,ps*ps).transpose(1,2)
    def merge(z):
        return reverse(z.transpose(1,2).reshape(b,-1,c,ps,ps),x,stride,ps)
    if self.global_pe:
        m=self.attn
        t=self.norm1(x.flatten(2).transpose(1,2))
        q,k,v=m.qkv(t).chunk(3,-1)
        spatial=lambda z:z.transpose(1,2).reshape(b,c,h,w)
        pe=m.pe(spatial(q)).flatten(2).transpose(1,2)
        q,k,v=[split(spatial(a)) for a in (q,k,v)]
        if self.rate:
            keep=keys(ps,self.rate,self.index%self.rate,x.device)
            k=k.index_select(1,keep)
            v=v.index_select(1,keep)
        scores=q@k.transpose(-1,-2)*m.scale
        z=merge(scores.softmax(-1)@v).flatten(2).transpose(1,2)
        x=x.flatten(2).transpose(1,2)+m.proj((z+pe)*m.act(m.gate(t)))
    else:
        z=split(x)
        z=z+patch_attention(self.attn,self.norm1(z),self.rate,self.index)
        x=merge(z).flatten(2).transpose(1,2)
    x=x+self.ffn(self.norm2(x),(h,w))
    return x.transpose(1,2).reshape(b,c,h,w)


def profile(offset,overlap=2,rate=0,global_pe=False,scale=1.):
    return dict(sizes=[p+offset for p in PATCHES],overlap=overlap,rate=rate,global_pe=global_pe,scale=scale)


def modify(core,cfg):
    for j,(layer,p) in enumerate(zip(core.feats,cfg['sizes'])):
        layer.patch_size=p
        m=layer.meda
        m.attn.scale=30**(-.5)*cfg['scale']
        m.global_pe=cfg['global_pe']
        m.overlap=cfg['overlap']
        m.rate=cfg['rate']
        m.index=j
        m.forward=types.MethodType(meda_forward,m)
    return core


def cost(cfg,h,w):
    # Difference vs CUST-Small. Includes the projection costs and spatial convolutions.
    base=sum(meda_flops(h,w,p) for p in PATCHES)+saved_flops(h,w)
    used=0
    ov=cfg['overlap']
    for j,p in enumerate(cfg['sizes']):
        windows=math.ceil((h-ov)/(p-ov))*math.ceil((w-ov)/(p-ov))
        src=len(keys(p,cfg['rate'],j%cfg['rate'],'cpu')) if cfg['rate'] else p*p
        used+=(h*w if cfg['global_pe'] else windows*p*p)*(2*(5*30*30+9*30))
        used+=windows*4*30*src*p*p
    return (used-base)*1e-9


def cases():
    cfg=dict(ref=profile(8),p4=profile(4,scale=.97),p2=profile(2,scale=.95))
    for offset in (4,6,8):
        for overlap in (0,1):
            cfg['p%do%d'%(offset,overlap)]=profile(offset,overlap,scale=.94+.0075*offset)
        cfg['p%dglobal'%offset]=profile(offset,0,global_pe=True,scale=.94+.0075*offset)
    for off,n in [(8,2),(8,3),(6,3),(4,4)]:
        cfg['p%ds%d'%(off,n)]=profile(off,2,n,scale=.93+.0075*off)
    return cfg

@torch.inference_mode()
def main(a):
    setup()
    modes=cases()
    if a.only:modes={k:modes[k] for k in a.only}
    costs={k:{f'{h}x{w}':round(cost(v,h,w),5) for h,w in BUDGETS} for k,v in modes.items()}
    print('Main ops, GFLOPs difference vs reference',flush=True)
    for k,v in costs.items():print(k,list(v.values()),flush=True)
    if a.check:
        net=read_model(a.weight)
        x=torch.randn(1,3,66,95)
        sr=net(x)
        assert torch.equal(sr,modify(net,modes['ref'])(x))
        for k,v in modes.items():
            pred=modify(net,v)(x)
            assert pred.shape==sr.shape and pred.isfinite().all()
        print('CPU pass')
        return
    net=read_model(a.weight).cuda().eval()
    valid=get_rows(False)[1]
    rows=[r for i,r in enumerate(valid) if a.split=='all' or (i%4==0)==(a.split=='screen')]
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    rows_done=[]
    settings=dict(args=vars(a),configs=modes,delta_gflops=costs,sha=digest(OUT/a.weight),ids=[r['id'] for r in rows])
    atomic_json(folder/'config.json',settings)
    start=time.monotonic()
    def status():
        status=dict(stage='complete' if len(rows_done)==len(rows) else 'validating',updated=stamp(),
                    step=len(rows_done),steps=len(rows),config=dict(kind='probe',params=count(net),name=a.name),
                    description='核对窗口重叠、键值抽样和空间位置编码对重建质量及运算量的影响。',valid=[],loss=[],
                    elapsed=time.monotonic()-start)
        atomic_json(folder/'status.json',status)
        atomic_json(PUB,status)
    status()
    for item,(x,y) in zip(rows,get_pairs(rows)):
        row=dict(id=item['id'])
        for k,cfg in modes.items():
            modify(net,cfg)
            pred=projection(net(x),x,.5)
            row[k+'_p'],row[k+'_s']=metrics(y,pred.clamp(0,1).mul(255).round()).tolist()
        rows_done.append(row)
        if len(rows_done)%5==0 or len(rows_done)==len(rows):
            avg={k:float(np.mean([r[k] for r in rows_done])) for k in row if k!='id'}
            print(len(rows_done),round(time.monotonic()-start,1),{k:round(v-avg['ref_p'],5) for k,v in avg.items() if k.endswith('_p')},flush=True)
            atomic_json(folder/'means.json',avg)
            write_rows(folder/'scores.csv',rows_done)
            status()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--weight',default='yctrl01/ema_002200.pt')
    p.add_argument('--split',choices=('screen','hold','all'),default='screen')
    p.add_argument('--only',nargs='+')
    p.add_argument('--check',action='store_true')
    main(p.parse_args())
