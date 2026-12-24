"""Single-variable receptive field probes on development images only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import argparse,time
import torch
from torch.nn import functional as F
import numpy as np
from x4_sub200 import setup,ROOT
from x4_sub200_hybrid import load
from x4_four_eval import tr,reference,stamp
from x4_sub200_quality import groups

@torch.inference_mode()
def study(a):
    setup()
    torch.set_num_threads(a.threads)
    folder=ROOT/'probe'/a.name
    folder.mkdir(parents=True,exist_ok=a.resume)
    model=load(ROOT/a.model)
    net=model.core
    pieces=net.feats
    active=[j+1 for j,b in enumerate(pieces) if hasattr(b.meda,'attn')]
    assert active and all(pieces[j-1].patch_size==16 and getattr(pieces[j-1].meda,'overlap',2)<=1 for j in active)
    inputs=tr.get_rows(False)[1]
    ref=reference()
    ids,ranking=groups()
    assert len(inputs)==len(ref)==len(ids)==100
    assert ids==[r['id'] for r in ref]==[r['id'] for r in inputs]
    rng=np.random.default_rng(374685)
    order=np.stack([rng.permutation(q) for q in ranking.reshape(4,25)]).T.reshape(-1)
    meta=dict(sha=tr.digest(ROOT/a.model),model=a.model,sides=a.sides,
        positions=len(pieces),n=a.n,validation=tr.digest(tr.MAN/'valid_x4.csv'),ids=[ids[j] for j in order],
        top25=[ids[j] for j in ranking[:25]],protocol='One block altered at a time. New windows have stride equal to width. Full-frame CPU FP32 Y-PSNR, shave 4.')
    if len(active)<len(pieces):meta['active']=active
    saved=[]
    if a.resume:
        from x4_four_eval import read
        assert read(folder/'selection.json')==meta
        for row in tr.read_csv(folder/'per_image.csv'):
            idx,j=divmod(len(saved),len(active)*len(a.sides))
            layer,side=divmod(j,len(a.sides))
            assert row['id']==ids[order[idx]] and row['top25']==str(order[idx] in ranking[:25])
            assert int(row['layer'])==active[layer] and int(row['side'])==a.sides[side]
            row.update(layer=active[layer],side=a.sides[side],top25=row['top25']=='True')
            for field in ('gain','ref','baseline','trial'):row[field]=float(row[field])
            saved.append(row)
    else:tr.atomic_json(folder/'selection.json',meta)
    offset,remainder=divmod(len(saved),len(active)*len(a.sides))
    assert not remainder and offset<=a.n
    print(stamp(),'starting at',offset,'of',a.n,flush=True)
    started=time.monotonic()
    for k,i in enumerate(order[offset:a.n],offset+1):
        low,high=tr.get_pair(inputs[i],False)
        x,y=(torch.from_numpy(t.copy()).permute(2,0,1)[None].float() for t in (low,high))
        x=x/255.
        t=net.to_feat(x)
        linear=F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)
        def finish(u):
            raw=linear+net.head(t+u)
            reduced=F.interpolate(raw.clamp(0,1),scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
            correction=(x-reduced).clamp(-.5/255,.5/255)
            return raw+F.interpolate(correction,scale_factor=4,mode='bicubic',align_corners=False)
        def metric(v):
            d=(v.clamp(0,1).mul(255.).round()-y)[:,:,4:-4,4:-4]
            s=(65.481*d[:,0]+128.553*d[:,1]+24.966*d[:,2])/(255.*255.)
            return float(-10*torch.log10(s.square().mean()))
        original=finish(pieces(t))
        if k==offset+1:assert torch.equal(original,model(x))
        score=metric(original)
        u=t
        for l,b in enumerate(pieces):
            if l+1 not in active:
                u=b(u)
                continue
            global_branch=b.cust(u)
            old=b.meda.overlap
            for side in a.sides:
                b.meda.overlap=0
                v=u+b.mid_conv(b.meda(global_branch,side))
                b.meda.overlap=old
                candidate=metric(finish(pieces[l+1:](v)))
                saved.append(dict(id=ids[i],top25=bool(i in ranking[:25]),layer=l+1,side=side,gain=candidate-score,
                    ref=float(ref[i]['psnr']),baseline=score,trial=candidate))
            u=u+b.mid_conv(b.meda(global_branch,b.patch_size))
        if k%4==0 or k==a.n:
            summary=[]
            for l in active:
                for side in a.sides:
                    data=[r for r in saved if r['layer']==l and r['side']==side]
                    gain=float(np.mean([r['gain'] for r in data]))
                    high=float(np.mean([r['gain'] for r in data if r['top25']]))
                    summary.append(dict(n=k,layer=l,side=side,mean=gain,top25=high,score=.65*gain+.35*high,
                        better=sum(r['gain']>0 for r in data)))
            summary.sort(key=lambda v:-v['score'])
            tr.write_rows(folder/'per_image.csv',saved)
            tr.write_rows(folder/'summary.csv',summary)
            print(stamp(),k,'images, seconds',round(time.monotonic()-started,1),'top',
                [(v['layer'],v['side'],round(v['score'],6)) for v in summary[:4]],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--n',type=int,default=100,choices=range(4,101,4))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--sides',type=int,nargs='+',default=[21,24])
    study(p.parse_args())
