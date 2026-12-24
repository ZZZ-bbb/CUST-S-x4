"""Estimate single-layer losses of two-band attention on real training images."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import argparse,time
import torch
from x4_sub200_hybrid import load
from x4_sub200 import setup,ROOT
from x4_sub200_variants import training_only
from x4_sub200_windows import retarget
from x4_four_eval import tr,stamp

@torch.no_grad()
def trial(a):
    setup()
    torch.set_num_threads(a.threads)
    parent=load(ROOT/a.source)
    assert len(parent.core.feats)==8 and parent.spec['windows']==[16]*8
    images,truth,chosen=training_only(a.n,64,'cpu')
    def output(net):return torch.cat([net(t).clamp(0.,1.) for t in images.split(4)])
    def score(out):
        z=(out-truth)[...,12:-12,12:-12]
        d=.299*z[:,0]+.587*z[:,1]+.114*z[:,2]
        return -10*d.square().mean((1,2)).log10()
    directory=ROOT/'probe'/a.name
    directory.mkdir(parents=True,exist_ok=False)
    tr.atomic_json(directory/'selection.json',dict(inputs=chosen,source=a.source,sha=tr.digest(ROOT/a.source),
        protocol='Paired training samples from Flickr2K. Full-range Y. Float RGB. One 16-pixel window type is changed.'))
    start=time.monotonic()
    original=output(parent)
    base=score(original)
    results=[]
    for layer in range(8):
        for kind in ('full','row2','col2') if a.keep else ('row2','col2'):
            parts=list(parent.spec.get('partition',['full']*8)) if a.keep else ['full']*8
            if kind==parts[layer]:continue
            parts[layer]=kind
            model=retarget(parent,None,partition=parts)
            proposed=output(model)
            loss=base-score(proposed)
            item=dict(block=layer+1,kind=kind,mean=float(loss.mean()),median=float(loss.median()),p90=float(loss.quantile(.9)),
                    rms=255.*float((proposed-original).square().mean().sqrt()),n=a.n)
            results.append(item)
            tr.write_rows(directory/'summary.csv',results)
            print(stamp(),layer+1,kind,round(item['mean'],6),round(time.monotonic()-start,1),flush=True)
    minloss=[]
    for j in range(8):
        pair=[r for r in results if r['block']==j+1]
        assert len(pair)==2
        first=min(pair,key=lambda p:p['mean'])
        minloss.append(dict(layer=j+1,choice=first['kind'],mean=float(first['mean']),average=sum(q['mean'] for q in pair)*.5))
    tr.write_rows(directory/'order.csv',sorted(minloss,key=lambda row:row['average']))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('source')
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--keep',action='store_true',help='Retain the current partition of every other layer')
    p.add_argument('--threads',type=int,default=6)
    args=p.parse_args()
    assert args.name.isidentifier()
    trial(args)
