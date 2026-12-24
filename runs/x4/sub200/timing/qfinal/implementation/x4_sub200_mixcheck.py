"""Exercise focused DF2K crops and direct SST output supervision together on CPU."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse
import numpy as np
import torch
from x4_sub200 import ROOT,setup
from x4_sub200_focus import FocusStream
from x4_sub200_secondary import Mixed
from x4_four_eval import tr,read,stamp

def bytes_hwc(t):
    return t.permute(0,2,3,1).mul(255.).round().byte().numpy()

def score(pred,hr):
    # Same luminance definition for the two extra targets. This is a
    # diagnostic of training signals only, not a benchmark score.
    y=hr.astype(np.float32)@np.array([.299,.587,.114],np.float32)
    e=pred.astype(np.float32)-y
    return -10*np.log10(max(1e-10,np.mean(e[8:-8,8:-8]**2)/255.**2))

def verify(a):
    setup()
    torch.set_num_threads(2)
    tr.PATCH=64
    tr.BATCH=8
    folder=ROOT/'probe'/a.name
    folder.mkdir(parents=True,exist_ok=True)
    n=a.steps
    def open_source(offset):
        stream=FocusStream(a.focus,'mentor',a.seed,.48,n+8,offset,capacity=42,device='cpu')
        mix=Mixed(stream,ROOT/a.bank,a.rate)
        return stream,mix
    stream,mix=open_source(0)
    p=tr.PATCH
    rows=[]
    snapshots=[]
    for i in range(n):
        current=stream.sample(None)
        if i>=n-3:snapshots.append((current,list(stream.history[-1])))
        lr,hr,tgt=map(bytes_hwc,current)
        base=i//stream.every
        for j,(idx,y,x,k) in enumerate(stream.history[-1]):
            assert 0<=idx<3391
            location=np.flatnonzero(stream.order[base:base+stream.capacity]==idx)
            assert len(location)>0
            low,high,t=stream.images[(base+int(location[0]))%stream.capacity][:3]
            if j==0 and i%8==0:
                xx,yy=tr.get_pair(stream.train[idx],False)
                assert np.array_equal(xx,low) and np.array_equal(yy,high)
            assert np.array_equal(lr[j],low[y:y+p,x:x+p])
            assert np.array_equal(hr[j],high[4*y:4*(y+p),4*x:4*(x+p)])
            original=t[4*y:4*(y+p),4*x:4*(x+p)]
            if k<0:
                pos=idx*mix.slots-1-k
                ref=mix.meta[pos]
                assert (ref['id'],ref['dataset'])==(stream.train[idx]['id'],stream.train[idx]['dataset'])
                u=y-int(ref['top'])
                v=x-int(ref['left'])
                assert 4<=min(u,v) and max(u,v)<=96-p-4
                expected=mix.lum[pos,4*u:4*(u+p),4*v:4*(v+p)]
            else:
                assert k in (1,10)
                expected=original
            assert np.array_equal(tgt[j,:,:,0],expected)
            rows.append(dict(step=i,frame=idx,y=y,x=x,mode=k,
                base=score(original,hr[j]),target=score(expected,hr[j])))
    stream.close()
    other,_=open_source(n-3)
    for prior,meta in snapshots:
        current=other.sample(None)
        assert all(torch.equal(t,z) for t,z in zip(prior,current))
        assert meta==other.history[-1]
    other.close()
    extra=np.array([v['target']-v['base'] for v in rows if v['mode']<0])
    assert 0<len(extra)<len(rows)
    assert sum(v['mode']==10 for v in rows)>0 and sum(v['mode']==1 for v in rows)>0
    tr.write_rows(folder/'crops.csv',rows)
    files=['mentor/finished.json',a.focus+'/finished.json',a.bank+'/finished.json']
    record=dict(args=vars(a),records=len(rows),distinct_training_images=len({v['frame'] for v in rows}),
                sst=len(extra),mean_gain=float(extra.mean()),median_gain=float(np.median(extra)),wins=int((extra>0).sum()),
                replay=len(snapshots),csv=tr.digest(folder/'crops.csv'),sha={k:tr.digest(ROOT/k) for k in files},
                metric='Training signal check, 8-bit luma, border 8, no test images.')
    tr.atomic_json(folder/'checked.json',record)
    print(stamp(),record,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--focus',default='focus6')
    p.add_argument('--bank',default='sstbank')
    p.add_argument('--steps',type=int,default=160)
    p.add_argument('--seed',type=int,default=157131)
    p.add_argument('--rate',type=float,default=.4)
    args=p.parse_args()
    assert all(k.isidentifier() for k in (args.name,args.focus,args.bank))
    verify(args)
