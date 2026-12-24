"""Sample predictable detail across multiple real DF2K training images.
The 8-block model is used only for ranking if the KD coefficient is zero.
No benchmark IDs or validation scores enter this sampler.
"""
import argparse
import numpy as np
import torch
from x4_four_eval import tr,stamp
from x4_sub200 import ROOT,setup
from x4_sub200_teacher import TeacherStream

def priority(energy_bicubic,energy_parent,edge):
    # Input errors are patch means of squared full-range Y differences in
    # eight-bit levels. The floor suppresses uninformative flat areas.
    decibels=10.*np.log10((energy_bicubic+8.)/(energy_parent+8.))
    return decibels+.035*np.minimum(edge,35.)

class StructureStream(TeacherStream):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        assert self.capacity>=4 and 0<=self.bias<1.
    def get(self,i):
        pos=i//self.every
        assert self.i==i and self.start<=pos<=self.top-self.capacity+2
        if pos+self.capacity-1>self.top:
            self.top+=1
            self.update(self.top)
        rng=np.random.default_rng([self.seed,168553,i])
        items=[]
        p=self.p
        for j in range(self.n):
            ranked=rng.random()<self.bias
            candidates=4 if ranked else 1
            patches=3 if ranked else 1
            options=[]
            for ix in rng.choice(self.capacity,candidates,replace=False)+pos:
                x,y,g,t,eb,et=self.images[ix%self.capacity]
                h,w=x.shape[:2]
                a,b=rng.integers([0,0],[h-p+1,w-p+1],size=(patches,2)).T
                def mean(z):
                    return (z[a+p,b+p]+z[a,b]-z[a+p,b]-z[a,b+p])/(p*p)
                bic,truth,edge=mean(eb),mean(et),mean(g)
                raw=priority(bic,truth,edge)
                value=raw+.42*rng.gumbel(size=patches)
                k=int(np.argmax(value))
                options.append((float(value[k]),int(ix),int(a[k]),int(b[k]),float(raw[k])))
            _,ix,u,v,score=max(options)
            x,y,_,teacher,_,_=self.images[ix%self.capacity]
            meta=[int(self.order[ix]),u,v,candidates*patches]
            items.append((x[u:u+p,v:v+p],y[4*u:4*(u+p),4*v:4*(v+p)],
                teacher[4*u:4*(u+p),4*v:4*(v+p),None],meta,score))
        self.last_scores=[row[-1] for row in items]
        return tuple([row[j] for row in items] for j in range(4))

def check(a):
    setup()
    torch.set_num_threads(1)
    result=[]
    assert a.name.isidentifier() and a.source.isidentifier()
    for p in (64,128):
        tr.PATCH=p
        tr.BATCH=3
        args=[a.source,39103,.50,300]
        stream=StructureStream(*args,capacity=21,device='cpu')
        saved=[]
        strata={1:[],12:[]}
        n=0
        try:
            for i in range(147):
                low,high,teacher=stream.sample(None)
                meta=stream.history[-1]
                for rec,score in zip(meta,stream.last_scores):strata[rec[3]].append(score)
                if i<143:continue
                for j,(idx,u,v,k) in enumerate(meta):
                    x,y=tr.get_pair(stream.train[idx],False)
                    row=stream.records[idx]
                    t=stream.pix[int(row['offset']):int(row['end'])].reshape(y.shape[:2])
                    for raw,expected in [(low[j],x[u:u+p,v:v+p]),(high[j],y[4*u:4*(u+p),4*v:4*(v+p)]),
                                (teacher[j],t[4*u:4*(u+p),4*v:4*(v+p),None])]:
                        actual=raw.permute(1,2,0).mul(255).round().byte().numpy()
                        assert np.array_equal(actual,expected)
                    n+=1
                saved.append((low,high,teacher,meta))
            distinct=len(set(np.array(stream.history)[:,:,0].ravel()))
            images=stream.top-stream.start+1
        finally:stream.close()
        del stream
        second=StructureStream(*args,offset=143,capacity=21,device='cpu')
        try:
            for batch in saved:
                replay=second.sample(None)
                assert second.history[-1]==batch[-1]
                assert all(torch.equal(q,k) for q,k in zip(batch[:3],replay))
        finally:second.close()
        del second
        entry=dict(patch=p,samples=sum(map(len,strata.values())),random=len(strata[1]),
            ranked=len(strata[12]),score_random=np.mean(strata[1]),score_ranked=np.mean(strata[12]),
            distinct=distinct,loaded=images,aligned=n,resumed=len(saved))
        assert entry['score_ranked']>entry['score_random'] and distinct>=56
        print(stamp(),entry,flush=True)
        result.append(entry)
    from pathlib import Path
    dest=ROOT/'probe'/a.name
    dest.mkdir(exist_ok=True)
    tr.atomic_json(dest/'checked.json',dict(sampler=tr.digest(Path(__file__)),records=result,
        mentor=tr.digest(ROOT/a.source/'finished.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--source',default='mentor')
    check(p.parse_args())
