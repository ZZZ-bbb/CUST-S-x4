"""Deterministic full-image training crops from the disjoint DF2K files.

A rotating CPU pool bounds RAM without retaining only predefined crops. The
sequence of samples at a given step is independent of asynchronous completion.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import cv2
import torch
from x4_four_eval import tr,stamp
from x4_four_data import descriptions,FLICKR,CHECK
from x4_sub200 import ROOT,setup


def decode(row):
    low,high=tr.get_pair(row,False)
    h,w=low.shape[:2]
    assert (h,w)==(int(row['lr_height']),int(row['lr_width'])) and high.shape==(4*h,4*w,3)
    g=cv2.cvtColor(low,cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3,scale=.125)
    dy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3,scale=.125)
    def avg(t):return cv2.blur(t,(11,11))
    a,b,c=avg(dx*dx),avg(dy*dy),avg(dx*dy)
    oriented=np.hypot(a-b,2*c)/(a+b+32.)
    score=(np.minimum(np.hypot(dx,dy),48.)*(1.+.80*oriented))
    return low,high,cv2.integral(score,sdepth=cv2.CV_32F)


class Stream:
    def __init__(self,seed,bias,steps,offset=0,capacity=320,every=3,device='cuda'):
        self.train,self.valid=descriptions()
        self.bias=bias
        self.device=device
        self.capacity=capacity
        self.every=every
        self.steps=steps
        self.seed=seed
        self.p=tr.PATCH
        self.n=tr.BATCH
        self.i=offset
        n=len(self.train)
        rng=np.random.default_rng(seed)
        self.order=np.concatenate([rng.permutation(n) for _ in range((capacity+steps//every+32)//n+2)])
        self.start=offset//every
        self.images=[None]*capacity
        self.pool=ThreadPoolExecutor(max_workers=3)
        self.queue={}
        self.top=0
        t0=time.monotonic()
        for i in range(self.start,self.start+capacity):
            self.update(i)
        self.top=self.start+capacity-1
        gb=sum(t.nbytes for pair in self.images for t in pair)/2**30
        print(stamp(),'CPU image pool',len(self.images),'GiB',round(gb,2),'from',self.start,'seconds',round(time.monotonic()-t0,1),flush=True)
        self.vpairs=[]
        if device=='cuda':
            for r in self.valid:self.vpairs.append(tuple(torch.from_numpy(t.copy()).to('cuda').permute(2,0,1)[None] for t in tr.get_pair(r,False)))
        self.history=[]
    def update(self,key):
        for idx in range(key,key+12):
            if idx not in self.queue:self.queue[idx]=self.pool.submit(decode,self.train[self.order[idx]])
        self.images[key%self.capacity]=self.queue.pop(key).result()
    def get(self,i):
        position=i//self.every
        assert self.i==i and self.start<=position<=self.top-self.capacity+2
        if position+self.capacity-1>self.top:
            self.top+=1
            self.update(self.top)
        p,n=self.p,self.n
        rng=np.random.default_rng([self.seed,7611,i])
        picks=rng.integers(position,position+self.capacity,size=n)
        low,high=[],[]
        meta=[]
        for idx in picks:
            x,y,acc=self.images[idx%self.capacity]
            h,w=x.shape[:2]
            k=6 if rng.random()<self.bias else 1
            a,b=rng.integers([0,0],[h-p+1,w-p+1],size=(k,2)).T
            values=acc[a+p,b+p]+acc[a,b]-acc[a+p,b]-acc[a,b+p]
            j=np.argmax(values)
            u,v=int(a[j]),int(b[j])
            low.append(x[u:u+p,v:v+p])
            high.append(y[4*u:4*(u+p),4*v:4*(v+p)])
            meta.append([int(self.order[idx]),u,v,k])
        return low,high,meta
    def sample(self,g,advance=True):
        low,high,meta=self.get(self.i)
        if advance:
            self.i+=1
            self.history.append(meta)
        def prepare(parts):
            x=torch.empty((len(parts),*parts[0].shape),pin_memory=self.device=='cuda',dtype=torch.uint8)
            np.stack(parts,out=x.numpy())
            return x.to(self.device,non_blocking=True).permute(0,3,1,2).float().div_(255.)
        return prepare(low),prepare(high),None
    def save_log(self,folder):
        if not self.history:return
        file=folder/'locations.npy'
        v=np.asarray(self.history,dtype=np.int16)
        if file.exists() and len(v)<self.i:
            last=np.load(file,allow_pickle=False,mmap_mode='r')
            assert len(last)>=self.i-len(v)
            v=np.concatenate((last[:self.i-len(v)],v))
            del last
        assert len(v)==self.i
        temp=file.with_suffix('.tmp.npy')
        np.save(temp,v,allow_pickle=False)
        temp.replace(file)
        tr.atomic_json(folder/'sampling.json',dict(count=len(v),images=len(np.unique(v[:,:,0])),
            crops=v.shape[0]*v.shape[1],side=self.p,every=self.every,capacity=self.capacity,
            description='Train index, LR top, LR left, candidate count per step and example',location_sha=tr.digest(file)))
        self.history=[]
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)


def check():
    setup()
    tr.PATCH=64
    tr.BATCH=6
    path=ROOT/'stream_check'
    path.mkdir(exist_ok=True)
    a=Stream(56574,.4,120,capacity=26,device='cpu')
    saved=[]
    for i in range(99):
        if i in (4,53,98):
            xs,ys,info=a.get(i)
            for x,y,loc in zip(xs,ys,info):
                k,u,v,_=loc
                l,h=tr.get_pair(a.train[k],False)
                assert np.array_equal(x,l[u:u+64,v:v+64]) and np.array_equal(y,h[u*4:u*4+256,v*4:v*4+256])
        x,y,_=a.sample(None)
        if i>=93:saved.append((x,y))
        if i==54:a.save_log(path)
    a.save_log(path)
    a.close()
    b=Stream(56574,.4,120,offset=93,capacity=26,device='cpu')
    for x,y in saved:
        l,h,_=b.sample(None)
        assert torch.equal(x,l) and torch.equal(y,h)
    b.close()
    print('Verified 18 aligned crops, 6 identical resumed batches')
    tr.atomic_json(path/'checks.json',dict(aligned=18,repeated=6,files=FLICKR,audit=CHECK))

if __name__=='__main__':check()
