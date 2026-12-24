"""Create a repeatable mix of natural and detailed regions in deduplicated DF2K only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,time,argparse
import numpy as np
import torch
import cv2
from x4_four_data import descriptions,FLICKR,CHECK
from x4_four_eval import read,stamp,tr
from x4_sub200 import ROOT,setup

SIDE=96
NUM=4
def locations(row,index,seed):
    rng=np.random.default_rng(seed+index)
    low,high=tr.get_pair(row,False)
    h,w=low.shape[:2]
    assert (h,w)==(int(row['lr_height']),int(row['lr_width']))
    assert high.shape==(4*h,4*w,3)
    g=cv2.cvtColor(low,cv2.COLOR_RGB2GRAY).astype(np.float32)
    # A clipped gradient score plus concentration of locally oriented edges.
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3,scale=.125)
    gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3,scale=.125)
    def avg(z):return cv2.blur(z,(9,9))
    p,q,r=avg(gx*gx),avg(gy*gy),avg(gx*gy)
    structure=np.sqrt((p-q)**2+4*r**2)/(p+q+64.)
    score=(np.minimum(np.hypot(gx,gy),45.)*(1.+.65*structure))
    acc=cv2.integral(score,sdepth=cv2.CV_64F)
    y1=(h-SIDE)//2
    x1=(w-SIDE)//2
    batch=np.empty((NUM,SIDE,SIDE,51),np.uint8)
    params=[]
    for k in range(NUM):
        a,b=(0,y1) if k//2==0 else (y1+1,h-SIDE)
        c,d=(0,x1) if k%2==0 else (x1+1,w-SIDE)
        detail=(k+index)%2==0
        pts=rng.integers([a,c],[b+1,d+1],size=(12 if detail else 1,2))
        y,x=pts.T
        v=(acc[y+SIDE,x+SIDE]+acc[y,x]-acc[y+SIDE,x]-acc[y,x+SIDE])/(SIDE*SIDE)
        j=int(v.argmax())
        top,left=map(int,pts[j])
        params.append(dict(dataset=row['dataset'],id=row['id'],slot=k,top=top,left=left,detail=int(detail),
            score=round(float(v[j]),5)))
        batch[k,:,:,:3]=low[top:top+SIDE,left:left+SIDE]
        y=high[4*top:4*(top+SIDE),4*left:4*(left+SIDE)]
        batch[k,:,:,3:]=y.reshape(SIDE,4,SIDE,4,3).transpose(0,2,1,3,4).reshape(SIDE,SIDE,48)
    return batch,params

def create(name,seed):
    setup()
    rows,_=descriptions()
    folder=ROOT/name
    folder.mkdir(exist_ok=True)
    source=folder/'df2k.npy'
    done=folder/'cache.json'
    cfg=dict(seed=seed,source=FLICKR,audit=CHECK,div=tr.digest(tr.MAN/'train_x4.csv'),
             n=len(rows),side=SIDE,windows=NUM,fit='DF2K training only, two uniform quadrants and two detailed quadrants per image')
    if done.exists():
        old=read(done)
        assert old['config']==cfg and old['sha']==tr.digest(source)
        print('Existing cache verified')
        return
    out=np.lib.format.open_memmap(source,mode='w+',dtype=np.uint8,shape=(len(rows)*NUM,SIDE,SIDE,51))
    sites=[]
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for first in range(0,len(rows),24):
            jobs=[pool.submit(locations,row,i,seed) for i,row in enumerate(rows[first:first+24],first)]
            for i,job in enumerate(jobs,first):
                data,info=job.result()
                out[NUM*i:NUM*(i+1)]=data
                sites.extend(info)
            if first%240==0:print(stamp(),first,'of',len(rows),'seconds',round(time.monotonic()-start),flush=True)
    out.flush()
    del out
    tr.write_rows(folder/'training.csv',sites)
    tiles=np.load(source,mmap_mode='r')
    for idx in [0,799,800,2488,3390]:
        low,high=tr.get_pair(rows[idx],False)
        for pos in range(idx*NUM,idx*NUM+NUM):
            t=sites[pos]
            y,x=t['top'],t['left']
            assert np.array_equal(tiles[pos,:,:,:3],low[y:y+SIDE,x:x+SIDE])
            raw=tiles[pos,:,:,3:].reshape(SIDE,SIDE,4,4,3).transpose(0,2,1,3,4).reshape(4*SIDE,4*SIDE,3)
            assert np.array_equal(raw,high[4*y:4*(y+SIDE),4*x:4*(x+SIDE)])
    hist=[float(np.mean([t['score'] for t in sites if t['detail']==d])) for d in [0,1]]
    tr.atomic_json(done,dict(config=cfg,sha=tr.digest(source),locations=tr.digest(folder/'training.csv'),
        mean_detail=hist,paired_checks=20,seconds=time.monotonic()-start))
    print(stamp(),'Checked',len(sites),hist,flush=True)

class Details(tr.Data):
    def __init__(self,name,bias):
        self.images,self.valid=descriptions()
        folder=ROOT/name
        report=read(folder/'cache.json')
        assert report['config']['source']==FLICKR and report['config']['audit']==CHECK
        assert report['config']['div']==tr.digest(tr.MAN/'train_x4.csv')
        self.train=tr.read_csv(folder/'training.csv')
        assert len(self.train)==len(self.images)*NUM==13564 and tr.digest(folder/'training.csv')==report['locations']
        path=folder/'df2k.npy'
        assert report['sha']==tr.digest(path)
        tiles=np.load(path,mmap_mode='c')
        assert tiles.shape==(len(self.train),SIDE,SIDE,51) and tiles.dtype==np.uint8
        self.pix=torch.empty((len(tiles)*SIDE*SIDE,51),dtype=torch.uint8,device='cuda')
        m=SIDE*SIDE
        for j in range(0,len(tiles),32):self.pix[j*m:(j+32)*m].copy_(torch.from_numpy(tiles[j:j+32].reshape(-1,51)))
        self.axis=torch.arange(tr.PATCH,device='cuda')
        self.index=torch.tensor([(k*m,SIDE,SIDE) for k in range(len(tiles))],device='cuda')
        self.mask=None
        self.pilot=False
        self.vpairs=[]
        for r in self.valid:
            self.vpairs.append(tuple(torch.from_numpy(t.copy()).to('cuda').permute(2,0,1)[None] for t in tr.get_pair(r,False)))
        if bias:
            vals=np.array([float(v['score']) for v in self.train])
            self.bias=float(bias)
            self.top=torch.tensor(np.nonzero(vals>=np.quantile(vals,.75))[0],device='cuda')
        else:self.bias=0.
        print(stamp(),'DF2K tiles',len(self.train),report['mean_detail'],'detail fraction',self.bias,flush=True)
    def sample(self,g):
        if not self.bias:return super().sample(g)
        n=tr.BATCH
        ids=torch.randint(len(self.train),(n,),device='cuda',generator=g)
        hard=torch.randint(len(self.top),(n,),device='cuda',generator=g)
        choice=torch.rand(n,device='cuda',generator=g)<self.bias
        ids=torch.where(choice,self.top.index_select(0,hard),ids)
        p=tr.PATCH
        a,b=torch.randint(SIDE-p+1,(2,n),generator=g,device='cuda')
        start=(ids*SIDE+a)*SIDE+b
        addr=(start[:,None,None]+self.axis[None,:,None]*SIDE+self.axis).reshape(-1)
        t=self.pix.index_select(0,addr).reshape(n,p,p,51)
        x=t[...,:3].permute(0,3,1,2).float().mul_(1/255)
        y=t[...,3:].reshape(n,p,p,4,4,3).permute(0,5,1,3,2,4).reshape(n,3,p*4,p*4)
        return x,y.float().mul_(1/255),None

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',default='bank1',nargs='?')
    p.add_argument('--seed',type=int,default=25508)
    a=p.parse_args()
    create(a.name,a.seed)
