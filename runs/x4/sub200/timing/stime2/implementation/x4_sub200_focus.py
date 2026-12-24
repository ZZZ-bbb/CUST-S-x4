"""Find missing detail using only paired training images.

A frozen pilot and the 8-block teacher see the full training frames. Each
non-overlapping 32x32 HR cell stores three integer sums of squared luma error.
During training, the crop sampler queries their exact rectangle sums. It never
needs the pilot, and uniform draws always remain in the mixture.
"""
import argparse,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
import torch
from x4_four_eval import tr,read,stamp,SHA
from x4_four_data import descriptions,FLICKR,CHECK
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import load
from x4_sub200_teacher import TeacherStream,frame_data,luminance,sha

STEP=8
CELL=STEP*4

def geometry(row):
    return int(row['lr_height'])//STEP,int(row['lr_width'])//STEP

def errors(actual,truth,teacher):
    assert actual.shape==teacher.shape==truth.shape and actual.ndim==2
    h,w=actual.shape[0]//CELL,actual.shape[1]//CELL
    def clip(x):return x[:h*CELL,:w*CELL].astype(np.int32)
    x,y,z=map(clip,(actual,truth,teacher))
    def tile(a):
        return (a*a).reshape(h,CELL,w,CELL).sum(axis=(1,3),dtype=np.int32)
    return np.stack([tile(x-y),tile(z-y),tile(x-z)],axis=2)

def integral(c):
    # Summation uses exact integer arithmetic up to 2**53. Float64 also makes
    # ratios well-defined on low-contrast and flat areas.
    return np.pad(c.astype(np.float64).cumsum(0).cumsum(1),((1,0),(1,0),(0,0)))

def lookup(table,top,left,p):
    assert p%STEP==0
    h,w=table.shape[:2]
    s=p//STEP
    r=np.clip((top+STEP//2)//STEP,0,h-1-s)
    c=np.clip((left+STEP//2)//STEP,0,w-1-s)
    v=table[r+s,c+s]-table[r,c+s]-table[r+s,c]+table[r,c]
    return np.moveaxis(v/((p*4)**2),-1,0)

def priority(energy):
    # A disagreement is most useful when the larger model can explain it.
    # The floor of 4 is expressed in squared levels of [0,255] luma.
    pilot,teacher,difference=energy
    gain=10*np.log10((pilot+4.)/(teacher+4.))
    return gain+3.5*np.log10(1.+difference/(teacher+4.))

def config(rows,model,source):
    return dict(pilot=model,pilot_sha=tr.digest(ROOT/model),mentor=source,teacher=SHA,
        mentor_sha=tr.digest(ROOT/source/'finished.json'),train=tr.digest(tr.MAN/'train_x4.csv'),
        flickr=FLICKR,audit=CHECK,n=len(rows),cells=sum(h*w for h,w in map(geometry,rows)),step=STEP,
        method='Full training images only, native FP32 before consistency, full-range luma rounded to 8 bits. No validation or test inputs.')

def checked(name,source,verify=True):
    folder=ROOT/name
    rows,_=descriptions()
    finished=read(folder/'finished.json')
    cfg=finished['config']
    assert cfg==config(rows,cfg['pilot'],source)
    if verify:assert tr.digest(folder/'cells.npy')==finished['sha']
    assert tr.digest(folder/'frames.csv')==finished['frames']
    data=np.load(folder/'cells.npy',allow_pickle=False,mmap_mode='r')
    assert data.shape==(cfg['cells'],3) and data.dtype==np.int32
    frames=tr.read_csv(folder/'frames.csv')
    assert len(frames)==len(rows)==3391
    off=0
    maps=[]
    for i,(q,r) in enumerate(zip(rows,frames)):
        assert i==int(r['row']) and q['id']==r['id'] and q['dataset']==r['dataset']
        assert q['lr_sha256']==r['lr_sha'] and q['hr_sha256']==r['hr_sha']
        h,w=geometry(q)
        tile=data[off:off+h*w].reshape(h,w,3)
        if verify:assert sha(tile)==r['sha']
        maps.append(tile)
        off+=h*w
    assert off==cfg['cells']
    return maps

@torch.inference_mode()
def scan(a):
    setup()
    rows,_=descriptions()
    folder=ROOT/a.name
    assert a.name.isidentifier() and a.mentor.isidentifier() and a.model
    folder.mkdir(exist_ok=True)
    cfg=config(rows,a.model,a.mentor)
    if (folder/'config.json').exists():assert read(folder/'config.json')==cfg
    tr.atomic_json(folder/'config.json',cfg)
    data_path=folder/'cells.npy'
    if (folder/'finished.json').exists():
        print(stamp(),'Replayed',len(checked(a.name,a.mentor)),'records',flush=True)
        return
    rec,pix=frame_data(rows,ROOT/a.mentor)
    done=tr.read_csv(folder/'frames.csv')
    if done:assert data_path.is_file()
    cells=np.lib.format.open_memmap(data_path,mode='r+' if data_path.exists() else 'w+',dtype=np.int32,shape=(cfg['cells'],3))
    off=0
    for i,item in enumerate(done):
        h,w=geometry(rows[i])
        assert sha(cells[off:off+h*w])==item['sha'] and int(item['row'])==i
        off+=h*w
    net=load(ROOT/a.model,'cuda')
    assert check(net)<200000
    t0=time.monotonic()
    prev=len(done)
    def status():
        elapsed=time.monotonic()-t0
        info=dict(n=len(done),total=len(rows),time=round(elapsed,1),remaining=round((len(rows)-len(done))*elapsed/max(1,len(done)-prev),1))
        tr.atomic_json(folder/'progress.json',info)
        if a.live:
            from train_x4_sub200 import publish
            publish(name=a.name,n=check(net),stage='calibration',step=len(done),steps=len(rows),unit=' 张',
                    title='细节采样准备',elapsed=round(elapsed,1),
                    description='校对压缩模型与八块版在 DF2K 训练集上的亮度误差，用于选择下一轮的训练图块。')
        if len(done)%200==0 or len(done)==len(rows):print(stamp(),info,flush=True)
    status()
    def image(i):
        x,y=tr.get_pair(rows[i],False)
        r=rec[i]
        target=pix[int(r['offset']):int(r['end'])].reshape(y.shape[:2])
        assert sha(target)==r['y_sha']
        return x.copy(),cv2.cvtColor(y,cv2.COLOR_RGB2GRAY),target
    def log(i,values):
        nonlocal off
        r=rows[i]
        assert values.shape==(*geometry(r),3) and values.min()>=0
        h,w=values.shape[:2]
        cells[off:off+h*w]=values.reshape(-1,3)
        off+=h*w
        assert len(done)==i
        done.append(dict(row=i,dataset=r['dataset'],id=r['id'],lr_sha=r['lr_sha256'],hr_sha=r['hr_sha256'],sha=sha(values)))
        if len(done)%50==0 or len(done)==len(rows):
            cells.flush()
            tr.write_rows(folder/'frames.csv',done)
            status()
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending=[]
        queue={}
        for i in range(prev,len(rows)):
            for k in range(i,min(len(rows),i+6)):
                if k not in queue:queue[k]=pool.submit(image,k)
            low,gt,t=queue.pop(i).result()
            x=torch.from_numpy(low).to('cuda').permute(2,0,1)[None].float().div_(255.)
            pred=net.core(x)
            assert pred.isfinite().all() and pred.shape==(1,3,*gt.shape)
            y=luminance(pred)
            pending.append((i,pool.submit(errors,y,gt,t)))
            if len(pending)>=3:
                j,task=pending.pop(0)
                log(j,task.result())
        for i,task in pending:log(i,task.result())
    assert len(done)==cfg['n'] and off==cfg['cells'] and cfg==config(rows,a.model,a.mentor)
    cells.flush()
    del cells
    tr.atomic_json(folder/'finished.json',dict(config=cfg,sha=tr.digest(data_path),frames=tr.digest(folder/'frames.csv')))
    assert len(checked(a.name,a.mentor))==3391

class FocusStream(TeacherStream):
    def __init__(self,focus,source,seed,bias,steps,offset=0,capacity=288,every=3,device='cuda'):
        self.cells=checked(focus,source)
        super().__init__(source,seed,bias,steps,offset,capacity,every,device)
        assert self.p%STEP==0 and 0.<=self.bias<1.
    def pair(self,idx):
        x,y=tr.get_pair(self.train[idx],False)
        row=self.records[idx]
        t=self.pix[int(row['offset']):int(row['end'])].reshape(y.shape[:2])
        assert sha(t)==row['y_sha']
        return x.copy(),y.copy(),t.copy(),integral(self.cells[idx])
    def get(self,i):
        pos=i//self.every
        assert self.i==i and self.start<=pos<=self.top-self.capacity+2
        if pos+self.capacity-1>self.top:
            self.top+=1
            self.update(self.top)
        rng=np.random.default_rng([self.seed,59353,i])
        p,n=self.p,self.n
        low,high,target,meta=[],[],[],[]
        for idx in rng.integers(pos,pos+self.capacity,n):
            x,y,t,score=self.images[idx%self.capacity]
            h,w=x.shape[:2]
            k=10 if rng.random()<self.bias else 1
            a,b=rng.integers([0,0],[h-p+1,w-p+1],size=(k,2)).T
            if k>1:
                rank=priority(lookup(score,a,b,p))
                # Randomize close calls to avoid locking onto isolated maxima.
                j=int(np.argmax(rank+.055*rng.gumbel(size=k)))
            else:j=0
            u,v=int(a[j]),int(b[j])
            low.append(x[u:u+p,v:v+p])
            high.append(y[4*u:4*(u+p),4*v:4*(v+p)])
            target.append(t[4*u:4*(u+p),4*v:4*(v+p),None])
            meta.append([int(self.order[idx]),u,v,k])
        return low,high,target,meta

def verify(a):
    setup()
    out=[]
    for p in (64,128):
        tr.PATCH=p
        tr.BATCH=5
        args=[a.name,a.mentor,116032,.57,80]
        stream=FocusStream(*args,capacity=13,device='cpu')
        first=[]
        for i in range(14):
            x,y,t=stream.sample(None)
            if i<12:continue
            for j,(idx,u,v,k) in enumerate(stream.history[-1]):
                low,high=tr.get_pair(stream.train[idx],False)
                r=stream.records[idx]
                z=stream.pix[int(r['offset']):int(r['end'])].reshape(high.shape[:2])
                for label,pixels in ((x[j],low[u:u+p,v:v+p]),(y[j],high[4*u:4*(u+p),4*v:4*(v+p)]),
                        (t[j],z[4*u:4*(u+p),4*v:4*(v+p),None])):
                    assert np.array_equal(label.permute(1,2,0).mul(255.).round().byte().numpy(),pixels)
            first.append((x,y,t))
        maps=stream.cells
        stream.close()
        other=FocusStream(*args,offset=12,capacity=13,device='cpu')
        for batch in first:
            replay=other.sample(None)
            assert all(torch.equal(v,w) for v,w in zip(batch,replay))
        other.close()
        gains=[]
        rng=np.random.default_rng(199163)
        for data in maps:
            h,w,_=data.shape
            table=integral(data)
            rr,cc=rng.integers([0,0],[h-p//STEP+1,w-p//STEP+1],size=(20,2)).T*STEP
            score=lookup(table,rr,cc,p)
            delta=10*np.log10((score[0]+4)/(score[1]+4))
            selected=np.argmax(priority(score)+.055*rng.gumbel(size=len(delta)))
            gains.append((delta[0],delta[selected]))
        raw,focused=np.mean(gains,axis=0)
        out.append(dict(patch=p,triples=10,resume=2,random=raw,focused=focused,images=len(maps)))
        print(stamp(),out[-1],flush=True)
    tr.atomic_json(ROOT/a.name/'checked.json',dict(records=out,sha=tr.digest(ROOT/a.name/'finished.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--model')
    p.add_argument('--mentor',default='mentor')
    p.add_argument('--live',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    if not a.verify_only:scan(a)
    verify(a)
