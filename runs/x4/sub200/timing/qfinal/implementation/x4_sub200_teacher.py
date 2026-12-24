"""Cache full-frame training predictions and supply aligned crop-level luminance targets.

The frozen eight-block teacher is used only when building the cache. Each record
is tied to the original paired training image. Neither validation nor test outputs
are used for training. No teacher features are serialized into the student.
"""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,time
import numpy as np
import cv2
import torch
from x4_sub200 import ROOT,setup
from x4_four_eval import tr,teacher,SHA,stamp,read
from x4_four_data import descriptions,FLICKR,CHECK
from x4_sub200_stream import Stream,decode
from x4_recovery_holdout import exclusive

def config(rows):
    return dict(train=tr.digest(tr.MAN/'train_x4.csv'),flickr=FLICKR,overlap=CHECK,source=SHA,n=len(rows),
                y_size=sum(int(q['lr_height'])*int(q['lr_width'])*16 for q in rows),
                protocol='Full training images, original FP32 eight-block core, before final correction. Clamp RGB to [0,1], multiply by [.299,.587,.114], round full-range Y to uint8.')

def sha(u):return hashlib.sha256(np.ascontiguousarray(u)).hexdigest()

def ready(path,rows):
    records=tr.read_csv(path/'frames.csv')
    bound=0
    for i,(r,q) in enumerate(zip(records,rows)):
        assert r['dataset']==q['dataset'] and r['id']==q['id'] and int(r['row'])==i
        assert q['lr_sha256']==r['lr_sha'] and q['hr_sha256']==r['hr_sha']
        assert int(r['offset'])==bound
        bound+=int(q['lr_width'])*int(q['lr_height'])*16
        assert int(r['end'])==bound
    return records,bound

def frame_data(rows,path):
    cfg=config(rows)
    rec=read(path/'finished.json')
    assert rec['config']==cfg and rec['frames']==tr.digest(path/'frames.csv')
    records,n=ready(path,rows)
    assert n==cfg['y_size'] and len(records)==len(rows)
    pix=np.load(path/'luma.npy',mmap_mode='r',allow_pickle=False)
    assert pix.shape==(n,) and pix.dtype==np.uint8
    return records,pix

def luminance(output):
    r,g,b=output[0].float().clamp(0,1).unbind()
    return ((.299*r+.587*g+.114*b)*255).round().byte().cpu().numpy()

@torch.inference_mode()
def cache(a):
    setup()
    folder=ROOT/a.name
    rows,_=descriptions()
    cfg=config(rows)
    if (folder/'config.json').exists():assert read(folder/'config.json')==cfg
    tr.atomic_json(folder/'config.json',cfg)
    out=folder/'luma.npy'
    if (folder/'finished.json').is_file():
        entries,pix=frame_data(rows,folder)
        assert read(folder/'finished.json')['sha']==tr.digest(out)
        print('Verified prior cache',len(entries))
        return
    records,offset=ready(folder,rows)
    if records:assert out.is_file()
    buf=np.lib.format.open_memmap(out,mode='r+' if out.exists() else 'w+',dtype=np.uint8,shape=(cfg['y_size'],))
    assert buf.size==cfg['y_size']
    for r in records:assert sha(buf[int(r['offset']):int(r['end'])])==r['y_sha']
    net=teacher().core
    n=len(rows)
    start=time.monotonic()
    count0=len(records)
    def progress(stage):
        t=time.monotonic()-start
        info=dict(stage=stage,done=len(records),n=n,seconds=round(t,2),eta=round((n-len(records))*t/max(len(records)-count0,1),2))
        tr.atomic_json(folder/'progress.json',info)
        if a.live:
            from train_x4_sub200 import publish
            publish(name=a.name,stage='calibration',step=len(records),steps=n,unit=' 张',elapsed=info['seconds'],
                title='训练数据准备',description='用冻结的八块模型处理完整的 DF2K 训练图。监督信号只在训练时使用。')
        if len(records)%200==0 or stage!='computing':print(stamp(),info,flush=True)
    progress('loading')
    def image(i):
        x,_=tr.get_pair(rows[i],False)
        return x.copy()
    with ThreadPoolExecutor(2) as pool:
        queue={}
        for i in range(count0,n):
            for k in range(i,min(i+5,n)):
                if k not in queue:queue[k]=pool.submit(image,k)
            frame=queue.pop(i).result()
            x=torch.from_numpy(frame).to('cuda').permute(2,0,1)[None].float().div_(255.)
            pred=net(x)
            assert tuple(pred.shape)==(1,3,x.shape[2]*4,x.shape[3]*4) and pred.isfinite().all()
            lum=luminance(pred)
            q=rows[i]
            end=offset+lum.size
            buf[offset:end]=lum.reshape(-1)
            records.append(dict(row=i,id=q['id'],dataset=q['dataset'],lr_sha=q['lr_sha256'],hr_sha=q['hr_sha256'],
                           offset=offset,end=end,y_sha=sha(lum)))
            offset=end
            if (i+1)%40==0 or i+1==n:
                buf.flush()
                tr.write_rows(folder/'frames.csv',records)
                progress('computing')
            del x,pred,lum
    assert offset==cfg['y_size']
    buf.flush()
    del buf
    rec,end=ready(folder,rows)
    assert len(rec)==n and end==offset
    pix=np.load(out,mmap_mode='r',allow_pickle=False)
    checked=[]
    for i in [0,88,799,800,n//2,n-1]:
        x=torch.from_numpy(image(i)).to('cuda').permute(2,0,1)[None].float().div_(255.)
        true=luminance(net(x))
        r=rec[i]
        data=pix[int(r['offset']):int(r['end'])].reshape(true.shape)
        assert sha(data)==r['y_sha'] and np.array_equal(true,data)
        checked.append(i)
    tr.atomic_json(folder/'finished.json',dict(config=cfg,frames=tr.digest(folder/'frames.csv'),sha=tr.digest(out),
        replay=checked,device=torch.cuda.get_device_name(),torch=str(torch.__version__),time=stamp()))
    progress('ready')

def maps(x,y,teacher_y):
    """Low-resolution integral tables for teacher's gain over the resized input."""
    h,w=x.shape[:2]
    ref=cv2.cvtColor(y,cv2.COLOR_RGB2GRAY).astype(np.float32)
    resized=cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(np.float32),(w*4,h*4),interpolation=cv2.INTER_CUBIC)
    def energy(pred):
        z=(ref-pred)**2
        z=cv2.resize(z,(w,h),interpolation=cv2.INTER_AREA)
        return cv2.integral(z,sdepth=cv2.CV_64F)
    return energy(resized),energy(teacher_y)

class TeacherStream(Stream):
    def __init__(self,source,seed,bias,steps,offset=0,capacity=256,every=3,device='cuda'):
        rows,_=descriptions()
        self.records,self.pix=frame_data(rows,ROOT/source)
        super().__init__(seed,bias,steps,offset,capacity,every,device)
    def pair(self,idx):
        row=self.train[idx]
        x,y,grad=decode(row)
        r=self.records[idx]
        t=self.pix[int(r['offset']):int(r['end'])].reshape(y.shape[:2])
        assert sha(t)==r['y_sha']
        t=t.copy()
        b,e=maps(x,y,t)
        return x,y,grad,t,b,e
    def update(self,key):
        for idx in range(key,key+9):
            if idx not in self.queue:self.queue[idx]=self.pool.submit(self.pair,self.order[idx])
        self.images[key%self.capacity]=self.queue.pop(key).result()
    def get(self,i):
        position=i//self.every
        assert self.i==i and self.start<=position<=self.top-self.capacity+2
        if position+self.capacity-1>self.top:
            self.top+=1
            self.update(self.top)
        p,n=self.p,self.n
        rng=np.random.default_rng([self.seed,7813,i])
        picks=rng.integers(position,position+self.capacity,size=n)
        low,high,mentor,meta=[],[],[],[]
        for idx in picks:
            x,y,g,t,eb,et=self.images[idx%self.capacity]
            h,w=x.shape[:2]
            k=9 if rng.random()<self.bias else 1
            a,b=rng.integers([0,0],[h-p+1,w-p+1],size=(k,2)).T
            def mean(z):return (z[a+p,b+p]+z[a,b]-z[a+p,b]-z[a,b+p])/(p*p)
            # Prefer predictable edges. Mild regularization avoids bright,
            # almost constant patches with artificially large PSNR gains.
            gain=10*np.log10((mean(eb)+8.)/(mean(et)+8.))
            score=gain+.045*np.minimum(mean(g),35.)
            j=int(np.argmax(score))
            u,v=int(a[j]),int(b[j])
            low.append(x[u:u+p,v:v+p])
            high.append(y[u*4:4*(u+p),v*4:4*(v+p)])
            mentor.append(t[u*4:4*(u+p),v*4:4*(v+p),None])
            meta.append([int(self.order[idx]),u,v,k])
        return low,high,mentor,meta
    def sample(self,g,advance=True):
        low,high,mentor,meta=self.get(self.i)
        if advance:
            self.i+=1
            self.history.append(meta)
        def prepare(parts):
            x=torch.empty((len(parts),*parts[0].shape),pin_memory=self.device=='cuda',dtype=torch.uint8)
            np.stack(parts,out=x.numpy())
            return x.to(self.device,non_blocking=True).permute(0,3,1,2).float().div_(255.)
        return prepare(low),prepare(high),prepare(mentor)

def test(source):
    setup()
    tr.PATCH=64
    tr.BATCH=6
    stream=TeacherStream(source,57231,.58,120,capacity=19,device='cpu')
    saved=[]
    for i in range(21):
        x,y,t=stream.sample(None)
        if i<19:continue
        for j,(idx,u,v,k) in enumerate(stream.history[-1]):
            low,high=tr.get_pair(stream.train[idx],False)
            r=stream.records[idx]
            z=stream.pix[int(r['offset']):int(r['end'])].reshape(high.shape[:2])
            def rgb(im):return im.permute(1,2,0).mul(255).round().byte().numpy()
            assert np.array_equal(low[u:u+64,v:v+64],rgb(x[j]))
            assert np.array_equal(high[u*4:u*4+256,v*4:v*4+256],rgb(y[j]))
            assert np.array_equal(z[u*4:u*4+256,v*4:v*4+256],rgb(t[j])[:,:,0])
        saved.append((x,y,t))
    stream.close()
    stream=TeacherStream(source,57231,.58,120,offset=19,capacity=19,device='cpu')
    for batch in saved:
        actual=stream.sample(None)
        assert all(torch.equal(u,v) for u,v in zip(actual,batch))
    stream.close()
    tr.atomic_json(ROOT/source/'aligned.json',dict(triples=12,resumed=2,config=tr.digest(ROOT/source/'finished.json')))
    print('12 aligned training triples and 2 resumed batches passed.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',default='mentor',nargs='?')
    p.add_argument('--live',action='store_true')
    p.add_argument('--test-only',action='store_true')
    a=p.parse_args()
    assert a.name.isidentifier()
    if not a.test_only:
        with exclusive(ROOT/a.name):cache(a)
    test(a.name)
