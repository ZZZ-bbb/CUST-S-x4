"""Cache SST-XL+ RGB reconstructions on real, audited DF2K training crops only.

Sample the luminance of those outputs as supplementary supervision. Real HR
is retained for every crop. This module is used only by the trainer.
"""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from x4_four_eval import tr,read,stamp
from x4_four_data import descriptions
from x4_recovery_holdout import exclusive
from x4_sub200_teacher import sha,TeacherStream
from x4_sub200_teacher_trial import raw_tiles,sample,luminance,sst
from x4_sub200 import ROOT,setup

def indices(rows,slots):
    assert slots in (2,4)
    out=[]
    training,_=descriptions()
    assert len(rows)==4*len(training)==13564
    rng=np.random.default_rng(100063)
    for i,q in enumerate(training):
        seq=range(4*i,4*i+4)
        assert all(rows[k]['dataset']==q['dataset'] and rows[k]['id']==q['id'] and int(rows[k]['slot'])==k%4 for k in seq)
        for detail in (0,1):
            ids=[j for j in seq if int(rows[j]['detail'])==detail]
            assert len(ids)==2
            out.extend(sorted(map(int,rng.choice(ids,slots//2,replace=False))))
    return out

def config(info,rows,slots,batch):
    seq=indices(rows,slots)
    return dict(bank=info['sha'],locations=info['locations'],source=sst.SHA,
                manifest=info['config'],indices=seq,slots=slots,batch=batch,
                loader=tr.digest(Path(sst.__file__)),modules=sst.CHECKS,
                format='Direct SST-XL+ RGB reconstruction on 96x96 paired LR crops, clipped and rounded to 8-bit full-range luma. BF16 attention. No latent targets.')

def checked(folder):
    report=read(folder/'finished.json')
    rec=report['config']
    bank=ROOT/'bank1'
    info=read(bank/'cache.json')
    items=tr.read_csv(bank/'training.csv')
    assert info['locations']==tr.digest(bank/'training.csv')
    assert rec==config(info,items,rec['slots'],rec['batch'])
    assert tr.digest(folder/'luma.npy')==report['sha'] and tr.digest(folder/'targets.csv')==report['table']
    lum=np.load(folder/'luma.npy',mmap_mode='r',allow_pickle=False)
    assert lum.shape==(len(rec['indices']),384,384) and lum.dtype==np.uint8
    meta=tr.read_csv(folder/'targets.csv')
    assert len(meta)==len(lum)
    for i,(key,record) in enumerate(zip(rec['indices'],meta)):
        q=items[key]
        assert int(record['index'])==key and int(record['offset'])==i
        assert record['sha']==sha(lum[i])
        assert all(q[k]==record[k] for k in q)
    return lum,meta,rec['slots']

@torch.inference_mode()
def make(a):
    folder=ROOT/a.name
    if (folder/'finished.json').exists():
        _,_,slots=checked(folder)
        assert slots==a.slots
        return
    loc,pixels,info=raw_tiles()
    cfg=config(info,loc,a.slots,a.batch)
    if (folder/'config.json').exists():assert cfg==read(folder/'config.json')
    else:tr.atomic_json(folder/'config.json',cfg)
    seq=cfg['indices']
    n=len(seq)
    rows=tr.read_csv(folder/'targets.csv')
    target=folder/'luma.npy'
    if rows:assert target.exists()
    lum=np.lib.format.open_memmap(target,mode='r+' if target.exists() else 'w+',dtype=np.uint8,shape=(n,384,384))
    for i,q in enumerate(rows):
        assert int(q['index'])==seq[i] and int(q['offset'])==i and q['sha']==sha(lum[i])
    net=sst.load_teacher()
    assert not net.training and not any(t.requires_grad for t in net.parameters())
    def render(pos):
        x,_=sample(pixels,seq[pos:pos+a.batch])
        rgb=net(x)
        assert torch.isfinite(rgb).all() and rgb.shape==(len(x),3,384,384)
        return luminance(rgb).round().byte().cpu().numpy()
    first=len(rows)
    assert first==n or first%a.batch==0
    start=time.monotonic()
    def progress():
        dt=time.monotonic()-start
        k=len(rows)
        rec=dict(n=k,total=n,seconds=round(dt,1),remaining=round(dt*(n-k)/max(1,k-first),1))
        tr.atomic_json(folder/'progress.json',rec)
        print(stamp(),rec,flush=True)
        if a.live:
            from train_x4_sub200 import publish
            publish(name=a.name,stage='calibration',step=k,steps=n,unit=' 个图块',elapsed=rec['seconds'],
                title='训练图块的超分结果',description='SST-XL+ 为真实 DF2K 训练图块提供亮度参考。压缩模型的推理不需要教师。')
    progress()
    for i in range(first,n,a.batch):
        z=render(i)
        lum[i:i+len(z)]=z
        for j,arr in enumerate(z,i):
            key=seq[j]
            rows.append(dict(offset=j,index=key,sha=sha(arr),**loc[key]))
        if (i//a.batch+1)%32==0 or len(rows)==n:
            lum.flush()
            tr.write_rows(folder/'targets.csv',rows)
            progress()
    replay=[]
    for pos in [0,113,3206,n//2,n-1]:
        i=pos//a.batch*a.batch
        actual=render(i)
        diff=int(np.max(np.abs(lum[i:i+len(actual)].astype(np.int16)-actual.astype(np.int16))))
        assert diff==0
        replay.append(dict(i=i,max_pixel_error=diff,count=len(actual)))
    del lum
    tr.atomic_json(folder/'finished.json',dict(config=cfg,sha=tr.digest(target),table=tr.digest(folder/'targets.csv'),
        replay=replay,device=torch.cuda.get_device_name(),torch=str(torch.__version__),time=stamp()))
    checked(folder)

class Mixed:
    """Reuse the same training frame drawn by the rotating pool for each substitution."""
    def __init__(self,stream,folder,rate):
        assert 0<rate<1 and 48<=stream.p<=88
        self.lum,self.meta,self.slots=checked(folder)
        self.source=stream
        self.rate=rate
        self.seed=stream.seed
        self.p=stream.p
        self.standard=stream.get
        stream.get=self.get
    def get(self,i):
        x,y,t,meta=self.standard(i)
        rng=np.random.default_rng([self.seed,446383,i])
        p=self.p
        pool=self.source
        for j,(idx,u,v,k) in enumerate(meta):
            if rng.random()>=self.rate:continue
            frame=idx*self.slots
            detail=1 if k>1 else int(rng.integers(2))
            which=(self.slots//2)*detail+int(rng.integers(self.slots//2))
            row=self.meta[frame+which]
            assert int(row['index'])//4==idx and int(row['detail'])==detail
            du,dv=map(int,rng.integers(4,96-p-3,size=2))
            u,v=int(row['top'])+du,int(row['left'])+dv
            # The frame just sampled by the main stream is always in the CPU pool.
            begin=i//pool.every
            sites=np.flatnonzero(pool.order[begin:begin+pool.capacity]==idx)
            assert len(sites)
            low,high=pool.images[(int(sites[0])+begin)%pool.capacity][:2]
            x[j]=low[u:u+p,v:v+p]
            y[j]=high[4*u:4*(u+p),4*v:4*(v+p)]
            t[j]=self.lum[frame+which,4*du:4*(du+p),4*dv:4*(dv+p),None]
            meta[j]=[idx,u,v,-1-which]
        return x,y,t,meta

def verify(a):
    tr.PATCH=64
    tr.BATCH=6
    folder=ROOT/a.name
    args=['mentor',971552,.51,50]
    stream=TeacherStream(*args,capacity=16,device='cpu')
    mix=Mixed(stream,folder,.55)
    saved=[]
    extra=0
    counts=0
    for i in range(15):
        x,y,t=stream.sample(None)
        if i<12:continue
        saved.append((x,y,t))
        for j,(idx,u,v,k) in enumerate(stream.history[-1]):
            low,high=tr.get_pair(stream.train[idx],False)
            if k<0:
                pos=idx*mix.slots-1-k
                row=mix.meta[pos]
                target=mix.lum[pos]
                a0=u-int(row['top'])
                b0=v-int(row['left'])
                extra+=1
            else:
                row=stream.records[idx]
                target=stream.pix[int(row['offset']):int(row['end'])].reshape(high.shape[:2])
                a0,b0=u,v
            for seen,want in ((x[j],low[u:u+64,v:v+64]),(y[j],high[4*u:4*u+256,4*v:4*v+256]),
                                (t[j],target[4*a0:4*a0+256,4*b0:4*b0+256,None])):
                assert np.array_equal(want,seen.permute(1,2,0).mul(255).round().byte().numpy())
            counts+=1
    assert 0<extra<counts
    stream.close()
    other=TeacherStream(*args,offset=12,capacity=16,device='cpu')
    Mixed(other,folder,.55)
    for prior in saved:
        actual=other.sample(None)
        assert all(torch.equal(a,b) for a,b in zip(prior,actual))
    other.close()
    record=dict(triples=counts,secondary=extra,resumed=len(saved),sha=tr.digest(folder/'finished.json'))
    tr.atomic_json(folder/'checked.json',record)
    print(stamp(),record,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--slots',type=int,choices=[2,4],default=2)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    assert a.name.isidentifier() and 1<=a.batch<=8
    setup()
    with exclusive(ROOT/a.name):
        make(a)
        verify(a)
