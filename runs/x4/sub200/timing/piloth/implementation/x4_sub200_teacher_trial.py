"""Check whether a second frozen RGB teacher offers complementary train-only supervision.

Uses only the direct x4 reconstruction. There are no masks, auxiliary heads or
latent feature objectives. Never read a benchmark or validation input here.
"""
import argparse,time
import numpy as np
import torch
from x4_sub200 import ROOT,setup
from x4_sub200_hybrid import load
from x4_four_eval import SHA,tr,teacher,stamp,read
from x4_four_data import FLICKR,CHECK
import x4_sst_encoder as sst

def raw_tiles():
    folder=ROOT/'bank1'
    cfg=read(folder/'cache.json')
    assert cfg['config']['source']==FLICKR and cfg['config']['audit']==CHECK
    assert cfg['config']['div']==tr.digest(tr.MAN/'train_x4.csv')
    assert cfg['config']['side']==96 and cfg['config']['windows']==4
    assert cfg['locations']==tr.digest(folder/'training.csv') and cfg['sha']==tr.digest(folder/'df2k.npy')
    records=tr.read_csv(folder/'training.csv')
    pixels=np.load(folder/'df2k.npy',mmap_mode='r',allow_pickle=False)
    assert pixels.shape==(13564,96,96,51) and len(records)==13564
    return records,pixels,cfg

def sample(pixels,ids):
    arr=torch.tensor(pixels[ids],device='cuda').float()/255.
    x=arr[...,:3].permute(0,3,1,2).contiguous()
    y=arr[...,3:].reshape(-1,96,96,4,4,3).permute(0,5,1,3,2,4).reshape(-1,3,384,384)
    return x,y

def luminance(z):
    v=z.clamp(0,1).float()*255
    return .299*v[:,0]+.587*v[:,1]+.114*v[:,2]

def metric(d):
    return -10*torch.log10(d.square().mean((1,2))/255**2+1.e-12)

@torch.inference_mode()
def trial(a):
    setup()
    folder=ROOT/'probe'/a.name
    folder.mkdir(exist_ok=False,parents=True)
    records,pixels,cfg=raw_tiles()
    # One random crop and one texture-biased crop per pair of source images.
    rng=np.random.default_rng(37015)
    ordered=rng.permutation(3391)[:a.n]
    ids=[]
    for j,i in enumerate(ordered):
        choices=[k for k in range(4*i,4*i+4) if int(records[k]['detail'])==j%2]
        ids.append(int(rng.choice(choices)))
    assert len(ids)==a.n and len({(records[i]['dataset'],records[i]['id']) for i in ids})==a.n
    fixed=teacher('cuda').core
    net=load(ROOT/a.model,'cuda').core
    extra=sst.load_teacher()
    assert not any(t.requires_grad for t in extra.parameters())
    settings=dict(student=a.model,sha=tr.digest(ROOT/a.model),parent=SHA,extra=sst.SHA,bank=cfg['sha'],
        indices=ids,metric='96x96 train LR, shave 16 HR, full-range floating luma dB, before consistency',batch=a.batch,
        supervision='Direct RGB reconstruction only, no representation loss, no generated images.')
    tr.atomic_json(folder/'selection.json',settings)
    rows=[]
    duration=[]
    start=time.monotonic()
    def update():
        if not a.live:return
        from train_x4_sub200 import publish
        from x4_sub200 import check
        publish(name=a.name,stage='calibration',n=check(net),step=len(rows),steps=len(ids),unit=' 个图块',
                elapsed=round(time.monotonic()-start,1),title='辅助监督对照',
                description='只在真实 DF2K 训练图块上比较学生、八块版和 SST-XL+ 的最终重建图像。')
    update()
    for pos in range(0,len(ids),a.batch):
        batch=ids[pos:pos+a.batch]
        x,y=sample(pixels,batch)
        s,p=net(x),fixed(x)
        torch.cuda.synchronize()
        t0=time.monotonic()
        v=extra(x)
        torch.cuda.synchronize()
        duration.append((time.monotonic()-t0)/len(x))
        assert v.shape==s.shape==y.shape==p.shape and torch.isfinite(v).all() and v.dtype==torch.float32
        def cropped(q):return luminance(q)[:,16:-16,16:-16]
        gt,lite,orig,big=map(cropped,(y,s,p,v))
        values=torch.stack([metric(z-gt) for z in (lite,orig,big,.5*(big+orig),.5*(lite+orig),.5*(lite+big))],1)
        for idx,stats in zip(batch,values.cpu().numpy()):
            student,base,strong,mix,old_avg,new_avg=map(float,stats)
            row=dict(index=idx,detail=int(records[idx]['detail']),student=student,original=base,extra=strong,
                     gain=strong-base,mean_pair=mix,blend_change=new_avg-old_avg)
            rows.append(row)
        if len(rows)%32==0 or len(rows)==len(ids):
            tr.write_rows(folder/'per_tile.csv',rows)
            update()
            print(stamp(),len(rows),'seconds',round(time.monotonic()-start,1),'gain',round(np.mean([r['gain'] for r in rows]),5),flush=True)
    summary={}
    for key in ('all',0,1):
        part=[r for r in rows if key=='all' or r['detail']==key]
        avg={k:float(np.mean([r[k] for r in part])) for k in ('student','original','extra','gain','mean_pair','blend_change')}
        summary[str(key)]=dict(n=len(part),wins=sum(r['gain']>0 for r in part),**avg)
    result=dict(config=settings,groups=summary,seconds_per_tile=float(np.median(duration)),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    tr.atomic_json(folder/'summary.json',result)
    print(stamp(),summary['all'],'sec/tile',result['seconds_per_tile'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--live',action='store_true')
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--n',type=int,default=192)
    a=p.parse_args()
    assert a.name.isidentifier() and a.n%2==0 and 8<=a.n<=3390
    trial(a)
