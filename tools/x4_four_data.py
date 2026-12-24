"""Optional training extension using aligned DIV2K and deduplicated Flickr2K pairs.

The GPU keeps four 112x112 LR windows per image. Samples are uniformly drawn
inside those windows; the standard paired ablation uses the original full DIV2K.
No benchmark images or metrics are read by this module.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time
import numpy as np
import torch

from x4_four_eval import ROOT,tr,setup,read

FLICKR='457a7f401edcc0d923cc6aafa796b9f1f125fc69e5784ae77965aaa731cd959a'
CHECK='db526ac95538c2eb26a744675094d95e64c4ed32a51d189e17a419fd00fa954b'
SIDE=112
PER_IMAGE=4


def descriptions():
    train,valid=tr.get_rows(False)
    f=tr.MAN/'flickr2k_x4_unique.csv'
    audit=tr.MAN/'flickr2k_overlap.csv'
    assert tr.digest(f)==FLICKR and tr.digest(audit)==CHECK
    flickr=tr.read_csv(f)
    assert len(flickr)==2591 and all(r['split']=='train' and r['dataset']=='Flickr2K' and r['scale']=='4' for r in flickr)
    assert all(r[key].startswith('train/Flickr2K/') and (tr.ROOT/r[key]).is_file() for r in flickr for key in ('lr','hr'))
    rows=train+flickr
    assert len(rows)==3391 and min(min(int(r[k]) for k in ['lr_width','lr_height']) for r in rows)>=SIDE
    for key in ('lr_sha256','hr_sha256'):
        hashes={r[key] for r in rows}
        assert len(hashes)==len(rows) and hashes.isdisjoint({r[key] for r in valid})
    # The previously generated overlap audit contains counts only.
    checks=tr.read_csv(audit)
    assert all(int(r['shared_with_flickr2k_hr'])==int(r['shared_with_flickr2k_lr'])==0
               for r in checks if r['manifest']!='flickr2k_x4.csv')
    return rows,valid


def sample_sites(rows,seed):
    gen=np.random.default_rng(seed)
    result=[]
    for row in rows:
        h,w=(int(row[k]) for k in ('lr_height','lr_width'))
        # Draw independently by image, stratifying the four window origins.
        y1,x1=(h-SIDE)//2,(w-SIDE)//2
        points=[]
        for y0,y2 in ((0,y1),(y1+1,h-SIDE)):
            for x0,x2 in ((0,x1),(x1+1,w-SIDE)):
                y,x=gen.integers([y0,x0],[y2+1,x2+1])
                points.append(dict(dataset=row['dataset'],id=row['id'],y=int(y),x=int(x)))
        result.append(points)
    return result


def crop_window(pair):
    row,sites=pair
    x,y=tr.get_pair(row,False)
    tile=np.empty((PER_IMAGE,SIDE,SIDE,51),np.uint8)
    for i,s in enumerate(sites):
        a,b=s['y'],s['x']
        lo=x[a:a+SIDE,b:b+SIDE]
        high=y[4*a:4*(a+SIDE),4*b:4*(b+SIDE)]
        tile[i,:,:,:3]=lo
        tile[i,:,:,3:]=high.reshape(SIDE,4,SIDE,4,3).transpose(0,2,1,3,4).reshape(SIDE,SIDE,48)
    return tile


class Extended(tr.Data):
    def __init__(self,folder,bank_seed):
        assert tr.PATCH<=SIDE and tr.DEVICE=='cuda'
        self.images,self.valid=descriptions()
        sites=sample_sites(self.images,bank_seed)
        self.train=[x for p in sites for x in p]
        total=len(self.train)*SIDE**2
        self.pilot=False
        self.axis=torch.arange(tr.PATCH,device=tr.DEVICE)
        self.mask=None
        free,_=torch.cuda.mem_get_info()
        assert free>total*51+3*2**30
        self.pix=torch.empty((total,51),device=tr.DEVICE,dtype=torch.uint8)
        self.index=torch.tensor([(k*SIDE*SIDE,SIDE,SIDE) for k in range(len(self.train))],device=tr.DEVICE)
        start=time.monotonic()
        print('DF2K selected images',len(self.images),'cached windows',len(self.train),'GiB',round(total*51/2**30,2),flush=True)
        dg=hashlib.sha256()
        with ThreadPoolExecutor(3) as workers:
            m=PER_IMAGE*SIDE*SIDE
            for first in range(0,len(self.images),18):
                part=zip(self.images[first:first+18],sites[first:first+18])
                for idx,tile in enumerate(workers.map(crop_window,part),first):
                    dg.update(tile)
                    self.pix[idx*m:(idx+1)*m].copy_(torch.from_numpy(tile.reshape(-1,51)))
                if first%360==0:print('decoded',first,'seconds',round(time.monotonic()-start,2),flush=True)
        tr.write_rows(folder/'bank.csv',self.train)
        info=dict(seed=bank_seed,images=len(self.images),div2k=800,flickr2k_unique=2591,tiles=len(self.train),side=SIDE,
                  sites_sha=tr.digest(folder/'bank.csv'),pixel_sha=dg.hexdigest(),manifest=FLICKR,overlap=CHECK)
        if (folder/'bank.json').exists():assert info==read(folder/'bank.json')
        tr.atomic_json(folder/'bank.json',info)
        self.vpairs=[]
        for r in self.valid:
            a,b=tr.get_pair(r,False)
            self.vpairs.append(tuple(torch.from_numpy(t.copy()).to(tr.DEVICE).permute(2,0,1)[None] for t in (a,b)))
        print('mixed cache ready',info,flush=True)


def check():
    setup()
    rows,_=descriptions()
    sites=sample_sites(rows,4459)
    assert len(sites)==3391
    for i in (0,457,799,800,1883,2926,3390):
        row=rows[i]
        x,y=tr.get_pair(row,False)
        tiles=crop_window((row,sites[i]))
        for s,t in zip(sites[i],tiles):
            a,b=s['y'],s['x']
            hr=t[:,:,3:].reshape(SIDE,SIDE,4,4,3).transpose(0,2,1,3,4).reshape(SIDE*4,SIDE*4,3)
            assert np.array_equal(hr,y[a*4:(a+SIDE)*4,b*4:(b+SIDE)*4])
            assert np.array_equal(t[:,:,:3],x[a:a+SIDE,b:b+SIDE])
    print('Checked unique DIV2K + Flickr2K manifests, 28 windows, LR and HR pixels bit-exact.')


if __name__=='__main__':check()
