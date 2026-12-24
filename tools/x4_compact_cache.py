"""GPU sampler for previously computed compact SR training targets (no test data)."""
import json
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from train_x4 import get_rows, get_pair, digest, MAN, read_csv
from x4_compact import OUT
from x4_compact_targets import S, CHANNELS


class PairedCache:
    def __init__(self, folder, patch, batch):
        directory=OUT/folder
        info=json.loads((directory/'cache.json').read_text(encoding='utf-8'))
        meta=info['config']
        self.meta=meta
        self.channels=meta['channels']
        assert info['finished'] and self.channels in (51,CHANNELS) and meta['patch']==S
        assert (self.channels==51)==(meta['teacher_sha'] is None)
        assert info['sha']==digest(directory/'pack.npy') and 41<=patch<=S
        self.sha=info['sha']
        self.patch=patch
        self.batch=batch
        train,self.valid=get_rows(False)
        if meta['dataset']=='DIV2K':
            assert digest(MAN/'train_x4.csv')==meta['manifest']
        else:
            assert meta['dataset']=='Flickr2K' and digest(MAN/'flickr2k_x4_unique.csv')==meta['manifest']
            train=read_csv(MAN/'flickr2k_x4_unique.csv')
        raw=np.load(directory/'pack.npy',mmap_mode='c',allow_pickle=False)
        self.n=len(raw)
        assert raw.shape==(len(info['positions']),S,S,self.channels) and raw.dtype==np.uint8
        # Check the LR/HR coordinates and polyphase ordering on independent entries.
        by_id={r['id']:r for r in train}
        for i in (0,self.n//2,self.n-1):
            dataset,k,top,left=info['positions'][i]
            assert dataset==meta['dataset']
            x,y=get_pair(by_id[k],False)
            assert np.array_equal(raw[i,:,:,:3],x[top:top+S,left:left+S])
            expected=y[top*4:(top+S)*4,left*4:(left+S)*4]
            actual=raw[i,:,:,3:51].reshape(S,S,4,4,3).transpose(0,2,1,3,4).reshape(4*S,4*S,3)
            assert np.array_equal(expected,actual)
        self.cache=torch.empty((self.n,S,S,self.channels),dtype=torch.uint8,device='cuda')
        for i in range(0,self.n,32):
            self.cache[i:i+32].copy_(torch.from_numpy(raw[i:i+32]))
        del raw
        self.cache=self.cache.view(-1,self.channels)
        self.vpairs=[]
        for r in self.valid:
            pair=get_pair(r,False)
            self.vpairs.append(tuple(torch.from_numpy(v.copy()).permute(2,0,1)[None].cuda() for v in pair))
        self.axis=torch.arange(patch,device='cuda')

    def sample(self,gen):
        p,b=self.patch,self.batch
        ids=torch.randint(self.n,(b,),generator=gen,device='cuda')
        lo=torch.randint(S-p+1,(2,b),generator=gen,device='cuda')
        addr=ids*S*S+lo[0]*S+lo[1]
        sel=addr[:,None,None]+self.axis[None,:,None]*S+self.axis
        tile=self.cache.index_select(0,sel.flatten()).view(b,p,p,self.channels)
        lr=tile[...,:3].permute(0,3,1,2)
        n=(self.channels-3)//48
        rgb=tile[...,3:].reshape(b,p,p,n,4,4,3).permute(3,0,6,1,4,2,5).reshape(n,b,3,p*4,p*4)
        batch=tuple(q.float().div_(255) for q in (lr,*rgb))
        return batch if n==2 else (*batch,None)


def distill(sr,hr,tg,mix,fft,kind):
    # All losses are functions of the same RGB crop, after any spatial augmentation.
    err=sr-hr
    l1=err.abs().mean()
    assert 0<=mix<=1 and (tg is not None or mix==0)
    target=sr-tg if mix else None
    kd=target.abs().mean() if mix else l1.new_zeros(())
    if kind=='rgb':
        value=(1-mix)*l1+mix*kd
    elif kind=='gated' and mix:
        with torch.no_grad():
            # Trust the teacher chiefly where it beats the current student, using
            # the training target on 8 x 8 HR regions. Bound support near zero error.
            avg=lambda t:F.avg_pool2d(t.abs().mean(1,keepdim=True),8,8)
            cur,other=avg(err),avg(tg-hr)
            trust=torch.sigmoid(6*(cur-other)/(cur+other+.003))
            trust=F.interpolate(trust,size=sr.shape[-2:],mode='nearest')
        kd=(trust*target.abs()).mean()
        value=(1-mix)*l1+mix*kd
    elif kind=='psnr':
        def logmse(z):
            lum=.299*z[:,0]+.587*z[:,1]+.114*z[:,2]
            return .01*torch.log1p(lum.square().mean((1,2))/.000025).mean()
        value=.25*l1+.75*((1-mix)*logmse(err)+mix*logmse(target) if mix else logmse(err))
    elif kind=='gated':
        value=l1
    else:
        raise ValueError(kind)
    if fft:
        freq=torch.view_as_real(torch.fft.rfft2(err)).abs().mean()
        value=value+fft*freq
    return value,l1.detach(),kd.detach()
