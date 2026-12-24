"""CPU-only structural sanity checks on held-out training images."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
import sys
import argparse,time,copy
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from x4_sub200 import ROOT,setup,load
from x4_sub200_head import bank
from x4_four_eval import teacher,read,tr

def candidates(net):
    for tag,groups in [('lth_all',range(8)),('lth_last4',range(4,8)),('lth_first4',range(4))]+[('lth_'+str(i),[i]) for i in range(8)]:
        other=copy.deepcopy(net)
        for i in groups:other.core.feats[i].meda.lth=nn.Identity()
        yield tag,other
    for d in [8,4,0]:
        other=copy.deepcopy(net)
        for b in other.core.feats:b.cust.attn.flank=d
        yield 'flank'+str(d),other
    for p in [(16,)*4,(16,18,20,22),(18,20,22,24),(20,)*4,(14,)*4]:
        other=copy.deepcopy(net)
        for i,b in enumerate(other.core.feats):b.patch_size=p[i%4]
        yield 'local_'+'_'.join(map(str,p)),other

@torch.inference_mode()
def run(a):
    setup()
    torch.set_num_threads(4)
    source=teacher('cpu') if not a.model else load(ROOT/a.model)
    ids=read(ROOT/'head8a/split.json')['indices'][:a.tiles]
    raw,_=bank()
    start=time.monotonic()
    q=torch.tensor(raw[ids,16:80,16:80]).float().div_(255)
    low=q[...,:3].permute(0,3,1,2).contiguous()
    high=q[...,3:].reshape(len(q),64,64,4,4,3).permute(0,5,1,3,2,4).reshape(len(q),3,256,256)
    def f(net):
        z=torch.cat([net(u) for u in low.split(3)])
        err=(z-high)[...,12:-12,12:-12]
        return -10*(.299*err[:,0]+.587*err[:,1]+.114*err[:,2]).square().mean((1,2)).log10()
    base=f(source)
    results=[]
    for name,net in candidates(source):
        change=f(net)-base
        row=dict(name=name,mean=float(change.mean()),worst=float(change.min()),best=float(change.max()),seconds=round(time.monotonic()-start))
        results.append(row)
        tr.write_rows(ROOT/(a.name+'.csv'),results)
        print(row,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--model')
    parser.add_argument('--tiles',type=int,default=24)
    run(parser.parse_args())
