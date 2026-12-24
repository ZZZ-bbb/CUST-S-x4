"""Compare a memory-bounded FP32 attention candidate to PyTorch SDPA for the exact x4 shapes."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch.nn import functional as F
import x4_sub200_cuda as module
from x4_compact_speed import bench
from x4_four_eval import tr
from x4_sub200 import ROOT,setup

def tile(cu,x,rows):
    _,groups,_,n,d=x.shape
    assert d==24
    out=torch.empty_like(x[0])
    cu('win'+str(rows),groups*((n+rows-1)//rows)*256,x,out,groups*n,n)
    return out

@torch.inference_mode()
def run(a):
    setup()
    module.SOURCE=Path(__file__).with_name('x4_sub200_attention.cu')
    cu=module.Kernels(torch.device('cuda',0))
    data=[]
    for p in (16,12,14,15,18,20,22,24,26):
        n=p*p
        count=(180*320+n-1)//n
        inp=torch.randn((3,count,1,n,24),device='cuda')
        q,k,v=inp.unbind()
        def main():return F.scaled_dot_product_attention(q,k,v,scale=30**(-.5)).contiguous()
        base=main()
        detail=dict(side=p,groups=count,sdpa=bench(main,8,a.rounds)['ms'])
        for r in (32,48,64):
            name='win'+str(r)
            actual=tile(cu,inp,r)
            err=(actual-base).abs()
            detail[name+'_peak']=float(err.max())
            detail[name+'_rms']=float(err.square().mean().sqrt())
            assert detail[name+'_rms']<1e-5 and detail[name+'_peak']<2e-4
            detail[name]=bench(lambda:tile(cu,inp,r),8,a.rounds)['ms']
        data.append(detail)
        print(p,*[f"{tag}={detail[tag]:.4f}" for tag in ('sdpa','win32','win48','win64')],flush=True)
    tr.write_rows(ROOT/(a.name+'.csv'),data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--rounds',type=int,default=7)
    run(p.parse_args())
