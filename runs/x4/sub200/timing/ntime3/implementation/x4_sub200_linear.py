"""Choose dense FP32 projection layouts for the single-image spatial extent."""
import torch
from torch.nn import functional as F
from x4_sub200 import ROOT,setup
from x4_four_eval import tr,stamp
from x4_compact_speed import bench
import argparse

@torch.no_grad()
def run(a):
    setup()
    h,w=a.h,a.w
    def data(shape):return torch.randn(*shape,device='cuda')
    records=[]
    for inc,out in [(29,48),(48,30),(29,60),(60,30),(29,108),(29,89),(30,30),(30,41),(41,30),(30,68),(68,30),(32,48),(48,32),(32,64),(64,32),(32,32)]:
        x=data([h*w,inc])
        weight=data([out,inc])
        bias=data([out])
        target=F.linear(x,weight,bias)
        p=(-inc)%8
        q=(-out)%8
        inner=12
        obs=dict(cin=inc,cout=out)
        def timeit(label,fn):
            err=(fn()-target).square().mean().sqrt().item()
            assert err<1.e-5,err
            obs[label]=round(bench(fn,inner,a.rounds)['ms'],5)
        def conv():
            z=F.conv2d(x.view(1,h,w,inc).permute(0,3,1,2),weight[:,:,None,None],bias)
            return z.permute(0,2,3,1).reshape(-1,out).contiguous()
        timeit('linear',lambda:F.linear(x,weight,bias))
        timeit('nobias',lambda:F.linear(x,weight)+bias)
        w2=weight.t().contiguous()
        timeit('addmm',lambda:torch.addmm(bias,x,w2))
        timeit('conv',conv)
        w3,b3=F.pad(weight,(0,p,0,q)).contiguous(),F.pad(bias,(0,q)).contiguous()
        x3=F.pad(x,(0,p))
        timeit('pad',lambda:F.linear(F.pad(x,(0,p)) if p else x,w3,b3)[:,:out].contiguous())
        timeit('prep',lambda:F.linear(x3,w3,b3)[:,:out])
        print(obs,flush=True)
        records.append(obs)
    tr.write_rows(ROOT/(a.name+'.csv'),records)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--h',type=int,default=180)
    p.add_argument('--w',type=int,default=320)
    p.add_argument('--rounds',type=int,default=5)
    run(p.parse_args())
