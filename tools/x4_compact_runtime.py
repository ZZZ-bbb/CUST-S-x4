"""Compare inference choices before finalizing a single model. No benchmark images."""
import argparse
import torch
from x4_compact import setup,OUT,count,from_ema
from x4_compact_fast import Consistency
from x4_compact_candidates import model
from x4_compact_speed import latency
from x4_compact_affine import affine
from train_x4 import atomic_json,digest


def run(a):
    setup()
    sources={}
    models={'EMA':from_ema().cuda()}
    for tag in a.choice:
        name,path,offset=tag.split(',')
        sources[name]=dict(file=path,sha=digest(OUT/path),offset=int(offset))
        for method in a.method:
            for reduction in a.reduction:
                net=model(path,int(offset),method)
                net=affine(net,reduction)
                models[f'{name}_{method}_{reduction}']=Consistency(net).eval().cuda()
    sizes=[(64,64),(192,320),(320,480)]
    report=latency(models,sizes,a.rounds)
    atomic_json(OUT/a.output,dict(sources=sources,device=torch.cuda.get_device_name(),latency=report,rounds=a.rounds,
                                 count={k:count(v) for k,v in models.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--choice',nargs='+',default=['r20,basis20_init.pt,6'])
    p.add_argument('--method',nargs='+',default=['regular','reuse','stream'])
    p.add_argument('--reduction',nargs='+',default=['none','local','all'])
    run(p.parse_args())
