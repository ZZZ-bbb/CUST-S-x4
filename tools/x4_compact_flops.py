"""Compute covered FLOPs on independent CUST-EMA and compact x4 models."""
import argparse
import torch
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import sdpa_kernel,SDPBackend
from x4_compact import setup,OUT,from_ema
from x4_compact_fast import load_deploy
from train_x4 import atomic_json,digest


@torch.no_grad()
def calculate(weight,output='flops.json',full=False):
    setup()
    models=dict(EMA=from_ema(),compact=load_deploy(weight))
    data={}
    shapes=[(64,64),(192,320)]
    if full:shapes=[(64,64),(180,320),(192,320),(240,320),(270,480),(320,480),(360,640)]
    for h,w in shapes:
        x=torch.rand(1,3,h,w)
        example={}
        for name,model in models.items():
            # Fused CPU flash SDPA is opaque to torch 2.5's counter. Count the
            # two dense BMM equivalents for all attention calls, including padding.
            with sdpa_kernel(SDPBackend.MATH),FlopCounterMode(display=False) as counter:
                pred=model(x)
            assert pred.shape==(1,3,h*4,w*4)
            assert counter.get_total_flops()>0
            example[name]=dict(params=sum(p.numel() for p in model.parameters()),flops=counter.get_total_flops(),
                               by_op={str(k):int(v) for k,v in counter.get_flop_counts()['Global'].items()})
        data[f'{h}x{w}']=example
        print(h,w,example,flush=True)
    atomic_json(OUT/output,dict(sha=digest(weight),data=data,attention='dense equivalent including shape padding, math SDPA',multiply_add=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=str)
    p.add_argument('--out',default='flops.json')
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    calculate(OUT/a.model,a.out,a.full)
