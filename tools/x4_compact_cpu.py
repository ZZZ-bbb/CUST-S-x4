"""Small-image wall-clock benchmark of the exported inference model on CPU."""
import argparse
import platform
import time
import numpy as np
import torch
from x4_compact import OUT,from_ema,setup,count
from x4_compact_fast import load_deploy
from train_x4 import digest,atomic_json


@torch.inference_mode()
def main(a):
    setup()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    models=dict(EMA=from_ema(),deploy=load_deploy(OUT/a.weight))
    data={}
    rng=np.random.default_rng(2304)
    for h,w in [(64,64),(128,128),(180,320)]:
        x=torch.rand(1,3,h,w)
        measurements={name:[] for name in models}
        for net in models.values():
            for _ in range(2):
                y=net(x)
                assert y.shape==(1,3,h*4,w*4) and torch.isfinite(y).all()
        for j in range(a.rounds):
            for name in rng.permutation(list(models)):
                begin=time.perf_counter()
                z=models[name](x)
                measurements[name].append(1000*(time.perf_counter()-begin))
                assert torch.isfinite(z).all()
        data[f'{h}x{w}']={k:dict(ms=float(np.median(times)),observations=times) for k,times in measurements.items()}
        print(h,w,[(k,round(np.median(v),3)) for k,v in measurements.items()],flush=True)
    atomic_json(OUT/a.out,dict(sha=digest(OUT/a.weight),threads=a.threads,rounds=a.rounds,
                processor=platform.processor(),torch=str(torch.__version__),hardware=a.processor,
                parameters={name:count(m) for name,m in models.items()},network=data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weight')
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--processor',default='')
    p.add_argument('--out',default='locked_cpu.json')
    main(p.parse_args())
