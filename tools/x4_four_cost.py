"""Compare four and eight blocks without other workloads on the GPU for timings."""
import argparse
from pathlib import Path
import torch
import numpy as np
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import sdpa_kernel,SDPBackend

from x4_four import load_four,PARAMS,WINDOWS
from x4_four_eval import ROOT,SHA,teacher,read
from x4_compact import count,setup
from train_x4 import digest,atomic_json

SHAPES=[(64,64),(180,320),(192,320),(240,320),(270,480),(320,480),(360,640)]


@torch.no_grad()
def measure(weight, gpu=False):
    setup()
    device='cuda' if gpu else 'cpu'
    nets={'eight':teacher(device),'four':load_four(weight,device)}
    assert list(map(count,nets.values()))==[296013,PARAMS]
    assert tuple(b.patch_size for b in nets['four'].core.feats)==WINDOWS
    info=dict(sha=digest(weight),reference=SHA,device=torch.cuda.get_device_name() if gpu else 'cpu',
              torch=str(torch.__version__),params={k:count(v) for k,v in nets.items()},
              dtype='fp32',tf32=False,batch=1,shapes={})
    if gpu:
        from x4_compact_speed import latency
        info['protocol']='CUDA events, interleaved random order, 13 rounds. No file I/O or other SR jobs.'
        stats=latency(nets,SHAPES,13)
        for shape,res in stats.items():
            a,b=res['eight']['ms'],res['four']['ms']
            res.update(speedup=a/b,saved=1-b/a)
            for k in ['eight','four']:
                vals=res[k]['observations']
                res[k].update(p25=float(np.quantile(vals,.25)),p75=float(np.quantile(vals,.75)))
            info['shapes'][shape]=res
        atomic_json(ROOT/'latency.json',info)
        return
    info['protocol']='PyTorch FlopCounterMode: conv, linear, dense attention matrix products with real padded shapes. FMA=2. Elementwise ops, sorting and memory access excluded.'
    for h,w in SHAPES:
        x=torch.rand(1,3,h,w)
        result={}
        for k,m in nets.items():
            with sdpa_kernel(SDPBackend.MATH),FlopCounterMode(display=False) as counter:
                y=m(x)
            assert y.shape==(1,3,h*4,w*4) and y.isfinite().all()
            ops={str(name):int(value) for name,value in counter.get_flop_counts()['Global'].items()}
            result[k]=dict(flops=counter.get_total_flops(),operators=ops)
            assert sum(ops.values())==result[k]['flops']
        result['saved']=1-result['four']['flops']/result['eight']['flops']
        assert 0<result['saved']<0.5
        info['shapes'][f'{h}x{w}']=result
        print(h,w,*(result[k]['flops']/1e9 for k in nets),result['saved'],flush=True)
        atomic_json(ROOT/'flops.json',info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--weights',default=str(ROOT/'prune/cut_1278.pt'))
    a=p.parse_args()
    measure(Path(a.weights),a.gpu)
