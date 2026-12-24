"""Latency of the three validated patch schedules before selecting a model. One pass per input."""
import copy
import torch
from x4_compact import OUT,setup,from_ema,count
from x4_compact_fast import deploy,load_deploy,Consistency
from x4_compact_speed import latency
from x4_compact_probe import fold
from train_x4 import atomic_json


if __name__=='__main__':
    setup()
    models={'EMA':from_ema().cuda()}
    for off,gain in [(0,1.),(4,1.05),(6,1.06),(8,1.08)]:
        m=load_deploy(OUT/'v2_init.pt')
        m=fold(m,off,gain,1.1 if off else 1.)
        models[f'p{off}']=Consistency(m).eval().cuda() if off else m.cuda()
    stats=latency(models,[(64,64),(192,320),(240,320),(320,480)],5)
    atomic_json(OUT/'schedule_latency.json',dict(bench=stats,device=torch.cuda.get_device_name(),
                                              params={k:count(m) for k,m in models.items()}))
