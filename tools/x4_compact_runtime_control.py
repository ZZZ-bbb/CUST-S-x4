"""Controlled timing with matched local-attention backends, no updates to any weights."""
import torch
import numpy as np
from train_x4 import digest,atomic_json
from x4_compact import OUT,setup,from_ema,count
from x4_compact_fast import load_deploy
from x4_compact_speed import latency
from x4_compact_share import sharing
from x4_cust_dino import SHA


def load():
    students=[load_deploy(OUT/'compact_x4.pt') for _ in range(2)]
    ref=[from_ema() for _ in range(2)]
    sharing(ref[1],'stream')
    sharing(students[0].core,'regular')
    groups=dict(EMA=ref[0],EMA_stream=ref[1],deploy_regular=students[0],deploy=students[1])
    for pair in (ref,students):
        a,b=[x.state_dict() for x in pair]
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    return groups


@torch.inference_mode()
def run():
    setup()
    models=load()
    stats=dict(sha=digest(OUT/'compact_x4.pt'),reference_sha=SHA,device=torch.cuda.get_device_name(),
               torch=str(torch.__version__),tf32=False,dtype='fp32',batch=1,rounds=7,
               params={name:count(m) for name,m in models.items()})
    assert stats['params']==dict(EMA=309213,EMA_stream=309213,deploy_regular=296013,deploy=296013)
    checks=[]
    for model in models.values():model.double()
    for h,w in ((57,83),(86,95)):
        x=torch.rand(1,3,h,w,dtype=torch.float64)
        for name,other in [('EMA','EMA_stream'),('deploy','deploy_regular')]:
            diff=(models[name](x)-models[other](x)).abs().max().item()
            print('FP64',h,w,name,diff,flush=True)
            assert diff<1e-8
            checks.append(dict(h=h,w=w,name=name,max_abs=diff))
    stats['fp64']=checks
    for model in models.values():model.float().cuda()
    stats['network']=latency(models,[(180,320),(270,480),(360,640)],stats['rounds'])
    report={}
    for shape,output in stats['network'].items():
        def reduction(orig,new):
            return 100*(1-output[new]['ms']/output[orig]['ms'])
        report[shape]=dict(EMA_gain_pct=reduction('EMA','EMA_stream'),
                           student_gain_pct=reduction('deploy_regular','deploy'),
                           both_stream_gain_pct=reduction('EMA_stream','deploy'),
                           both_regular_gain_pct=reduction('EMA','deploy_regular'))
    stats['latency_reduction_pct']=report
    atomic_json(OUT/'runtime_control.json',stats)
    print(report,flush=True)


if __name__=='__main__':
    run()
