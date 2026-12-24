"""Cross-check overlap reuse for regular, thin, odd and triple-overlap cases."""
import argparse
import copy
import torch
from x4_compact_share import sharing
from x4_compact import setup, OUT, count,from_ema
from x4_compact_fast import load_deploy,Consistency
from x4_compact_speed import latency
from train_x4 import atomic_json,digest


@torch.inference_mode()
def check(a):
    setup()
    shapes=[(1,3,80,80),(2,3,57,63),(1,3,92,95),(1,3,61,67)]
    report={}
    for source in (a.full,a.thin):
        model=load_deploy(OUT/source).double()
        reference=copy.deepcopy(model)
        findings=[]
        for shape in shapes:
            x=torch.rand(shape,dtype=torch.float64)
            target=reference(x)
            for method in ['reuse','stream']:
                net=sharing(model,method)
                result=net(x)
                err=float((result-target).abs().max())
                assert count(net)==count(reference) and err<1e-8,(err,shape,method)
                findings.append(dict(shape=list(shape),method=method,max_abs=err))
        report[source]=dict(sha=digest(OUT/source),checks=findings)
        print(source,max(q['max_abs'] for q in findings),flush=True)
    atomic_json(OUT/'share_check.json',report)
    if a.gpu:
        models={'EMA':from_ema().cuda()}
        for src,tag in [(a.full,'wide'),(a.thin,'thin')]:
            for method in ['regular','reuse','stream']:
                models[tag+'_'+method]=Consistency(sharing(load_deploy(OUT/src),method)).cuda().eval()
        info=latency(models,[(64,64),(192,320),(320,480)],a.rounds)
        atomic_json(OUT/'share_speed.json',dict(measured=info,device=torch.cuda.get_device_name(),rounds=a.rounds,source=report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',default='full01/ema_005000.pt')
    p.add_argument('--thin',default='refit01/refit.pt')
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--rounds',type=int,default=5)
    check(p.parse_args())
