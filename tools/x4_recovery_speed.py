"""Interleaved, warm, GPU-only speed measurements for the exact evaluated weights."""
import argparse
import torch
import numpy as np
from x4_recovery_eval import BASE,FOLDER,load,D4,setup,tr,read,count
from x4_compact_speed import latency


@torch.no_grad()
def test(args):
    setup()
    models,meta={},{}
    for tag in args.labels:
        report=read(FOLDER/tag/'summary.json')
        source=BASE/report['file']
        assert report['name']==tag and report['sha']==tr.digest(source)
        net=load(source,'cuda')
        assert count(net)==report['parameters']
        if report['passes']>1:net=D4(net,report['passes']).eval()
        meta[tag]={k:report[k] for k in ('sha','parameters','passes','file')}
        models[tag]=net
    shapes=[(180,320),(270,480)]
    if args.more:shapes.append((360,640))
    results={}
    for idx,shape in enumerate(shapes):
        if args.live:
            from x4_four_eval import update
            update(stage='fps_running',name=args.name,step=idx,steps=len(shapes),point=dict(
                       shape=list(shape),rounds=args.rounds,labels=args.labels),
                   extra_cfg=None,extra_loss=[],extra_valid=[],loss_target=.15)
        results.update(latency(models,[shape],args.rounds))
    csv=[]
    for shape,entries in results.items():
        for tag,r in entries.items():
            ms=np.asarray(r['observations'])
            assert len(ms)==args.rounds and np.all(ms>0)
            r.update(fps=1000/r['ms'],p25=float(np.quantile(1000/ms,.25)),p75=float(np.quantile(1000/ms,.75)))
            csv.append(dict(lr_hxw=shape,variant=tag,params=meta[tag]['parameters'],passes=meta[tag]['passes'],
                         ms=r['ms'],fps=r['fps'],fps_p25=r['p25'],fps_p75=r['p75'],peak_extra_mib=r['extra_mib']))
    path=FOLDER/args.name
    path.mkdir(exist_ok=True)
    tr.atomic_json(path/'speed.json',dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),dtype='FP32',
            batch=1,tf32=False,timer='GPU synchronized CUDA events excluding input and output transfer',
            rounds=args.rounds,models=meta,shapes=results))
    tr.write_rows(path/'speed.csv',csv)
    if args.live:
        update(stage='fps_done',name=args.name,step=len(shapes),steps=len(shapes),
               point=dict(rounds=args.rounds,labels=args.labels))
    print('Verified',args.name,len(csv),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('labels',nargs='+')
    p.add_argument('--rounds',type=int,default=13)
    p.add_argument('--more',action='store_true')
    p.add_argument('--live',action='store_true')
    test(p.parse_args())
