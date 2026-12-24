"""Evaluate frozen alternative six/seven-block weights on DIV2K validation only.

Run after x4_depth_fit.py completes. Uses the same full-image metric helpers and
reference as x4_four_eval.py. Optional CUDA event timings should be collected
only with other SR jobs stopped.
"""
import argparse
from pathlib import Path
import time

import torch
import numpy as np

from x4_depth_model import DEPTH_ROOT,load_depth,param_count,windows_for
from x4_four_eval import validate,pairs,setup,reference,tr,count,read,SHA,stamp,teacher


def selected(depths=(6,7)):
    run=read(DEPTH_ROOT/'screen.json')
    assert run['teacher']==SHA
    assert run['complete'] and len(run['trials'])==28
    assert run['calibration_sha']==tr.digest(DEPTH_ROOT/'calibration.json')
    result=[]
    for depth in depths:
        chosen=run['selection'][str(depth)]
        assert chosen==max((r for r in run['trials'] if r['depth']==depth),key=lambda r:r['psnr'])
        f=DEPTH_ROOT/chosen['file']
        assert tr.digest(f)==chosen['sha']
        result.append(f)
    return result


def inspect(path):
    source=Path(path).resolve()
    assert source.is_relative_to(DEPTH_ROOT.resolve()) and source.suffix=='.pt'
    cfg=torch.load(source,map_location='cpu',weights_only=True)
    model=load_depth(source)
    stages=cfg['keep']
    assert cfg['count']==count(model)==param_count(len(stages))
    assert tuple(q.patch_size for q in model.core.feats)==windows_for(stages)
    return dict(tag=source.stem,path=source.relative_to(DEPTH_ROOT).as_posix(),
                sha=tr.digest(source),params=cfg['count'],keep=stages,windows=cfg['windows'])


@torch.inference_mode()
def evaluate(paths,tag='valid',timings=False):
    setup()
    assert tag.isidentifier()
    start=time.monotonic()
    folder=DEPTH_ROOT/tag
    folder.mkdir(exist_ok=True)
    entries=[inspect(path) for path in paths]
    assert len(entries)==len(set(r['tag'] for r in entries))
    cfg=dict(source=SHA,items=entries,dataset='DIV2K validation 0801 to 0900',
             manifest=tr.digest(tr.MAN/'valid_x4.csv'),device=torch.cuda.get_device_name(),
             torch=str(torch.__version__),precision='FP32 TF32 off',
             scoring='RGB uint8 BT.601 Y. Four HR border pixels excluded. Single pass, half-code correction.')
    path=folder/'protocol.json'
    if path.exists():assert read(path)==cfg
    else:tr.atomic_json(path,cfg)
    valid,data=pairs()
    assert len(valid)==len(reference())==100
    scores=[]
    models={}
    for entry in entries:
        path=DEPTH_ROOT/entry['path']
        net=load_depth(path,'cuda')
        ident=entry['tag']
        def progress(i,n):
            print(stamp(),ident,i,n,flush=True)
        score=validate(net,valid,data,folder,ident,progress)
        records=tr.read_csv(folder/(ident+'.csv'))
        assert len(records)==score['n']==100
        assert all(row['id']==d['id'] for row,d in zip(valid,records))
        for metric in ('psnr','ssim','delta','ds'):
            assert abs(float(np.mean([float(r[metric]) for r in records]))-score[metric])<1.e-8
        assert tr.digest(path)==entry['sha']
        row=dict(**entry,**{k:v for k,v in score.items() if k!='tag'},
                 passes=score['delta']>-.15,csv_sha=tr.digest(folder/(ident+'.csv')))
        scores.append(row)
        tr.atomic_json(folder/'valid.json',scores)
        print('DEPTH',len(entry['keep']),'parameters',entry['params'],'PSNR',row['psnr'],
              'delta',row['delta'],'SSIM',row['ssim'],'delta>-0.15',row['passes'],flush=True)
        models[ident]=net
    tr.write_rows(folder/'summary.csv',scores)
    if timings:
        from x4_compact_speed import latency
        del data
        torch.cuda.empty_cache()
        models={'eight':teacher(),**models}
        measured=latency(models,[(180,320),(270,480)],13)
        for group in measured.values():
            for stats in group.values():
                stats['fps']=1000/stats['ms']
        tr.atomic_json(folder/'latency.json',dict(protocol=cfg,shapes=measured,rounds=13,
            timing='CUDA events, randomized model order, batch 1, median, excludes codec and host transfers.'))
    print('Completed',round(time.monotonic()-start,1),'seconds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depths',nargs='+',type=int,choices=[6,7],default=[6,7])
    p.add_argument('--weights',nargs='+',help='Custom .pt paths relative to runs/x4/depth_alt')
    p.add_argument('--tag',default='valid',help='Separate output folder for different weights')
    p.add_argument('--timings',action='store_true')
    a=p.parse_args()
    paths=[DEPTH_ROOT/w for w in a.weights] if a.weights else selected(a.depths)
    evaluate(paths,a.tag,a.timings)
