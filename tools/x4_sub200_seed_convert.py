"""Replay a CUST-S calibration or geometry change inside one seed directory (CPU)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import argparse
import uuid
from types import SimpleNamespace

import x4_sub200_retarget as calibration
import x4_sub200_windows as windows
from x4_sub200_seed_stage import SEEDS, STEPS, STUDY, ROOT, read, tr
from x4_sub200_hybrid import load
import torch

SWITCHES=('hybm','rma5','c3p','ptv1357')

def convert(seed,name,check_original=False):
    assert name in SWITCHES
    cfg=read(ROOT/name/'config.json')
    root=STUDY/('replay' if check_original else 's'+str(seed))
    root.mkdir(exist_ok=True,parents=True)
    dest=root/name
    parent=cfg['init'].split('/')[0]
    src=(ROOT if check_original and parent in STEPS else root)/cfg['init']
    key=src.relative_to(ROOT).as_posix()
    if parent in STEPS and not check_original:
        valid=read(src.parent/'valid.json')[-1]
        assert valid['tag']+'.pt'==src.name and valid['step']==STEPS[parent]
        assert tr.digest(src)==valid['sha']
    elif parent in SWITCHES:
        assert tr.digest(src)==read(src.parent/'train_check.json')['sha']
    else:assert tr.digest(src)==cfg['source']
    def check(path):
        d=read(path/'config.json')
        assert d['source']==tr.digest(src) and d['init']==key
        assert d['parameters']==198873 and d['spec']==cfg['spec']
        if name=='hybm':
            assert d['sample']==cfg['sample']
            assert d['args']==dict(cfg['args'],source=key,no_window_ffn=[])
            proof=read(path/'train_check.json')
        else:
            assert d['before']==cfg['before']
            proof=read(path/'check.json')
            assert proof['same_weights']
        final=path/'initial.pt'
        assert proof['sha']==tr.digest(final) and proof['source']==tr.digest(src)
        net=load(final,'cpu')
        assert net.spec==cfg['spec']
        if name=='ptv1357':assert net.spec==read(ROOT/'selection/sfreeze.json')['spec']
        if check_original:
            orig=load(ROOT/name/'initial.pt','cpu').state_dict()
            tensors=net.state_dict()
            assert orig.keys()==tensors.keys()
            biggest=max((orig[k]-v).abs().max().item() for k,v in tensors.items())
            print('Original checkpoint replay. Maximum absolute weight error',biggest,flush=True)
            assert biggest==0.
        print('Verified',seed,name,proof['sha'],flush=True)
    if dest.exists():
        check(dest)
        return
    temp=root/('building_'+name+'_'+uuid.uuid4().hex[:10])
    if name=='hybm':
        args=SimpleNamespace(**dict(cfg['args'],source=key,no_window_ffn=[]))
        calibration.run(args,run_dir=temp)
    else:
        windows.setup()
        s=cfg['spec']
        windows.publish(name,key,s['windows'],s['overlap'],s['flank'],s['partition'],
                        s['transient'],s['routes'],s.get('halos'),run_dir=temp)
    check(temp)
    temp.rename(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed',choices=[*SEEDS,0],type=int,help='0 performs a CPU replay on the original inputs only')
    p.add_argument('phase',choices=(*SWITCHES,'replay'))
    a=p.parse_args()
    if a.phase=='replay':
        assert a.seed==0
        for name in SWITCHES:convert(0,name,True)
    else:
        assert a.seed in SEEDS
        convert(a.seed,a.phase)
