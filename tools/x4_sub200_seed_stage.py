"""One isolated stage of the locked CUST-S random-seed replication."""
import argparse
from pathlib import Path
import numpy as np
import train_x4_sub200 as trainer
from x4_sub200 import ROOT
from x4_four_eval import read, tr, stamp, SHA

STUDY=ROOT/'seeds'
SEEDS=(42,123,2024,3407,8888)
STEPS={'b1':10500,'b2':41000,'rt':20000,'r2':110000,'r3':50000,'r4t':18000}
assert sum(STEPS.values())==249500

def args_for(seed, stage):
    assert seed in SEEDS and stage in STEPS
    orig=read(ROOT/stage/'config.json')
    n=list(STEPS).index(stage)
    rng=np.random.SeedSequence([seed,n,0x535234]).generate_state(2)
    source=orig['init'] if stage=='b1' else f'seeds/s{seed}/'+orig['init']
    args=trainer.argument_parser().parse_args([stage,'--init',source])
    for k in vars(args):
        if k in orig and k not in ('init','seed','bank_seed'):
            setattr(args,k,orig[k])
    args.seed=seed if n==0 else int(rng[0])
    args.bank_seed=int(rng[1])
    assert orig['checkpoints'][-1]==args.steps and STEPS[stage] in orig['checkpoints']
    return args

def run(seed,stage):
    a=args_for(seed,stage)
    dest=STUDY/f's{seed}'/stage
    orig=read(ROOT/stage/'config.json')
    if stage=='b1':assert tr.digest(ROOT/a.init)==orig['source']
    else:
        src=ROOT/a.init
        assert src.is_file() and src.resolve().is_relative_to(dest.parent.resolve())
        if src.name=='initial.pt':
            assert tr.digest(src)==read(src.parent/'check.json')['sha']
        else:
            prev=src.parent.name
            rec=read(src.parent/'valid.json')[-1]
            assert rec['step']==STEPS[prev] and rec['sha']==tr.digest(src)
    assert tr.digest(tr.MAN/'train_x4.csv')==orig['train_sha']
    assert tr.digest(tr.MAN/'valid_x4.csv')==orig['valid_sha']
    if orig['teacher_sha']:assert orig['teacher_sha']==SHA
    def check_status(state):
        cfg=state['cfg']
        if state['stage']=='loading' or state['stage']=='complete':
            for key in ('spec','n','train_sha','valid_sha','teacher_sha','checkpoints','extra_manifest',
                        'overlap_audit','mentor_manifest','secondary_sha','focus_sha','structure_sha'):
                assert cfg.get(key)==orig.get(key),key
            assert cfg['seed']==a.seed and cfg['bank_seed']==a.bank_seed
            if stage=='rt':
                assert cfg['transition_start']['source']==f'seeds/s{seed}/b2/ema_041000.pt'
    trainer.train(a,run_dir=dest,on_status=check_status,until=STEPS[stage],stop_file=STUDY/'STOP')
    status=read(dest/'status.json')
    if status['stage']=='paused':raise SystemExit(75)
    assert status['stage']=='complete' and status['step']==STEPS[stage]
    rec=read(dest/'valid.json')[-1]
    assert rec['step']==STEPS[stage] and rec['sha']==tr.digest(dest/(rec['tag']+'.pt'))
    print(stamp(),'verified',seed,stage,rec['sha'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed',choices=SEEDS,type=int)
    p.add_argument('stage',choices=STEPS)
    opt=p.parse_args()
    run(opt.seed,opt.stage)
