"""Serial, resumable replication of the six-stage S training recipe, on one GPU."""
from pathlib import Path
import argparse
import contextlib
import ctypes
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
import psutil

from x4_sub200_seed_stage import STUDY,ROOT,STEPS,SEEDS,args_for,read,tr,stamp,SHA

TOOLS=Path(__file__).resolve().parent
BASE=TOOLS.parent
PUBLIC=BASE/'dashboard/dist/samples/sub200/seeds.json'
LOGS=STUDY/'logs'
ORDER=('b1','b2','hybm','rma5','rt','r2','c3p','r3','r4t','ptv1357','test')
DATASETS=('Set5','Set14','BSD100','Urban100','Manga109')
TOTAL=sum(STEPS.values())
STOP=STUDY/'STOP'
STUDY.mkdir(exist_ok=True,parents=True)
LOGS.mkdir(exist_ok=True)
EXPECTED={k:read(ROOT/k/'status.json')['elapsed']*(n/read(ROOT/k/'config.json')['steps'])+5 for k,n in STEPS.items()}
EXPECTED.update(hybm=70,rma5=4,c3p=4,ptv1357=4,test=65)

def atomic(path,obj):
    for k in range(30):
        try:
            tr.atomic_json(path,obj)
            return
        except PermissionError:
            if k==29:raise
            time.sleep(.1)

def lock_config():
    hashes={}
    for phase in ORDER[:-1]:
        hashes[phase]=tr.digest(ROOT/phase/'config.json')
    cfg=read(ROOT/'selection/sfreeze.json')
    assert cfg['spec']==read(ROOT/'ptv1357/config.json')['spec']
    assert cfg['parameters']==198873 and cfg['ref']==SHA
    assert cfg['sha']==tr.digest(ROOT/cfg['path'])
    for key,value in cfg['implementation'].items():assert tr.digest(TOOLS/key)==value,key
    fixed=['cal8c/initial.pt','selection/sfreeze.json','mentor/finished.json','sstbank/finished.json',
           'focus6/finished.json','probe/structcheck/checked.json','release/srelease/per_image.csv']
    files={f:tr.digest(ROOT/f) for f in fixed}
    assert files[fixed[0]]==read(ROOT/'b1/config.json')['source']
    codes=['x4_sub200_seed_stage','train_x4_sub200','x4_sub200_seed_convert','x4_sub200_windows',
           'x4_sub200_retarget','x4_sub200_structure','x4_sub200_focus','x4_sub200_teacher',
           'x4_sub200_secondary','x4_sub200_stream','x4_sub200_fade','x4_sub200_transition',
           'x4_sub200_margin','x4_four_step','x4_compact_cache','x4_four_eval']
    stage_args={str(s):{k:vars(args_for(s,k)) for k in STEPS} for s in SEEDS}
    all_seeds=[n for stages in stage_args.values() for a in stages.values() for n in (a['seed'],a['bank_seed'])]
    assert len(set(all_seeds))==len(all_seeds)
    payload=dict(seeds=list(SEEDS),stages=list(ORDER),updates=STEPS,recipe_sha=hashes,parameters=198873,
                 initial=files[fixed[0]],parent=SHA,training_code={f:tr.digest(TOOLS/(f+'.py')) for f in codes},
                 fixed=files,settings=stage_args,calibration_seed=73534,
                 score='parent_fast minus student_fast PSNR-Y in dB, 5 datasets equally weighted, sample sd with ddof=1',
                 selection='No test selection. Fixed original EMA steps, original S excluded from seed statistics.')
    file=STUDY/'protocol.json'
    if file.is_file():
        existing=read(file)
        assert existing['protocol']==payload,'Seed protocol or code changed'
    else:atomic(file,dict(created=stamp(),protocol=payload))
    return tr.digest(file)

def read_if(f,empty=None):
    return read(f) if f.exists() else empty

def publish(active=None,overall='running',error=None):
    rows=[]
    costs={k:[] for k in STEPS}
    left={k:0. for k in ORDER}
    for seed in SEEDS:
        d=STUDY/f's{seed}'
        r=dict(seed=seed,stage='queued',phase='',step=0,steps=0,done=0,total=TOTAL,valid=None,
               macro=None,micro=None,losses=None)
        for phase in ORDER:
            f=d/phase
            if phase in STEPS:
                n=STEPS[phase]
                st=read_if(f/'status.json',{})
                step=min(st.get('step',0),n)
                r['done']+=step
                if step or (active==(seed,phase)):
                    status=st.get('stage','loading')
                    r.update(phase=phase,step=step,steps=n,
                             stage=status if status in ('training','validation','paused') else 'preparing')
                    if status=='validation':
                        r.update(processed=st.get('processed',0),images=st.get('total',100))
                    vals=read_if(f/'valid.json',st.get('val',[]))
                    if vals:r.update(valid=-vals[-1]['delta'],validPhase=phase,validStep=vals[-1]['step'])
                if step==n and st.get('stage')=='complete':
                    costs[phase].append(st['elapsed']+5)
                else:
                    if step>=2500:
                        costs[phase].append((st['elapsed']-10)*n/step+15)
                    left[phase]+=1-step/n
            elif phase=='test':
                record=read_if(d/'result.json')
                if record is not None:
                    assert record['seed']==seed and r['done']==TOTAL
                    r.update(stage='complete',phase='test',step=328,steps=328,macro=record['macro']['loss'],
                             micro=record['pooled']['loss'],losses=[record['groups'][ds]['loss'] for ds in DATASETS])
                else:
                    left[phase]+=1
                    if active==(seed,phase):
                        r.update(stage='testing',phase='test',step=0,steps=328)
            else:
                if not (f/'initial.pt').exists():left[phase]+=1
                if active==(seed,phase):
                    r.update(stage='preparing',phase=phase,step=0,steps=0)
        if active and seed==active[0] and overall in ('paused','failed'):
            r['stage']=overall
        rows.append(r)
    eta=0.
    for k in left:
        dur=EXPECTED[k]
        if costs.get(k):dur=statistics.median(costs[k])
        eta+=dur*left[k]
    now=dt.datetime.now().astimezone().isoformat(timespec='seconds')
    data=dict(updated=now,stage=overall,etaSeconds=round(eta) if overall in ('running','complete') else None,
              totalSteps=len(SEEDS)*TOTAL,completedSteps=sum(r['done'] for r in rows),runs=rows,error=error)
    atomic(STUDY/'progress.json',data)
    atomic(PUBLIC,data)
    return data

def good(seed,k):
    d=STUDY/f's{seed}'
    if k=='test':
        rec=read_if(d/'result.json')
        return rec is not None and rec['seed']==seed and rec['weights_sha']==tr.digest(d/'ptv1357/initial.pt')
    f=d/k
    cfg=read_if(f/'config.json')
    if not cfg:return False
    orig=read(ROOT/k/'config.json')
    init=orig['init'] if k=='b1' else f'seeds/s{seed}/'+orig['init']
    assert cfg['init']==init and cfg['spec']==orig['spec']
    assert cfg['source']==tr.digest(ROOT/init)
    if k in STEPS:
        opt=args_for(seed,k)
        assert cfg['seed']==opt.seed and cfg['bank_seed']==opt.bank_seed
        v=read_if(f/'status.json',{})
        if v.get('stage')!='complete' or v['step']!=STEPS[k]:return False
        q=read(f/'valid.json')[-1]
        assert q['step']==STEPS[k] and q['sha']==tr.digest(f/(q['tag']+'.pt'))
        assert q['n']==100
    else:
        proof=read(f/('train_check.json' if k=='hybm' else 'check.json'))
        assert proof['sha']==tr.digest(f/'initial.pt') and cfg['parameters']==198873
    return True

def command(seed,phase):
    if phase=='test':return ['tools/x4_sub200_seed_eval.py','--root',str(STUDY),'--seed',str(seed)]
    task='stage' if phase in STEPS else 'convert'
    return ['tools/x4_sub200_seed_'+task+'.py',str(seed),phase]

def existing(cmd):
    matches=[]
    for proc in psutil.process_iter(['pid','name']):
        if not (proc.info['name'] or '').lower().startswith('python'):continue
        try:
            line=proc.cmdline()
            if line[-len(cmd):]==cmd and Path(proc.cwd()).resolve()==BASE:
                matches.append(proc)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    assert len(matches)<2,('duplicate workers',cmd)
    return matches[0] if matches else None

def invoke(seed,k,cmd):
    tag=f's{seed}-{k}'
    with (LOGS/(tag+'.log')).open('ab') as out,(LOGS/(tag+'.err')).open('ab') as err:
        p=existing(cmd)
        if p is not None:
            print(stamp(),'observing active worker',p.pid,cmd,flush=True)
        else:
            print(stamp(),'starting',cmd,flush=True)
            p=psutil.Popen([sys.executable,'-B','-u',*cmd],stdout=out,stderr=err,cwd=BASE,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        atomic(STUDY/'worker.json',dict(seed=seed,phase=k,pid=p.pid,supervisor=os.getpid(),cmd=cmd))
        while True:
            try:
                code=p.wait(timeout=5)
                break
            except (psutil.TimeoutExpired,subprocess.TimeoutExpired):
                publish((seed,k))
        if code==75 or STOP.exists():raise InterruptedError
        if code:
            raise RuntimeError(f'{tag} failed, exit code {code}. See logs/{tag}.err')

@contextlib.contextmanager
def prevent_idle_sleep():
    # Per-thread Windows execution request only. No changes to power settings.
    if os.name=='nt':
        import msvcrt
        lock=(STUDY/'worker.lock').open('a+b')
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        request=ctypes.windll.kernel32.SetThreadExecutionState
        request.argtypes=[ctypes.c_uint]
        request.restype=ctypes.c_uint
        print('keep system awake during training',bool(request(0x80000001)),flush=True)
    try:yield
    finally:
        if os.name=='nt':
            request(0x80000000)
            lock.close()

def run():
    active=None
    try:
        digest=lock_config()
        print(stamp(),'protocol',digest,'pid',os.getpid(),flush=True)
        publish()
        for seed in SEEDS:
            for phase in ORDER:
                active=(seed,phase)
                if STOP.exists() or (STUDY/f's{seed}'/phase/'STOP').exists():raise InterruptedError
                if good(seed,phase):continue
                assert lock_config()==digest
                if phase=='test':
                    # Freeze the single deployment checkpoint before opening test images.
                    d=STUDY/f's{seed}'
                    assert all(good(seed,k) for k in ORDER[:-1])
                    sha=tr.digest(d/'ptv1357/initial.pt')
                    rec=dict(protocol_sha=digest,seed=seed,weights_sha=sha,params=198873,
                             selected_steps=STEPS,config={k:tr.digest(d/k/'config.json') for k in ORDER[:-1]})
                    if (d/'freeze.json').exists():assert read(d/'freeze.json')['record']==rec
                    else:atomic(d/'freeze.json',dict(time=stamp(),record=rec))
                publish(active)
                cmd=command(seed,phase)
                for attempt in range(2):
                    try:
                        invoke(seed,phase,cmd)
                        assert good(seed,phase),(seed,phase)
                        break
                    except RuntimeError:
                        if attempt:raise
                        print(stamp(),'retrying from last saved checkpoint',seed,phase,flush=True)
                        time.sleep(12)
                print(stamp(),'verified',seed,phase,flush=True)
                publish(active)
            invoke(seed,'summary',['tools/x4_sub200_seed_eval.py','--root',str(STUDY),'--summary'])
            # On resume, later seeds may already have valid complete results.
            finished=read(STUDY/'summary.json')['completed']
            assert SEEDS.index(seed)<len(finished) and finished==list(SEEDS[:len(finished)])
            publish()
        final=publish(None,'complete')
        assert final['completedSteps']==TOTAL*len(SEEDS)
        print(stamp(),'complete',flush=True)
    except InterruptedError:
        publish(active,'paused')
        print(stamp(),'paused',active,flush=True)
    except Exception as exc:
        traceback.print_exc()
        label=' '.join(map(str,active or ('protocol',)))
        publish(active,'failed',label+' · '+type(exc).__name__+' · 请检查训练日志')
        raise
    finally:
        atomic(STUDY/'worker.json',dict(supervisor=None,updated=stamp()))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Validate the plan and print its digest without training')
    cmdline=parser.parse_args()
    if cmdline.check:print(lock_config())
    else:
        with prevent_idle_sleep():run()
