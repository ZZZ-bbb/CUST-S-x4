"""Lock a deployment path before full evaluation. Default verification is DIV2K only."""
import argparse
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from x4_sub200 import ROOT,setup,check
from x4_sub200_speed import choose,sources
from x4_four_eval import OUT,SHA,TEACHER,tr,read,stamp
from x4_four_review import paired_effect
from x4_recovery_holdout import exclusive
from audit_bicubic import scores
from train_x4_sub200 import publish

def speed_details(name,path,mode):
    folder=ROOT/'timing'/name
    rec=read(folder/'results.json')
    assert rec['sha']==tr.digest(path) and rec['parent']==SHA
    assert rec['model_code']==sources(path) and not rec['tf32'] and rec['batch']==1
    assert rec['csv_sha']==tr.digest(folder/'fps.csv') and rec['rounds']>=7
    values={}
    for s in ('720p','1080p'):
        info=rec['shapes'][s]
        for tag in ('parent',mode):
            item=info[tag]
            assert len(item['observations'])==rec['rounds']
            assert abs(item['fps']-1000./np.median(item['observations']))<1.e-8
        assert abs(info[mode]['gain']-100*(info[mode]['fps']/info['parent']['fps']-1))<1.e-7
        values[s]={k:info[mode][k] for k in ('fps','gain','base','ms','lo','hi')}
    return values

def verify(name,root):
    folder=ROOT/root/name
    record=read(folder/'summary.json')
    assert record['params']<200000 and record['parent']==SHA
    assert tr.digest(ROOT/record['path'])==record['sha'] and record['model_code']==sources(ROOT/record['path'])
    assert record['csv_sha']==tr.digest(folder/'per_image.csv')
    assert record['lock_sha']==tr.digest(folder/'selection.json')
    sel=read(folder/'selection.json')
    assert all(record[k]==v for k,v in sel.items())
    rows=tr.read_csv(folder/'per_image.csv')
    assert len(rows)==sum(record['counts'].values())==record['n']
    for key in ('psnr','ssim','delta','ds'):
        assert abs(math.fsum(float(v[key]) for v in rows)/len(rows)-record['pooled'][key])<1.e-9
    return record

def quality(stats):
    keys=['psnr','ssim','delta','ds','reference','reference_ssim']
    def mean(k):return math.fsum(float(r[k]) for r in stats)/len(stats)
    d=np.array([[float(r['delta']),float(r['ds'])] for r in stats])
    eff=paired_effect(stats,d,'student','parent')
    return dict(n=len(stats),**{k:mean(k) for k in keys},loss=-mean('delta'),
                under=int((d[:,0]>-.15).sum()),p90=float(np.quantile(-d[:,0],.9)),
                lo=-eff['hi'],hi=-eff['lo'],passed=mean('delta')>-.15)

def prepare(a,path):
    speed=speed_details(a.timing,path,a.mode) if a.timing else None
    locked={}
    if a.split=='test':
        from x4_benchmark import SIZE
        selected=verify(a.valid,'valid')
        assert selected['sha']==tr.digest(path) and selected['mode']==a.mode
        assert selected['n']==100 and selected['pooled']['passed']
        assert speed
        if getattr(a,'paired_fast',None):
            # An optional reproducibility control may measure raw PyTorch
            # quality on a fast deployment that has ALREADY passed. It must
            # have the identical file, implementation and timing session.
            assert a.mode=='torch' and not a.matched and a.paired_fast.isidentifier()
            other=verify(a.paired_fast,'test')
            assert other['mode']=='fast' and other['matched'] and other['n']==328
            assert other['sha']==selected['sha']==tr.digest(path)
            assert other['timing']==a.timing==selected['timing']
            assert other['timing_sha']==selected['timing_sha']==tr.digest(ROOT/'timing'/a.timing/'results.json')
            assert other['model_code']==selected['model_code'] and other['path']==a.model
            assert other['pooled']['passed'] and other['matched_pooled']['passed']
            proof=read(ROOT/'timing'/a.timing/'results.json')
            assert all(v['fast']['matched_gain']>=50 for v in proof['shapes'].values())
        else:
            assert all(v['gain']>=50 for v in speed.values())
        locked=dict(valid=a.valid,valid_sha=tr.digest(ROOT/'valid'/a.valid/'summary.json'))
        if getattr(a,'paired_fast',None):
            locked.update(paired_fast=a.paired_fast,paired_fast_sha=tr.digest(ROOT/'test'/a.paired_fast/'summary.json'))
        counts=SIZE
        manifest='test.csv'
    else:
        counts={'DIV2K':100}
        manifest='valid_x4.csv'
    if a.timing:locked.update(timing=a.timing,timing_sha=tr.digest(ROOT/'timing'/a.timing/'results.json'))
    assert tr.digest(TEACHER)==SHA and a.name.isidentifier()
    expected=OUT/('locked_'+a.split)
    original=read(expected/'verified.json')
    assert original['config']['model_sha']==SHA
    assert original['audit']['score_file_sha']==tr.digest(expected/'per_image.csv')
    ref=tr.read_csv(expected/'per_image.csv')
    assert len(ref)==sum(counts.values())
    labels=['parent',a.mode]
    if a.matched:
        labels.append('parent_fast')
        assert a.timing and 'parent_fast' in read(ROOT/'timing'/a.timing/'results.json')['shapes']['720p']
        if a.split=='test':assert selected.get('matched',False)
    models={key:choose(path,key) for key in labels}
    n=check(models[a.mode])
    assert n<200000 and check(models['parent'])==296013
    cfg=dict(tag=a.name,split=a.split,path=a.model,mode=a.mode,sha=tr.digest(path),params=n,parent=SHA,
          parent_file=tr.digest(expected/'per_image.csv'),model_code=sources(path),manifest=tr.digest(tr.MAN/manifest),
          device=torch.cuda.get_device_name(),dtype='FP32',tf32=False,torch=str(torch.__version__),counts=counts,
          scores='8-bit RGB rounded and clamped, Y BT.601 PSNR and SSIM with 4 HR pixels removed',**locked)
    if a.matched:
        cfg['matched']=True
        cfg['fast_parent_code']=tr.digest(Path(__file__).with_name('x4_sub200_tune.py'))
        assert cfg['fast_parent_code']==read(ROOT/'timing'/a.timing/'results.json')['same_kernels_ref']
    return cfg,models,ref,speed

@torch.no_grad()
def run(a):
    setup()
    path=ROOT/a.model
    assert path.resolve().is_relative_to(ROOT.resolve())
    cfg,models,ref,speed=prepare(a,path)
    folder=ROOT/a.split/a.name
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'selection.json'
    if lock.exists():assert read(lock)==cfg
    else:tr.atomic_json(lock,cfg)
    lock_sha=tr.digest(lock)
    if (folder/'summary.json').exists():
        existing=verify(a.name,a.split)
        print('Already checked',existing['pooled'],flush=True)
        return
    print(stamp(),'locked',lock_sha,flush=True)
    start=time.monotonic()
    n=len(ref)
    stats=tr.read_csv(folder/'per_image.csv')
    def status(phase):
        print(stamp(),phase,len(stats),'of',n,round(time.monotonic()-start,2),'s',flush=True)
        if a.live:
            fair=None
            if a.matched:
                v=read(ROOT/'timing'/a.timing/'results.json')
                fair={s:z[a.mode] for s,z in v['shapes'].items()}
            publish(name=a.name,n=cfg['params'],stage='scoring',step=len(stats),steps=n,unit=' 张',speed=speed,matched=fair,
                    description='冻结权重后，在同一批图片上重新运行八块基准和压缩版。'+('五套标准测试集。' if a.split=='test' else 'DIV2K 验证集。'))
    status('start')
    if a.split=='test':
        from x4_benchmark import check_manifest,load_images
        from x4_recovery_holdout import disjoint
        rows=check_manifest()
        splits=disjoint(rows)
        def get(row):return load_images(row)
    else:
        rows=tr.get_rows(False)[1]
        splits={'train_x4.csv':800}
        def get(row):return tr.get_pair(row,False)
    def key(r):return r.get('dataset','DIV2K'),r['id']
    base={key(r):r for r in ref}
    assert len(rows)==len(base)==n and set(key(r) for r in rows)==set(base)
    assert [key(r) for r in stats]==[key(r) for r in rows[:len(stats)]]
    def consume(data):
        row,tasks=data
        ref=base[key(row)]
        values={k:list(map(float,v.result())) for k,v in tasks.items()}
        p,s=values[a.mode]
        u,v=values['parent']
        assert np.isfinite([p,s,u,v]).all()
        ep=abs(u-float(ref['psnr']))
        es=abs(v-float(ref['ssim']))
        assert ep<.0001 and es<.0001,(row['id'],ep,es)
        stats.append(dict(dataset=key(row)[0],id=row['id'],psnr=p,ssim=s,reference=u,reference_ssim=v,delta=p-u,ds=s-v,
                          reference_repeat_error=ep,ssim_repeat_error=es))
        if a.matched:
            a0,b0=values['parent_fast']
            assert np.isfinite([a0,b0]).all()
            stats[-1].update(parent_fast=a0,parent_fast_ssim=b0,delta_matched=p-a0,ds_matched=s-b0)
        if len(stats)%10==0 or len(stats)==n:
            tr.write_rows(folder/'per_image.csv',stats)
            status('running')
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending=[]
        for row in rows[len(stats):]:
            low,high=get(row)
            x=torch.from_numpy(low.copy()).to('cuda').permute(2,0,1)[None].float().div_(255.)
            tasks={}
            for label,model in models.items():
                sr=model(x)
                assert sr.shape==(1,3,*high.shape[:2]) and torch.isfinite(sr).all()
                out=sr[0].clamp(0,1).mul(255.).round().byte().permute(1,2,0).cpu().numpy()
                tasks[label]=pool.submit(scores,high,out,4)
            pending.append((row,tasks))
            if len(pending)>=2:consume(pending.pop(0))
        for v in pending:consume(v)
    assert len(stats)==n and tr.digest(lock)==lock_sha and tr.digest(path)==cfg['sha'] and sources(path)==cfg['model_code']
    pooled=quality(stats)
    groups={}
    for name,num in cfg['counts'].items():
        subset=[s for s in stats if s['dataset']==name]
        assert len(subset)==num
        groups[name]=quality(subset)
    macro={k:float(np.mean([v[k] for v in groups.values()])) for k in ['psnr','ssim','delta','ds','reference','reference_ssim','loss']}
    summary=dict(**cfg,lock_sha=lock_sha,n=n,seconds=round(time.monotonic()-start,2),pooled=pooled,groups=groups,
        macro=macro,reference_repeat_error=max(float(t['reference_repeat_error']) for t in stats),
        csv_sha=tr.digest(folder/'per_image.csv'),speed=speed,train_counts=splits)
    if a.matched:
        other=[dict(v,reference=v['parent_fast'],reference_ssim=v['parent_fast_ssim'],delta=v['delta_matched'],ds=v['ds_matched']) for v in stats]
        summary['matched_pooled']=quality(other)
        summary['matched_groups']={k:quality([r for r in other if r['dataset']==k]) for k in groups}
    tr.atomic_json(folder/'summary.json',summary)
    verify(a.name,a.split)
    print(stamp(),'Verified',a.split,a.name,'loss',pooled['loss'],'macro loss',macro['loss'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--split',default='valid',choices=['valid','test'])
    p.add_argument('--mode',default='fast',choices=['torch','fast','ordered'])
    p.add_argument('--valid')
    p.add_argument('--timing')
    p.add_argument('--live',action='store_true')
    p.add_argument('--matched',action='store_true')
    p.add_argument('--paired-fast',help='Only for a secondary PyTorch control of an already verified CUDA release')
    a=p.parse_args()
    if a.paired_fast:assert a.split=='test' and a.mode=='torch' and not a.matched
    assert a.name.isidentifier()
    with exclusive(ROOT/a.split/a.name):run(a)
