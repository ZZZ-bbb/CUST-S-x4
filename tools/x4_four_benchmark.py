"""Lock four-block models using DIV2K only, then perform a single held-out evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from x4_four_review import paired_effect
from x4_four import PARAMS,WINDOWS,load_four
from x4_four_eval import ROOT,SHA,read,reference,teacher,tr,update,setup,count,stamp
from x4_compact import OUT

LOCK=ROOT/'evaluation_lock.json'
CORE={'prefix':'prune/cut_1234.pt','direct':'prune/cut_1278.pt',
      'plain':'pair01/plain_008000.pt','jepa':'pair01/jepa_008000.pt',
      'local':'local01/ema_008000.pt'}


def record(path):
    file=ROOT/path
    assert file.exists() and file.resolve().is_relative_to(ROOT.resolve())
    model=load_four(file)
    assert count(model)==PARAMS==sum(t.numel() for t in model.state_dict().values())
    assert not list(model.buffers()) and len(model.core.feats)==4
    assert tuple(b.patch_size for b in model.core.feats)==WINDOWS
    assert all(v.isfinite().all() and v.dtype==torch.float32 for v in model.parameters())
    parent=file.parent
    table=file.with_suffix('.csv')
    cols=tr.read_csv(table)
    assert [q['id'] for q in cols]==[q['id'] for q in reference()]
    candidates=read(parent/'valid.json')
    val=next(r for r in candidates if r['tag']==file.stem)
    assert val['n']==100 and val['sha']==tr.digest(file)
    s=float(np.mean([float(v['psnr']) for v in cols]))
    assert abs(val['psnr']-s)<1e-8
    return dict(path=path,sha=val['sha'],validation=s,parameters=count(model),valid_sha=tr.digest(table),
                bytes=file.stat().st_size,windows=list(WINDOWS))


def lock(extra):
    tags=dict(CORE)
    assert read(ROOT/'pair01/paired_review.json')['complete']
    assert read(ROOT/'local01/replayed.json')['sampler_state_match']
    for tag,path in extra:
        assert tag.isidentifier() and tag!='eight' and tag not in tags
        tags[tag]=path
    models={k:record(path) for k,path in tags.items()}
    assert len({v['sha'] for v in models.values()})==len(models)
    winner=max(models,key=lambda k:models[k]['validation'])
    cfg=dict(teacher=SHA,models=models,selection=winner,
             criterion='max full-image DIV2K valid Y-PSNR among the listed four-block models; no testing before lock',
             matched=['plain','jepa','local'],primary='pair01 JEPA - plain at 8000 steps',
             precision='FP32, TF32 off. No TTA. Same one-step clipped correction for all models.',
             metrics='rounded uint8 RGB, BT.601 Y, 4 HR pixel border. Per-image mean; paired 20k within-dataset bootstrap.',
             train_manifest=tr.digest(tr.MAN/'train_x4.csv'),valid_manifest=tr.digest(tr.MAN/'valid_x4.csv'))
    if LOCK.exists():assert read(LOCK)==cfg,'test lock already made'
    else:tr.atomic_json(LOCK,cfg)
    print('LOCK',winner,models[winner],flush=True)


def summarize(rows,labels,winner):
    data={}
    for label in labels:
        vals=np.array([[float(row[label+'_'+k]) for k in ('psnr','ssim')] for row in rows])
        assert vals.shape==(len(rows),2) and np.isfinite(vals).all()
        data[label]=vals
    table={name:dict(psnr=float(z[:,0].mean()),ssim=float(z[:,1].mean())) for name,z in data.items()}
    effects={}
    requested=[(k,'eight') for k in labels if k!='eight']
    requested+=[('jepa','plain'),('local','plain'),('local','jepa'),('plain','direct'),(winner,'direct'),(winner,'plain')]
    for cand,base in dict.fromkeys(requested):
        if cand==base:continue
        effects[cand+'_vs_'+base]=paired_effect(rows,data[cand]-data[base],cand,base)
    return dict(n=len(rows),means=table,effects=effects)


@torch.inference_mode()
def evaluate(split):
    # Benchmark imports and filesystem access are deliberately after the selection lock.
    cfg=read(LOCK)
    assert split in ('valid','test')
    assert cfg['teacher']==SHA and cfg['selection']==max(cfg['models'],key=lambda k:cfg['models'][k]['validation'])
    for k,o in cfg['models'].items():assert record(o['path'])==o
    if split=='test':
        assert read(ROOT/'locked_valid/verified.json')['lock_sha']==tr.digest(LOCK)
    from x4_benchmark import check_manifest,SIZE,load_images,tensor,scores
    setup()
    folder=ROOT/('locked_'+split)
    folder.mkdir(exist_ok=True)
    if (folder/'verified.json').exists():
        rep=read(folder/'verified.json')
        assert rep['lock_sha']==tr.digest(LOCK) and rep['csv_sha']==tr.digest(folder/'per_image.csv')
        print('Previously verified',split,flush=True)
        return
    started=time.monotonic()
    source=OUT/('locked_'+split)
    parent=read(source/'verified.json')
    assert parent['config']['model_sha']==SHA and parent['audit']['score_file_sha']==tr.digest(source/'per_image.csv')
    assert parent['config']['manifest']==tr.digest(tr.MAN/('test.csv' if split=='test' else 'valid_x4.csv'))
    rows=check_manifest() if split=='test' else tr.get_rows(False)[1]
    sets=SIZE if split=='test' else {'DIV2K':100}
    assert len(rows)==sum(sets.values())
    old={(r['dataset'],r['id']):r for r in tr.read_csv(source/'per_image.csv')}
    nets={'eight':teacher()}
    nets.update({k:load_four(ROOT/v['path'],'cuda') for k,v in cfg['models'].items()})
    labels=list(nets)
    winner=cfg['selection']
    # Allow restart only from fully scored records on the same locked files.
    signature=dict(split=split,lock_sha=tr.digest(LOCK),manifest=parent['config']['manifest'],
                   labels=labels,selection=winner,dtype='fp32',tf32=False,
                   device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==signature
    else:tr.atomic_json(folder/'protocol.json',signature)
    details=tr.read_csv(folder/'per_image.csv')
    checks=tr.read_csv(folder/'metric_check.csv')
    old_n=len(details)
    order=[(r['dataset'],r['id']) for r in rows]
    assert all(k in old for k in order) and len(set(order))==len(rows)
    assert [(r['dataset'],r['id']) for r in details]==order[:old_n]
    def save():
        if checks:tr.write_rows(folder/'metric_check.csv',checks)
        if details:tr.write_rows(folder/'per_image.csv',details)
        point=dict(split=split,n=len(details),total=len(rows),models=len(labels),winner=winner)
        update(stage='testing' if split=='test' else 'locked_validation',step=len(details),steps=len(rows),point=point,
               extra_cfg=None,extra_valid=[],extra_loss=[],name=winner)
        print(stamp(),point,'seconds',round(time.monotonic()-started,1),flush=True)
    save()
    with ThreadPoolExecutor(3) as pool:
        for j,row in enumerate(rows):
            if j<old_n:continue
            dataset,code=order[j]
            key=dataset,code
            low,high=load_images(row)
            x=tensor(low)/255.
            rec=dict(dataset=dataset,id=code)
            pending={}
            first=j==0 or rows[j-1]['dataset']!=dataset
            last=j==len(rows)-1 or rows[j+1]['dataset']!=dataset
            for label,model in nets.items():
                sr=model(x)
                assert sr.shape==(1,3,*high.shape[:2]) and torch.isfinite(sr).all()
                u=sr.clamp(0,1).mul(255).round()
                rgb=u.byte()[0].permute(1,2,0).cpu().numpy()
                task=pool.submit(scores,high,rgb,4)
                pending[label]=task
                if first or last:
                    p0,q0=tr.metrics(tensor(high),u).tolist()
                    p,q=task.result()
                    assert abs(p0-p)<1e-4 and abs(q0-q)<2e-4
                    checks.append(dict(dataset=dataset,id=code,arm=label,psnr_abs=abs(p-p0),ssim_abs=abs(q-q0)))
            for label,task in pending.items():
                p,q=task.result()
                rec[label+'_psnr']=p
                rec[label+'_ssim']=q
            for metric in ('psnr','ssim'):
                ref=float(old[key][metric])
                rec['eight_replay_'+metric]=abs(rec['eight_'+metric]-ref)
            details.append(rec)
            if len(details)%10==0 or last:save()
    assert len(details)==len(rows) and len(order)==len(set(order))
    report={}
    for dataset,n in sets.items():
        items=[r for r in details if r['dataset']==dataset]
        assert len(items)==n
        report[dataset]=summarize(items,labels,winner)
    pooled=summarize(details,labels,winner)
    if split=='valid':
        for k,v in cfg['models'].items():
            assert abs(v['validation']-pooled['means'][k]['psnr'])<.0002
    largest={m:max(float(r['eight_replay_'+m]) for r in details) for m in ('psnr','ssim')}
    for k,v in cfg['models'].items():assert tr.digest(ROOT/v['path'])==v['sha']
    data=dict(**signature,groups=report,pooled=pooled,seconds=time.monotonic()-started,
              max_ref_replay=largest,csv_sha=tr.digest(folder/'per_image.csv'),
              checks=len(checks),peak_bytes=torch.cuda.max_memory_allocated())
    tr.atomic_json(folder/'verified.json',data)
    flat=[]
    for name,part in list(report.items())+[('overall',pooled)]:
        for tag in labels:
            mean=part['means'][tag]
            effect=part['effects'].get(tag+'_vs_eight',{})
            flat.append(dict(dataset=name,n=part['n'],model=tag,**mean,delta=effect.get('delta',0.),
                    ds=effect.get('ds',0.),lo=effect.get('lo',0.),hi=effect.get('hi',0.)))
    tr.write_rows(folder/'summary.csv',flat)
    print('Means',split,pooled['means'],'parent replay',largest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['lock','valid','test'])
    p.add_argument('--extra',action='append',nargs=2,default=[])
    a=p.parse_args()
    if a.mode=='lock':lock(a.extra)
    else:evaluate(a.mode)
