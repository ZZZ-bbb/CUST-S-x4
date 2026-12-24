"""Publish the audited, locked compact x4 comparison into the existing SR Lab dashboard."""
import argparse
import json
import sys
import shutil
from pathlib import Path

import numpy as np
import cv2
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from x4_compact import OUT,from_ema,setup
from x4_compact_fast import load_deploy
from train_x4 import MAN,read_csv,atomic_json,digest
from x4_benchmark import load_images,tensor,scores
from train_x4_compact import PUB,stamp
from x4_compact_history import update
from audit_bicubic import luminance

DATA=PUB.parent

def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write_png(path,rgb):
    cv2.imencode('.png',rgb[...,::-1])[1].tofile(path)


def detail(gt,size):
    lum=cv2.cvtColor(gt,cv2.COLOR_RGB2GRAY).astype('float32')
    strength=cv2.magnitude(cv2.Sobel(lum,-1,1,0),cv2.Sobel(lum,-1,0,1))
    integral=cv2.integral(strength)
    all_scores=integral[size:,size:]+integral[:-size,:-size]-integral[:-size,size:]-integral[size:,:-size]
    choices=all_scores[4:-4:4,4:-4:4]
    top,left=np.unravel_index(choices.argmax(),choices.shape)
    return int(top*4+4),int(left*4+4)


@torch.inference_mode()
def examples(path,table):
    setup()
    manifest=[r for r in read_csv(MAN/'test.csv') if r['scale']=='4']
    m=load_deploy(path,'cuda')
    ref=from_ema().cuda()
    folder=DATA/'compact'
    folder.mkdir(parents=True,exist_ok=True)
    results=[]
    for dataset in dict.fromkeys(r['dataset'] for r in table):
        group=sorted((r for r in table if r['dataset']==dataset),key=lambda r:float(r['delta']))
        for kind,selected in [('median',group[len(group)//2]),('max',group[-1]),('min',group[0])]:
            row=next(r for r in manifest if r['id']==selected['id'] and r['dataset']==dataset)
            lr,gt=load_images(row)
            x=tensor(lr)/255.
            sr,old=[model(x).clamp(0,1).mul(255).round().byte()[0].permute(1,2,0).cpu().numpy() for model in [m,ref]]
            for rgb,key in [(sr,'psnr'),(old,'reference')]:
                assert abs(scores(gt,rgb,4)[0]-float(selected[key]))<1e-4
            size=min(224,(min(gt.shape[:2])-12)//4*4)
            y,x0=detail(gt,size)
            sr,old,gt=[v[y:y+size,x0:x0+size] for v in (sr,old,gt)]
            diff=np.clip(np.abs(sr.astype(np.int16)-old.astype(np.int16))*16,0,255).astype(np.uint8)
            luminance_gt=luminance(gt)
            gain=np.abs(luminance(old)-luminance_gt)-np.abs(luminance(sr)-luminance_gt)
            tint=np.where((gain>=0)[...,None],np.array([59,231,186]),np.array([255,122,115]))
            dark=np.array([18,28,37])
            overlay=(dark+(tint-dark)*np.clip(np.abs(gain)/3,0,1)[...,None]).round().astype(np.uint8)
            files={}
            for label,rgb in [('model',sr),('EMA',old),('gt',gt),('difference',diff),('gain',overlay)]:
                f=folder/f'{dataset}_{kind}_{label}.png'
                write_png(f,rgb)
                files[label]='/samples/compact/'+f.name
            results.append(dict(dataset=dataset,kind=kind,id=selected['id'],top=y,left=x0,size=size,psnr=float(selected['psnr']),
                                reference=float(selected['reference']),delta=float(selected['delta']),files=files))
    return results


def build(a):
    test=OUT/a.test
    valid=OUT/a.valid
    path=OUT/a.model
    r=read(test/'verified.json')
    v=read(valid/'verified.json')
    speed=read(OUT/a.speed)
    operations=read(OUT/'flops.json')
    audit=read(OUT/'release_audit.json')
    assert digest(path)==audit['model_sha']
    for filename,sha in audit['files'].items():
        assert digest(OUT/filename)==sha
    control=read(OUT/'runtime_control.json')
    assert control['sha']==digest(path) and control['reference_sha']==r['config']['reference_sha']
    matched=[]
    for shape,times in control['network'].items():
        matched.append(dict(shape=shape,**{key:t['ms'] for key,t in times.items()},
                       reduction=control['latency_reduction_pct'][shape]['both_stream_gain_pct']))
    kernel=speed['kernel']
    thin=[dict(n=m['n'],side=m['side'],ms=[m[str(d)]['pv']['ms'] for d in (30,24,16)])
          for m in speed['attention_kernel'].values()]
    equal=read(OUT/'matched_control/test_comparison.json')
    equal_speed=read(OUT/'matched_control/speed.json')
    assert equal['config']['model_sha']==digest(path) and equal_speed['plan']==equal['config']
    assert equal['config']['params']==r['config']['parameters'] and equal['results'][-1]['n']==328
    assert equal['source_sha']==r['audit']['score_file_sha']
    equal_cost=[dict(shape=k,control=v['control']['ms'],deploy=v['deploy']['ms'],
                     timePercent=(v['deploy']['ms']/v['control']['ms']-1)*100)
                for k,v in equal_speed['network'].items()]
    bundle=OUT/'CUST-296K-x4.zip'
    archive=read(OUT/'CUST-296K-x4_audit.json')
    assert r['config']['model_sha']==v['config']['model_sha']==digest(path)==speed['sha']
    assert digest(bundle)==archive['zip_sha'] and digest(path)==archive['files']['compact_x4.pt']==operations['sha']
    assert archive['parameters']==r['config']['parameters'] and not any(archive['byte_max_errors'])
    assert set(operations['data'])==set(speed['network'])
    assert digest(valid/'per_image.csv')==v['audit']['score_file_sha']
    assert r['config']['parameters']<300000 and r['config']['parameters']==r['config']['stored_scalars']
    assert r['audit']['rows']==328 and v['audit']['rows']==100
    assert digest(test/'per_image.csv')==r['audit']['score_file_sha']
    rows=read_csv(test/'per_image.csv')
    assert len(rows)==328
    total=r['results'][-1]
    macro=float(np.mean([row['delta'] for row in r['results'][:-1]]))
    stats=speed['network']['192x320']
    t0,t1=stats['EMA']['ms'],stats['deploy']['ms']
    selected=v['results'][0]
    decision=read(OUT/'selection.json')
    assert decision['sha256']==digest(path) and decision['selected']['params']==r['config']['parameters']
    assert decision['configuration']['source'].startswith(a.run+'/')
    cuts=[-np.inf,-.05,-.02,-.005,0,.005,.02,.05,np.inf]
    histogram=np.histogram([float(r['delta']) for r in rows],bins=cuts)[0].tolist()
    ablation=[d for d in read(OUT/'context_ablation.json')['rows'] if d['split']=='all']
    intermediate={d['name']:d for d in read_csv(OUT/'basis_all/summary.csv')}
    for key,label in [('full','高秩微调'),('raw24','压至 24 维'),('fit24','逐层拟合')]:
        ablation.append(dict(variant=key,label=label,**{t:float(intermediate[key][t]) for t in ('psnr','ssim','delta','ds')}))
    costs=[]
    for shape,measurement in speed['network'].items():
        raw=operations['data'][shape]
        ours,original=measurement['deploy'],measurement['EMA']
        assert raw['compact']['params']==r['config']['parameters']
        costs.append(dict(shape=shape,ms=ours['ms'],ema=original['ms'],timePercent=100*(ours['ms']/original['ms']-1),
                          flop=raw['compact']['flops']/1e9,flopEMA=raw['EMA']['flops']/1e9,
                          memory=ours['extra_mib'],memoryEMA=original['extra_mib']))
    package=dict(results=r['results'],selectedValidation=selected,sha256=digest(path),config=r['config'],audit=r['audit'],
                 histogram=histogram,ablation=ablation,selection=decision,
                 costs=costs,archiveSHA256=archive['zip_sha'],archiveBytes=archive['zip_bytes'],
                 matched=matched,matchedRounds=control['rounds'],thin=thin,
                 equalBudget=dict(results=equal['results'],drift=equal['control_vs_official']['delta'],
                     params=equal['config']['params'],costs=equal_cost,rounds=equal_speed['rounds']),
                 gemmUs=dict(dense=kernel['one_gemm']['ms']*1000,grouped=kernel['batch_gemm']['ms']*1000),
                 costNote=(f"每个尺寸交替测量 {speed['rounds']} 轮，报告预热后的中位数。MiB 为前向时新增的峰值显存。"
                           "GFLOPs 统计卷积与矩阵乘法，乘加按两次运算计，不含排序、插值和逐点操作。"),
                 runtime=f"RTX 3090 · FP32 · 批量 1 · 192 × 320 低清输入。中位前向耗时为 {t1:.2f} ms，EMA 为 {t0:.2f} ms。两者均不含图像解码和传输。",
                 note=(f"同一组 328 张图，双三次 ×4，单次整图推理。逐图等权 Δ PSNR 的 95% 配对区间为 "
                       f"[{total['lo']:+.5f}, {total['hi']:+.5f}] dB，{total['wins']} 张改善，{total['losses']} 张下降。"
                       f"五套数据集等权的差值为 {macro:+.5f} dB。"),
                 samples=examples(path,rows))
    if (OUT/'two_column/report.json').is_file():
        pair=read(OUT/'two_column/report.json')
        assert pair['sha']==digest(path)
        assert pair['cuda_sha']==digest(ROOT/'tools/x4_pair_pv.cu')
        assert pair['python_sha']==digest(ROOT/'tools/x4_compact_two_column.py')
        assert [v['n'] for v in pair['pv']]==[400,484,576,676]
        assert len(pair['validation'])==15
        package['pairPV']=pair
    if (OUT/'replication/report.json').is_file():
        extra=read(OUT/'replication/report.json')
        assert extra['published']==digest(path) and len(extra['runs'])==3
        assert extra['protocol']==digest(OUT/'replication/protocol.json')
        package['repetitions']=extra
    update()
    destination=DATA/'compact'/bundle.name
    temporary=destination.with_suffix('.new')
    shutil.copyfile(bundle,temporary)
    assert digest(temporary)==archive['zip_sha']
    temporary.replace(destination)
    atomic_json(DATA/'compact_per_image.json',rows)
    atomic_json(DATA/'compact_results.json',package)
    current=read(OUT/a.run/'status.json')
    current.update(stage='complete',updated=stamp())
    current['config'].update(params=r['config']['parameters'])
    current['description']=a.description
    current['selected']=True
    atomic_json(PUB,current)
    print('Published',digest(path),total['delta'],macro,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test',default='locked_test')
    p.add_argument('--valid',default='locked_valid')
    p.add_argument('--speed',default='locked_speed.json')
    p.add_argument('--model',default='compact_x4.pt')
    p.add_argument('--run',default='refit24')
    p.add_argument('--description',required=True)
    build(p.parse_args())
