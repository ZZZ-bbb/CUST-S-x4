"""Audit one locked final deployment and publish local, reproducible tables."""
from pathlib import Path
import argparse,math,shutil,hashlib
import numpy as np
import torch
from x4_four_eval import tr,read,stamp,PUB,TEACHER,SHA
from x4_sub200 import ROOT,check,setup
from x4_sub200_hybrid import load
from x4_sub200_speed import sources
from x4_sub200_verify import verify,speed_details,quality
from x4_sub200_package import TITLE
from train_x4_sub200 import publish

LABELS={'parent':'原八块','torch':'压缩版 PyTorch','parent_fast':'八块 CUDA 优化','fast':'压缩版 CUDA 优化'}
SIZES={'720p':(320,180),'1080p':(480,270)}
LIMIT=.15

def recipe(checkpoint,transfers=None):
    result=[]
    path=ROOT/checkpoint
    visited=set()
    while path.is_file():
        assert path not in visited
        visited.add(path)
        p=path.parent
        cfg=read(p/'config.json') if (p/'config.json').is_file() else {}
        if not cfg.get('checkpoints'):
            if cfg.get('operation')=='geometry':
                target=ROOT/cfg['init']
                assert tr.digest(target)==cfg['source']
                rec=read(p/'check.json')
                assert rec['sha']==tr.digest(path) and rec['source']==cfg['source']
                before,after=load(target),load(path)
                assert before.spec==cfg['before'] and after.spec==cfg['spec']
                assert check(before)==cfg['parameters']==check(after)
                raw=before.state_dict()
                assert set(raw)==set(after.state_dict())
                assert all(torch.equal(raw[k],v) for k,v in after.state_dict().items())
                if transfers is not None:
                    transfers.append(dict(name=p.name,source=cfg['init'],geometry=cfg['spec']['windows'],sha=tr.digest(path)))
                path=target
                continue
            if 'sample' in cfg and cfg.get('init') and cfg.get('spec',{}).get('branches'):
                calibration=torch.load(path,map_location='cpu',weights_only=True)
                assert calibration['info']['source']==cfg['source']==tr.digest(ROOT/cfg['init'])
                assert calibration['info']['calibration']==tr.digest(p/'config.json')
                assert cfg['parameters']==calibration['count'] and cfg['spec']==calibration['spec']
                sites=cfg['sample']['source_ids']
                assert len(sites)==len(set(sites)) and all(1<=k<=800 for k in sites)
                assert len(sites)==cfg['sample']['fit']+cfg['sample']['diagnostic']
                if transfers is not None:transfers.append(dict(name=p.name,source=cfg['init'],n=cfg['sample']['fit'],
                    size=cfg['sample']['side'],sha=tr.digest(path),config=tr.digest(p/'config.json')))
                path=ROOT/cfg['init']
                continue
            break
        raw=torch.load(path,map_location='cpu',weights_only=True)
        step=raw['info']['step']
        valid=read(p/'valid.json')
        best=next(r for r in valid if r['step']==step)
        assert raw['info']['source']==cfg['source']==tr.digest(ROOT/cfg['init'])
        assert best['sha']==tr.digest(path) and best['n']==100
        assert cfg['train_sha']==tr.digest(tr.MAN/'train_x4.csv') and cfg['valid_sha']==tr.digest(tr.MAN/'valid_x4.csv')
        if cfg.get('teacher_sha'):assert cfg['teacher_sha']==SHA
        if cfg.get('extra_manifest'):assert cfg['extra_manifest']==tr.digest(tr.MAN/'flickr2k_x4_unique.csv')
        row=dict(run=cfg['name'],init=cfg['init'],checkpoint=str(path.relative_to(ROOT).as_posix()),
            steps=step,planned=cfg['steps'],data=cfg['data'],batch=cfg['batch'],patch=cfg['patch'],lr=cfg['lr'],end=cfg['end'],
            bias=cfg.get('bias',0.),kd=cfg['kd'],l1=cfg['l1'],fft=cfg['fft'],beta2=cfg['beta2'],ema=cfg['decay'],
            consistent=cfg.get('consistent',False),
            seed=cfg['seed'],bank_seed=cfg['bank_seed'],valid=best['psnr'],sha=best['sha'])
        if cfg.get('transition'):
            reference=cfg['transition_start']
            assert reference['source_sha']==tr.digest(ROOT/reference['source'])
            row.update(transition=cfg['transition'],prior=reference['source'])
        if (p/'resume.json').exists():
            info=read(p/'resume.json')
            assert info['name']==cfg['name'] and info['config']==tr.digest(p/'config.json')
            row['recovered']=info['step']
        if cfg['data']=='transfer':
            assert tr.digest(ROOT/cfg['mentor']/'finished.json')==cfg['mentor_manifest']
            assert read(ROOT/cfg['mentor']/'finished.json')['config']['source']==SHA
            if cfg.get('focus'):
                focus=ROOT/cfg['focus']
                assert cfg['focus_sha']==read(focus/'checked.json')['sha']==tr.digest(focus/'finished.json')
                pilot=read(focus/'finished.json')['config']
                assert tr.digest(ROOT/pilot['pilot'])==pilot['pilot_sha']
                assert pilot['n']==3391 and pilot['teacher']==SHA
                row['focus']=pilot['pilot']
            if cfg.get('structure'):
                assert not cfg.get('secondary') and not cfg.get('focus')
                path_check=ROOT/'probe'/cfg['structure']/'checked.json'
                assert tr.digest(path_check)==cfg['structure_sha']
                st=read(path_check)
                assert st['mentor']==cfg['mentor_manifest']
                assert st['sampler']==cfg['structure_sampler']==tr.digest(Path(__file__).with_name('x4_sub200_structure.py'))
                row['structure']=cfg['structure']
            if cfg.get('secondary'):
                from x4_sst_encoder import SHA as sst_sha
                other=ROOT/cfg['secondary']
                assert cfg['secondary_sha']==read(other/'checked.json')['sha']==tr.digest(other/'finished.json')
                assert read(other/'finished.json')['config']['source']==sst_sha
                row.update(secondary=cfg['secondary'],secondary_rate=cfg['secondary_rate'])
        if cfg['data'] in ('stream','transfer'):
            samp=read(p/'sampling.json')
            assert samp['location_sha']==tr.digest(p/'locations.npy')
            index=np.load(p/'locations.npy',allow_pickle=False,mmap_mode='r')[:step]
            assert index.shape==(step,cfg['batch'],4) and index[:,:,0].min()>=0 and index[:,:,0].max()<3391
            row['images_used']=len(np.unique(index[:,:,0]))
            if cfg.get('structure'):
                assert set(np.unique(index[:,:,3]))=={1,12}
                row['structure_actual']=float((index[:,:,3]==12).mean())
            if cfg.get('secondary'):
                qty=int((index[:,:,3]<0).sum())
                assert 0<qty<index.shape[0]*index.shape[1]
                row['secondary_actual']=qty/(index.shape[0]*index.shape[1])
        result.append(row)
        path=ROOT/cfg['init']
    return list(reversed(result))

def audited(test_name,package_name):
    r=verify(test_name,'test')
    folder=ROOT/'test'/test_name
    val=verify(r['valid'],'valid')
    assert tr.digest(ROOT/'valid'/r['valid']/'summary.json')==r['valid_sha']
    assert val['sha']==r['sha'] and val['mode']==r['mode']=='fast' and r['matched'] and val['matched']
    assert val['manifest']==tr.digest(tr.MAN/'valid_x4.csv') and r['manifest']==tr.digest(tr.MAN/'test.csv')
    assert r['n']==328 and val['n']==100 and tr.digest(TEACHER)==SHA
    assert r['reference_repeat_error']<.0001 and val['reference_repeat_error']<.0001
    p=ROOT/r['path']
    net=load(p)
    assert check(net)==r['params']<200000
    pieces=dict(stem=check(net.core.to_feat),blocks=[check(layer) for layer in net.core.feats],head=check(net.core.head))
    assert pieces['stem']+sum(pieces['blocks'])+pieces['head']==r['params']
    timing=ROOT/'timing'/r['timing']
    assert tr.digest(timing/'results.json')==r['timing_sha']
    t=read(timing/'results.json')
    assert t['file']==r['path'] and t['model_code']==sources(p)
    assert t['same_kernels_ref']==r['fast_parent_code']==val['fast_parent_code']
    assert t['params']==dict(parent=296013,parent_fast=296013,torch=r['params'],fast=r['params'])
    assert r['speed']==speed_details(r['timing'],p,'fast')
    assert t['device']==r['device']==val['device'] and t['rounds']>=9 and t['batch']==1 and t['dtype']=='fp32'
    assert r['parent']==val['parent']==t['parent']==SHA
    assert r['sha']==tr.digest(p)==t['sha']
    for s,q in t['shapes'].items():
        for tag,d in q.items():
            assert all(float(v)>0 for v in d['observations'])
            assert math.isclose(d['ms'],float(np.median(d['observations'])),abs_tol=1e-7)
            assert math.isclose(1000/d['ms'],d['fps'],abs_tol=1e-7)
            assert math.isclose(100*(d['fps']/q['parent_fast']['fps']-1),d['matched_gain'],abs_tol=1e-7)
            assert math.isclose(100*(d['fps']/q['parent']['fps']-1),d['gain'],abs_tol=1e-7)
    rows=tr.read_csv(folder/'per_image.csv')
    assert len(set((s['dataset'],s['id']) for s in rows))==328
    for group,cnt in r['counts'].items():
        part=[v for v in rows if v['dataset']==group]
        assert len(part)==cnt
        for key in ('psnr','ssim','reference','reference_ssim','ds','delta'):
            assert math.isclose(r['groups'][group][key],math.fsum(float(v[key]) for v in part)/cnt,abs_tol=1e-8)
        assert abs(r['matched_groups'][group]['loss']+np.mean([float(v['delta_matched']) for v in part]))<1e-8
    for item in rows:
        assert abs(float(item['delta'])-float(item['psnr'])+float(item['reference']))<1e-8
        assert abs(float(item['delta_matched'])-float(item['psnr'])+float(item['parent_fast']))<1e-8
    for key in ('psnr','ssim','reference','reference_ssim','loss'):
        assert abs(np.mean([u[key] for u in r['groups'].values()])-r['macro'][key])<1e-8
    release=ROOT/'release'/package_name
    proof=read(release/'package.json')
    assert proof['source_sha']==r['sha']==tr.digest(release/TITLE/'model.pt')
    assert proof['zip_sha']==tr.digest(release/(TITLE+'.zip'))
    assert proof['params']==r['params']
    assert len(proof['checks'])>=4 and set(k['device'] for k in proof['checks'])=={'cpu','cuda'}
    assert all(k['byte_max_error']==0 for k in proof['checks'])
    for k,v in t['model_code'].items():assert proof['files'][k]==v
    return r,val,t,release,pieces,net.spec

def compare_release(other,t,s,timing=None):
    """Use identical timing inputs for both releases, preserving the original archive."""
    old=read(other/'public.json')
    sums=read(other/'sha256.json')
    assert old['stage']=='ready' and all(tr.digest(other/k)==u for k,u in sums.items())
    before=read(other/'test.json')
    assert before['parent']==t['parent'] and before['manifest']==t['manifest']
    assert before['n']==t['n'] and before['sha']!=t['sha']
    archived=read(other/'timing.json')
    prior=archived
    if timing:
        assert timing.isidentifier()
        prior=read(ROOT/'timing'/timing/'results.json')
        assert prior['tag']==timing
        for k in ('file','sha','model_code','parent','params','device','torch','dtype','batch','tf32','same_kernels_ref'):
            assert prior[k]==archived[k],k
        assert prior['sha']==tr.digest(ROOT/prior['file'])==before['sha']
        assert prior['model_code']==sources(ROOT/prior['file'])
        assert prior['csv_sha']==tr.digest(ROOT/'timing'/timing/'fps.csv')
    for key in ('real_frames','rounds','device','validation','batch','tf32','torch','dtype','parent','same_kernels_ref','protocol'):
        assert prior[key]==s[key],key
    assert len(set(prior['real_frames']))==prior['rounds'] and not prior['tf32']
    result={k:old[k] for k in ['name','n','test','local','blocks']}
    result['speed']={}
    result['matched']={}
    result['bench']=[]
    for size in SIZES:
        models=prior['shapes'][size]
        for row in models.values():
            obs=np.array(row['observations'])
            assert len(obs)==prior['rounds'] and np.all(obs>0)
            assert math.isclose(1000./np.median(obs),row['fps'])
            assert abs((row['fps']/models['parent_fast']['fps']-1)*100-row['matched_gain'])<1e-7
            assert abs((row['fps']/models['parent']['fps']-1)*100-row['gain'])<1e-7
        result['speed'][size]={k:models['fast'][k] for k in ('fps','gain','base','ms','lo','hi')}
        result['matched'][size]={k:models['fast'][k] for k in ('fps','matched_base','matched_gain','matched_lo','matched_hi')}
    for tag,label in LABELS.items():
        x,y=[prior['shapes'][size][tag] for size in SIZES]
        result['bench'].append(dict(name=label,a=x['fps'],b=y['fps'],gainA=x['gain'],gainB=y['gain'],chosen=tag=='fast'))
    return result,prior

def number(d):return f"{d:.5f}"

def run(a):
    setup()
    t,v,s,release,parts,spec=audited(a.test,a.package)
    comparison=None
    if getattr(a,'compare',None):
        assert a.compare.isidentifier() and a.compare!=a.package
        comparison,prior=compare_release(ROOT/'release'/a.compare,t,s,getattr(a,'compare_timing',None))
        tr.atomic_json(release/'comparison_timing.json',prior)
    transfers=[]
    fit=recipe(t['path'],transfers)
    from x4_sub200_cost import account
    arithmetic=account([t['path']])
    tr.write_rows(release/'arithmetic.csv',arithmetic)
    stages=[]
    fields=list(dict.fromkeys(k for f in fit for k in f))
    for f in fit:
        stages.append({k:f.get(k,'') for k in fields})
    if fit:tr.write_rows(release/'training.csv',stages)
    n=t['params']
    depth=len(spec['layers'])
    values=s['shapes']
    speed,acc=t['speed'],t['pooled']
    test_rows=[dict(name=k,n=u['n'],psnr=u['psnr'],ssim=u['ssim'],base=u['reference'],loss=u['loss'],
        ssim_ref=u['reference_ssim'],loss_same=t['matched_groups'][k]['loss'],under=u['under']) for k,u in t['groups'].items()]
    standard=all(q['fast']['gain']>=50 for q in values.values())
    matched=all(q['fast']['matched_gain']>=50 for q in values.values())
    quality_ok=all(z<LIMIT for z in (v['pooled']['loss'],t['macro']['loss'],acc['loss']))
    matched_macro=float(np.mean([q['loss_same'] for q in test_rows]))
    matched_means=all(z<LIMIT for z in (v['matched_pooled']['loss'],t['matched_pooled']['loss'],matched_macro))
    allsets=all(q['loss']<LIMIT for q in test_rows)
    same_quality=all(u<LIMIT for u in [v['matched_pooled']['loss'],t['matched_pooled']['loss'],*[q['loss_same'] for q in test_rows]])
    fair={key:{k:value['fast'][k] for k in ('fps','matched_base','matched_gain','matched_lo','matched_hi')} for key,value in values.items()}
    audit=dict(weight=t['sha'],parent=SHA,params=n,saved=296013-n,parameter_reduction=100*(1.-n/296013),
        calibration=transfers,matched=fair,
        matched_macro=matched_macro,matched_pooled=t['matched_pooled']['loss'],
        passed=dict(size=n<200000,fps_original=standard,fps_matched=matched,means=quality_ok,means_matched=matched_means,each=allsets,each_matched=same_quality,
                    fps_matched_ci=all(x['matched_lo']>=50 for x in fair.values()),
                    fps_torch=all(q['torch']['gain']>=50 for q in values.values())),
        code=sources(ROOT/t['path']),parts=parts,spec=spec,stages=stages,timing=t['timing'],validation=t['valid'],test=t['tag'],quality=test_rows)
    tr.atomic_json(release/'metrics.json',audit)
    print('Results',audit['passed'],flush=True)
    bench=[]
    for tag,label in LABELS.items():
        x=values['720p'][tag]
        y=values['1080p'][tag]
        bench.append(dict(name=label,a=x['fps'],b=y['fps'],gainA=x['gain'],gainB=y['gain'],chosen=tag=='fast'))
    modes=spec.get('branches',['AA']*depth)
    assert len(modes)==depth
    n_global=sum(g=='A' for g,l in modes)
    n_local=sum(l=='A' for g,l in modes)
    layout=f"{depth} 个残差块，{n_global} 个聚类注意力模块，{n_local} 个局部注意力模块。"
    windows=[p for p,(_,l) in zip(spec['windows'],modes) if l=='A']
    title=f'CUST ×4 · {depth} 块 · {n:,} 个参数'
    summary=f"相对 296,013 参数的原八块版减少 {296013-n:,} 个参数，降幅 {audit['parameter_reduction']:.2f}%。"
    gain=[values[x]['fast']['matched_gain'] for x in SIZES]
    note=f"给八块版应用相同的 CUDA 优化后，压缩版在 720p 和 1080p 的帧率变化分别为 {gain[0]:+.2f}% 和 {gain[1]:+.2f}%。"
    text=[f'# {title}','',summary+note,'',
      f"同一份权重在 DIV2K 验证集上的平均损失为 {v['pooled']['loss']:.5f} dB。五套标准测试集等权损失为 {t['macro']['loss']:.5f} dB，328 张逐图等权损失为 {acc['loss']:.5f} dB。"
      f"其中 {acc['under']} 张单图损失小于 0.15 dB。",'',
      '## 帧率与延迟','',
      '| 输出 | 实现 | FPS | 单帧 ms | 对原八块 | 对同样优化的八块 | 增量显存 MiB |',
      '|---|---|---:|---:|---:|---:|---:|']
    for s0 in SIZES:
        for tag,label in LABELS.items():
            item=values[s0][tag]
            text.append(f"| {s0} | {label} | {item['fps']:.3f} | {item['ms']:.3f} | {item['gain']:+.2f}% | {item['matched_gain']:+.2f}% | {item['peak_extra_mib']:.1f} |")
    text+=['',f"设备为 {s['device']}，PyTorch {s['torch']}。全部使用单张整图 FP32，关闭 TF32。×4 输入为 320×180 或 480×270，输出分别为 1280×720、1920×1080。"
        f"四个版本随机交错测试 {s['rounds']} 轮。每轮预热后用 CUDA 事件测量，取每轮平均耗时的中位数，FPS 等于 1000 除以毫秒耗时。"
        "包含一次完整前向与回投影。未计入冷启动编译、窗口索引初始化、文件读写、图像编解码或 CPU 与 GPU 间的传输。训练进程未参与测速。",'']
    if s.get('real_frames'):
        assert s['validation']==v['manifest'] and len(set(s['real_frames']))==s['rounds']
        text+=['每轮用一张不同的 DIV2K 验证图，从低分辨率图像中心裁出指定尺寸。四种实现使用完全相同的 RGB 输入。图片编号保存在原始测速记录中。','']
    else:text+=['输入为固定随机种子生成、同一分辨率下各模型共享的张量。','']
    for s0 in SIZES:
        u=values[s0]['fast']
        text.append(f"- {s0} 的帧率增幅对原版为 {u['gain']:+.2f}%（按轮配对重采样的 95% 区间为 {u['lo']:+.2f}% 至 {u['hi']:+.2f}%），对同样优化的八块为 {u['matched_gain']:+.2f}%（{u['matched_lo']:+.2f}% 至 {u['matched_hi']:+.2f}%）。")
    if comparison is not None:
        text+=['', f"对照版本 {comparison['name']} 的 {comparison['n']:,} 参数权重也在相同的 {s['rounds']} 张输入上独立测速。其 CUDA 版在 720p 和 1080p 分别为 "+
               ' 和 '.join(f"{comparison['speed'][k]['fps']:.3f}" for k in SIZES)+' FPS。详见[对照版本测速轮次](comparison_timing.json)。各模型的增幅使用同一轮次内测量的八块基准。']
    text+=['', '两边都使用原生 PyTorch 时，720p 和 1080p 的增幅分别为 '+
        ' 和 '.join(f"{values[k]['torch']['gain']:+.2f}%" for k in SIZES)+'。表中的 CUDA 两行用于同等优化的对照。']
    if 'x4_sub200_joint.cu' in s['model_code']:
        text+=['','两边都在 FP32 下合并聚类分支的输入投影、掩码注意力、输出投影及归一化。完整版保留左右各 16 个相邻候选，压缩版按权重文件指定的邻域计算。局部注意力根据位置数量选用相应的 CUDA 实现。']
    if 'x4_sub200_ffn.cu' in s['model_code']:
        text+=['','两边的前馈层都以 64 个位置为一组，把激活函数或残差加法与相应的线性投影合并。未使用半精度、量化或跨帧特征复用。']
    text+=['','## 同一组图片上的画质','',
      '| 数据 | 张数 | 原八块 PSNR | 压缩 PSNR | 损失 dB | 相对优化八块损失 | 原 SSIM | 压缩 SSIM |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    def item(name,z,q,num):
        text.append(f"| {name} | {num} | {z['reference']:.5f} | {z['psnr']:.5f} | {z['loss']:.5f} | {q:.5f} | {z['reference_ssim']:.6f} | {z['ssim']:.6f} |")
    item('DIV2K 验证',v['pooled'],v['matched_pooled']['loss'],100)
    for name,d in t['groups'].items():item(name,d,t['matched_groups'][name]['loss'],d['n'])
    item('五集等权',t['macro'],np.mean([m['loss_same'] for m in test_rows]),'5 组')
    item('逐图等权',acc,t['matched_pooled']['loss'],328)
    text+=['',
      f"损失按八块 PSNR 减压缩版 PSNR 计算，负值表示提升。逐图平均损失的分层配对重采样 95% 区间为 {acc['lo']:.5f} 至 {acc['hi']:.5f} dB。单图损失的第 90 百分位为 {acc['p90']:.5f} dB。"
      f"平均值不保证所有图片都低于阈值。逐图 CSV 中 delta 是压缩版减八块版，符号与这里的损失相反。",'',
      '经典双三次 ×4。输入为对齐的 LR，每张整图独立处理。RGB 裁至有效范围并四舍五入为 8 位，转换到 BT.601 Y 通道，去掉高分辨率四边各 4 像素。计算逐图 PSNR、SSIM 后平均。'
      '五集等权给各数据集相同权重，逐图等权给每张图相同权重。DIV2K 0801–0900 仅用于验证。五个测试集使用冻结后的部署权重。原八块版逐图重跑并与存档复核。'
      '训练源文件的 LR 和 HR 哈希均与测试文件分开核对。','',
      '## 模型与训练','',
      f"输入卷积 {parts['stem']:,}，各主块分别为 "+'、'.join(f"{k:,}" for k in parts['blocks'])+f"，上采样头 {parts['head']:,}。合计 {n:,} 个独立稠密 FP32 参数。没有其他持久权重缓冲区。"
      +layout+f"使用的局部窗口边长依次为 {windows}，两次 PixelShuffle 各放大两倍。一个模型单次前向，保留一次有界回投影。",'',
      '训练和选型不使用 JEPA 或生成图片。使用图像级损失与真实成对超分数据。轻量解码器在压缩前学习原有模型的输出。'
      '部署时不需要教师。加速版和 PyTorch 版共享参数，浮点运算顺序会改变少量离散聚类分配，因此画质单独用测速的 CUDA 版复测。','']
    notes=[f"第 {j} 块" for j in spec.get('no_lth',[])]
    if notes:
        text+=['为减少局部计算，'+'、'.join(notes)+'省略多尺度误差细化分支。','']
    if spec.get('no_window_ffn'):
        places='、'.join(map(str,spec['no_window_ffn']))
        text+=[f"第 {places} 块在局部注意力后直接接重新拟合的 3×3 卷积，省去第二个前馈网络。",'']
    if spec.get('transient'):
        text+=['在含 CP 分解的层上，CUDA 版每帧将分解因子合成为一个临时 3×3 卷积核。合成用时和卷积计算均计入，推理不跨帧保存展开后的卷积核。','']
    if spec.get('routes'):
        ids=spec['routes']
        active=len(set(ids)-{0})
        text+=[f"每帧做 {active} 次聚类分配。各层使用的分组源层依次为 {ids}，0 表示该层无聚类。仅复用本次前向的整数排序与分组标签。各层独立投影当前特征，并重新计算注意力。跨图片不保留分组。",'']
    if any(q!='full' for q in spec.get('partition',[])):
        labels={'full':'完整','row2':'两条横带','col2':'两条竖带','row4':'四条横带','col4':'四条竖带','check2':'棋盘二分','pair2':'2×2 棋盘二分',
            'cell2':'4×4 棋盘二分','line2':'隔行二分','lane2':'隔列二分','grid4':'隔行隔列四分','quad4':'四象限','pair4':'2×2 交错四分','band4':'4×4 交错四分'}
        for u in spec['partition']:
            if u.startswith('shift_'):
                _,y,x=u.split('_')
                labels[u]=f'纵向偏移 {y} 横向偏移 {x}'
        parts_text='、'.join(labels[u] if m[1]=='A' else '无局部注意力' for u,m in zip(spec['partition'],modes))
        text+=['每一层的局部注意力分区依次为'+parts_text+'。卷积位置编码覆盖原窗口，点积注意力在各分区独立计算。每个窗口内的像素均计算一次查询、键和值。','']
    for entry in reversed(transfers):
        if 'geometry' in entry:
            text+=[f"在 {entry['name']} 阶段从 {entry['source']} 继承全部参数，仅调整注意力覆盖范围，局部窗口边长为 {entry['geometry']}。已复核参数逐元素相同。",'']
            continue
        text+= [f"结构校准 {entry['name']} 从 {entry['source']} 继承保留的层。在 DIV2K 训练集的 {entry['n']} 张独立图像上各取一个 {entry['size']}×{entry['size']} 输入块，用带正则项的最小二乘法重新拟合中间卷积。",'']
    text+=['| 主块 | 聚类分支 | 局部分支 | 中间卷积 | 窗口边长 | 常规重叠宽度 | 参数 |',
           '|---|---|---|---|---:|---:|---:|']
    def branch_label(code,width):
        return {'A':f'注意力 + FFN {width}','F':f'FFN {width}','X':'省略'}[code]
    for i,(a1,a2,r1,r2) in enumerate(spec['layers']):
        fun='完整 3×3' if r1==r2==30 else f'中心卷积 + CP 秩 {r1}' if r1>30 else f'Tucker {r1}×{r2}'
        overlap=spec.get('overlap',[2]*depth)[i]
        g,l=modes[i]
        side=spec['windows'][i] if l=='A' else '—'
        text.append(f"| {i+1} | {branch_label(g,a1)} | {branch_label(l,a2)} | {fun} | {side} | {overlap if l=='A' else '—'} | {parts['blocks'][i]:,} |")
    text+=['','表中重叠宽度针对内部规则窗口。最外侧的窗口可能平移，以覆盖图像边界。','']
    text+=['### 主要乘加运算估算','','| 输出 | 原八块 GMAC | 压缩版 GMAC | 减少 |','|---|---:|---:|---:|']
    for parent,student in zip(arithmetic[::2],arithmetic[1::2]):
        text.append(f"| {parent['output']}p | {parent['mac']/1e9:.3f} | {student['mac']/1e9:.3f} | {student['reduction']:.2f}% |")
    text+=['','按张量形状估算卷积、线性投影和注意力矩阵的稠密乘加次数。包括填充、重叠区域和掩码内外的注意力计算，未计入排序、归一化、激活、插值和内存传输等操作。[分项估算](arithmetic.csv) 与实际耗时分别列出。','','### 训练阶段','']
    for stage in stages:
        text.append(f"- {stage['run']} 使用 {stage['data']} 采样，选取第 {stage['steps']:,} 步 EMA。输入图块 {stage['patch']}×{stage['patch']}，批量 {stage['batch']}，峰值学习率 {stage['lr']:.6g}，输出蒸馏系数 {stage['kd']:.3g}。")
        if stage.get('focus'):
            text.append(f"  在整图采样部分，从 {stage['focus']} 与原八块在 3,391 张训练图的亮度误差中计算局部差距，{stage['bias']:.0%} 的裁剪优先取差距较大的区域。其余均匀随机抽取。")
        if stage.get('structure'):
            text.append(f"  {stage['structure_actual']:.2%} 的图块从四张训练图各三个候选区域中抽取，优先考虑八块版相对双三次插值恢复了更多可辨细节的区域，同时保留随机性。其余图块均匀随机抽取。")
            if not stage['kd']:text.append("  八块输出仅用于训练图块排序，损失直接根据真实高清图像计算。")
        if stage.get('secondary'):
            if stage['kd']>0:
                text.append(f"  在该阶段的 {stage['secondary_actual']:.2%} 训练图块上用 SST-XL+ 的最终超分图像提供亮度监督。全部保留真实高清标签。")
            else:
                text.append(f"  在该阶段的 {stage['secondary_actual']:.2%} 训练图块上复用同一批裁剪坐标，损失函数只用真实高清图，输出蒸馏系数为零。")
        if stage.get('transition'):
            text.append(f"  训练前 {stage['transition']:,} 步逐步移除来自 {stage['prior']} 的冻结分支。各次验证和部署均只用学生模型。")
        if stage.get('recovered') and stage['steps']>stage['recovered']:
            text.append(f"  应用更新后从第 {stage['recovered']:,} 步的完整检查点恢复训练，未保存的步数未重复计入。")
        if stage.get('consistent'):
            text.append("  本阶段训练时也使用部署时的有界回投影。")
    text+=['','tiles 为 DIV2K 训练图块，div 为 DIV2K 整图随机裁剪。stream、mixed、detailed 与 transfer 使用 DIV2K 800 张与去重 Flickr2K 2,591 张。stream 从完整配对图像滚动采样。transfer 根据训练图的局部亮度误差选择裁剪区域，蒸馏系数为正时还会使用教师的亮度输出。','',
       '## 文件与复核','',
       '- [推理包](CUST-Sub200-x4.zip) 包含权重、独立推理和测速代码。',
       '- [逐图评分](per_image.csv)、[帧率与耗时](fps.csv)、[原始测速轮次](timing.json)、[测试记录](test.json)、[验证记录](validation.json)。',
       f"- 压缩模型 SHA-256 为 {t['sha']}。",
       f"- 原八块 SHA-256 为 {SHA}。",
       f"- 打包后在隔离目录用 CPU 与 CUDA 各执行两例，导出 PNG 与相应项目内实现逐像素一致。"]
    (release/'report.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    copies={'per_image.csv':ROOT/'test'/a.test/'per_image.csv','validation.csv':ROOT/'valid'/t['valid']/'per_image.csv',
            'test.json':ROOT/'test'/a.test/'summary.json','validation.json':ROOT/'valid'/t['valid']/'summary.json',
            'fps.csv':ROOT/'timing'/t['timing']/'fps.csv','timing.json':ROOT/'timing'/t['timing']/'results.json'}
    for filename,src in copies.items():
        shutil.copyfile(src,release/filename)
        assert tr.digest(src)==tr.digest(release/filename)
    if getattr(a,'strict',False):
        assert all((standard,matched,quality_ok,matched_means)),audit['passed']
    if a.publish:
        assert standard and quality_ok
        folder=PUB.parent/'sub200'
        folder.mkdir(exist_ok=True)
        links={}
        for id_,fn in [('subZip',TITLE+'.zip'),('subCSV','per_image.csv'),('subFPS','fps.csv')]:
            tmp=folder/(fn+'.tmp')
            shutil.copyfile(release/fn,tmp)
            tmp.replace(folder/fn)
            assert tr.digest(folder/fn)==tr.digest(release/fn)
            links[id_]='/samples/sub200/'+fn
        local={}
        if a.local:
            # Older running dashboard versions serve JSON and display assets.
            # Show a local path to the model and let the UI export the score tables.
            links={}
            tables={}
            for key,filename in [('subCSV','per_image.csv'),('subFPS','fps.csv')]:
                rows=tr.read_csv(release/filename)
                assert not any(any(sym in value for sym in (',','\n','\r','"')) for row in rows for value in row.values())
                tables[key]=dict(filename=filename,columns=list(rows[0]),data=[list(row.values()) for row in rows])
            tr.atomic_json(folder/'tables.json',tables)
            local=dict(directory=str(release.resolve()),archive=TITLE+'.zip',scores='/samples/sub200/tables.json')
        live=dict(name=a.test,stage='ready',n=n,blocks=depth,title='×4 超分部署版',step=328,steps=328,unit=' 张',
                  description=summary+layout+f"冻结部署权重后，DIV2K 验证损失为 {v['pooled']['loss']:.5f} dB。",
                  notes=f"{acc['under']} / 328 张图片的单图损失小于 0.15 dB。帧率可分别与两种八块实现对比。"+note+
                  " RTX 3090，单张 FP32 整图前向，预热后计时，不含读写和编解码。",
                  speed=speed,matched=fair,test=dict(pooled=acc['loss'],macro=t['macro']['loss'],groups=test_rows,
                      under=acc['under'],p90=acc['p90'],lo=acc['lo'],hi=acc['hi']),
                  bench=bench,download=links,local=local)
        live['timing_rounds']=s['rounds']
        live['test']['matched_pooled']=t['matched_pooled']['loss']
        live['test']['matched_macro']=matched_macro
        live['audit']=audit['passed']
        live['native']={size:{k:value['torch'][k] for k in ('fps','gain','base','lo','hi')} for size,value in values.items()}
        if comparison is not None:live['compare']=comparison
        publish(**live)
        tr.atomic_json(release/'public.json',read(ROOT/'live.json'))
    tr.atomic_json(release/'sha256.json',{p.name:tr.digest(p) for p in release.iterdir() if p.is_file() and p.name!='sha256.json'})
    print('Report',release/'report.md',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('test')
    p.add_argument('package')
    p.add_argument('--publish',action='store_true')
    p.add_argument('--strict',action='store_true',help='Require 50% against both original and matched CUDA baselines')
    p.add_argument('--compare',help='Additional verified release for the dashboard')
    p.add_argument('--compare-timing',help='New timing run of the same comparison weights on the same real frames')
    p.add_argument('--local',action='store_true',help='Show the existing local output folder in the dashboard')
    run(p.parse_args())
