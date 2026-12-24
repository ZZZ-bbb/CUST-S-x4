"""Verify locked records, publish the four-block dashboard and offline report."""
from pathlib import Path
import math
import shutil
import numpy as np

from x4_four_eval import ROOT, SHA, PUB, read, tr, update, PARAMS, TEACHER, stamp
from x4_four_benchmark import LOCK, record
from x4_four_status import refresh


def timeline(file):
    """Follow every training stage back to the initializer, checking its hash."""
    file=Path(file)
    assert file.is_relative_to(ROOT) and file.exists()
    folder=file.parent
    name=folder.name
    if name in ('prune','ridge'):
        return [dict(name=name,filename=file.name,steps=0,method=name,sha=tr.digest(file))]
    cfg=read(folder/'config.json')
    selected=next(r for r in read(folder/'valid.json') if r['tag']==file.stem)
    assert tr.digest(file)==selected['sha']
    origin=ROOT/cfg['init']
    if 'arms' in cfg:
        origin=ROOT/'prune'/(cfg['init']+'.pt')
    assert tr.digest(origin)==cfg['init_sha'] and origin!=file
    return timeline(origin)+[dict(name=name,filename=file.name,method=selected['arm'],steps=selected['step'],
                sha=selected['sha'],seed=cfg['seed'],patch=cfg['patch'],batch=cfg['batch'],
                training_set='DIV2K 800 + Flickr2K 2,591' if cfg.get('bank_seed') is not None else 'DIV2K 800')]


def check(split,cfg):
    folder=ROOT/('locked_'+split)
    v=read(folder/'verified.json')
    assert v['lock_sha']==tr.digest(LOCK) and v['csv_sha']==tr.digest(folder/'per_image.csv')
    assert v['selection']==cfg['selection'] and v['labels']==['eight',*cfg['models']]
    assert v['manifest']==tr.digest(tr.MAN/('test.csv' if split=='test' else 'valid_x4.csv'))
    assert all(float(x)<.0002 for x in v['max_ref_replay'].values())
    samples=tr.read_csv(folder/'per_image.csv')
    assert len(samples)==v['pooled']['n']==(100 if split=='valid' else 328)
    assert len({(r['dataset'],r['id']) for r in samples})==len(samples)
    summary=tr.read_csv(folder/'summary.csv')
    assert len(summary)==(1+len(v['groups']))*len(v['labels'])
    for row in summary:
        dataset,label=row['dataset'],row['model']
        section=v['pooled'] if dataset=='overall' else v['groups'][dataset]
        subset=[r for r in samples if dataset=='overall' or r['dataset']==dataset]
        assert len(subset)==section['n']==int(row['n'])
        for k in ['psnr','ssim']:
            val=math.fsum(float(r[label+'_'+k]) for r in subset)/len(subset)
            assert abs(val-section['means'][label][k])<1.e-9 and abs(val-float(row[k]))<1.e-9
    guards=tr.read_csv(folder/'metric_check.csv')
    assert len(guards)==v['checks']==2*len(v['labels'])*len(v['groups'])
    assert max(float(g['psnr_abs']) for g in guards)<1.e-4
    assert max(float(g['ssim_abs']) for g in guards)<2.e-4
    return v


def collect():
    assert tr.digest(TEACHER)==SHA
    cfg=read(LOCK)
    selected=cfg['selection']
    assert selected==max(cfg['models'],key=lambda k:cfg['models'][k]['validation'])
    for e in cfg['models'].values():assert record(e['path'])==e
    chosen=cfg['models'][selected]
    val,test=(check(split,cfg) for split in ('valid','test'))
    archive=read(ROOT/'CUST-181K-x4-audit.json')
    assert archive['sha']==tr.digest(ROOT/'four_x4.pt')==chosen['sha']
    assert archive['zip_sha']==tr.digest(ROOT/'CUST-181K-x4.zip')==tr.digest(PUB.parent/'four/CUST-181K-x4.zip')
    assert all(p['pixel_match'] for p in archive['tests'])
    assert archive['parameters']==PARAMS
    shipping=read(ROOT/'package_replay.json')
    assert shipping['sha']==chosen['sha'] and shipping['zip_sha']==archive['zip_sha']
    assert set(shipping['datasets'])==set(test['groups'])
    assert all(s['exact'] for s in shipping['datasets'].values())
    costs,speeds=(read(ROOT/f) for f in ('flops.json','latency.json'))
    assert speeds['reference']==costs['reference']==SHA and speeds['sha']==costs['sha']==chosen['sha']
    speed={}
    for size,r in speeds['shapes'].items():
        for model in ('eight','four'):
            o=r[model]['observations']
            assert len(o)==13 and min(o)>0 and abs(float(np.median(o))-r[model]['ms'])<1.e-6
        c=costs['shapes'][size]
        speed[size]=dict(ms8=r['eight']['ms'],ms4=r['four']['ms'],speedup=r['speedup'],saved=r['saved'],
                        ops8=c['eight']['flops']/1e9,ops4=c['four']['flops']/1e9,
                        memory8=r['eight']['extra_mib'],memory4=r['four']['extra_mib'])
    assert '180x320' in speed
    steps=timeline(ROOT/chosen['path'])
    result=dict(name=selected,path=chosen['path'],sha=chosen['sha'],size=archive['bytes'],zip_size=archive['zip_bytes'],
                zip_sha=archive['zip_sha'],steps=sum(i['steps'] for i in steps),chain=steps,locked=tr.digest(LOCK),
                primary=cfg['primary'],device=speeds['device'],speed=speed,valid=val['pooled'],pooled=test['pooled'],
                groups=test['groups'],labels=test['labels'],metric=cfg['metrics'],precision=cfg['precision'],
                checks=val['checks']+test['checks'],max_replay=test['max_ref_replay'],created=stamp())
    for s in [result['valid'],result['pooled'],*result['groups'].values()]:
        delta=s['effects'][selected+'_vs_eight']['delta']
        loss=-s['effects']['direct_vs_eight']['delta']
        s['recovered_fraction']=1+delta/loss if loss>0 else None
    return result


def markdown(doc):
    k=doc['name']
    d=doc['pooled']
    h=doc['valid']
    speed=doc['speed']['180x320']
    eff=d['effects'][k+'_vs_eight']
    title={'eight':'八块原版','direct':'直接裁剪','prefix':'只取前四块','plain':'普通 8k',
           'jepa':'大块 JEPA 8k','local':'局部 JEPA 8k','calibrated':'卷积校准','ridge':'校准后微调 8k'}
    lines=['# CUST-181K ×4 复核报告','',
           f"冻结的四块模型为 `{k}`。从八块模型出发，CUST、MEDA 和块末卷积各由 8 组减至 4 组，参数从 296,013 降到 181,353，减少 38.73%。超分倍率仍为 ×4。八块教师和辅助预测器均不参与推理。",'',
           f"按 DIV2K 验证集 100 张整图的平均 Y-PSNR 选择模型。仅在冻结模型清单后运行本轮五套测试。验证为 {h['means'][k]['psnr']:.5f} dB。测试集 328 张逐图等权，四块为 {d['means'][k]['psnr']:.5f} dB，八块为 {d['means']['eight']['psnr']:.5f} dB。四块减八块为 {eff['delta']:+.5f} dB，95% 图像配对区间 [{eff['lo']:+.5f}, {eff['hi']:+.5f}] dB。",'',
           '## 训练来源','',
           f"从裁剪起点累计 {doc['steps']:,} 步。主训练使用 DIV2K 0001–0800，验证使用 0801–0900。以下按实际加载的权重顺序列出。",'']
    for i in doc['chain']:
        text=f"增加 {i['steps']:,} 步，随机种子 {i['seed']}，每批 {i['batch']} 张 {i['patch']}×{i['patch']} LR 裁块，训练数据为 {i['training_set']}" if i['steps'] else '初始化'
        lines.append(f"- `{i['name']}/{i['filename']}`，{i['method']}，{text}。")
    lines.extend(['','## 同预算对照和最终模型','',
        '表内为 Y-PSNR，单位 dB。普通组、两组 JEPA 均从同一裁剪状态出发，重放相同 8,000 步训练样本，JEPA 的训练计算量更大。所选模型的累计训练量见上文。','',
        '| 数据 | 张数 | 八块 | 直接裁剪 | 普通 8k | 大块 JEPA 8k | 局部 JEPA 8k | 选定四块 | 四块减八块 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    groups=[('DIV2K 验证',h),*doc['groups'].items(),('测试合计',d)]
    for name,s in groups:
        vals=' | '.join(f"{s['means'][j]['psnr']:.4f}" for j in ['eight','direct','plain','jepa','local',k])
        lines.append(f"| {name} | {s['n']} | {vals} | {s['effects'][k+'_vs_eight']['delta']:+.4f} |")
    lines.extend(['','## 逐图配对差值','',
        '| 数据 | 比较 | PSNR 差，dB | 95% 区间，dB | SSIM 差 | 升 / 平 / 降 |',
        '|---|---|---:|---|---:|---:|'])
    for name,s in [('DIV2K 验证',h),('五套测试',d)]:
        for j,b,t in [('plain','direct','普通 8k 减直接裁剪'),('jepa','plain','大块 JEPA 减普通'),('local','plain','局部 JEPA 减普通'),(k,'eight','选定四块减八块')]:
            e=s['effects'][j+'_vs_'+b]
            lines.append(f"| {name} | {t} | {e['delta']:+.5f} | [{e['lo']:+.5f}, {e['hi']:+.5f}] | {e['ds']:+.6f} | {e['wins']} / {e['ties']} / {e['losses']} |")
    lines.extend(['','区间按图像配对重采样 20,000 次，测试合计分层保持各集合的张数。区间不包含重新训练的随机变化。大块和局部版共用冻结八块教师、25% 遮挡率和重建任务。局部版更换了遮挡尺寸、填充方式、预测器、目标网格与损失权重。两版的差值反映整套配置的变化。','',
        '## 全部冻结候选','',
        '| 名称 | 试验代号 | 验证 PSNR | 测试 PSNR | 测试 SSIM | 测试 PSNR 相对八块 |',
        '|---|---|---:|---:|---:|---:|'])
    for j in doc['labels']:
        v=d['means'][j]
        nm=title.get(j,j)+('（选定）' if j==k else '')
        lines.append(f"| {nm} | `{j}` | {h['means'][j]['psnr']:.5f} | {v['psnr']:.5f} | {v['ssim']:.6f} | {v['psnr']-d['means']['eight']['psnr']:+.5f} |")
    lines.extend(['','## 推理成本','',
        f"在 {doc['device']} 上以单图 FP32 运行，关闭 TF32。以 CUDA 事件计时，随机交替运行 13 轮，报告中位数。时间不含解码、磁盘和图像传输。计算量包括卷积和主要矩阵乘法，乘加计两次运算，未统计排序、逐元素操作和内存访问。",'',
        '| LR 高 × 宽 | 八块 GFLOPs | 四块 GFLOPs | 八块 ms | 四块 ms | 加速比 |',
        '|---|---:|---:|---:|---:|---:|'])
    for shape,b in doc['speed'].items():
        lines.append(f"| {shape} | {b['ops8']:.2f} | {b['ops4']:.2f} | {b['ms8']:.3f} | {b['ms4']:.3f} | {b['speedup']:.2f}× |")
    lines.extend(['','## 复核与下载','',
        f"全图推理、单次前向、无自集成。所有候选都采用同样的固定限幅回投，RGB 量化到 8 位后取 BT.601 Y，去掉四个 HR 边界像素。以 CPU 复算全部分数，并对每个数据集首尾样本做 GPU 指标交叉检查，共 {doc['checks']} 组。解压推理包并在每套测试集各一张真实图片上与项目推理逐像素核对。",'',
        f"- 四块权重文件为 {doc['size']:,} 字节，SHA256 为 `{doc['sha']}`。",
        f"- 推理包 SHA256 为 `{doc['zip_sha']}`。",
        '- [推理包](CUST-181K-x4.zip) · [权重](four_x4.pt) · [结构图](architecture/CUST-181K-x4.pdf)',
        '- [冻结清单](evaluation_lock.json) · [复核 JSON](final_report.json) · [逐图测试结果](locked_test/per_image.csv) · [分组汇总](locked_test/summary.csv)',
        '- [测速明细](latency.json) · [计算量](flops.json) · [模型导出核对](package_replay.json) · [训练日志](实验日志/CUST/深度裁剪/CUST-GPU-261222-001.md)',''])
    return '\n'.join(lines)


def publish():
    result=collect()
    tr.atomic_json(ROOT/'final_report.json',result)
    (ROOT/'RESULTS.md').write_text(markdown(result),encoding='utf-8')
    for key in ('summary.csv','per_image.csv'):
        src=ROOT/'locked_test'/key
        dst=PUB.parent/'four'/key
        shutil.copyfile(src,dst)
        assert tr.digest(src)==tr.digest(dst)
    refresh()
    update(stage='reported',point={'winner':result['name']},name=result['name'],step=328,steps=328,
           extra_cfg=None,extra_valid=[],extra_loss=[])
    print('Verified',result['name'],result['pooled']['means'][result['name']],flush=True)


if __name__=='__main__':publish()
