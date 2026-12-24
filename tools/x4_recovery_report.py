"""Publish audited FPS versus fidelity for independently reloaded ×4 models."""
import argparse
from pathlib import Path
import math
import numpy as np

from x4_four_eval import ROOT,read,tr,reference,SHA,TEACHER
from x4_recovery_eval import FOLDER,BASE
from x4_four_status import refresh


def four_baseline():
    rows=read(ROOT/'validation_export/report.json')['rows']
    run=read(ROOT/'ridge01/valid.json')[-1]
    bench=read(ROOT/'fps_base/latency.json')
    assert tr.digest(TEACHER)==SHA==bench['reference']
    assert bench['sha']==run['sha']==tr.digest(ROOT/'validation_export/four_x4.pt')
    return rows[0],rows[-1],bench


def old_scores():
    a,b,bench=four_baseline()
    items=[]
    for k,v in [('eight',a),('four',b)]:
        vals=bench['shapes']
        items.append(dict(title='八块基准' if k=='eight' else '四块 · 上次校准版',params=v['params'],
                    psnr=v['psnr'],ssim=v['ssim'],delta=v['delta'],n=v['n'],fps=1000/vals['180x320'][k]['ms'],
                    full=1000/vals['270x480'][k]['ms'],label=k,passes=1,qualified=k!='eight' and v['delta']>-.15))
    return items


def check_label(tag,curves):
    path=FOLDER/tag
    meta=read(path/'summary.json')
    assert meta['sha']==tr.digest(BASE/meta['file']) and meta['teacher']==SHA
    assert meta['csv_sha']==tr.digest(path/'per_image.csv') and meta['manifest']==tr.digest(tr.MAN/'valid_x4.csv')
    assert meta['name']==tag and meta['n']==100 and meta['device']=='cuda'
    detail=tr.read_csv(path/'per_image.csv')
    ref=reference()
    assert [x['id'] for x in detail]==[r['id'] for r in ref]
    for k in ('psnr','ssim','delta'):
        assert abs(math.fsum(float(r[k]) for r in detail)/100-meta[k])<1.e-8
    assert abs(meta['psnr']-meta['reference']-meta['delta'])<1.e-8
    assert meta['passes_threshold']==(meta['delta']>-.15)
    for c in curves:
        if tag not in c['models']:continue
        info=c['models'][tag]
        assert info['sha']==meta['sha'] and info['parameters']==meta['parameters'] and info['passes']==meta['passes']
        def fps(shape):
            obj=c['shapes'][shape][tag]
            assert len(obj['observations'])==c['rounds'] and c['rounds']>=7
            assert abs(1000./np.median(obj['observations'])-obj['fps'])<1e-6
            return obj['fps']
        return meta, fps('180x320'), fps('270x480')
    return meta,None,None


def publish(args):
    rows=old_scores()
    curves=[read(FOLDER/k/'speed.json') for k in args.speed]
    more=[]
    for tag,title in args.candidate:
        rec,fps1,fps2=check_label(tag,curves)
        p=rec['parameters']
        assert p<=296013
        if p==296013:
            assert rec['sha']==SHA
            assert np.abs(rec['delta'])<.0001
            rows[0]['fps'],rows[0]['full']=fps1,fps2
            continue
        if tag=='original':
            assert rec['sha']==tr.digest(ROOT/'validation_export/four_x4.pt')
            assert abs(rec['psnr']-rows[1]['psnr'])<1e-4
            rows[1].update(fps=fps1,full=fps2,psnr=rec['psnr'],ssim=rec['ssim'],delta=rec['delta'])
            more.append(rec)
            continue
        new=dict(title=title,params=p,psnr=rec['psnr'],ssim=rec['ssim'],delta=rec['delta'],n=100,
                 fps=fps1,full=fps2,label=tag,passes=rec['passes'],qualified=rec['passes_threshold'])
        rows.append(new)
        more.append(rec)
    for row in rows:
        tag={'eight':'parent','four':'original'}.get(row['label'],row['label'])
        per_file=FOLDER/tag/'per_image.csv'
        if per_file.is_file():
            loss=np.array([-float(v['delta']) for v in tr.read_csv(per_file)])
            assert len(loss)==100 and abs(loss.mean()+row['delta'])<1e-5
            row.update(pass_count=int((loss<.15).sum()),loss_p50=float(np.median(loss)),
                       loss_p90=float(np.quantile(loss,.9)))
        else:
            row.update(pass_count=None,loss_p50=None,loss_p90=None)
    goal=rows[0]['psnr']-.15
    single=max((r for r in rows if r['params']==181353 and r['passes']==1),key=lambda v:v['psnr'])
    report=dict(rows=rows,threshold=goal,single=single['psnr'],details=more,
        notes='DIV2K 0801 to 0900, quantized uint8 RGB, BT.601 Y, shave 4 HR pixels; all deltas use the reference eight-block model. GPU times exclude file I/O and host transfers.')
    if args.finish:
        assert all(v['fps'] and v['full'] for v in rows)
        report['complete']=True
    # Report the deployed dense graph separately from file compression.
    storage={}
    for item in more:
        weight=BASE/item['file']
        if weight.name not in ('expanded.pt','decoded.pt'):continue
        audit=read(weight.parent/'audit.json')
        code=weight.name=='expanded.pt'
        assert audit['expanded_sha' if code else 'decoded_sha']==item['sha']
        archive=weight.parent/audit['archive']
        assert tr.digest(archive)==audit['archive_sha']
        storage[item['name']]=dict(
            method='码本共享' if code else 'INT8 存储',dense=item['parameters'],
            active=audit.get('independent_fp32',item['parameters']),indices=audit.get('index_bytes'),
            weight_bytes=audit['shared_bytes' if code else 'int8_bytes'],zip_bytes=audit['archive_bytes'],
            archive=archive.relative_to(BASE).as_posix())
    report['storage']=storage
    locked=FOLDER/'holdout'/'summary.json'
    if locked.is_file():
        h=read(locked)
        assert h['n']==328 and h['csv_sha']==tr.digest(locked.parent/'per_image.csv')
        assert h['selection_sha']==tr.digest(locked.parent/'selection.json')
        assert all(v['validation_sha']==tr.digest(FOLDER/t/'summary.json') for t,v in h['models'].items())
        report['holdout']={key:h[key] for key in ('labels','groups','macro','pooled','n')}
        for row in rows:
            tag={'eight':'parent','four':'original'}.get(row['label'],row['label'])
            for k,g in [('macro',h['macro']),('pooled',h['pooled']),*h['groups'].items()]:
                result=g['means'].get(tag,{})
                for field in ('psnr','delta','ssim','passes_threshold'):
                    row[k+'_'+field]=result.get(field)
    tr.write_rows(FOLDER/'comparison.csv',rows)
    tr.atomic_json(ROOT/'recovery.json',report)
    refresh()
    lines=['# CUST ×4 压缩精度与推理速度','',
        f"以八块模型的 {rows[0]['psnr']:.6f} dB 为基准。若损失严格低于 0.15 dB，四舍五入前的 Y-PSNR 需大于 {goal:.6f} dB。",'',
        '| 模型 | 参数 | 参数减少 | 前向次数 | Y-PSNR | Δ 八块 | Y-SSIM | 720p FPS | 1080p FPS | 损失 < 0.15 dB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    for s in rows:
        mark='基准' if s['label']=='eight' else '是' if s['qualified'] else '否'
        ms=lambda val:f"{val:.2f}" if val is not None else '未测'
        lines.append(f"| {s['title']} | {s['params']:,} | {100*(1-s['params']/296013):.2f}% | {s['passes']} | {s['psnr']:.5f} | {s['delta']:+.5f} | {s['ssim']:.6f} | {ms(s['fps'])} | {ms(s['full'])} | {mark} |")
    lines+=['','## 口径','',
        '同一批 DIV2K 验证图 0801–0900，共 100 张，均使用完整图像。先将 RGB 裁剪并量化至 8 位，再转 BT.601 Y，去掉 4 个 HR 边界像素，最后按图像等权平均。验收用平均 PSNR，单张图片的损失可能更大。验证集参与选型，这些数值不能替代五套测试集的结果。','',
        'NVIDIA GeForce RTX 3090，单张 FP32，禁用 TF32。720p 与 1080p 分别表示从 320×180 和 480×270 输出宽高各四倍的画面。预热后，随机交替模型顺序，以 CUDA 事件记录时间。FPS 等于 1000 除以每帧耗时中位数（毫秒），不含编解码和主机传输。不同批次的测速受系统占用与 GPU 温度影响。','',
        '原四块校准版的[首轮实测](../fps_base/README.md)为 720p 25.90 FPS、1080p 11.48 FPS。复测的基准和候选均在同机上测量，请以同一批次进行比较。四块续训加入了去重后的 Flickr2K，使用 800 张 DIV2K 和 2,591 张 Flickr2K。扩窗版采用训练图块选择的窗口。六块与七块标准版分别从八块原模型独立校准并微调。','',
        '八次平均指对同一张低清图做八种旋转与翻转组合，分别推理、反变换后平均，再量化一次。所有 FPS 都包含实际使用的前向次数。六块轻量头采用单级 ×4 重建，保留 181,198 个稠密参数。重建微调只用图像损失，未加 JEPA。','']
    if 'holdout' in report:
        overview=['## 五套测试集复核','',
            '测试前已锁定 13 份单次推理权重，包括八块基准。所有收益或损失均以同图八块基准为准。下表用正数表示 PSNR 损失，严格小于 0.15 dB 为达标。','',
            '| 模型 | 推理参数 | 720p FPS | 1080p FPS | DIV2K 损失 | 五集等权损失 | 328 张等权损失 | 两种测试平均均达标 |',
            '|---|---:|---:|---:|---:|---:|---:|:---:|']
        for s in rows:
            if s['macro_delta'] is None:continue
            ok='基准' if s['label']=='eight' else '是' if s['macro_passes_threshold'] and s['pooled_passes_threshold'] else '否'
            overview.append(f"| {s['title']} | {s['params']:,} | {ms(s['fps'])} | {ms(s['full'])} | {0-s['delta']:.5f} | {0-s['macro_delta']:.5f} | {0-s['pooled_delta']:.5f} | {ok} |")
        overview+=['','[五套测试集各项结果](holdout/README.md) · [逐图记录](holdout/per_image.csv) · [速度及精度总表](comparison.csv)。五集等权先算每个集合的均值再平均，逐图等权则让 328 张图像权重相同。测试集未参与本轮调参。','',
                   '## DIV2K 验证结果','','以下各行用带符号的变化量表示候选模型减去基准。','']
        lines[4:4]=overview
    if all(r['loss_p50'] is not None for r in rows):
        lines+=['## 单图差异','',
            '均值达标不能保证每张图都达标。下表中损失等于同图八块分数减去压缩版分数，单位为 dB。P90 表示约 90% 的图片损失不超过这个值。','',
            '| 模型 | 单张损失小于 0.15 dB | 损失中位数 | 损失 P90 |',
            '|---|---:|---:|---:|']
        for s in rows[1:]:
            lines.append(f"| {s['title']} | {s['pass_count']} / 100 | {s['loss_p50']:.5f} | {s['loss_p90']:.5f} |")
        lines.append('')
    if storage:
        lines+=['## 存储和推理','',
            '上表参数为实际推理使用的稠密位置数。两种存储方案都在加载时一次性还原成 FP32，测速不包含解码权重的时间。码本共享将部分权重表示为查表索引，独立浮点数同时计入未压缩的权重和所有码字。INT8 方案按输出通道量化矩阵和卷积，向量仍为浮点，不改变可训练参数总数。','',
            '| 文件 | 格式 | 展开参数 | 独立系数 | 索引字节 | 权重文件字节 | 独立包字节 |',
            '|---|---|---:|---:|---:|---:|---:|']
        for name,v in storage.items():
            idx=f"{v['indices']:,}" if v['indices'] else '—'
            lines.append(f"| [{name}](../../{v['archive']}) | {v['method']} | {v['dense']:,} | {v['active']:,} | {idx} | {v['weight_bytes']:,} | {v['zip_bytes']:,} |")
        lines.append('')
    lines+=['## 部署文件','',
            '以下 ZIP 均包含权重、推理代码和使用说明。独立加载后已用合成输入比对打包前后的输出。','']
    packs={'fast':'four/recovery_packages/fast/CUST-181K-x4.zip',
           'wide':'four/recovery_packages/wide/CUST-181K-x4.zip',
           'lite':'litehead/packages/CUST-181K-LiteHead-x4-lite01-ema_016000.zip',
           'six':'depth_alt/packages/CUST-238K-x4-six01-ema_011000.zip',
           'seven':'depth_alt/packages/CUST-267K-x4-seven01-ema_002400.zip',
           'sevenplus':'depth_alt/packages/CUST-267K-x4-sevenplus-ema_006500.zip'}
    from zipfile import ZipFile
    import hashlib
    for item in more:
        tag=item['name']
        if tag not in packs:continue
        package=BASE/packs[tag]
        if not package.exists() and not args.finish:continue
        with ZipFile(package) as z:
            weights=[n for n in z.namelist() if n.endswith('.pt')]
            assert len(weights)==1 and hashlib.sha256(z.read(weights[0])).hexdigest()==item['sha']
        title=next(t for k,t in args.candidate if k==tag)
        lines.append(f"- [{title}](../../{packs[tag]})，{package.stat().st_size:,} 字节。")
    lines+=['','[模型来源、训练记录与复现](方法与复现.md) · [比较表](comparison.csv)','','## 检查记录','']
    for item in more:
        k=item['name']
        eff=item['effect']
        lines.append(f"- [{k} 逐图分数]({k}/per_image.csv) · [权重](../../{item['file']}) · {item['passes']} 次前向，平均差的 95% 配对图像重采样区间为 [{eff['lo']:+.5f}, {eff['hi']:+.5f}] dB。")
    for k in args.speed:
        lines.append(f"- [{k} 计时明细]({k}/speed.json) · [表格]({k}/speed.csv)")
    lines+=['','区间基于同一模型的图像差值重采样 20,000 次，不体现训练随机性和验证集选型带来的不确定性。','']
    (FOLDER/'README.md').write_text('\n'.join(lines),encoding='utf8')
    if args.finish:
        from x4_four_eval import update
        n=report.get('holdout',{}).get('n',100)
        update(stage='holdout_done' if n==328 else 'recovery_complete',step=n,steps=n,name='recovery',extra_cfg=None,
               extra_valid=[],extra_loss=[],point=dict(candidates=len(rows),goal=goal))
    for s in rows:print(s['label'],s['params'],s['psnr'],s['delta'],s['fps'],s['qualified'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--candidate',nargs=2,metavar=('LABEL','TITLE'),action='append',default=[])
    p.add_argument('--speed',action='append',default=[])
    p.add_argument('--finish',action='store_true')
    publish(p.parse_args())
