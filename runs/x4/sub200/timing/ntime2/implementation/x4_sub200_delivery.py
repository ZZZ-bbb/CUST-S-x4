"""Recompute the x4 acceptance table from released archives with the standard library.

This script only reads already frozen results. It is independent of project
imports, the neural network code, training, and model selection.
"""
import argparse,csv,hashlib,json,math,statistics,zipfile
from collections import Counter
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]/'runs/x4/sub200/release'
REF='eee134f4933d7625ee57d243ca4234010fdff429d16e2c3444c924d14314452d'
DATA={'Set5':5,'Set14':14,'BSD100':100,'Urban100':100,'Manga109':109}
SIZES=['720p','1080p']
NAME='CUST-Sub200-x4'
mean=statistics.fmean

def digest(x):
    return hashlib.sha256(x.read_bytes() if isinstance(x,Path) else x).hexdigest()

def get(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def same(a,b):
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-7,(a,b)

def verify(path):
    sums=get(path/'sha256.json')
    for name,value in sums.items():assert digest(path/name)==value,(path,name)
    p=get(path/'package.json')
    t=get(path/'timing.json')
    c=get(path/'selection.json')
    assert c['ref']==t['parent']==REF
    assert t['params']['parent']==t['params']['parent_fast']==296013
    assert p['params']==c['parameters']==t['params']['fast']==t['params']['torch']<200000
    assert c['sha']==t['sha']==p['source_sha']
    assert c['timing_sha']==sums['timing.json'] and c['validation_sha']==sums['validation.json']
    assert t['file']==c['path'] and t['csv_sha']==sums['fps.csv']
    assert t['dtype']=='fp32' and not t['tf32'] and t['batch']==1
    assert len(t['real_frames'])==len(set(t['real_frames']))==t['rounds']==88
    assert t['model_code']==c['implementation'] and t['same_kernels_ref']
    assert p['zip']==NAME+'.zip' and sums[p['zip']]==p['zip_sha']
    assert all(r['byte_max_error']==0 for r in p['checks'])
    assert Counter((r['device'],r['mode']) for r in p['checks'])=={('cpu','torch'):2,('cuda','fast'):2,('cuda','torch'):2}
    with zipfile.ZipFile(path/p['zip']) as f:
        assert len(f.namelist())==len(p['files']) and not f.testzip()
        for k,v in p['files'].items():
            assert digest(f.read(NAME+'/'+k))==v
        assert p['files']['model.pt']==t['sha']
        assert all(p['files'][k]==v for k,v in t['model_code'].items())
        manifest=json.loads(f.read(NAME+'/manifest.json'))
        assert manifest['sha256']==t['sha'] and manifest['parameters']==p['params']
        assert manifest['spec']==c['spec'] and manifest['model_code']==t['model_code']
    return t

def speeds(path,t,mode):
    pairs=rows(path/'timing_pairs.csv')
    stats=rows(path/'fps.csv')
    assert len(pairs)==176 and len(stats)==8
    before='parent_fast' if mode=='fast' else 'parent'
    tag='matched_' if mode=='fast' else ''
    out={}
    for size in SIZES:
        part=[r for r in pairs if r['output']==size]
        assert [str(r['frame']) for r in part]==list(map(str,t['real_frames']))
        a=t['shapes'][size]
        rates={}
        for key in (mode,before):
            q=a[key]
            data=[float(v[key+'_ms']) for v in part]
            assert data==q['observations'] and len(data)==88 and min(data)>0
            rates[key]=1000/statistics.median(data)
            same(rates[key],q['fps'])
            row=next(r for r in stats if r['output']==size and r['model']==key)
            same(rates[key],float(row['fps']))
            same(statistics.median(data),float(row['ms']))
            same(q['peak_extra_mib'],float(row['peak_extra_mib']))
            for field in ('gain','lo','hi'):
                same(q[tag+field],float(row[tag+field]))
        gain=100*(rates[mode]/rates[before]-1)
        same(gain,a[mode][tag+'gain'])
        out[size]=dict(reference=rates[before],fps=rates[mode],gain=gain,
            lo=a[mode][tag+'lo'],hi=a[mode][tag+'hi'],
            reference_ms=1000/rates[before],ms=1000/rates[mode],
            reference_peak_mib=a[before]['peak_extra_mib'],peak_mib=a[mode]['peak_extra_mib'],
            successful_pairs=sum(float(v[before+'_ms'])/float(v[mode+'_ms'])>=1.5 for v in part))
    return out

def quality(path,t,mode):
    fast=mode=='fast'
    meta=get(path/('test.json' if fast else 'torch_test.json'))
    src=path/('per_image.csv' if fast else 'torch_test.csv')
    records=rows(src)
    assert meta['csv_sha']==digest(src) and meta['mode']==mode
    assert meta['valid_sha']==digest(path/('validation.json' if fast else 'torch_valid.json'))
    assert meta['timing_sha']==digest(path/'timing.json')
    assert meta['parent']==REF and meta['sha']==t['sha'] and meta['params']==t['params'][mode]
    assert t['model_code']==meta['model_code']
    if fast:assert t['same_kernels_ref']==meta['fast_parent_code']
    assert Counter(r['dataset'] for r in records)==DATA
    keys=[(r['dataset'],r['id']) for r in records]
    assert len(set(keys))==len(keys)==328
    ref='parent_fast' if fast else 'reference'
    delta='delta_matched' if fast else 'delta'
    groups={}
    for name in [*DATA,'all']:
        data=[r for r in records if name=='all' or r['dataset']==name]
        d=[float(r[ref])-float(r['psnr']) for r in data]
        for v,r in zip(d,data):same(v,-float(r[delta]))
        ref_mean=mean(float(r[ref]) for r in data)
        psnr=mean(float(r['psnr']) for r in data)
        info=meta[('matched_' if fast else '')+('pooled' if name=='all' else 'groups')]
        if name!='all':info=info[name]
        same(info['loss'],mean(d))
        same(info['psnr'],psnr)
        same(info['reference'],ref_mean)
        n=sum(v<.15 for v in d)
        assert n==info['under']
        groups[name]=dict(count=len(d),reference=ref_mean,psnr=psnr,loss=mean(d),under=n,
                          median=statistics.median(d),p90=statistics.quantiles(d,n=10,method='inclusive')[-1],
                          ssim=mean(float(r['ssim']) for r in data),worst=max(d),improved=sum(v<0 for v in d))
    return dict(groups=groups,macro=mean(groups[k]['loss'] for k in DATA),
        pooled=groups['all']['loss'],under=groups['all']['under']),keys

def run(packages):
    order=None
    common=None
    report=[]
    for key in packages:
        assert key.isidentifier()
        path=BASE/key
        t=verify(path)
        shared={k:t[k] for k in ('parent','real_frames','device','torch','script','same_kernels_ref','dtype','tf32','protocol')}
        if common is None:common=shared
        assert common==shared
        for mode in ('fast','torch'):
            rates=speeds(path,t,mode)
            scores=None
            if mode=='fast' or (path/'torch_test.json').exists():
                scores,keys=quality(path,t,mode)
                if order is None:order=keys
                assert keys==order
            passed=bool(scores) and min(v['gain'] for v in rates.values())>=50 and all(v['loss']<.15 for v in scores['groups'].values())
            report.append(dict(package=key,n=t['params'][mode],mode=mode,sha=t['sha'],speed=rates,quality=scores,
                passed=passed,all_speed_intervals=min(v['lo'] for v in rates.values())>=50))
    return report

def save(report):
    base=BASE/'comparison'
    base.mkdir(exist_ok=True)
    body=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    (base/'runs.json').write_text(body+'\n',encoding='utf8')
    lines=['# ×4 压缩模型验收','','对照为同一份 296,013 参数的八块权重。每行的速度和画质对应同一份压缩模型、同一种实现。CUDA 行的两边使用相同优化。PyTorch 行的两边均使用 GPU 上的原生算子。表中的通过要求参数少于 200,000、两档增幅均至少 50% 且五套测试集各自的平均损失都低于 0.15 dB。','',
      '| 模型与实现 | 参数 | 720p FPS | 增幅 | 1080p FPS | 增幅 | 五集等权 dB | 逐图等权 dB | 单图低于 0.15 dB | 通过 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    def label(r):return ('主模型' if r['package']=='srelease' else '备选模型')+(' CUDA' if r['mode']=='fast' else ' PyTorch')
    for r in report:
        a,b=[r['speed'][k] for k in SIZES]
        q=r['quality']
        stats=f"{q['macro']:.5f} | {q['pooled']:.5f} | {q['under']}/328" if q else '— | — | —'
        lines.append(f"| {label(r)} | {r['n']:,} | {a['reference']:.2f} → {a['fps']:.2f} | {a['gain']:+.2f}% | {b['reference']:.2f} → {b['fps']:.2f} | {b['gain']:+.2f}% | {stats} | {'是' if r['passed'] else '否'} |")
    lines+=['','RTX 3090，单张 FP32，TF32 关闭。分别以 320×180、480×270 的 RGB 输入推理。共用 88 张 DIV2K 验证图，随机交错执行，FPS 为各轮平均前向耗时中位数的倒数。包含一次回投影，不含编译、数据传输、读写或编解码。只有完成对应模式的 328 张复测才列出画质。','','## 各测试集平均 PSNR 损失','','| 模型与实现 | '+' | '.join(DATA)+' |','|---|'+'---:|'*5]
    for r in report:
        if r['quality']:
            g=r['quality']['groups']
            lines+=['| '+label(r)+' | '+' | '.join(f"{g[k]['loss']:.5f}" for k in DATA)+' |']
    lines+=['','对 8 位 RGB 输出计算 BT.601 亮度 Y 通道上的 PSNR 与 SSIM，去除高分辨率边界 4 像素。损失等于八块 PSNR 减去压缩版 PSNR，单位为 dB。五集等权为各集平均损失的算术平均，逐图等权为 328 个单图损失的算术平均。','','## 单图损失分布','',
        '| 模型与实现 | 参数降幅 | 八块 → 压缩版 PSNR | 压缩版 SSIM | 中位损失 | 第 90 百分位 | 最大损失 | 损失 ≥ 0.15 dB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in report:
        if not r['quality']:continue
        g=r['quality']['groups']['all']
        lines+=[f"| {label(r)} | {1-r['n']/296013:.2%} | {g['reference']:.4f} → {g['psnr']:.4f} | {g['ssim']:.5f} | {g['median']:.4f} | {g['p90']:.4f} | {g['worst']:.4f} | {g['count']-g['under']}/328 |"]
    lines+=['','各数据集均值达标并不保证每张图都达标。下表中每种实现均与采用同种模式的八块版进行比较，帧率增幅的 95% 区间取自 20,000 次配对重采样。','','## 时延与帧率增幅','',
        '| 模型与实现 | 输出 | 单帧中位耗时 ms | 峰值额外显存 MiB | 增幅 95% 区间 | 配对增幅 ≥ 50% |',
        '|---|---|---:|---:|---:|---:|']
    for r in report:
        for size in SIZES:
            p=r['speed'][size]
            lines+=[f"| {label(r)} | {size} | {p['reference_ms']:.2f} → {p['ms']:.2f} | {p['reference_peak_mib']:.1f} → {p['peak_mib']:.1f} | {p['lo']:+.2f}% 至 {p['hi']:+.2f}% | {p['successful_pairs']}/88 |"]
    lines+=['','显存为预热后各轮计时期间的最大额外分配量。配对计数按同一张图片上两个平均耗时的比值统计。验收增幅按全部图片的两组中位耗时计算。各次测试的八块帧率会随硬件状态略有差异，比较时采用同轮八块结果。详见[独立复算结果](runs.json)。','','## 使用方法','']
    for r in report:
        if r['mode']!='fast':continue
        name=r['package']
        lines+=[f"- {r['n']:,} 参数版的[模型与推理代码](../{name}/{NAME}.zip)、[详细报告](../{name}/report.md)、[逐图记录](../{name}/per_image.csv)和[帧率记录](../{name}/fps.csv)。"]
    lines+=['','将各版本分别解压到独立目录。进入所需版本的 CUST-Sub200-x4 目录，使用下列命令。输出文件请使用新文件名。','',
        '~~~powershell','py -3.11 -B inference.py input.png cuda.png --device cuda','py -3.11 -B inference.py input.png torch.png --device cuda --mode torch','~~~','',
        '复核时读取推理包的 ZIP 与模型摘要、六次独立运行的结果、完整测速时间和同序逐图评分。从项目根目录运行下列命令即可复算表中各项。','',
        '~~~powershell','py -3.11 -B tools/x4_sub200_delivery.py '+' '.join(v['package'] for v in report if v['mode']=='fast'),'~~~','']
    (base/'summary.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packages',nargs='+')
    a=p.parse_args()
    assert __debug__ and len(set(a.packages))==len(a.packages)
    rows_out=run(a.packages)
    for r in rows_out:
        q=r['quality']
        print(r['package'],r['mode'],r['n'],*[round(s['gain'],4) for s in r['speed'].values()],
              round(q['pooled'],6) if q else None,r['passed'])
    save(rows_out)
