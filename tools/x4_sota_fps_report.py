"""Summarize paired inference timings without a GPU, images, or weights."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from x4_sota_data import PLAN, ROOT, SEEDS, REF, sha, read, rows, verify, write_csv
from x4_sota_figure import Page, setup, W, INK, SUB, ACCENT, PAPER, PALE, GRID

DEST=ROOT/'reports/sota/speed'
SIZES=['720p','1080p']

def summary():
    p=read(DEST/'protocol.json')
    verify(len(p['frames'])==len(set(p['frames']))==15 and p['batch']==1 and not p['tf32'],'protocol')
    verify(sha(Path(__file__).with_name('x4_sota_fps.py'))==p['script'],'Timer changed')
    verify(sha(DEST/'timings.csv')==p['timings_sha'],'CSV changed')
    model=p['models']
    release=read(REF/'timing.json')
    verify(release['real_frames'][:15]==p['frames'] and p['validation']==release['validation'],'validation')
    verify(model['parent']['weights']==model['parent_fast']['weights']==release['parent'],'reference')
    for seed in PLAN:
        ref=read(SEEDS/f's{seed}/result.json')['weights_sha']
        verify(model[f'fast-{seed}']['weights']==model[f'torch-{seed}']['weights']==ref,'weights')
    data=rows(DEST/'timings.csv')
    verify(len(data)==len(SIZES)*len(model)*len(p['frames'])==570,'paired design')
    runs=[]
    for res in SIZES:
        bymodel=defaultdict(list)
        for f in p['frames']:
            trial=[r for r in data if r['output']==res and r['frame']==f]
            verify(sorted(int(r['order']) for r in trial)==list(range(1,len(model)+1)),'Order')
            verify(set(r['key'] for r in trial)==set(model),'Unpaired')
            for row in trial:
                bymodel[row['key']].append(float(row['ms']))
        for key,meta in model.items():
            v=np.array(bymodel[key])
            verify(np.isfinite(v).all() and min(v)>0 and len(v)==15,key)
            ms=float(np.median(v))
            runs.append(dict(output=res,key=key,model=meta['name'],backend=meta['backend'],
                        seed=meta['seed'] or '',params=meta['params'],median_ms=ms,fps=1000/ms,
                        fps_p25=float(np.quantile(1000/v,.25)),fps_p75=float(np.quantile(1000/v,.75))))
    write_csv(DEST/'per_checkpoint.csv',runs)
    summary=[]
    for name,backend in dict.fromkeys((r['model'],r['backend']) for r in runs):
        group=[r for r in runs if (r['model'],r['backend'])==(name,backend)]
        row=dict(model=name,backend=backend,params=group[0]['params'])
        for res in SIZES:
            part=[r for r in group if r['output']==res]
            v=np.array([r['fps'] for r in part])
            check=PLAN if name=='CUST-S' else ['']
            verify([r['seed'] for r in part]==check,'Missing replicate')
            row['n_weights']=len(part)
            row[res+'_fps']=float(v.mean())
            row[res+'_sd']=float(v.std(ddof=1)) if len(v)>1 else ''
            row[res+'_ms']=float(np.mean([r['median_ms'] for r in part]))
        summary.append(row)
    verify(len(summary)==11,'Expected 2 custom CUDA and 9 PyTorch rows')
    summary.sort(key=lambda r:(r['backend']!='CUDA',-r['1080p_fps']))
    write_csv(DEST/'fps.csv',summary)
    return summary

def gains(table,backend):
    s,b=[next(r for r in table if r['backend']==backend and r['model']==name) for name in ('CUST-S','CUST-296K')]
    return [100*(s[res+'_fps']/b[res+'_fps']-1) for res in SIZES]

def figure(table):
    setup()
    page=Page(435)
    page.text(14,15,'×4 超分辨率     /     RTX 3090     /     单帧推理',7.7,ACCENT,True)
    page.text(W-14,15,'DIV2K 验证集     ·     15 张图',7.4,SUB,False,'right')
    page.text(14,36,'轻量超分模型在 720p 和 1080p 的推理帧率',13.7,INK,True)
    g=gains(table,'CUDA')
    page.text(14,55,f'相对同样使用专用 CUDA 内核的八块版，CUST-S 在 720p 和 1080p 的 FPS 分别提升 {g[0]:.1f}% 和 {g[1]:.1f}%。',7.95,SUB)
    page.box(14,68,W-28,19,INK)
    for x,s in [(19,'模型'),(135,'参数量'),(205,'720p   FPS'),(298,'毫秒 / 帧'),(378,'1080p   FPS'),(471,'毫秒 / 帧')]:
        page.text(x,77,s,7.25,'white',True,'left' if x==19 else 'center')
    y=87
    for backend,desc in [('CUDA','专用 CUDA 内核   ·   两个八块模型使用同等级优化'),('PyTorch','PyTorch 实现   ·   按 1080p 帧率排序')]:
        page.box(14,y,W-28,17,GRID)
        page.text(19,y+8.5,desc,7.3,INK,True)
        y+=17
        subset=[r for r in table if r['backend'].startswith(backend)]
        for idx,r in enumerate(subset):
            ours=r['model']=='CUST-S'
            color=ACCENT if ours else INK
            if ours or idx%2:page.box(14,y,W-28,20,PALE if ours else PAPER)
            name=r['model']+(' *' if r['model']=='SST-XL+' else '')
            page.text(19,y+10,name,7.5,color,ours)
            page.text(135,y+10,f"{r['params']:,}",7.1,color,ours,'center')
            for res,x in zip(SIZES,[205,378]):
                fps,ms=r[res+'_fps'],r[res+'_ms']
                page.text(x,y+10,f'{fps:.2f}',8.4,color,True,'center')
                page.text(x+93,y+10,f'{ms:,.2f}',7.4,color,ours,'center')
            y+=20
    page.line(y)
    s=next(r for r in table if r['model']=='CUST-S' and r['backend']=='CUDA')
    page.text(14,y+14,f"五次训练的 CUST-S（专用 CUDA）   720p   {s['720p_fps']:.2f} ± {s['720p_sd']:.2f} FPS      1080p   {s['1080p_fps']:.2f} ± {s['1080p_sd']:.2f} FPS",7.8,ACCENT,True)
    page.text(14,y+30,'输入 320 × 180 和 480 × 270，输出 1280 × 720 和 1920 × 1080。批量 1，计时排除读图、主机传输、编码及显示。',6.95,SUB)
    page.text(14,y+43,'每份权重按 15 张图的中位耗时换算帧率。CUST-S 取五份权重的均值，± 为样本标准差。其他模型各测一份权重。',6.95,SUB)
    page.text(14,y+56,'* SST-XL+ 的注意力使用 BF16，其余计算使用 FP32。不同实现的优化程度会影响结果，分组内更适合直接比较。',6.95,SUB)
    page.fig.savefig(DEST/'fps.png',dpi=320)
    page.fig.savefig(DEST/'fps.pdf',metadata={'CreationDate':None})
    page.fig.savefig(DEST/'fps.svg',metadata={'Date':None})

def main():
    table=summary()
    figure(table)
    lines=['# ×4 推理帧率补测','','![FPS 同机复测](fps.png)','',
           '| 模型 | 后端 | 720p FPS | 1080p FPS |','|---|---|---:|---:|']
    for r in table:
        lines.append(f"| {r['model']} | {r['backend']} | {r['720p_fps']:.2f} | {r['1080p_fps']:.2f} |")
    lines+=['','### 与八块版的对比','']
    for tag in ('CUDA','PyTorch'):
        a,b=gains(table,tag)
        lines.append(f'- {tag} 后端下，CUST-S 在 720p 的帧率变化为 {a:+.2f}%，在 1080p 为 {b:+.2f}%。')
    lines+=['','### 计时口径','',
        '本次计时选取原部署测速顺序中的前 15 张 DIV2K 验证图，所有模型处理同一批居中裁剪的输入。'
        '720p 与 1080p 均指输出分辨率。使用同一块 RTX 3090、批量 1、FP32、关闭 TF32，SST-XL+ 的注意力使用 BF16。'
        '只计 GPU 上的完整前向，包括模型内填充、裁剪与适用的回投影。输入已解码并在 GPU 上，计时不含文件读取、上传、下载、编码或显示。','',
        '每个分辨率先为各模型预热两次，再逐图随机打乱模型顺序。每次先运行一次预热，再用 CUDA Event 记录单次推理。'
        '各权重的 FPS 为 1000 除以 15 次耗时的中位数（毫秒）。CUST-S 的两种实现均使用五个预先选定的训练种子，分别计算 FPS 后取均值。'
        '± 表示五份权重间的样本标准差，包含运行时噪声。其他模型各使用一份权重。','',
        '原报告的部署测速使用 88 张图和原 S 权重，预热与重复次数也有差异。两轮结果分别保留。'
        '图中 PyTorch 指在 GPU 上使用各自的 PyTorch 实现，CUDA 组额外使用本项目专用内核。不同后端结果不能单独用来判断结构优劣。','',
        '[汇总 CSV](fps.csv) · [每份权重](per_checkpoint.csv) · [570 次原始计时](timings.csv) · [环境与权重摘要](protocol.json) · [原部署测速](../../../runs/x4/sub200/release/srelease/fps.csv)','',
        '在项目根目录执行 python tools/x4_sota_fps_report.py 可离线重建图表。'
        '使用 python tools/x4_sota_fps.py 重新测速需额外的模型权重、验证图、CUDA 环境和空的计时输出目录。','']
    (DEST/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[4:22]))
    print('5-seed FPS SD',[(r['backend'],r['720p_sd'],r['1080p_sd']) for r in table if r['model']=='CUST-S'])

if __name__=='__main__':
    main()
