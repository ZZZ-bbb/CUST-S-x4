"""Write the source-linked Markdown accompanying the x4 plots."""
from x4_sota_data import SIZES

def report(dest,loc,papers,losses,summary):
    s = loc['ours']
    stats = summary['stats']
    def model_link(r):
        return '['+r['name']+']('+r['source']+')' if r['source'] else r['name']
    def row(r):
        return f"| {model_link(r)} | {r['params']:,} | {r['train']} | {r['macro_psnr']:.4f} | {r['macro_ssim']:.5f} |"
    table = ['| 模型及来源 | 参数量 | 训练数据 | 平均 PSNR (dB) | 平均 SSIM |','|---|---:|---|---:|---:|']
    lines = ['# ×4 超分辨率对比','',
        '[五份训练权重和各参照模型的 FPS 补测](speed/README.md) · [帧率与耗时图](speed/fps.png)','',
        '![同图复测](cust-s-x4-local.png)','',
        f"在固定初始化下，CUST-S 的五集等权 PSNR 为 **{s['macro_psnr']:.5f} ± {s['macro_psnr_sd']:.5f} dB**。"
        f"相对八块版的平均损失为 **{losses[:,-1].mean():.5f} ± {losses[:,-1].std(ddof=1):.5f} dB**，"
        f"按 328 张图等权计算为 {stats['pooled']['loss']['mean']:.5f} ± {stats['pooled']['loss']['std']:.5f} dB。"
        '误差为五个训练种子的样本标准差。其余模型均使用单组权重。','',
        '## 同一批测试图上的差距','',
        '| 参照 | CUST-S 减参比例 | CUST-S 与参照的 PSNR 差值 (dB) | 差距最大的测试集 |',
        '|---|---:|---:|---|']
    for k in ['MAN','parent','EMA','Graphene','SST']:
        r=loc[k]
        gaps = {d:s[d+'_psnr']-r[d+'_psnr'] for d in SIZES}
        d = max(gaps,key=lambda d:abs(gaps[d]))
        lines.append(f"| {r['name']} | {1-s['params']/r['params']:+.2%} | {s['macro_psnr']-r['macro_psnr']:+.5f} | {d} ({gaps[d]:+.5f}) |")
    lines += ['','减参比例为正表示节省参数，为负表示参数更多。PSNR 差值为正表示 CUST-S 得分更高。','',
        '单图按数据集名与图像 ID 对齐。Set5、Set14、BSD100、Urban100、Manga109 分别有 5、14、100、100、109 张。'
        '采用双三次 ×4、单次推理、8 位 RGB、裁去 4 个高分辨率边缘像素后计算 BT.601 Y 上的 PSNR 与 SSIM。'
        '先取每个测试集的均值，再对五集等权平均。RTX 3090，SST-XL+ 的注意力使用 BF16，其他运算为 FP32。','',
        'CUST-S 从同一校准权重开始，改变图块采样和数据增强的随机种子。使用 DIV2K 及去重后的 Flickr2K，部分阶段使用八块版与 SST-XL+ 输出蒸馏。'
        '不同模型的训练预算和教师信息量存在差异。随机初始化和真实退化不在本次测试范围内。','',
        '[本机完整 PSNR 与 SSIM](local.csv) · [训练记录](../../runs/x4/sub200/seeds/summary.md) · [逐图稳定性](../../runs/x4/sub200/seeds/stability.md) · [速度原始数据](../../runs/x4/sub200/release/srelease/fps.csv)','',
        *table, *[row(r) for r in sorted(loc.values(),key=lambda r:r['params'])],'',
        '图中选用 CUST-Small 的 EMA 权重。表内同时保留普通权重与双三次基线。八块版的配对参照取自 parent_fast。'
        '旧版逐图文件内的 S 列属于早期辅助损失实验，本报告从独立的训练目录读取 CUST-S。','',
        '## 代表性论文结果','', '![论文数据](cust-s-x4-literature.png)','',
        '文献结果仅供定位，各文献的训练方式、评测实现和参数量舍入精度不同。由论文的逐集公开值计算等权均值。'
        '文献 PSNR 保留原始两位小数，聚合值多显示的小数来自算术平均。表中结果不能确立全领域排名。'
        '[文献逐集 PSNR、SSIM 和原文链接](literature.csv)','',*table,
        *[row(r) for r in sorted(papers.values(),key=lambda r:r['params'])],'',
        '## 文件','',
        '[本机 PDF](cust-s-x4-local.pdf) · [本机 SVG](cust-s-x4-local.svg) · [文献 PDF](cust-s-x4-literature.pdf) · [文献 SVG](cust-s-x4-literature.svg)','',
        '在项目根目录运行 `python tools/x4_sota_figure.py` 重建两图和表格。无需 GPU、训练数据或权重。渲染需要中文字体。','']
    (dest/'README.md').write_text('\n'.join(lines),encoding='utf-8')
