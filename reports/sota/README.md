# ×4 超分辨率对比

[五份训练权重和各参照模型的 FPS 补测](speed/README.md) · [帧率与耗时图](speed/fps.png)

![同图复测](cust-s-x4-local.png)

在固定初始化下，CUST-S 的五集等权 PSNR 为 **29.32844 ± 0.00249 dB**。相对八块版的平均损失为 **0.04691 ± 0.00249 dB**，按 328 张图等权计算为 0.05812 ± 0.00243 dB。误差为五个训练种子的样本标准差。其余模型均使用单组权重。

## 同一批测试图上的差距

| 参照 | CUST-S 减参比例 | CUST-S 与参照的 PSNR 差值 (dB) | 差距最大的测试集 |
|---|---:|---:|---|
| MAN-tiny | -32.56% | +0.50475 | Manga109 (+0.95193) |
| CUST-296K | +32.82% | -0.04691 | Urban100 (-0.11946) |
| CUST-Small EMA | +35.68% | -0.02852 | Urban100 (-0.08552) |
| Graphene-light | +71.25% | -0.59606 | Urban100 (-1.26381) |
| SST-XL+ | +99.43% | -1.43251 | Urban100 (-2.86623) |

减参比例为正表示节省参数，为负表示参数更多。PSNR 差值为正表示 CUST-S 得分更高。

单图按数据集名与图像 ID 对齐。Set5、Set14、BSD100、Urban100、Manga109 分别有 5、14、100、100、109 张。采用双三次 ×4、单次推理、8 位 RGB、裁去 4 个高分辨率边缘像素后计算 BT.601 Y 上的 PSNR 与 SSIM。先取每个测试集的均值，再对五集等权平均。RTX 3090，SST-XL+ 的注意力使用 BF16，其他运算为 FP32。

CUST-S 从同一校准权重开始，改变图块采样和数据增强的随机种子。使用 DIV2K 及去重后的 Flickr2K，部分阶段使用八块版与 SST-XL+ 输出蒸馏。不同模型的训练预算和教师信息量存在差异。随机初始化和真实退化不在本次测试范围内。

[本机完整 PSNR 与 SSIM](local.csv) · [训练记录](../../runs/x4/sub200/seeds/summary.md) · [逐图稳定性](../../runs/x4/sub200/seeds/stability.md) · [速度原始数据](../../runs/x4/sub200/release/srelease/fps.csv)

| 模型及来源 | 参数量 | 训练数据 | 平均 PSNR (dB) | 平均 SSIM |
|---|---:|---|---:|---:|
| Bicubic | 0 | 无需训练 | 25.7008 | 0.72586 |
| [MAN-tiny](https://github.com/icandle/MAN) | 150,024 | DF2K | 28.8237 | 0.81807 |
| [CUST-S](../../runs/x4/sub200/seeds/README.md) | 198,873 | DIV2K + Flickr2K (deduplicated), distillation | 29.3284 | 0.82732 |
| [CUST-296K](../../runs/x4/sub200/release/srelease/per_image.csv) | 296,013 | DIV2K | 29.3753 | 0.82848 |
| [CUST-Small EMA](https://github.com/jwgdmkj/CUST) | 309,213 | DIV2K | 29.3570 | 0.82788 |
| [CUST-Small](https://github.com/jwgdmkj/CUST) | 309,213 | DIV2K | 29.3488 | 0.82785 |
| [RLFN-cut](https://arxiv.org/pdf/2205.07514#page=8) | 317,218 | DF2K | 28.9712 | 0.82069 |
| [Graphene-light](https://github.com/skethz/Graphene) | 691,623 | DF2K | 29.9245 | 0.83721 |
| [IMDN](https://github.com/Zheng222/IMDN) | 715,176 | DIV2K | 28.9670 | 0.82043 |
| [PLKSR-tiny](https://github.com/dslisleedh/PLKSR) | 2,370,544 | DIV2K | 29.0208 | 0.82297 |
| [SST-XL+](https://huggingface.co/dslisleedh/SSTXLarge_Plus_DFLIP_X4) | 34,888,675 | DFLIP | 30.7610 | 0.85310 |

图中选用 CUST-Small 的 EMA 权重。表内同时保留普通权重与双三次基线。八块版的配对参照取自 parent_fast。旧版逐图文件内的 S 列属于早期辅助损失实验，本报告从独立的训练目录读取 CUST-S。

## 代表性论文结果

![论文数据](cust-s-x4-literature.png)

文献结果仅供定位，各文献的训练方式、评测实现和参数量舍入精度不同。由论文的逐集公开值计算等权均值。文献 PSNR 保留原始两位小数，聚合值多显示的小数来自算术平均。表中结果不能确立全领域排名。[文献逐集 PSNR、SSIM 和原文链接](literature.csv)

| 模型及来源 | 参数量 | 训练数据 | 平均 PSNR (dB) | 平均 SSIM |
|---|---:|---|---:|---:|
| [MAN-tiny](https://arxiv.org/pdf/2209.14145v3#page=8) | 150,000 | DF2K | 28.8260 | 0.81818 |
| [SCAN-tiny](https://www.mdpi.com/1424-8220/23/19/8213) | 165,000 | DF2K | 28.9260 | 0.82034 |
| [HGLN](https://www.mdpi.com/2076-3417/16/3/1382) | 203,000 | DF2K | 29.1460 | 0.82360 |
| [EchoSR-lite](https://arxiv.org/html/2605.17470v2#S4.T6) | 257,000 | DF2K | 29.1200 | 0.82310 |
| [IST-tiny](https://arxiv.org/pdf/2612.18129v1#page=9) | 258,000 | DF2K | 29.2840 | 0.82740 |
| [SP-MoMamba-T](https://arxiv.org/pdf/2605.25892v1#page=8) | 271,000 | DF2K | 29.2440 | 0.82634 |
| [CUST-Small](https://arxiv.org/html/2607.11088v1) | 309,000 | DIV2K | 29.3560 | 0.82790 |
| [Graphene-light](https://arxiv.org/html/2611.11139v2) | 691,600 | DF2K | 29.9300 | 0.83730 |
| [IET-light](https://arxiv.org/html/2601.08341v2) | 801,000 | DIV2K | 29.7380 | 0.83688 |
| [Graphene](https://arxiv.org/html/2611.11139v2#A5.T13) | 13,000,000 | DF2K | 30.4760 | 0.84824 |
| [SST-L](https://arxiv.org/html/2603.06738v2) | 21,300,000 | DFLIP | 30.5600 | 0.85040 |
| [SST-XL+](https://arxiv.org/html/2603.06738v2) | 34,900,000 | DFLIP | 30.7600 | 0.85308 |

## 文件

[本机 PDF](cust-s-x4-local.pdf) · [本机 SVG](cust-s-x4-local.svg) · [文献 PDF](cust-s-x4-literature.pdf) · [文献 SVG](cust-s-x4-literature.svg)

在项目根目录运行 `python tools/x4_sota_figure.py` 重建两图和表格。无需 GPU、训练数据或权重。渲染需要中文字体。
