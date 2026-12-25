# CUST-S ×4 权重

训练用的 cal8c、compact_x4.pt、ptv1357、model.pt、六个阶段的 EMA 与转换权重可[一次下载](training/CUST-S-x4-training.zip)。[六阶段文件说明](training/README.md)列出了关键路径和缓存准备方法。

**[独立推理包（含代码和默认权重）](runs/x4/sub200/release/srelease/CUST-Sub200-x4.zip)** · [仅下载 model.pt](runs/x4/sub200/release/srelease/CUST-Sub200-x4/model.pt) · [SHA-256 校验清单](WEIGHTS.sha256)

在 GitHub 文件页选择 “Download raw file” 即可下载。解压推理包后进入 CUST-Sub200-x4 目录，按照 [环境说明](runs/x4/sub200/release/srelease/CUST-Sub200-x4/README.md) 安装依赖，用以下命令运行原发布版。输入文件需存在，输出路径需尚未使用。

```sh
python inference.py input.png output.png --device cuda
```

CPU 推理可将 `--device cuda` 改为 `--device cpu`。默认的 model.pt 和[实验目录中的原始文件](runs/x4/sub200/ptv1357/initial.pt) 逐字节一致，分别供推理脚本与原训练流程读取。

## 五次独立训练

下列文件均为 198,873 参数的最终部署权重。表中 Y-PSNR 是五套测试集的等权平均，见[逐集实验记录](runs/x4/sub200/seeds/summary.md)。五次均值 29.32844 dB 统计的是五个模型各自的得分。推理包使用独立于这五次训练的原发布版。

| 训练种子 | 最终权重 | Y-PSNR (dB) |
|---|---|---:|
| 42 | [s42](runs/x4/sub200/seeds/s42/ptv1357/initial.pt) | 29.32733 |
| 123 | [s123](runs/x4/sub200/seeds/s123/ptv1357/initial.pt) | 29.32784 |
| 2024 | [s2024](runs/x4/sub200/seeds/s2024/ptv1357/initial.pt) | 29.32606 |
| 3407 | [s3407](runs/x4/sub200/seeds/s3407/ptv1357/initial.pt) | 29.32834 |
| 8888 | [s8888](runs/x4/sub200/seeds/s8888/ptv1357/initial.pt) | 29.33262 |

克隆仓库后，可在仓库根目录通过 `--model` 指定某次训练的权重，保留默认 model.pt 及其校验记录。以下命令以种子 42 为例。

```sh
python runs/x4/sub200/release/srelease/CUST-Sub200-x4/inference.py input.png output.png --device cuda --model runs/x4/sub200/seeds/s42/ptv1357/initial.pt
```

## 对照与训练初始化

- [CUST-296K 八块对照](runs/x4/compact/compact_x4.pt) 包含 296,013 个参数，使用 [load_deploy](tools/x4_compact_fast.py) 加载。
- [cal8c 校准权重](runs/x4/sub200/cal8c/initial.pt) 包含 199,407 个参数，是五次训练的共同起点。训练依赖详见[协议](runs/x4/sub200/seeds/README.md)。

## 历史部署版本

以下文件用于重放早期对照实验，请配合各自目录中的 inference.py 使用。上方的五次训练统计仅涵盖 CUST-S。

- [N 版](runs/x4/sub200/release/nrelease/CUST-Sub200-x4/model.pt) 有 199,485 个参数。
- [Q 版](runs/x4/sub200/release/qrelease/CUST-Sub200-x4/model.pt) 有 199,407 个参数。[qjoint](runs/x4/sub200/release/qjoint/CUST-Sub200-x4/model.pt) 和 [qff](runs/x4/sub200/release/qff/CUST-Sub200-x4/model.pt) 使用这份权重的相同副本。
- [打包测试版](runs/x4/sub200/release/packageTrial/CUST-Sub200-x4/model.pt) 保留早期打包测试的独立权重。

## 核验下载

在带有 GNU coreutils 的环境中，从仓库根目录执行 `sha256sum -c WEIGHTS.sha256` 即可核对全部文件。Windows PowerShell 可用 `Get-FileHash -Algorithm SHA256` 核对单个文件。
