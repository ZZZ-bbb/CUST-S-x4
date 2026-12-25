# CUST-S ×4 六阶段训练文件

**[下载训练包 ZIP](https://github.com/ZZZ-bbb/CUST-S-x4/raw/refs/heads/main/training/CUST-S-x4-training.zip)** · [压缩包 SHA-256](https://github.com/ZZZ-bbb/CUST-S-x4/blob/main/training/CUST-S-x4-training.zip.sha256) · [仓库训练文件清单](https://github.com/ZZZ-bbb/CUST-S-x4/blob/main/training/training-files.sha256)

从头复训时，把 ZIP 解压到一个新目录，进入 CUST-S-x4-training 后执行下方命令。它保留原版六阶段输入、固定配置、评测参照、训练代码和协议，只在 seeds 下保留 protocol.json。Git 仓库另含五个已完成种子的各阶段权重和完成记录，适合逐段核验。直接在已完成的目录执行调度器会跳过已完成的阶段。

## 主要权重

| 文件（路径相对项目根目录） | 用途 |
|---|---|
| [runs/x4/sub200/cal8c/initial.pt](../runs/x4/sub200/cal8c/initial.pt) | B1 统一初始化，199,407 个参数 |
| [runs/x4/compact/compact_x4.pt](../runs/x4/compact/compact_x4.pt) | 296,013 参数八块教师和对照 |
| [runs/x4/sub200/ptv1357/initial.pt](../runs/x4/sub200/ptv1357/initial.pt) | 完成训练和几何转换后的 CUST-S，198,873 个参数 |
| [runs/x4/sub200/release/srelease/CUST-Sub200-x4/model.pt](../runs/x4/sub200/release/srelease/CUST-Sub200-x4/model.pt) | 上一行的相同副本，供独立推理及复现实验核对 |
| [runs/x4/sub200/s2/ema_140000.pt](../runs/x4/sub200/s2/ema_140000.pt) | focus6 的难样本筛选模型 |
| [runs/x4/sub200/head8a/decoder.pt](../runs/x4/sub200/head8a/decoder.pt) | 原始 cal8c 校准用的解码头 |

## 六阶段交接

各行输入及输出路径相对 runs/x4/sub200。每个阶段和转换目录均有自己的 config.json。种子复训从同一份 cal8c 开始，之后在 seeds/s种子号 下生成各自的权重和转换记录。原版目录仅作为配方及参照。归档包含各阶段选定的 EMA 和中间转换结果，可用于检查阶段边界。任意一步的优化器状态和 last.pt 需在自己的训练过程中保存。

| 阶段 | 初始化文件 | 选用步数 | 输出文件 |
|---|---|---:|---|
| B1 | cal8c/initial.pt | 10,500 | b1/ema_010500.pt |
| B2 | b1/ema_010500.pt | 41,000 | b2/ema_041000.pt |
| RT | rma5/initial.pt | 20,000 | rt/ema_020000.pt |
| R2 | rt/ema_020000.pt | 110,000 | r2/ema_110000.pt |
| R3 | c3p/initial.pt | 50,000 | r3/ema_050000.pt |
| R4T | r3/ema_050000.pt | 18,000 | r4t/ema_018000.pt |

- B2 使用 45,000 步的学习率计划，在 41,000 步提取 EMA。通过 hybm/initial.pt 校准后得到 rma5/initial.pt。RT 前 5,300 步的冻结分支也依赖同一种子的 b2/ema_041000.pt。
- R2 的 EMA 转换为 c3p/initial.pt。R4T 的 EMA 转换为 ptv1357/initial.pt。固定种子和每个阶段的超参数见 [protocol.json](../runs/x4/sub200/seeds/protocol.json)。

## 准备与验证

1. 原环境为 Windows、Python 3.11、RTX 3090、PyTorch 2.5.0+cu124 和 CUDA 12.4。安装对应的 PyTorch 和 torchvision，再安装 requirements.txt。评测脚本会核对原显卡型号和 PyTorch 版本。其他设备可检查文件，完整的锁定评测需要匹配原环境。
2. 在项目根目录执行以下两条命令，检查文件摘要和六阶段配方。第一条仅用 Python 标准库。这两条均不会启动训练。

```sh
python -B tools/x4_training_inputs.py
python -B tools/x4_sub200_seeds.py --check
```

3. 另行准备符合使用条件的图像。按 datasets/manifests 的 train_x4.csv、valid_x4.csv、flickr2k_x4_unique.csv、test.csv 中的 lr 和 hr 字段放在 datasets 下。训练使用 DIV2K 800 对和去重 Flickr2K 2,591 对，验证 100 对，最终测试 328 对。test.csv 只需 scale=4。数据准备脚本为 tools/sr_data.py test、tools/prepare_x4.py、tools/prepare_flickr.py。建议在独立数据目录准备图像，保留训练包中原始清单的字节和换行。
4. 如需重建 SST 教师缓存，以下命令会从[作者的固定版本](https://huggingface.co/dslisleedh/SSTXLarge_Plus_DFLIP_X4/tree/d52597f388fe9778dfa4252b683c2189dd5eea3d) 获取教师并核对 SHA-256。已有对应文件时只核验。也可把 SSTXLarge_Plus_DFLIP_X4.pth 手动放入 datasets/models/sst_xl_plus_x4。首次构建缓存需要 CUDA 和足够的本地磁盘空间。

```sh
python -B tools/x4_training_inputs.py --fetch-sst
python -B tools/x4_training_inputs.py --build-caches
python -B tools/x4_training_inputs.py --check-inputs
```

构建器依次生成 div96/pack.npy、bank1/df2k.npy、mentor/luma.npy、focus6/cells.npy、sstbank/luma.npy，五项合计约 18 GiB。原始图片、第三方 SST 权重和这些大数组未打入 ZIP。重建使用独立的 build_* 目录，校验数组和坐标表的哈希后，优先通过硬链接复用数组。文件系统不支持硬链接时需要额外的复制空间。固定的 finished.json 含原时间戳，不要用新生成的文件覆盖。若软硬件或数据版本不同导致摘要不一致，脚本会明确停止。已有原始缓存时可直接按原路径放置数组并运行 --check-inputs。

5. 准备就绪后，以下命令将按 42、123、2024、3407、8888 依次执行训练和测试。每个种子共 249,500 步。只有第一条会启动训练，后两条用于完成后的统计与核验。

```sh
python -B -u tools/x4_sub200_seeds.py
python -B tools/x4_sub200_seed_eval.py --summary
python -B tools/x4_sub200_seed_audit.py
```

在 runs/x4/sub200/seeds 放入名为 STOP 的空文件可请求安全暂停。恢复前移走 STOP，在同一复训目录执行调度器。完整审计会读取此次训练生成的采样数组。
