# CUST-S ×4 超分辨率

**[下载六阶段训练包 ZIP](training/CUST-S-x4-training.zip)** · [初始化权重与缓存准备说明](training/README.md) · [全部阶段文件校验清单](training/training-files.sha256)

**[下载独立推理包（含权重）](runs/x4/sub200/release/srelease/CUST-Sub200-x4.zip)** · [默认 model.pt](runs/x4/sub200/release/srelease/CUST-Sub200-x4/model.pt) · [五个随机种子及参照权重](WEIGHTS.md) · [SHA-256 校验清单](WEIGHTS.sha256)

保留八个主块，缩窄上采样头和前馈网络，在前七块中使用中心卷积与 CP 分解，并调整细化分支和注意力范围。部署模型有 **198,873 个参数**。训练中部分阶段使用原八块模型和 SST-XL+ 的输出提供监督，推理只使用学生网络。

![本机对照](reports/sota/cust-s-x4-local.png)

### [推理速度补测](reports/sota/speed/README.md)

同一张 RTX 3090 上，五个种子的 CUST-S 与八块版均测试 PyTorch 和专用 CUDA 内核。另有七个参考模型在相同输入上的逐次延迟记录。原部署测速和本轮补测单独列出。

![同机帧率与每帧耗时](reports/sota/speed/fps.png)

[同图复测与公开论文对照](reports/sota/README.md) · [五次训练逐集分数](runs/x4/sub200/seeds/summary.md) · [单图稳定性](runs/x4/sub200/seeds/stability.md) · [结构图](reports/CUST-S-x4.png) · [第三方说明](THIRD_PARTY.md)

## 结果与范围

- 主指标为五集等权 Y-PSNR。CUST-S 得分 **29.32844 ± 0.00249 dB**，较 296,013 参数的八块 CUDA 版平均低 **0.04691 ± 0.00249 dB**。± 为五次独立训练的样本标准差。种子为 42、123、2024、3407、8888，固定初始权重、结构、教师、校准集与各阶段取用步数，改变采样及训练随机数。种子 123 在第一阶段第 600 步保存点接续。最初发布的 S 版单次结果单列。
- 同一批 328 张测试图取自 Set5、Set14、BSD100、Urban100、Manga109，按数据集和图像编号配对。双三次 ×4，8 位 RGB 量化，四边裁掉 4 个高分辨率像素后计算 BT.601 Y 上的 PSNR 与 SSIM。测试清单见 [test.csv](datasets/manifests/test.csv)，仅取 scale=4。论文数据另列。
- 原部署速度在 RTX 3090 上按批量 1、FP32、两边同等 CUDA 优化测得。按输出分辨率，720p 从 44.65 增至 68.12 FPS，1080p 从 20.53 增至 31.68 FPS。该数字来自[原部署实测](runs/x4/sub200/release/srelease/fps.csv)，随机种子实验只复测画质。普通 PyTorch 版本的加速比要小得多。

## 仅用仓库内的结果重建图表

推荐 Python 3.11。安装系统中文字体，如 Microsoft YaHei 或 Noto Sans CJK SC。可用环境变量 SOTA_CJK_FONT 指定字体族。以下步骤不需要 GPU 或图像。

```sh
python -m pip install -r requirements-figures.txt
python -B tools/x4_verify_archive.py
python -B tools/x4_sota_figure.py
```

离线检查读取逐图 CSV，重新计算 PSNR、SSIM 的均值与样本标准差，并核对训练步数、各阶段配置、记录的权重指纹与评分代码摘要。不会重新推理。图及配套 CSV 输出到 [reports/sota](reports/sota)。源码与 CSV 的哈希对换行敏感，Git 已禁用自动换行转换。

## 结构、推理与看板

安装与设备匹配的 PyTorch 2.5.0 和 torchvision 0.20.0 后安装 requirements.txt。原实验使用 Windows、Python 3.11、CUDA 12.4，快速后端依赖 NVIDIA 驱动和 NVRTC。旧 DINO 研究还需 transformers 及相应模型。

```sh
python -B tools/x4_check_model.py
python -B dashboard/test_server.py
python -B dashboard/server.py --port 8765
```

第一条命令从 [S 版配置](runs/x4/sub200/selection/sfreeze.json) 在 CPU 上构建未训练网络，验证参数量与输出尺寸。运行服务后可访问[本机看板](http://127.0.0.1:8765/#four)。仓库含看板源码与数值快照，图像对照、下载包和训练现场数据需原工作区支持。历史界面测试脚本在 [.runtime/compact-ui](.runtime/compact-ui)，依赖本地 Chromium 和 Playwright。

[独立推理代码](runs/x4/sub200/release/srelease/CUST-Sub200-x4) 默认加载随仓库提供的原 S 版 model.pt。可用 --model 指向[任一随机种子的部署权重](WEIGHTS.md)。在仓库根目录执行以下命令，输出路径必须尚不存在。

```sh
python runs/x4/sub200/release/srelease/CUST-Sub200-x4/inference.py input.png output.png --device cuda
```

## 训练与完整复测

仓库包含原 S 版及五个种子的阶段交接权重、八块对照、校准权重、筛选模型和所需配置。重新训练时请解压[六阶段训练包](training/CUST-S-x4-training.zip)到空目录，按[准备说明](training/README.md)配置图片、第三方 SST 教师和大容量缓存。包内去掉了各个种子的完成标记，保留冻结的训练协议。逐阶段权重不含任意步的优化器状态。

1. 数据准备脚本包括 [sr_data.py](tools/sr_data.py) 和 [audit_bicubic.py](tools/audit_bicubic.py)。训练使用 DIV2K 训练集 800 张和去重 Flickr2K 2,591 张，验证用 DIV2K 0801–0900。配对清单放在 datasets/manifests。
2. 训练入口包括 [单阶段训练](tools/train_x4_sub200.py)、[六阶段复现调度](tools/x4_sub200_seeds.py) 及 [阶段转换](tools/x4_sub200_seed_convert.py)。每个种子更新 249,500 步。完整实验依赖 compact/compact_x4.pt、cal8c/initial.pt、原 S 的 ptv1357/initial.pt、校准与教师缓存等。原始路径和哈希见 [实验协议](runs/x4/sub200/seeds/protocol.json) 与 [阶段说明](runs/x4/sub200/seeds/README.md)。
3. 恢复原实验文件后用 python tools/x4_sub200_seeds.py --check 核对依赖，运行 python tools/x4_sub200_seeds.py 可接续训练。完整核验用 [x4_sub200_seed_audit.py](tools/x4_sub200_seed_audit.py)，需要各阶段权重及采样数组。本仓库离线检查的范围见上文。
4. 各基准模型的单图评分代码见 [原基准](tools/x4_benchmark.py)、[MAN-tiny](tools/x4_benchmark_man.py)、[SST-XL+](tools/x4_benchmark_sst.py)。历史源码快照及 CUDA 内核保留在 runs 中以便追溯。基准 CSV 里较早的 S 辅助损失实验与当前 CUST-S 分开记录。
