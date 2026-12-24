# ×4 推理帧率补测

![FPS 同机复测](fps.png)

| 模型 | 后端 | 720p FPS | 1080p FPS |
|---|---|---:|---:|
| CUST-S | CUDA | 73.43 | 33.58 |
| CUST-296K | CUDA | 47.80 | 21.82 |
| RLFN-cut | PyTorch | 240.79 | 115.45 |
| IMDN | PyTorch | 132.12 | 62.03 |
| MAN-tiny | PyTorch | 92.83 | 43.21 |
| PLKSR-tiny | PyTorch | 47.80 | 20.64 |
| CUST-S | PyTorch | 20.49 | 8.94 |
| CUST-296K | PyTorch | 17.01 | 7.35 |
| CUST-Small EMA | PyTorch | 13.84 | 6.38 |
| Graphene-light | PyTorch | 3.85 | 1.97 |
| SST-XL+ | PyTorch BF16 attention | 0.85 | 0.34 |

### 与八块版的对比

- CUDA 后端下，CUST-S 在 720p 的帧率变化为 +53.60%，在 1080p 为 +53.91%。
- PyTorch 后端下，CUST-S 在 720p 的帧率变化为 +20.46%，在 1080p 为 +21.54%。

### 计时口径

本次计时选取原部署测速顺序中的前 15 张 DIV2K 验证图，所有模型处理同一批居中裁剪的输入。720p 与 1080p 均指输出分辨率。使用同一块 RTX 3090、批量 1、FP32、关闭 TF32，SST-XL+ 的注意力使用 BF16。只计 GPU 上的完整前向，包括模型内填充、裁剪与适用的回投影。输入已解码并在 GPU 上，计时不含文件读取、上传、下载、编码或显示。

每个分辨率先为各模型预热两次，再逐图随机打乱模型顺序。每次先运行一次预热，再用 CUDA Event 记录单次推理。各权重的 FPS 为 1000 除以 15 次耗时的中位数（毫秒）。CUST-S 的两种实现均使用五个预先选定的训练种子，分别计算 FPS 后取均值。± 表示五份权重间的样本标准差，包含运行时噪声。其他模型各使用一份权重。

原报告的部署测速使用 88 张图和原 S 权重，预热与重复次数也有差异。两轮结果分别保留。图中 PyTorch 指在 GPU 上使用各自的 PyTorch 实现，CUDA 组额外使用本项目专用内核。不同后端结果不能单独用来判断结构优劣。

[汇总 CSV](fps.csv) · [每份权重](per_checkpoint.csv) · [570 次原始计时](timings.csv) · [环境与权重摘要](protocol.json) · [原部署测速](../../../runs/x4/sub200/release/srelease/fps.csv)

在项目根目录执行 python tools/x4_sota_fps_report.py 可离线重建图表。使用 python tools/x4_sota_fps.py 重新测速需额外的模型权重、验证图、CUDA 环境和空的计时输出目录。
