# CUST ×4 单图超分辨率

本包基于 [CUST-Small](https://github.com/jwgdmkj/CUST) 改造，保留原项目的 MIT 许可，见 x4_cust_ref.py。包含 8 个主块、198,873 个 FP32 参数，权重独立保存在 model.pt。可脱离训练代码、参考模型和数据集使用。输出宽高分别放大四倍。

## 环境与调用

实测环境为 Windows、Python 3.11、带 CUDA 12.4 的 PyTorch 2.5.0、NumPy 和 OpenCV。加速推理还需要 NVIDIA 驱动和 NVRTC 动态库，可由 CUDA Toolkit 或 PyTorch 的 CUDA 依赖提供。先安装与本机驱动匹配的 PyTorch，再用 requirements.txt 检查其余依赖。

解压后进入本目录执行。输入图像按 8 位三通道读取，透明度会被忽略。输出文件请用尚不存在的 PNG 路径。

```powershell
py -3.11 -B inference.py input.png output.png --device cuda
py -3.11 -B inference.py --device cuda --benchmark --rounds 15
py -3.11 -B inference.py input.png torch.png --device cuda --mode torch
py -3.11 -B inference.py --device cuda --mode torch --benchmark --rounds 15
py -3.11 -B inference.py input.png cpu.png --device cpu
```

## 推理范围

默认 CUDA 使用 fast 模式并在第一次使用时即时编译。同一分辨率的窗口索引会缓存。测速使用已在显存中的单张 RGB 图，预热后用 CUDA 事件计算每轮平均耗时并取多轮中位数。输出 720p 对应输入 320×180，输出 1080p 对应 480×270。计时包含单次前向和有界反投影，不含编译、数据传输、图片编解码与文件读写。

CPU 默认使用 PyTorch 实现。CUDA 环境若没有 NVRTC，可指定 --mode torch。两种实现共享权重，浮点归约次序可能影响离散聚类分配，像素和指标可能有差别。交付的主测试结果按 fast 模式测量。

训练任务为标准双三次 ×4。任意一边小于 41 像素时，程序先复制边缘补齐，完成推理后再裁回对应大小。采用整图推理，超大图可能超出可用显存。加速实现要求补齐后低分辨率面积小于一千万像素。真实噪声或压缩退化需单独验证。

模型 SHA-256 为 217c04ea697e3b7837b0b25ae52529162668e2dd0716ce29ff7d2c0093dd15b9。
