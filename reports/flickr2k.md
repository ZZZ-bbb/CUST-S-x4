# Flickr2K ×4 扩展训练集

Flickr2K 的 2,650 张原图用于扩展训练，编号为 `000001` 至 `002650`。单独保存为 [Flickr2K ×4 配对表](../datasets/manifests/flickr2k_x4.csv)，不改变 DIV2K 的训练和验证划分。若做 DF2K 对照实验，将这张表和 DIV2K 的 800 条训练记录合并，按数据集名称和原始编号区分样本。保持验证集、模型结构、迭代次数、批大小及评测代码一致。额外数据的收益需要独立报告。

## 核验结果与重复样本

共 2,650 对，HR 和 ×4 LR 各 2,650 个 PNG。所有 HR 的宽高都能被 4 整除。与独立镜像的预制 ×4 LR 比较，全部 2,650 张逐像素一致，最大通道绝对差为 0。含 HR 归档约占 24.19 GB。

| 按 LR 文件 SHA-256 分组 | 组数 | 涉及样本 | 组内 HR 两两比较次数 |
|---|---:|---:|---:|
| 单张 | 2,535 | 2,535 | 0 |
| 两张相同 | 53 | 106 | 53 |
| 三张相同 | 3 | 9 | 9 |
| 合计 | 2,591 | 2,650 | 62 |

**56 组重复 LR 对应的 HR 有效区域也完全相同。** 虽然 2,650 个 HR 文件的 SHA-256 各不相同，但对 115 个相关编号的 HR 解码后，[62 次两两比较](../datasets/manifests/flickr2k_repeated_lr.csv) 均为 0 个差异像素。若按原始编号均匀采样，这 56 个场景各自会获得两倍或三倍的采样权重。

复现常用 DF2K 规模可保留原始 2,650 条记录，与 DIV2K 合计 3,450 条。另附 [可选去重表](../datasets/manifests/flickr2k_x4_unique.csv)，每组只保留最小编号，含 2,591 条，与 DIV2K 合计 3,391 条。两个版本使用相同的图像目录。实验记录应标明所用版本。

根据 [文件交集核验](../datasets/manifests/flickr2k_overlap.csv)，Flickr2K 与 DIV2K 训练 800 张、验证 100 张以及五组测试 328 张之间，未发现文件字节完全相同的 HR 或 ×4 LR。跨数据集检查只比较已有 SHA-256 清单，不能排除重新编码、重裁剪或近似场景重叠。

## 来源和文件

- [SwinIR 实验协议](https://github.com/JingyunLiang/SwinIR#training) 列出 Flickr2K 作为训练数据。准备期间无法从其链接的 SNU 服务器建立稳定连接，因此只下载 [Kaggle 上的 HR 压缩包](https://www.kaggle.com/datasets/daehoyang/flickr2k)。归档位置为 `datasets/archives/Flickr2K_HR.zip`，长度为 11,652,910,843 字节。[归档清单](../datasets/manifests/flickr2k_archives.csv) 记录来源、MD5、SHA-256 和图像目录摘要。镜像的可访问性不改变原图的使用许可。
- 对 [Hugging Face 的另一个版本](https://huggingface.co/datasets/yangtao9009/Flickr2K) 和 [含预制 LR 的版本](https://www.kaggle.com/datasets/hliang001/flickr2k) 读取 ZIP 目录。按 PNG 文件名排序的 2,650 组文件名、解压后字节数及 CRC32 与本地所用 HR 版本相同。该检查用于发现版本差异，无法代替来源方签名。
- [HR 目录](../datasets/train/Flickr2K/HR) 保留归档中的原始 PNG 字节。[LR 目录](../datasets/train/Flickr2K/LR_bicubic/X4) 存储离线生成的 ×4 输入。读取路径以 `datasets/` 为根目录。CSV 文件采用 UTF-8 BOM。

## 配对与核验

先从 HR 左上角取宽、高可被 4 整除的最大区域，再用 [工作区插值实现](../tools/audit_bicubic.py) 生成 LR。该实现采用半像素中心、抗混叠的 Keys 三次核和对称边界，每个方向计算完成时四舍五入并截断到 8 位。脚本逐图检查 ZIP CRC、PNG 解码、尺寸以及 LR 保存后的像素一致性，计算 HR 与 LR 文件的 SHA-256。

[独立核对表](../datasets/manifests/flickr2k_lr_check.csv) 比较本地 LR 与另一份预制 LR。对照源只读取 ZIP 目录和 bicubic ×4 图像区段。PNG 压缩方法可能改变文件哈希，图像一致性使用解码后的 RGB 数组判断。表中 `changed_values` 统计有差异的通道值个数，`max_abs` 为最大绝对差，`mae` 为平均绝对差。

## 复现

在工作区根目录运行 [准备脚本](../tools/prepare_flickr.py)。首行支持断点续传，完成后再次运行会复用归档、重新生成 LR 并与已有文件核对。第二行从对照源拉取 ×4 图像并在内存中校验，不保存第二份 LR。第三行核对文件名、目录与配对表，解码 Flickr2K 内重复 LR 对应的 HR，比较有效区域并生成去重表。跨数据集部分只读取其他清单。

```powershell
py -3.11 -B tools/prepare_flickr.py
py -3.11 -B tools/prepare_flickr.py --check-lr
py -3.11 -B tools/prepare_flickr.py --audit
```

下载日志为 [flickr2k.log](flickr2k.log)，交叉检查日志为 [flickr2k_check.log](flickr2k_check.log)。配对表在完整处理后一次发布。不要根据中间文件数量启动扩展训练。
