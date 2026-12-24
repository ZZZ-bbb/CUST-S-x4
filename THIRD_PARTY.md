# 第三方实现与使用条件

- [CUST](https://github.com/jwgdmkj/CUST) 的改造实现保留在 [x4_cust_ref.py](tools/x4_cust_ref.py) 和各部署副本中。文件头含 MIT 许可与原作者署名。
- [Graphene](https://github.com/skethz/Graphene/tree/a39752466e6244b9f80a6abd33d7297795baa9b7) 仅收录所用的架构、配置及推理代码。见 [Graphene 许可及署名](runs/x4/benchmark_x4/graphene/LICENSE)，包括 SRFormer 的 CC BY-NC 4.0、SwinIR 的 Apache 2.0 及相关 MIT 条款。使用该部分须遵循非商业限制。
- [MAN](https://github.com/icandle/MAN/tree/9cd43d94fe5500cb64c40cd22c08f4dc5f17de01) 在 [man_tiny](runs/x4/benchmark_x4/man_tiny) 中保留所用源文件及 [Apache 2.0](runs/x4/benchmark_x4/man_tiny/LICENSE)。实际复测使用 MAN_arch.py。
- [SST](https://github.com/dslisleedh/SST/tree/bcd613284145ddc1cb19a85c781060c03c9aa4c3) 收录所用源文件、配置及 [上游许可](datasets/models/sst_xl_plus_x4/LICENSE)。[SST-XL+ 权重](https://huggingface.co/dslisleedh/SSTXLarge_Plus_DFLIP_X4) 需另行获取。校验摘要见 [加载器](tools/x4_sst_encoder.py)。
- 图像、数据集、预训练权重和各类依赖沿用各自许可。测试使用的 [五集配对版本](https://www.kaggle.com/datasets/aagamjnn/datasets-set5-set14-bsd100-urban100-manga109) 只收录清单、哈希和分数。使用 [Manga109](https://manga109.github.io/manga109-project-website/en/) 及 [Berkeley 数据](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) 时须满足原始来源条件。
- 论文数据和权重来源逐一列在 [对照报告](reports/sota/README.md)。此代码快照没有为第三方资源授予额外权限。
