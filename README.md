# WEU: Weight Emission Unit

把“权重怎么学”和“这一步发不发”放进同一个算子。ANN 侧持有并训练 FFN
权重块，SNN 侧用漏电膜积分在离散时间上逐 token 判定每个权重块是否以脉冲
形式发射。发射判定位于矩阵乘之前，未发射的块整块跳过、字节一次不读；梯度
体系外的比例控制器把实测发射率钉在目标值 rho* 上，使 rho* 成为推理时可调
的运行时带宽旋钮。

论文给出三类实测边界。可控性方面，玩具规模上发射率偏差保持在目标值
±6% 以内。质量方面，饱和任务上 rho*=0.5 的困惑度代价不超过 0.3%，
容量受限语料上存在随模型规模加深的恒定差距，Qwen2.5-1.5B 上可训练块门
与学习率调优后的 dense 基线打平。速度方面，CPU fp32 加速 1.4~2.0 倍，
int4 加 AVX2 加速 5.9~8.5 倍，PCIe offload 在 rho=0.35 下接近减半单步
时间；GPU 权重常驻只在 dim 约 5500 以上转正。论文不主张 WEU 优于现有
稀疏算子，只给出这个旋钮在各硬件考场上的盈亏条件。

## 论文

- 英文投稿版：`paper/en/main.tex`，PDF 见 `paper/en/main.pdf`
- 中文稿：`paper/weu_preprint_zh.md`，PDF 见 `paper/zh/main.pdf`
- arXiv 自包含提交包：`paper/arxiv/`（main.tex 加 11 张图，可直接打包上传）
- 知乎通俗解读源稿：`paper/zhihu_weu_article.md`
- 引用信息：`CITATION.cff`

## 目录

- `src/ganglion/weu.py`：WEU torch 算子，只依赖 torch 与标准库，含路由
  投影、膜门、delta 相对化与 route cap
- `weu-core/`：独立 C 库，同一份源码编译标量与 AVX2 两个路径，附
  Python ctypes 绑定和对拍测试
- `scripts/`：WEU 训练、评测与速度基准脚本（文件名均带 weu）
- `configs/weu/`：各实验臂的 yaml 配置
- `paper/`：论文中英文稿、配图生成脚本与全部 300dpi 图件

## 快速开始

1. C 内核与 torch 对拍（需要 MSVC 或 clang/gcc、torch、numpy）：

```bat
cd weu-core\native
build_msvc.bat
cd ..\..
python weu-core\tests\test_against_torch.py
```

对拍覆盖 fp32 dense、int4 dense、int4 发射臂和标量/AVX2 一致性，
论文报告的相对误差为 4.2e-8。

2. 玩具规模单臂实验（合成语料可由 `scripts/prepare_data.py` 生成）：

```bat
python scripts\run_weu_one.py k_f1
```

臂名对应 `configs/weu/<臂名>.yaml`，产物默认写入 `runs/`。

3. 真实 Qwen2.5-1.5B 续训与评测：`scripts/train_weu_real.py`、
   `scripts/eval_weu_real.py`，依赖 transformers，语料路径在脚本内配置。

4. 重新生成全部配图：`python paper/make_figs.py`，图件输出到
   `paper/figs/`，数据来自 `runs/` 与 `paper/data_1p5b.json`。

## 环境

论文实验在 Windows + RTX 3060 Laptop 6GB 与 Ryzen 7 5800H 上完成，
1.5B 三臂实验在 ModelScope 免费 A10 上完成。训练侧依赖 PyTorch，
1.5B 脚本额外需要 transformers；C 库只需要 C 编译器。

## 许可

代码采用 MIT 许可，见 `LICENSE`；论文文字与图件采用 CC BY 4.0，
见 `paper/README.md`。
