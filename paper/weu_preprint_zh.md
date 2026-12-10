# WEU：把权重发射做成运行时带宽旋钮

**Weight Emission Unit：一个算子内 ANN 学权重、SNN 决定发不发送**

作者：蒋志宇

工作单位：中粮家佳康（河南）有限公司

通讯邮箱：jzy_88967@163.com

日期：2026-12-08

---

## 摘要

单 batch 自回归解码是带宽受限的。每生成一个 token，全部权重都要从内存搬到计算单元，算术强度接近零。这里有个一直没被认真利用的自由度：这一步实际要读多少权重字节。

WEU（Weight Emission Unit）把两件事放进同一个算子。ANN 侧持有并训练 FFN 权重块。SNN 侧用漏电膜积分、整数量化、发射后重置，在离散时间上逐 token 判定每个块发不发。发射判定放在矩阵乘之前。未发射的块整块跳过，权重字节一次不读。发射率由一个梯度体系之外的比例控制器钉在目标值 ρ\* 上。ρ\* 就是算力预算旋钮。

实验给出三组结果，各有明确的边界。(1) **可控性**：两个规模、三个目标档位、两个语料上，实测发射率与 ρ\* 的偏差都在 ±6% 以内。δ 相对化把控制器从钉底失控（发射率 0.141）拉回定点（0.48~0.56）。(2) **质量**：容量过剩的饱和任务上，ρ\*=0.5 的代价不超过 0.3%（三 seed 均值 +0.20%，6000 步 +0.15%）。容量受限的开放语料上，ρ\*=0.5 恒定付出 +0.77 nats，训练预算 ×3 也不收敛，而且代价随模型扩容加深（dim512/L8 上 +1.30 nats）。真实 Qwen2.5-1.5B 上，3000 步续训后"可训练块门 + LoRA"（ppl 1.4970）与学习率调优后的 dense（1.5376）相当，略优 2.6%。这一臂用幅值加偏置门代替完整膜门，只验证质量，不省 wall-clock（§6.2）。(3) **速度**：兑现率取决于考场。CPU fp32 ×1.4~2.0（C 实现达 ×2.04，兑现 102%），int4 加 AVX2 ×5.9~8.5，GPU offload（模型大于显存）ρ0.35 ×1.99。GPU 权重常驻要到 dim≈5500~6100 才由亏转盈。

WEU 是运行时带宽旋钮，不是质量改进方法。省多少字节可以在推理时连续调节，训完不用动权重。代价和收益的边界由任务容量决定。

**关键词**：块稀疏、动态路由、脉冲神经元、带宽受限推理、发射率控制

---

## 1. 引言

单 batch 自回归解码的算术强度极低。步时间几乎全花在搬运权重上 [13]。有个自由度一直没被认真利用：这一步究竟要读权重里的多少字节。

现有的几条路都没有直接回答这个问题。MoE 靠选专家减少每 token 的激活权重 [1,2,3]，代价是改变网络结构，涉及专家复制和容量重分配，路由用 per-token 独立 softmax。结构化剪枝减少静态参数量 [9,10]，剪完就定死，运行时不能按需让步。量化压缩单个数值的字节数 [11]，和读不读这块是两回事。免训练的激活稀疏方法 [4,5,6,7,8] 能在现成模型上直接造出稀疏，但稀疏度是模型和数据分布的被动结果，当不了预算旋钮（§7.1）。

WEU 的做法是把两件事拆成两个数学对象，再合回一个算子。

- **ANN 侧**负责"怎么学"：持有 FFN 权重块 $W_{(1)}\dots W_{(B)}$，用任务损失训练；
- **SNN 侧**负责"发不发"：用带漏电的膜电位跨时间积分，当 $|v_t|\ge\Delta$ 时以整数幅值 $a_t$ 发射，发射后按电荷守恒重置。

关键有两点。发射判定前置于矩阵乘，按块粒度执行。未发射的块不进计算图，权重字节不读。于是"发不发"不只是表示层面的调制，它直接决定算力和带宽。

本文做五件事：

1. **算子定义**：一个算子、两种角色；一次路由小投影加一次块稀疏矩阵乘；前向全离散，反向只在 STE 处连续化（§2）。
2. **定点发射率控制**：梯度体系外的比例控制器、ρ\* 课程、δ 相对化，让 ρ\* 成为可信的算力预算旋钮，偏差 ±6%（§3）。
3. **质量边界**：饱和区代价很小（≤0.3%）；容量受限区代价恒定（+0.77~1.30 nats）且随扩容加深；给出稳定化配方（route_cap 加学习率上限）（§4）。
4. **速度账，四个考场**：CPU、C 加 AVX2、offload、GPU 常驻，以及 B>1 批量路由的盈亏条件和交叉点实测（§5）。
5. **真实 1.5B 验证**：免训练门控消融（门控比随机好 1.7~10 nats）与 3000 步三臂对照（§6）。这一臂用幅值加偏置块门代替完整膜门，只覆盖质量维度。

## 2. 算子

![WEU 算子结构](figs/zh/fig1_operator.png)

### 2.1 结构

把 FFN 输出通道切成 $B$ 块，每块 $G=H/B$ 列（建议 $G\in\{64,128\}$）。对每个 token $x_t$，依次做六步：

1. 路由电流（唯一常驻稠密小投影）：$i_t = x_t W_r + b_r$，$W_r\in\mathbb{R}^{D\times B}$；
2. 逐块膜积分：$v_t = \lambda\odot v_{t-1} + i_t$；
3. 发射判定与整数幅值：$a_t = \mathrm{clamp}(\mathrm{trunc}(v_t/\Delta), -L, L)$，$\mathrm{fire}_t=\mathbf{1}[a_t\neq 0]$；
4. 发射后重置：$v_t \leftarrow v_t - \Delta\odot a_t$；
5. 块贡献（仅发射块计算）：$u_t^{(b)}=\phi(x_tW_{(b)}+b_{(b)})$，$c_t^{(b)}=\alpha\tanh(\beta a_t^{(b)}/L)\cdot u_t^{(b)}$；
6. 输出：$x_t + \hat y_t$，静默块位置为 0。

### 2.2 三个关键性质

- **前向全离散**。判定、幅值、重置都是整数或布尔运算，没有软门。离散性在结构上成立。
- **不发即不算**。$\mathrm{fire}=0$ 的块不进计算图。省算力发生在算子内部。
- **"何时发"带时序**。膜积分跨时间步。块可以沉默若干步攒电荷，然后发射。这是它和 per-token 独立路由的 MoE 的区别。

反向只在 STE 一处连续化：$a_t^{\mathrm{STE}} = v_t/\Delta + (a_t - v_t/\Delta)|_{\mathrm{detach}}$，沿用随机神经元梯度估计的做法 [12]。$W_r,\lambda,\alpha$ 从任务损失拿梯度。$W_{(b)}$ 只在发射时拿任务梯度，和 MoE 专家一样。$\Delta$ 不走梯度，由控制器设定。训练和推理的前向同构，差别只在训练期的 ε-探索开关。

### 2.3 算力核算

| 项目 | 量级 |
|---|---|
| 路由投影 $xW_r$ | 每 token $D\times B$，相对开销 $\approx B/H=1/G$（$G=64$ 约 1.6%） |
| 主矩阵乘 | 只算发射块，FLOPs $\approx \rho^\*\times$ 全量 |
| 膜状态 / 量化 / 门 | $B$ 维逐元素，可忽略 |
| 训练 | 稀疏前向与推理同构，无稠密参照前向 |

### 2.4 实验设置总览

下表把全部实验的规模、数据、预算、硬件列在一起，后面各节不再重复。除特别说明，训练用 headmix 结构：注意力是 GQA，FFN 是 WEU SwiGLU，块大小 64，`ffn_mult=4`。序列长 256，batch 8 × grad_accum 4 = 8192 token/步，AdamW。发射课程常数：`rho_warm=200`、`rho_anneal=800`、`beta` 1.0→8.0（1200 步）、控制器每 10 步一次、`ctrl_eps=0.15`、`delta0=0.8`、`eps_explore=0`。

| 实验 | 模型 / 规模 | 数据 | 预算 | 硬件 | 关键设置 |
|---|---|---|---|---|---|
| §3.3 部署口径 ρ\* 三档 | dim384/6L（10.4M）、dim768/12L（82.9M） | smoke（47.8M token，vocab 141） | 500 步，warmup 50 | RTX 3060 Laptop 6GB | lr 6e-4；ρ\*∈{0.25,0.5,0.75} |
| §4.1 饱和任务质量 | dim384/6L，heads 6 / kv 2，24 块 | smoke | 2000 步（warmup 200）/ 6000 步（warmup 600），seed 0/1/2 | 同上 | lr 6e-4；ρ\*∈{0.5,0.6,0.7} |
| §4.2 低 ρ 悬崖与修复 | 同上 | smoke | 2000 / 6000 步 | 同上 | ρ\*∈{0.35,0.4}；修复臂 `route_cap=0.6` |
| §4.3 容量墙 | dim384/6L、dim512/L8（heads 8 / kv 2） | zh 开放语料（893M token，vocab 8192） | 2000 / 6000 步 | 同上 | fire 臂 lr 3e-4 加 `route_cap=0.6`；ρ0.7 无 cap 臂 lr 6e-4 |
| §5.1 CPU fp32 | 纯 SwiGLU FFN 堆叠 S 0.07B / M 0.55B / L 1.11B | 合成权重 | 单 token GEMV（B=1） | Ryzen 7 5800H，8 线程 | fp32；块 128 行；down 权重行连续，跳块字节一次不碰 |
| §5.2 C / AVX2 int4 | 同上几何 | 合成权重 | 同上 | 同上 | MSVC `/O2 /openmp`；AVX2 `pshufb`+`blendv`+双累加 FMA |
| §5.3 GPU offload | 24 层 dim2048/hidden5632 ≈ 8.2GB fp32 | 合成权重 | B=1 | RTX 3060 6GB，PCIe 实测 6.7 GB/s | slab 聚合加双缓冲 |
| §5.4 GPU 权重常驻 | fp16 FFN 堆叠 dim512/L8、1024/L8、2048/L16、4096/L8、6144/L6、8192/L4 | 合成权重 | B=1 | RTX 3060 Laptop | CUDA Graph 对照 eager |
| §5.5 B>1 批量路由 | dim1024/L8、dim4096/L4，块 128 / 256 | 合成权重 | B ∈ {64,128,256,512,1024,2048,4096} | RTX 3060 独占，fp16 CUDA Graph | `cap=⌈ρB×1.25⌉`，padding 指向常量零行 |
| §6.1 免训练门控消融 | Qwen2.5-0.5B / 1.5B，fp16 | `corpus.txt` 300k token | 纯推理 | 本地 RTX 3060 6GB | CTX 2048，块 64；幅值门对照同发射率随机门 |
| §6.2 1.5B 三臂 | Qwen2.5-1.5B，冻结基座 + LoRA(r=8, scale 2.0) + 每块门偏置 | `corpus.txt` 前 1.5M token（1.2M 训练 / 300k 评测） | 3000 步 × 8192 token ≈ 24.6M token（训练切片重复约 20 遍） | ModelScope 免费 A10 24GB | CTX 1024，1×8 微批，AdamW wd=0，grad clip 1.0，seed 42，τ 0.25→0.02 |

## 3. 定点发射率控制

### 3.1 控制器

可学习阈值和惩罚项拉锯，有两个坍缩方向：永不发，或者全发。WEU 不用这条路，改用梯度体系外的比例控制器。每 $K$ 步执行一次：

$$\Delta_b \leftarrow \Delta_b \cdot \mathrm{clip}(\hat\rho_b/\rho^\*,\ 1-\epsilon_c,\ 1+\epsilon_c)$$

$\hat\rho_b$ 是块 $b$ 发射率的 EMA。发少了 $\Delta$ 自动降，发多了自动升。两个坍缩方向都被拉回。ρ\* 课程的做法是：前 $N_{\text{warm}}$ 步保持 1.0 全发射热身，再线性退火到目标。网络从稠密连续过渡到稀疏，没有断崖。负载均衡用 MoE 式 $L_{\text{balance}}=B\sum_b f_b\bar p_b$。扎堆用滑窗单边上界 $L_{\text{burst}}$。$\Delta$ 完全交给控制器管。

### 3.2 δ 相对化

绝对阈值在激活整体缩水时会被稀释。$\delta$ 钉在下限 0.05 时，发射率还是掉到 0.141，控制器失去权限。改成相对单位：$s=\mathrm{EMA}_{0.05}(|i|)$，有效量子 $=\delta\cdot s$。语义从"电压绝对阈值"变成"几倍典型单步电流"。

![δ 相对化](figs/zh/fig10_delta_rel.png)

| 指标 | 绝对 δ | 相对 δ |
|---|---|---|
| 末段 fire_mean（ρ\*=0.5） | 0.141（失控） | 0.481~0.556（±6%） |
| 最差模块 fire_min | 0.082 | 0.41~0.49 |
| δ 末段 | 0.05（钉底） | ~0.55（权限完好） |
| 稳态吞吐 | 22.9k tok/s | 22.2k tok/s（dense 的 74%） |
| val ppl | 1.16460 | 1.16538 |

相对化的收益在可控性。速度和质量没有受益。

### 3.3 部署口径

早期评测的发射率系统性偏高，在 0.72~0.78。排查后确认原因是训练期 ε-探索污染了激活分布。关掉探索（`eps_explore=0`，现在是默认值）后，训练和评测口径一致。下表是 500 步 smoke 任务，dense 基线 1.16157，dim768 基线 1.16188：

| 名义 ρ\* | 实测 fire_mean | val ppl | vs dense |
|---|---|---|---|
| 0.25 | 0.254 | 1.17360 | +1.04% |
| 0.50 | 0.493 | 1.16531 | +0.32% |
| 0.75 | 0.745 | 1.16628 | +0.41% |
| 0.50（dim768） | 0.517 | 1.16577 | +0.33% |

![ρ 定点](figs/zh/fig2_rho_pin.png)

## 4. 质量边界：饱和区代价很小，容量受限区是墙

### 4.1 饱和任务

dim384/6L 玩具模型在 smoke 语料上 2000 步就饱和（dense 1.16137，6000 步 1.1612）。FFN 发射 ρ\*=0.5 的代价：

| 预算 | dense | fire ρ0.5 | 差 |
|---|---|---|---|
| 2000 步 | 1.16137 | 1.16363 | +0.19% |
| 6000 步 | 1.1612 | 1.1629 | **+0.15%** |

三 seed 复现（2000 步）：dense 1.16137/1.16145/1.16142，fire 1.16363/1.16469/1.16283，代价 +0.19%/+0.28%/+0.12%，均值 +0.20%。ρ\* 取 0.6 和 0.7 时是 +0.24% 和 +0.32%。三档差异落在 seed 噪声里。能说的只有一句：三档代价都不超过 0.3%，彼此平坦。

![质量-发射率](figs/zh/fig3_quality_rho.png)

### 4.2 低 ρ 悬崖与修复

ρ\*≤0.4 且无保护时会训练发散（ρ0.4 的 ppl 是 2.368，ρ0.35 是 2.735）。机制链条是：低 ρ 造成末层容量压力 → 路由权重行范数失控（健康约 0.1，发散臂 0.78~18.8）→ 有效阈值被尺度耦合抬高 → 控制器追发射率 → 发射退化成均匀随机（块间 cv 0.08，健康时 0.3~0.6）。**发射率钉住，不等于选择性还活着。**

修复办法是对路由权重行范数做投影钳制（`route_cap`，默认 0 表示关闭）。ρ0.4 加 cap 在 2000 步是 1.2511（+7.7%），但那是欠训练。6000 步收敛到 1.1650（+0.33%），全程没有 spike。

### 4.3 容量墙

开放语料（zh，893M token，vocab 8192）上，情况反过来：

| 尺度 | dense 6k | fire 6k | gap |
|---|---|---|---|
| dim384/L6 | 25.03 | 53.85（ρ0.5+cap+lr3e-4） | +0.766 nats（×2.15） |
| dim512/L8 | 22.05 | 80.98（ρ0.5+cap） | +1.301 nats（×3.67） |

![容量墙](figs/zh/fig4_capacity_wall.png)

三点要看清楚：

1. **墙不随预算消失**。2000 步炸前快照 +0.75 nats，6000 步 +0.766 nats。预算 ×3，差距没有变化。
2. **墙随扩容加深**。参数量 ×3.3 后 gap 从 +0.77 涨到 +1.30 nats。发射门的代价不是固定的，它随模型潜力增长。
3. **提 ρ 不是出路**。ρ0.7 无 cap 虽未爆 loss，但模型把 4 个层的 α 压到接近零（相当于关掉发射通路来躲压力），终值 59.71，反而差于 ρ0.5 加 cap 加半 LR 的 53.85。

稳定化配方：**route_cap=0.6 必开；学习率峰值不超过常规值的一半**（zh 上 3e-4 能跑完 6000 步，6e-4 两种 ρ 都出现末层失控）。

## 5. 速度账：兑现率取决于考场

### 5.1 CPU（带宽受限，fp32）

Ryzen 7 5800H，8 线程，B=1 单 token GEMV，块 128 行，down 权重行连续布局，跳过块的字节一次不碰。实测 clone 带宽 16.96 GB/s，dense 变体有效流式带宽 17.7~23.4 GB/s，已经贴着内存上限。

| 尺寸 | dense | ρ0.5 | ρ0.35 |
|---|---|---|---|
| S 0.07B | 14.58 ms | 10.20（×1.43） | 8.03（×1.82） |
| M 0.55B | 99.62 ms | 59.61（×1.67） | 40.79（×2.44） |
| L 1.11B | 176.48 ms | 112.66（×1.57） | 77.25（×2.28） |

### 5.2 C/OpenMP 与 AVX2 int4

把同一几何翻译成 C（MSVC /O2 /openmp），Python 循环那部分开销去掉了。L 尺寸 ρ0.5 达 ×2.04，兑现率 102%（理论上限 1/ρ=2.0）。int4 要有真正的 SIMD 解包才划算：标量 nibble 解包下 i4 dense 比 f32 dense 还慢 28%；用了 AVX2（pshufb + blendv + FMA 双累加器）才转正。

![CPU 速度](figs/zh/fig5_cpu_speed.png)

| 臂 | M 0.55B | L 1.11B |
|---|---|---|
| f32 dense（标量 C 基线） | 87.28 ms | 173.61 ms |
| i4 dense（AVX2） | 25.74（×3.39） | 49.04（×3.54） |
| i4 ρ0.5（AVX2） | 14.66（×5.95） | 27.47（×6.32） |
| i4 ρ0.35（AVX2） | 11.39（×7.66） | 20.45（×8.49） |

量化轴和发射轴乘性叠加。跳块把解包算力一起跳过，所以 int4 之上再乘 ×1.76~1.79 不打折。kernel 已经做成库（可移植标量和 AVX2 用同一源文件加编译开关），和 torch 参考交叉验证四臂全过（相对误差 4.2e-8），标量与 AVX2 DLL 逐位相同。

### 5.3 GPU offload（模型大于显存）

24 层 dim2048/hidden5632 约 8.2 GB 权重，超过 6 GB 显存。权重放在内存，每 token 经 PCIe 流进 GPU（实测 6.7 GB/s，比 CPU 内存还窄）。细碎 DMA 是错误用法：每块 1 MB，每 token 约 1600 次 H2D，ρ0.5 只有 ×0.81。改成 slab 聚合加双缓冲流水线后：

![offload](figs/zh/fig6_offload.png)

| 变体 | ms/token | vs dense | 兑现率 |
|---|---|---|---|
| dense_pipe（3.09 GB/tok） | 532.2 | 1.00 | 实流 5.8 GB/s |
| batched ρ0.35 | 267.6 | **×1.99** | 70% |
| batched ρ0.5 | 664.1 | ×0.80 | 被 CPU 侧 gather 税吃穿 |

ρ0.5 的反常是测量实现的伪影。Python 侧逐次 `index_select+clone` 的 gather 成本随 ρ 线性涨（ρ0.35 每 token 148.7 ms，ρ0.5 每 token 266.0 ms），dense 整块直传的 gather 成本为零。**部署约束**：发射粒度要匹配传输介质。片上或内存侧用 128 行块没问题；跨 PCIe 要按层或按 slab 聚合。

### 5.4 GPU 权重常驻：交叉区，不是死区

亏损来自每发射块一组小 kernel 的固定开销（常数），省下的是 HBM 流式时间（随 dim 线性涨）。所以起决定作用的是 dim，不是层数。CUDA Graph 版剥掉 Python 启动开销后：

![GPU 交叉点](figs/zh/fig7_gpu_crossover.png)

| 尺寸 | GB/tok | dense ms | ρ0.5 | ρ0.35 |
|---|---|---|---|---|
| dim512/L8 | 0.032 | 0.271 | ×0.419 | ×0.606 |
| dim1024/L8 | 0.129 | 0.574 | ×0.454 | ×0.614 |
| dim2048/L16 | 1.031 | 4.408 | ×0.547 | ×0.799 |
| dim4096/L8 | 2.016 | 6.935 | ×0.755 | ×1.079 |
| dim6144/L6 | 0.844 | 3.197 | **×1.064** | **×1.539** |
| dim8192/L4 | 0.750 | 2.738 | **×1.231** | **×1.781** |

ρ0.5 的交叉点实测在 dim≈5500~6100，ρ0.35 在 dim≈4000。两条边界：eager 路径全线 ×0.05~0.17，**GPU 场景落地必须 CUDA Graph 或 kernel 融合**。更快的卡会把交叉点推远，不会拉近。HBM 快 5~9 倍时，同样的 dim 反而更 overhead-bound。

### 5.5 B>1 批量动态路由

批量场景下 grouped GEMM 的 kernel 底限是常数，省下的 FLOPs 随 B 线性涨，所以一定有交叉点。第一版实验把容量取成 `cap=max(B,1)`：每块喂满 B 行，其中大量补零。grouped 臂花了和 dense 相同的 FLOPs，只多付了拆块开销。那个"全线不兑现"的结论是 bug 造成的假象。修正为 `cap=⌈ρB×1.25⌉`，补零指向恒零 dummy 行，再加多级网格后：

![批量路由](figs/zh/fig9_batch.png)

| 档位 | B=64 | B=128 | B=256 | B=512 | B=1024 | B=2048 | B=4096 |
|---|---|---|---|---|---|---|---|
| dim4096 b256 ρ0.35 | 0.73 | 0.94 | **1.15** | **1.12** | **1.20** | **1.16** | **1.11** |
| dim1024 b256 ρ0.35 | 0.44 | 0.90 | 0.76 | 0.91 | **1.06** | 1.00 | **1.17** |
| dim4096 b256 ρ0.50 | 0.71 | 0.78 | 0.87 | 0.83 | 0.83 | — | — |
| dim1024 b128 ρ0.35 | 0.25 | 0.52 | 0.45 | 0.58 | 0.64 | — | — |

部署选型由此清楚：**GPU 批量场景可以用发射门，条件是块 ≥256 且 ρ ≤0.35**。ρ0.5 在 torch 级 grouped 下仍不转正（×0.6~0.87），需要更大的 B 或融合 kernel。

### 5.6 四考场汇总

| 考场 | 管道宽度 | ρ0.5 表现 | 机制 |
|---|---|---|---|
| GPU 权重常驻 | HBM ~290 GB/s 实流 | ×0.42~1.23（dim 交叉） | overhead-bound → 交叉区 |
| CPU decode fp32 | DDR4 ~17 GB/s | ×1.43~2.04，兑现 78~102% | 带宽-bound，字节=毫秒 |
| CPU decode int4+AVX2 | 同上 | ×5.95~6.32（ρ0.35 ×7.66~8.49） | 量化×发射乘性叠加 |
| GPU offload | PCIe ~6.7 GB/s | ×1.99（ρ0.35） | 管道更窄，旋钮更值钱 |

## 6. 真实预训练模型上的验证

### 6.1 免训练门控消融

把发射门直接挂到 Qwen2.5 base 权重上（不训练，纯推理评测），门打分为块内 $|h|$ 乘该块 $W_{\text{down}}$ 列范数的 top-ρ，对照臂是同发射率的随机门。300k en-wiki tokens，CTX 2048，fp16。

| 模型 | 门 | ρ=0.5 | ρ=0.35 |
|---|---|---|---|
| Qwen2.5-0.5B（dense 1.817） | 代理门 | +0.729 nats（×2.07） | +3.051 nats（×21.1） |
| | 随机 | +10.036 nats | +13.433 nats |
| Qwen2.5-1.5B（dense 1.691） | 代理门 | **+0.184 nats（×1.20）** | **+0.918 nats（×2.50）** |
| | 随机 | +1.911 nats（×6.76） | +9.731 nats |

两个结论。**块重要性包含大量信息**：同发射率下门控比随机好 1.7~10 nats，省下的算力必须砍对。**容量压力随规模缓解**：0.5B 到 1.5B，ρ0.5 的 gap 从 +0.73 收到 +0.18。这和玩具模型饿死区"随扩容加深"合在一起，指向同一个量：墙高是"参数除以有效容量"的函数。

### 6.2 3000 步三臂对照

Qwen2.5-1.5B [16]，A10 24GB，CTX 1024，seed 42，3000 步（约 2460 万 token），同数据切片。三臂共享同一份训练和评测切片（`data/corpus.txt` 分词后前 1.5M token：前 1.2M 训练、后 300k 评测），冻结基座，只训 LoRA（r=8、scale 2.0，挂在 gate/up/down 三个投影上）。

**这一臂的门不是完整的 WEU 算子。**它是一个"幅值 + 可训练偏置"的块门：分数为块内 $|h|$ 之和乘预计算的 $W_{\text{down}}$ 块列范数均值，再加每块可训练偏置 $b$；训练期用软掩码 $\sigma((\text{score}-\text{quantile}_{1-\rho})/\tau)$，$\tau$ 从 0.25 退火到 0.02（前 70% 步数），评测期换成硬 top-k。它没有膜电位、$\Delta$ 控制器和发射后重置，也不省 wall-clock（掩码乘在激活上，矩阵乘仍是稠密的）。所以本节验证的是：在真实 1.5B 上，一个可训练的块门加 LoRA，能否在不损失质量的前提下砍掉一半 FFN 中间通道。它不是"WEU 算子端到端在 1.5B 上成立"。完整的膜门加控制器只在 1~80M 的玩具模型上跑过（§3、§4）。

![1.5B 三臂](figs/zh/fig8_1p5b.png)

| 臂 | lr | 末段 soft-fired | 训练末 loss | eval ppl |
|---|---|---|---|---|
| dense | 2e-4 | 1.0000 | 0.5547 | 1.7388 |
| dense | 1e-4 | 1.0000 | 0.4309 | **1.5376** |
| fire（WEU 真门 ρ\*=0.5） | 2e-4 | 0.5008 | 0.4012 | **1.4970** |

![1.5B 训练曲线](figs/zh/fig11_1p5b_curves.png)

实测发射率从 0.5197 单调收敛到 0.5008，然后保持（dense 臂恒为 1.0）。**但这条曲线不能当作控制器定点在 1.5B 上复现的证据。**这一臂的发射率是按构造给定的：逐 token 取分数的 $1-\rho$ 分位作为阈值。软掩码均值略高于 $\rho$，完全来自 $\tau>0$。0.5197 降到 0.5008 的过程恰好在 step 2100 结束，那正是 $\tau$ 退火到终点（$0.7\times3000$）的那一步。之后 $\tau$ 恒定，发射率恒定。这条曲线是温度退火的记录，不是闭环控制的结果。控制器定点（±6%）的证据仍然只有 §3 的玩具模型实验。

质量上，fire 和学习率调优后的 dense 相当，略优 2.6%（gap 0.027 nats）。

训练 loss 曲线给了一个额外观察。三臂都在 step 200~500 触底（0.24 左右），随后回升：dense@2e-4 漂到 0.55，dense@1e-4 漂到 0.43，fire 漂到 0.40。dense 在 lr=2e-4 下的剧烈漂移不是全量更新的固有性质，是学习率造成的。fire 臂的漂移幅度最小。

**有个混杂因素要一起说。**训练切片只有 1.2M token，而 3000 步 × 8192 token/步 ≈ 24.6M token，意味着同一份训练数据被重复了约 20 遍。三臂在 step 200~500 触底后回升，这个形态和"小数据重复多轮"的过拟合一致，不能只归因于学习率。本文没有做"数据不重复"的对照，所以不能把漂移幅度的差异解释成 fire 臂更抗过拟合。评测 ppl 在未参与训练的 300k token 上测，三臂口径一致。

还有一处要更正。早期把 dense@2e-4 的 1.7388 当作基线，得出"fire 反超 0.150 nats"的结论，那是学习率假象：dense 只把 lr 从 2e-4 降到 1e-4，就追回 0.123 nats。本文的口径以调优后的 dense 为基线。

## 7. 相关工作

### 7.1 免训练的激活稀疏（与 WEU 最接近的一族）

这一族在**已有模型上不加训练**地造出稀疏，和 WEU 端到端训练一个门形成对照。

**Deja Vu** [4] 提出上下文稀疏：存在小的、输入相关的注意力头与 MLP 参数子集，能近似给出稠密模型的输出。它用低成本预测器在线预测这些子集，并配合异步、硬件感知的实现，在 OPT-175B 上相对 FasterTransformer 取得 2 倍以上、相对 HuggingFace 实现 6 倍以上的延迟下降，质量与上下文学习能力不受损。**CATS** [5] 把稀疏做成一个新的阈值型激活函数，在 Mistral-7B / Llama2-7B 上免微调即可在 50% 激活稀疏度下把下游任务性能保持在基座模型的 1~2% 以内，并配自定义 GPU kernel 换来约 15% 的生成延迟下降。**TEAL** [6] 走最简路线：对全模型隐状态做基于幅值的激活稀疏，免训练在 Llama-2/3 与 Mistral 7B~70B 上取得 40~50% 全模型稀疏度，性能损失很小，并改进稀疏 kernel 得到 40%/50% 稀疏度下 1.53×/1.8× 的解码加速；它同时声明与权重量化兼容。**ReLU Strikes Back** [8] 主张把 ReLU 重新放回 LLM，在几乎不损失收敛与性能的前提下减少计算与权重搬运，最多把推理计算量降到约三分之一。**PowerInfer** [7] 从系统侧切入：利用神经元激活的幂律分布把"热神经元"常驻 GPU、"冷神经元"留给 CPU，并配自适应预测器与神经元感知的稀疏算子，在单张 RTX 4090 上相对 llama.cpp 最高快 11.69 倍。

和这一族的差别有三点。

1. **稀疏的粒度与对象**。这一族的稀疏度定义在激活和神经元上（哪些行、哪些列要算），WEU 的稀疏度定义在权重块是否被读取上（哪些块整块跳过）。前者要靠 kernel 把稠密 matmul 改写成 gather 加 matmul 才能兑现，兑现率受 kernel 质量支配；后者天然是块稀疏 matmul，CPU 和 C 路径上兑现率能到 100% 以上（§5.1、§5.2）。
2. **是否训练门**。这一族不改权重也不训门（Deja Vu 的预测器是逐层离线训练的轻量分类器，不动主权重），所以 ρ 是模型和数据分布的被动结果，部署后当不了预算旋钮。WEU 把发射率做成闭环控制量，ρ\* 可在推理时设定并被钉住（±6%）。这是 WEU 唯一在可控性上明确领先的地方。
3. **时序**。这一族逐 token 独立判定；WEU 的膜电位跨时间步积分，块可以沉默若干步再发射（§2.2）。这一点在本文实验里没有被单独消融，"时序带来额外收益"目前只是设计主张，不是已验证结论。

反面也要说：这一族在真实大模型上的质量速度数据远比本文扎实（7B~175B、真实下游任务、真实 wall-clock）。本文最强的 1.5B 结果（§6.2）是同语料续训的相对 perplexity 对照，不是和 TEAL/CATS 同一设置下的比较，所以不能声称 WEU 优于它们（见 §8 第 4 条）。

### 7.2 混合专家

MoE 的经典路线是稀疏门控专家层 [1] 与 Switch Transformer 的单专家路由简化 [2]，块稀疏训练的系统侧由 MegaBlocks [3] 等工作推进。WEU 和 MoE 的差别在于：路由发生在同一个稠密 FFN 内部，只决定哪些权重块发射，没有专家复制与容量重分配，参数总量不变；门的判据是内容加时序，不是内容到子网络的选择；路由开销是一次 $D\times B$ 小投影，相对主矩阵乘约 $1/G$。MoE 的路由是训练出来的离散选择，WEU 的发射同样是训练出来的离散选择，但 MoE 没有发射率这个可闭环控制的预算量，负载均衡损失是软约束，不是定点控制。

### 7.3 剪枝与量化

剪枝类方法（SparseGPT [9]、Wanda [10]）在部署后静态减少参数量，剪完不能按需让步；WEU 的 ρ 是逐 token 的运行时量，训练和推理前向同构，不存在稠密训练到稀疏转换的转换误差。量化类方法（GPTQ [11]）压缩每个数值的字节数，和这块读不读是两回事：本文 §5.2 实测 int4 相对标量 fp32 稠密基线 ×3.4~3.5，与发射的 ×1.76~1.79 可乘性叠加（组合后 ×5.9~8.5）。所以 WEU 的定位是与量化、剪枝叠加的一层，不是替代。

### 7.4 脉冲神经网络

WEU 借用 SNN 的事件机制（漏电膜积分、阈值发射、发射后重置），但不需要神经形态硬件：前向的判定、幅值、重置全是标准硅上的整数或布尔运算。Spike-driven Transformer V2 [14] 代表的是另一条路线，把脉冲驱动做进 Transformer 结构以适配稀疏核硬件，目标是能耗与专用硬件效率，和本文在通用 CPU/GPU 上省字节的目标不同。WEU 只在 STE 处连续化反向，梯度穿过离散发射的估计方法沿用 Bengio 等人的随机神经元梯度估计框架 [12]。有一点要说清：WEU 不是 SNN 模型。权重学习、激活函数、归一化全部是常规 ANN 组件，脉冲只承担发不发这个门控角色。

### 7.5 带宽分析与线性时间序列模型

本文所有速度结论的框架是 Roofline 模型 [13]：单 batch 解码的算术强度接近零，落在带宽屋檐下，所以少读字节等价于少花时间，发射率 ρ\* 直接决定读多少字节。这也解释了为什么 GPU 常驻（算术强度高、带宽相对充裕）要先亏后盈，而 CPU 和 offload（带宽受限）立刻兑现（§5）。作为对照，Mamba [15] 走的是另一条降低解码成本的路：用选择性状态空间把序列建模做成线性时间、无需 KV cache。它省的是注意力与 cache 的成本，不省 FFN 权重的搬运，因此和 WEU 在 FFN 层上互补，不是竞争。本文实验用的基座为 Qwen2.5 [16]。

## 8. 局限与有效性威胁

1. **未做 tuned-versus-tuned**。fire 臂只跑了 lr=2e-4，未做学习率扫描，所以 §6.2 不是双方各自最优的对比。fire@1e-4 的方向未知。
2. **规模与语料**。1.5B 一组为单 seed、3000 步，语料落在 Qwen 训练分布内，绝对 ppl 不可与外部工作比较，只能看同口径相对 gap。容量墙的形状来自 1~8M 玩具模型与一份小语料。
3. **硬件面**。速度结论来自一台消费级笔记本（RTX 3060 6GB 加 Ryzen 7 5800H）和一张 A10。数据中心大卡上 GPU 常驻的交叉点会更远。dim6144/8192 两档是降层数的 FFN 堆叠基准，证明的是机制趋势，不是某个具体大模型的端到端数字。
4. **缺对照方法**。本文没有与 MoE、结构化剪枝、块稀疏基线在同一设置下比较，也没有与免训练激活稀疏族（Deja Vu / CATS / TEAL）在同一模型同一语料上比较，因此不能声称优于现有算子。§7.1 只做了机制层面的差异分析。
5. **训练侧**。普通 GPU 上训练吞吐恒定亏约 25~30%（块 GEMM 碎片化、膜环扫全块、窄块 tensor-core 低效），且该亏损不随规模或 ρ\* 变化。省算力的真实口径是 FLOP 和带宽，不是 wall-clock。
6. **工程债**。检查点未保存优化器状态，中断续训会掉约 0.4 nats。本文所有正式数字均为无中断运行。

## 9. 复现

- 算子实现：`src/ganglion/weu.py`（含 `route_cap`、`delta_rel`、干净掩码四元组）；
- 训练与评测脚本：`scripts/train_weu_real.py`、`scripts/eval_weu_real.py`、`scripts/run_weu_*.py`；
- 速度基准：`scripts/bench_weu_cpu.py`、`bench_weu_cpu_int4.py`、`bench_weu_c/bench.c`、`bench_weu_c/bench_avx2.c`、`bench_weu_offload2.py`、`bench_weu_gpu_scale.py`、`bench_weu_batch_graph2.py`；
- C 库与绑定：`weu-core/native/weu.c`（标量加 AVX2 双路径）、`weu-core/python/weu/`、`weu-core/tests/test_against_torch.py`；
- 原始产物：`runs/`（每臂 `metrics.jsonl` 加 `report.json`）、`runs/weu_*/summary.json`；
- 配图：`paper/make_figs.py`（全部图由上述 JSON/JSONL 生成）。

## 10. 结论

WEU 在一个算子内部安排了两种角色。ANN 侧持有并训练 FFN 权重块，SNN 侧在离散时间上决定每个 token 实际读取哪些块。比例控制器放在梯度体系之外，把实测发射率钉在选定目标上。于是 $\rho^{*}$ 成为推理时可用的旋钮，直接控制每个 token 搬运多少权重字节，训练后无需再动权重。

实验给出了这个旋钮的可用边界。完整膜门在玩具规模上控制可靠，偏差在目标值 $\pm 6\%$ 以内，δ 相对化能把控制器从钉底失效中拉回来。饱和任务上质量代价很小，困惑度最多 0.3%。容量受限语料上要付一笔恒定且随规模加深的代价。速度由硬件考场决定。CPU 上的省字节幅度逼近 $1/\rho$ 理论上限，并与 int4 量化乘性叠加，端到端达到 ×5.9~8.5。PCIe offload 在 ρ=0.35 下把单步时间几乎砍半。GPU 权重常驻要到 dim≈5500~6100 才转正。批量 GPU 推理则要求块宽至少 256、ρ 不高于 0.35。真实 1.5B 模型上，可训练块门和学习率调优后的 dense 基线相当，但这一臂只覆盖质量，不省 wall-clock。

本文做的是给一个运行时带宽旋钮画出实测边界，不主张它优于已有稀疏算子。从验证过的设计走向可部署的库，还差三件事。一，写融合 kernel 或 mega-kernel，拿掉逐块启动的固定开销。二，在 1.5B 以上做双方各自调优的质量外推。三，接进 llama.cpp 这类现成推理栈。在这些工作完成之前，WEU 最硬的使用场景仍是 CPU 和 offload 解码。那里一个 token 的成本由带宽决定，kernel 开销占不上主导。

## 致谢

1.5B 三臂对照实验在 ModelScope 提供的免费 A10（24GB）实例上完成；其余全部实验在本机 RTX 3060 Laptop 6GB 与 Ryzen 7 5800H 上完成。基座模型 Qwen2.5 由 Qwen 团队开源。本文的算子实现、C 库与全部配图脚本随论文一并提供。

## 参考文献

[1] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR 2017. arXiv:1701.06538.

[2] W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR 23(120):1–39, 2022. arXiv:2101.03961.

[3] T. Gale, D. Narayanan, C. Young, M. Zaharia. *MegaBlocks: Efficient Sparse Training with Block-Sparse Matrices.* MLSys 2023. arXiv:2211.15841.

[4] Z. Liu, J. Wang, T. Dao, T. Zhou, B. Yuan, Z. Zhao, B. Chen, T. Mao, C. Zhou, C. Ruan, Y. Li, F. Wei, H. Chen. *Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time.* ICML 2023. arXiv:2310.17157.

[5] J. Lee, W. Lee, J. Zhang, A. Tiwari, A. Mirhoseini. *CATS: Contextually-Aware Thresholding for Sparsity in Large Language Models.* COLM 2024. arXiv:2404.08763.

[6] J. Liu, P. Ponnusamy, Y. Cai, Z. Guo, Y. Kim, B. Athiwaratkun. *TEAL: Training-Free Activation Sparsity in Large Language Models.* ICLR 2025 (Spotlight). arXiv:2408.14690.

[7] Y. Song, Z. Mi, H. Xie, H. Chen. *PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU.* SOSP 2024. arXiv:2312.12456.

[8] S. I. Mirzadeh, K. Alizadeh, M. Farajtabar, A. Tuzel, Y. Cheng, H. Cho, M. Rastegari. *ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models.* arXiv:2310.04564 (preprint).

[9] E. Frantar, D. Alistarh. *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot.* ICML 2023. arXiv:2301.00774.

[10] M. Sun, Z. Liu, A. Bair, J. Z. Kolter. *A Simple and Effective Pruning Approach for Large Language Models.* ICLR 2024. arXiv:2306.11695.

[11] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023. arXiv:2210.17323.

[12] Y. Bengio, N. Léonard, A. Courville. *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* arXiv:1308.3432.

[13] S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* Communications of the ACM 52(4):65–76, 2009.

[14] M. Yao, J. Hu, Z. Zhou, L. Zhu, S. Guo, Z. Du, H. Gao, S. Xu, B. Xu, J. Li, W. Luo, C. Ruan, Y. Chen, B. Xu, Z. Zhou, G. Li, H. Zhang, X. Wang, W. Li, M. Li, B. Yang. *Spike-driven Transformer V2: Meta Spiking Neural Network Architecture Inspired by Brain Dynamics.* ICLR 2024. arXiv:2404.03663.

[15] A. Gu, T. Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* COLM 2024. arXiv:2312.00752.

[16] Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115.

说明：以上条目的作者名单、发表会议与 arXiv 编号均已联网逐条核对；[8] 为预印本，未标注会议。[12]、[13] 为经典文献，无 arXiv 编号的以期刊信息为准。
