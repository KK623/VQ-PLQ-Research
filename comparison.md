# VQ vs PLQ：全面比较分析

本文档从数学结构、误差特性、硬件成本、部署场景等维度，系统对比 Vector Quantization（VQ，向量量化）与 Piecewise Linear Quantization（PLQ，分段线性量化）两种神经网络量化范式。所有技术主张均标注可溯源的文献来源；本文不含独立实验，所有数值均来自已发表论文。

---

## §1 数学结构对比

### 1.1 VQ：查表与 Voronoi 划分

VQ 的核心思想是将输入空间划分为若干区域（Voronoi cell），每个区域用一个代表向量（codeword）近似。对于 $k$ 维输入向量 $x \in \mathbb{R}^k$，量化过程为最近邻搜索：

$$\hat{x} = C[k], \quad k = \arg\min_{i} \|x - c_i\|^2$$

其中 $C = \{c_1, c_2, \ldots, c_N\}$ 为 codebook，$N = 2^{kR}$，$R$ 为每维比特数。重建值 $\hat{x}$ 完全由索引 $k$ 决定，解码时仅需一次 LUT（lookup table）检索。

从几何视角看，VQ 的决策边界是各 codeword 之间的垂直平分超平面，将 $\mathbb{R}^k$ 划分为凸多面体。高维情形下，最优 cell 形状趋近于球体——这正是 lattice quantization（如 $E_8$、Leech lattice）的理论基础 [Gersho, 1979; Viazovska, 2017]。

### 1.2 PLQ：分段仿射映射

PLQ 将标量输入域划分为 $J$ 个区间，每个区间内使用独立的 affine 映射：

$$\hat{x} = s_j \cdot \left(\text{round}\left(\frac{x}{s_j}\right) + z_j\right), \quad x \in \text{segment } j$$

其中 $s_j$ 为第 $j$ 段的 scale，$z_j$ 为 zero-point。与 VQ 不同，PLQ 的重建值由输入 $x$ 经分段线性函数直接计算，无需查表。其决策边界是标量轴上的断点（breakpoints）$\{b_1, b_2, \ldots, b_{J-1}\}$。

以 PWLQ（2-segment）为例 [Fang et al., ECCV 2020]：中心区域 $[-p, p]$ 使用细步长 $s_1$，尾部区域使用粗步长 $s_2$，通过单一 breakpoint $p$ 切分。MX（Microscaling）格式 [Rouhani et al., 2023] 则将 PLQ 思想扩展到 block 粒度：每 32 个元素共享一个 scale，形成"分段常数 scale 场"。

### 1.3 公式对比表

| 维度 | VQ | PLQ |
|------|-----|------|
| 量化映射 | $\hat{x} = c_{\arg\min_i \|x-c_i\|^2}$ | $\hat{x} = s_j \cdot (\text{round}(x/s_j) + z_j)$ |
| 决策边界 | 高维超平面（Voronoi 面） | 标量轴断点 $b_j$ |
| 重建方式 | LUT 查表 | 分段乘加运算 |
| 参数存储 | Codebook $C$（$N \times k$ 浮点数）+ 索引 | Breakpoints $\{b_j\}$ + scales $\{s_j\}$ |
| 非均匀性来源 | Codebook 分布自适应 | Breakpoint 与 scale 数据驱动 |
| 典型维度 | $k = 2, 4, 8$（GPTVQ、QuIP#） | $J = 1$（uniform）、$2$（PWLQ）、$B$ blocks（MX） |
| 信息论极限 | 趋近 Shannon lower bound（$k \to \infty$） | 受限于标量量化，无维度增益 |

---

## §2 量化误差特性

### 2.1 Bias-Variance 分解

对任意量化器，重建误差可分解为：

$$\mathbb{E}[(x - \hat{x})^2] = \underbrace{(\mathbb{E}[\hat{x}] - x)^2}_{\text{bias}^2} + \underbrace{\text{Var}(\hat{x})}_{\text{variance}}$$

**VQ 的误差结构**：VQ 通过多维联合编码显著降低 variance。Zador's formula 表明，$k$ 维 VQ 的 distortion 以 $2^{-2R}$ 衰减，而 $k$ 次独立标量量化的 distortion 以 $k \cdot 2^{-2R/k}$ 衰减 [Zador, 1963; Gersho & Gray, 1992]。对于 correlated 信源，VQ 的 $\|p\|_{k/(k+2)}$ 项进一步缩小误差。然而，VQ 的 bias 取决于 codebook 对数据分布的拟合程度：若 codebook 训练不充分或分布偏移，bias 可能显著增大。

**PLQ 的误差结构**：PLQ 作为标量量化器，variance 高于同码率的 VQ，但 bias 可控性更强。由于每段内部是 uniform quantization，Bennett's high-resolution approximation 适用：$D \approx \Delta_j^2 / 12$。PLQ 通过优化 breakpoints 使 point density $\lambda(x)$ 逼近最优 $\lambda^*(x) \propto p(x)^{1/3}$，从而在标量约束下最小化 bias [Bennett, 1948]。

### 2.2 高维 vs 低维、高码率 vs 低码率

| 场景 | VQ 表现 | PLQ 表现 |
|------|---------|----------|
| 高维 + 低码率（$\leq$ 3 bit） | **优势显著**：维度增益大，codebook 仍能形成有效划分 [theory/rate-distortion.md] | 劣势：标量电平过少，无法表示复杂分布 |
| 高维 + 高码率（$\geq$ 8 bit） | 优势减弱：scalar 的 "6 dB per bit" 效率已高，VQ 边际增益有限 | **优势**：硬件简单，无查表开销 |
| 存在强 outlier | 中等：需配合 incoherence processing（QuIP）或 outlier 量化（SpQR） | **优势**：PWLQ 可在尾部设置粗步长，MX 可用 block scale 局部适配 |
| 任务敏感度异质 | **优势**：Hessian 加权 VQ（GPTVQ、VPTQ）可感知权重重要性 | 中等：per-channel scale 可部分适配，但无联合编码能力 |

### 2.3 关键洞察

VQ 在 low-rate regime（$\leq$ 3 bit）下具有理论上的结构性优势，因为此时 scalar quantizer 的 reconstruction levels 过于稀疏，无法有效覆盖高维数据分布；而 VQ 的 $2^{kR}$ 个 codevectors 能在 $k$ 维空间中形成更高效的划分 [theory/rate-distortion.md, §3.5]。在高码率下，PLQ 的硬件效率与实现简洁性使其成为更务实的选择。

---

## §3 比特宽度甜点区

### 3.1 核心经验法则

基于现有文献的系统性评估，VQ 与 PLQ 的"甜点区"（sweet spot）可概括如下：

| 比特宽度 | 推荐范式 | 代表方法 | 关键证据 |
|----------|----------|----------|----------|
| $\leq$ 2 bit | **VQ 主导** | AQLM、QuIP#、QTIP、VPTQ | AQLM 在 2-bit 下实现 Llama-2 70B 的 perplexity 达 FP16 的 97–98% [Egiazarian et al., ICML 2024]；QTIP 在 2-bit 下进一步将 perplexity gap 相比 QuIP# 减半 [Tseng et al., NeurIPS 2024] |
| 3 bit | VQ 仍有优势 | QuIP#、GPTVQ | GPTVQ 的 VQ-4D 在 2.25 bpv 下 zero-shot 平均准确率达 64.4，接近 FP16 [van Baalen et al., ICML 2024] |
| 4 bit | **PLQ 成本效益更高** | PWLQ、LLM-FP4、MXFP4 | PWLQ 在 4-bit 下将 ResNet-50 ImageNet Top-1 从 uniform 的 65.48% 提升至 74.28% [Fang et al., ECCV 2020]；LLM-FP4 在 LLaMA-13B W4A4 上平均 zero-shot 得分 63.1，仅比 FP16 低 5.8 分 [Liu et al., EMNLP 2023] |
| 5–6 bit | PLQ 为主 | MXFP6 | MXFP6 经 QAT 后在生成模型上 perplexity 与 FP32 差距小于 1%，且支持端到端训练 [Rouhani et al., 2023] |
| 8 bit | PLQ / FP 标准格式 | FP8（E4M3/E5M2）、MXFP8 | NVIDIA Hopper 原生支持 FP8 Tensor Core；MXINT8 可直接 cast 几乎无损 [Rouhani et al., 2023] |

### 3.2 为什么 VQ 在极低比特下不可替代

当每权重仅分配 1–2 bit 时，scalar quantizer 仅有 2–4 个离散电平。对于高斯或重尾分布，这导致大量权重被映射到同一电平，信息损失严重。VQ 通过联合编码 $k$ 个维度，将 $2^{kR}$ 个码字分布在 $k$ 维空间中，即使 $R=1$ bit/dim，8 维 VQ 仍有 $2^8 = 256$ 个 codewords，足以形成对局部分布的合理近似 [theory/rate-distortion.md, §3.5]。

### 3.3 为什么 PLQ 在 4–8 bit 下更实用

4 bit 提供 16 个离散电平，8 bit 提供 256 个——对于多数神经网络权重分布，这一密度已足够。此时 PLQ 的硬件优势（原生 GEMM 融合、标准 kernel 支持）压倒了 VQ 的理论精度优势。此外，4-bit PLQ（如 INT4、FP4、MXFP4）已获得工业级硬件支持（NVIDIA TensorRT-LLM、AMD ROCm），而 VQ 仍需自定义 kernel [context/hardware-cost.md]。

---

## §4 校准与训练成本

### 4.1 PLQ：轻量校准

PLQ 方法几乎完全属于 PTQ（Post-Training Quantization）范式，校准成本极低：

- **PWLQ** [Fang et al., ECCV 2020]：breakpoint 可通过闭式近似（Gaussian/Laplacian 假设）在 $O(1)$ 时间内确定，无需迭代优化。完整模型量化通常在分钟级完成。
- **MX 格式** [Rouhani et al., 2023]：block scale 通过每 block 内最大绝对值的 $\log_2$ 计算，无需校准数据即可确定（对权重而言）。
- **LLM-FP4** [Liu et al., EMNLP 2023]：仅需 32 个 calibration 样本搜索最优 exponent bit 数与 clipping range。

PLQ 的 calibration 负担主要集中在确定 breakpoints 或 scales，不涉及权重更新或反向传播 [context/ptq-vs-qat.md, §4.1]。

### 4.2 VQ：重度优化

VQ 方法的 calibration/optimization 成本显著更高：

- **AQLM** [Egiazarian et al., ICML 2024]：采用 EM 风格的交替优化（codebook 更新 + 索引分配），量化 Llama-2-7B 需约 35 小时（单 H100）。Layer-specific codebook 使每层必须独立训练。
- **GPTVQ** [van Baalen et al., ICML 2024]：虽为一次性 PTQ（无需迭代），但需 Hessian 矩阵计算与 EM 初始化，量化 70B 模型需 3–11 小时。
- **VPTQ** [Liu et al., EMNLP 2024]：通过分解式初始化将量化时间压缩至 AQLM 的 10.4–18.6%，但仍需 Hessian 矩阵计算。
- **QuIP#** [Tseng et al., ICML 2024]：需 incoherence processing（Hadamard 变换）与 $E_8$ lattice 解码，预处理与 codebook 构造增加额外开销。

### 4.3 成本对比表

| 维度 | PLQ（PWLQ / MX / FP4） | VQ（AQLM / GPTVQ / VPTQ） |
|------|------------------------|---------------------------|
| 是否需要 calibration 数据 | 是（少量，32–2048 样本） | 是（通常更多，需激活统计量） |
| 是否需要迭代优化 | 否（PWLQ、MX）；轻量搜索（FP4） | 是（AQLM 需 EM 交替；GPTVQ 需 EM 初始化） |
| 是否需要 Hessian | 否 | 是（GPTVQ、VPTQ 显式使用；AQLM 隐式通过输出误差） |
| 量化时间（7B 模型） | 分钟级 | 30 分钟–35 小时 |
| 量化时间（70B 模型） | 分钟级–小时级 | 3–35 小时 |
| 是否支持 QAT | 理论上可行，但文献中几乎未见 | VQ-VAE 等生成模型中有应用，但 LLM 压缩中罕见 |

### 4.4 关键洞察

PLQ 的校准流程简单、确定性强，适合"即插即用"的部署流水线。VQ 的优化成本是其主要工程障碍之一——尽管 VPTQ 等后续工作已将时间压缩一个数量级，但仍远高于 PLQ [context/calibration-and-rounding.md, §4]。

---

## §5 推理硬件代价

### 5.1 PLQ：与 GEMM 天然融合

PLQ（及其特例 uniform quantization）的 dequantization 仅需一次乘加：

$$x_{\text{dequant}} = (x_{\text{quant}} - z) \cdot s$$

该操作可与 GEMM 融合为单个 kernel：GEMM 以低精度（INT4/INT8/FP4）执行矩阵乘法，累加器转换为 FP16/FP32 后应用 scale 与 zero-point。NVIDIA Tensor Cores 从 Volta 到 Hopper 世代均原生支持这一路径，cuDNN、CUTLASS、TensorRT 提供开箱即用实现 [context/hardware-cost.md, §3.1]。

PWLQ 的 2-segment 版本硬件代价极低：每个 MAC 单元仅需增加 3 个累加器（2 段对应 3 次累加），存储开销仅为每通道一个 breakpoint 与两个 scale [Fang et al., ECCV 2020, §5.1]。

### 5.2 VQ：查表 + 重构的额外开销

VQ 的推理成本结构复杂，核心开销来自三个环节：

1. **LUT lookup**：根据索引从 codebook 检索向量片段。对于 PQ/AQ，输入向量被划分为 $m$ 个子空间，每个子空间独立索引 [context/hardware-cost.md, §3.2]。
2. **Reconstruction**：PQ 需 $m$ 次向量拼接；AQ 需 $m-1$ 次向量加法。典型配置 $m=8$ 或 $16$ 下，每个元素需 7–15 次浮点加法。
3. **GEMM 融合难度**：VQ 权重以"索引 + codebook"的间接表示存在，必须先重构为稠密 FP16/BF16 矩阵才能送入 GEMM。AQLM 等通过自定义 CUDA kernel 将查表、重构与 GEMM 打包为融合 kernel，但通用性较差，需针对特定矩阵维度与 GPU 架构手工调优 [context/hardware-cost.md, §3.2]。

### 5.3 盈亏平衡点

VQ 与 PLQ 的推理效率取决于 batch size 与瓶颈类型：

- **Batch size = 1（memory-bound）**：VQ 的高压缩比（8×–32×）显著减少权重读取量，带宽收益可能超过重构开销。AQLM 在 A100 上 batch=1 时的延迟已优于同精度 GPTQ [context/hardware-cost.md, §4.2]。
- **Batch size $\geq$ 16（compute-bound）**：PLQ 的低重构开销占优，标准 kernel 的成熟度进一步放大优势。
- **经验法则**：batch $\leq$ 4 的交互式 LLM 服务，VQ 通常更快；batch $\geq$ 16 的离线批处理，PLQ 通常更快 [context/hardware-cost.md, §4.3]。

### 5.4 硬件兼容性

| 维度 | PLQ / Uniform | VQ（PQ / AQ） |
|------|---------------|---------------|
| Dequantization 成本 | 1 MAC / element | $m$ 次 LUT lookup + $(m-1)$ 次加法 |
| GEMM 融合难度 | 低（原生支持） | 高（需自定义 kernel） |
| 内存压缩比 | 4×（INT8）– 8×（INT4） | 8× – 32× |
| 标准 kernel 支持 | 广泛（cuDNN、CUTLASS、TensorRT） | 有限（AQLM 等自定义实现） |
| NPU 兼容性 | 普遍支持 | 几乎不支持 |
| Cache 友好性 | 高（顺序访问） | 中（依赖 codebook 大小与访问模式） |

---

## §6 颗粒度对比

### 6.1 VQ 的颗粒度实践

| 方法 | 颗粒度 | 说明 |
|------|--------|------|
| AQLM | Layer-specific codebook | 每层独立学习 codebook，适配层间分布差异 [Egiazarian et al., ICML 2024] |
| GPTVQ | Per-channel（列级）+ per-group codebook | 每 $d$ 列共享一个 codebook，$d=1,2,4$ [van Baalen et al., ICML 2024] |
| VPTQ | Per-channel（channel-independent） | 每列独立量化，Hessian 加权 [Liu et al., EMNLP 2024] |
| QuIP# | Per-block（8D 向量块） | $E_8$ lattice 量化 8 维权重组 [Tseng et al., ICML 2024] |

VQ 的颗粒度选择涉及 trade-off：更细的颗粒度（per-channel）提升分布适配性，但增加 codebook 存储与索引开销；更粗的颗粒度（layer-specific）降低开销，但可能因分布不匹配而损失精度。

### 6.2 PLQ 的颗粒度实践

| 方法 | 颗粒度 | 说明 |
|------|--------|------|
| Uniform affine | Per-tensor / per-channel | 全局或逐通道单一 scale + zero-point |
| PWLQ | Per-channel（权重）/ per-layer（激活） | 每通道独立 breakpoint 与两段 scale [Fang et al., ECCV 2020] |
| MX（Microscaling） | Per-block（32 元素） | 每 32 元素共享一个 E8M0 scale [Rouhani et al., 2023] |
| LLM-FP4 | Per-channel（权重）+ per-channel 激活重参数化 | 激活的 channel-wise 指数偏置折叠进 weight [Liu et al., EMNLP 2023] |

### 6.3 颗粒度与精度的关系

- **Per-tensor**：实现最简单，但无法处理层内分布异质性。Outlier 会迫使 scale 放大，导致大量小值被量化为零。
- **Per-channel / per-block**：在复杂度与精度间取得平衡。MX 的 block=32 被选中正是因为其与 SIMD 宽度对齐，硬件友好 [Rouhani et al., 2023]。
- **Per-element**：理论上最优，但存储与计算开销过高，实际中仅见于浮点格式（每个元素自带 exponent）。

VQ 的 layer-specific codebook 可视为一种"超粗粒度"的 per-layer 适配，而 VPTQ 的 per-channel 策略则走向另一极端。PLQ 的 per-block（MX）位于两者之间，是工业标准的首选折中。

---

## §7 与其他技术的组合性

### 7.1 QuaRot / Hadamard 旋转

Hadamard 正交变换对 VQ 与 PLQ 均有益，但作用机制不同：

- **对 VQ**：QuIP [Chee et al., NeurIPS 2023] 与 QuIP# [Tseng et al., ICML 2024] 通过 Randomized Hadamard Transform（RHT）将权重"打散"为近似 i.i.d. 高斯分布，使 lattice codebook（$E_8$）或 TCQ 更高效。旋转消除了权重矩阵的低秩结构与 outlier，让 VQ 的 codebook 更容易逼近 [context/outlier-aware-quant.md, §4.3]。
- **对 PLQ**：QuaRot [Ashkboos et al., NeurIPS 2024] 对 activation 和 weight 施加 Hadamard 变换，将集中在少数维度的 outlier 能量分散到所有维度，使变换后的分布更适合 uniform quantization。SpinQuant [Liu et al., 2024] 进一步将固定 Hadamard 替换为可学习的正交矩阵。

**关键洞察**：rotation 是一种通用的预处理步骤，对 scalar quantization 和 vector quantization 都有益。它不依赖于 quantizer 的具体形式，而是通过改变数据的表示基底来消除结构性分布异常 [context/outlier-aware-quant.md, §4.3]。

### 7.2 SmoothQuant 缩放迁移

SmoothQuant [Xiao et al., ICML 2023] 通过 per-channel scaling 将量化难度从 activation 迁移到 weight：

$$X' = X \cdot \text{diag}(s), \quad W' = \text{diag}(s)^{-1} \cdot W$$

- **对 PLQ**：SmoothQuant 直接使 activation 更适合 uniform / piecewise linear quantization，是 INT8 无损推理的关键 enabler。
- **对 VQ**：SmoothQuant 的原理同样适用——将 activation outlier 的能量推入 weight 后，weight 的分布可能变得更适合 VQ codebook 的覆盖范围。但 VQ 方法（如 AQLM、GPTVQ）通常聚焦 weight-only quantization，activation 仍用 INT8/FP16，因此 SmoothQuant 与 VQ 的组合在文献中较少讨论。

### 7.3 LoRA 兼容性

- **PLQ + LoRA**：PLQ 的 per-channel / per-tensor scale 与 LoRA 的低秩更新天然兼容。LoRA 的增量权重 $BA$ 可在 FP16/BF16 下计算，与量化后的基础权重相加后再量化。工业部署中常见"PLQ 基础权重 + FP16 LoRA adapter"的混合方案。
- **VQ + LoRA**：VQ 的 codebook 结构使 LoRA 更新更复杂。若基础权重以索引 + codebook 形式存储，LoRA 增量需作用于重构后的稠密权重，或需更新 codebook 条目。后者涉及离散的 codebook 优化，目前缺乏成熟的端到端方案。实践中通常先重构 VQ 权重到 FP16，再应用 LoRA，最后可选择重新量化。

---

## §8 场景决策矩阵

| 场景 | 推荐方案 | 核心理由 | 代表方法 |
|------|----------|----------|----------|
| 极致压缩（$\leq$ 2-bit weights） | **VQ** | 标量量化在 2-bit 下电平过少，VQ 的维度增益不可替代。AQLM、QTIP 在 2-bit 下达到可用 perplexity，PLQ 无竞争力 | AQLM、QuIP#、QTIP、VPTQ |
| 边缘部署（4-bit，latency-critical） | **PLQ** | 标准 INT4/FP4 kernel 在 ARM/NPU 上成熟，无需自定义查表。PWLQ 的 2-segment 硬件代价极低（3 个累加器），MXFP4 获 NVIDIA Blackwell 原生支持 | GPTQ-INT4、PWLQ、MXFP4、LLM-FP4 |
| 数据中心推理（8-bit or mixed） | **PLQ** | FP8 Tensor Core（Hopper/Blackwell）提供原生 GEMM 加速，部署零摩擦。MXFP8 可直接 cast 几乎无损 | FP8（E4M3/E5M2）、MXFP8、SmoothQuant |
| 训练时量化（QAT） | **PLQ**（为主） | QAT 需端到端可微分，PLQ 的分段函数可通过 STE 近似梯度；VQ 的离散 assignment 难以在训练循环中优化。LLM 场景下 QAT 本身已因成本过高而罕见 | LSQ、PACT、MXFP6（训练） |
| 向量检索（ANN） | **VQ** | Product Quantization（PQ、OPQ）是 ANN 的标配技术，PLQ 不适用于此场景 | PQ、OPQ、AQ（Additive Quantization） |
| 快速原型 / 跨平台部署 | **PLQ** | 标准框架（PyTorch、TensorRT、ONNX Runtime）原生支持 INT8/INT4/FP8，无需自定义 kernel 或 codebook 训练 | GPTQ、AWQ、MX 格式 |
| 研究极限精度（regardless of 成本） | **VQ** | VQ 在 low-rate 下的理论优势尚未被完全挖掘。QTIP、VPTQ 等持续刷新 2-bit SOTA | QTIP、VPTQ、Leech Lattice VQ |

---

## §9 开放问题

### 9.1 Trellis-coded 量化：VQ 与标量之间的桥梁

QTIP [Tseng et al., NeurIPS 2024] 将 1990 年代的 Trellis-Coded Quantization（TCQ）引入 LLM 量化，通过 trellis 图上的状态机约束，在超高维（$>100$D）上实现了 tractable 的编码/解码。TCQ 的复杂度与码率无关，仅取决于 trellis 状态数 $2^L$，codebook 大小仅约 2 KiB（可放入 L1 cache）。

QTIP 的定位介于 VQ 与标量量化之间：它不像 VQ 那样需要显式的高维 codebook，也不像标量量化那样独立处理每个元素。其 2-bit 下的 perplexity 显著优于 QuIP#（$E_8$ lattice）与 AQLM（additive VQ），提示 trellis coding 可能是低比特量化的下一个前沿 [papers/vq/2024-QTIP.md]。

### 9.2 VQ + PLQ 混合可能性

当前文献中尚未出现系统性的"VQ + PLQ"混合量化方案，但理论上是可行的：

- **粗粒度 VQ + 细粒度 PLQ**：先用 VQ 将权重向量映射到 codebook 条目（粗量化），再用 PLQ 对残差进行分段线性量化（细修正）。VPTQ 的残差 VQ 已接近这一思想，但残差部分仍用 VQ 而非 PLQ。
- **PLQ 预处理 + VQ 编码**：先用 PWLQ 对每个维度做非均匀变换（适配边缘分布），再用 lattice VQ 处理向量块（利用联合分布的几何结构）[theory/lattice-and-high-dim.md, §3.4]。
- **分层混合**：对 outlier 严重的层使用 VQ（利用其高维表达能力），对分布平滑的层使用 PLQ（利用其硬件效率）。

这些混合方向的研究空白，既是挑战也是机遇。

### 9.3 训练-推理-硬件协同设计

当前 VQ 与 PLQ 的研究仍存在"断层"：

- **算法层**：AQLM、QTIP 等追求极致的 rate-distortion 性能，但很少考虑目标硬件的内存层次与计算特性。
- **硬件层**：NVIDIA Blackwell 支持 MXFP4/6/8，但尚未原生支持任何 VQ 格式。
- **训练层**：低比特训练（W4A4G4、W6A6G6）主要围绕 PLQ/FP 格式展开，VQ 在训练中的角色几乎空白。

未来的突破可能来自三者的协同：设计"硬件友好型 VQ"（如 trellis 的 bitshift 状态机），或"训练感知型 PLQ"（如 MX 格式的端到端训练支持）。

---

## §10 速查总结表

| 维度 | VQ | PLQ |
|------|-----|------|
| **核心操作** | LUT 查表 + 向量重构 | 分段乘加（scale × quant + zero_point） |
| **数学形式** | $\hat{x} = c_{\arg\min_i \|x-c_i\|^2}$ | $\hat{x} = s_j \cdot (\text{round}(x/s_j) + z_j)$ |
| **信息论优势** | 高维维度增益，趋近 Shannon bound | 标量最优，无维度增益 |
| **甜点区** | $\leq$ 3 bit（尤其 2 bit） | 4–8 bit |
| **校准成本** | 高（EM 迭代、Hessian 计算） | 低（闭式近似、直方图统计） |
| **量化时间（7B）** | 30 min – 35 h | 分钟级 |
| **推理硬件** | 需自定义 kernel，NPU 不支持 | 原生 Tensor Core / NPU 支持 |
| **GEMM 融合** | 困难（需重构中间张量） | 天然融合 |
| **内存压缩比** | 8× – 32× | 4× – 8× |
| **颗粒度** | Layer / group / channel / block | Tensor / channel / block |
| **Outlier 处理** | Incoherence processing、outlier 量化 | 分段粗步长、block scale |
| **标准框架支持** | 有限（AQLM/vLLM 插件） | 广泛（PyTorch、TensorRT、ONNX） |
| **训练兼容性（QAT）** | 困难（离散 assignment） | 可行（STE 通过分段函数） |
| **代表方法** | AQLM、GPTVQ、VPTQ、QuIP#、QTIP | PWLQ、GPTQ-INT4、MXFP4/6/8、LLM-FP4 |

---

## §11 方法论局限

**本文档的所有技术主张均来自已发表的学术论文或工业标准文档，未包含任何独立实验或原始测量。** 具体而言：

- 精度数值（perplexity、Top-1、zero-shot 得分）直接引用自 AQLM [Egiazarian et al., ICML 2024]、GPTVQ [van Baalen et al., ICML 2024]、VPTQ [Liu et al., EMNLP 2024]、PWLQ [Fang et al., ECCV 2020]、LLM-FP4 [Liu et al., EMNLP 2023]、MX [Rouhani et al., 2023]、QTIP [Tseng et al., NeurIPS 2024]、QuIP [Chee et al., NeurIPS 2023]、QuIP# [Tseng et al., ICML 2024] 等原始论文。
- 硬件成本分析基于 `context/hardware-cost.md` 中的综述性讨论，以及 NVIDIA、AMD 的公开架构白皮书。
- Rate-distortion 理论结果（Zador's formula、Bennett's integral、Gersho's conjecture）来自经典信息论文献 [Gersho & Gray, 1992; Cover & Thomas, 2006]。
- "甜点区"划分是对上述文献中实验结果的综合归纳，而非严格的统计推断。

**因此，读者应注意：**

1. 不同论文的实验设置（模型架构、校准数据量、评估指标）存在差异，跨论文的直接数值比较仅供参考。
2. 硬件性能数据（推理延迟、吞吐量）高度依赖于 GPU 代际、batch size、kernel 实现版本，本文给出的经验法则（如 "batch $\leq$ 4 选 VQ"）需结合实际 profiling 验证。
3. 部分比较维度（如 VQ + PLQ 混合方案、LoRA 与 VQ 的端到端兼容性）在文献中缺乏充分探索，本文的陈述带有推测性质，已尽可能明确标注。

---

## 参考文献

1. V. Egiazarian et al., "Extreme Compression of Large Language Models via Additive Quantization," *ICML*, 2024.
2. M. van Baalen et al., "GPTVQ: The Blessing of Dimensionality for LLM Quantization," *ICML*, 2024.
3. Y. Liu et al., "VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models," *EMNLP*, 2024.
4. A. Tseng et al., "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks," *ICML*, 2024.
5. A. Tseng et al., "QTIP: Quantization with Trellises and Incoherence Processing," *NeurIPS*, 2024.
6. J. Chee et al., "QuIP: 2-Bit Quantization of Large Language Models," *NeurIPS*, 2023.
7. J. Fang et al., "Post-training Piecewise Linear Quantization for Deep Neural Networks," *ECCV*, 2020.
8. S. Liu et al., "LLM-FP4: 4-Bit Floating-Point Quantized Transformers," *EMNLP*, 2023.
9. B. D. Rouhani et al., "Microscaling Data Formats for Deep Learning," arXiv:2310.10537, 2023.
10. A. Gersho & R. M. Gray, *Vector Quantization and Signal Compression*, Kluwer, 1992.
11. T. M. Cover & J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley, 2006.
12. P. L. Zador, "Development and Evaluation of Procedures for Quantizing Multivariate Distributions," PhD thesis, Stanford, 1963.
13. W. R. Bennett, "Spectra of Quantized Signals," *Bell System Technical Journal*, 1948.
14. A. Gersho, "Asymptotically Optimal Block Quantization," *IEEE Trans. Information Theory*, 1979.
15. M. S. Viazovska, "The Sphere Packing Problem in Dimension 8," *Annals of Mathematics*, 2017.
16. S. Ashkboos et al., "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs," *NeurIPS*, 2024.
17. Z. Liu et al., "SpinQuant: LLM Quantization with Learned Rotations," 2024.
18. G. Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models," *ICML*, 2023.
