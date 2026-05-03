# 混合精度与浮点格式：从 FP32 到 FP4 的量化光谱

## 1. 这个主题为什么存在

浮点格式（floating-point format）本质上是一种**隐式的分段非均匀量化器（implicit piecewise non-uniform quantizer）**。与 VQ（Vector Quantization）需要训练 codebook、PLQ（Piecewise Linear Quantization）需要优化 breakpoints 不同，浮点格式无需任何校准数据、无需反向传播、无需存储码表——它仅依靠硬件原生的位运算规则，就能将连续实数映射到离散的、非均匀的数值网格上。

这一特性使浮点格式在神经网络量化中占据独特地位。一方面，它是所有深度学习训练的起点：FP32、FP16、BF16 构成了当代 GPU/TPU 上模型训练的默认数值精度。另一方面，随着低比特浮点格式（FP8、FP6、FP4）的涌现，浮点正在从"训练精度"演变为"推理压缩工具"。NVIDIA Hopper 架构的 FP8 Tensor Core、AMD MI300 的 FP6/FP4 支持，以及 OCP（Open Compute Project）Microscaling 标准的制定，标志着工业界正系统性地将低比特浮点纳入量化推理的主流选项。

理解浮点格式的内部机制、精度与范围的权衡、以及 block scaling 等扩展技术，是把握当前 PLQ 研究格局的必要前提。因为 PLQ 与浮点并非竞争关系，而是同一光谱上的两个端点：PLQ 学习最优的分段断点（breakpoints）与缩放因子（scales），浮点则使用由指数位（exponent bits）预先固定的断点。二者在数学上同源，在工程上互补。

---

## 2. 关键工作时间线

| Year | Format / Event | Significance |
|---|---|---|
| 1985 | IEEE 754 FP32/FP64 标准化 | 奠定了所有浮点计算的数学基础，定义了 sign + exponent + mantissa 的经典三段式结构 |
| 2008 | IEEE 754-2008 增补 FP16 | 首次在标准中纳入 16-bit 浮点（1-5-10 结构），为 GPU 低精度计算打开大门 |
| 2016 | BF16（Google TPU） | 采用 1-8-7 结构，保留与 FP32 相同的指数范围，无需 loss scaling 即可稳定训练 |
| 2018 | Mixed Precision Training 普及（Micikevicius et al.） | 系统论证 FP16 + FP32 master weights + loss scaling 的训练范式，成为深度学习标准实践 |
| 2022 | FP8（NVIDIA Hopper） | 首个支持硬件 GEMM 的 8-bit 浮点格式，定义 E4M3（推理权重）与 E5M2（推理激活）两种变体 |
| 2023 | FP4 提案（LLM-FP4 等） | 探索 4-bit 浮点（E2M1）在 LLM 权重量化中的可行性，证明 FP4 可逼近甚至超越部分学习型量化器 |
| 2023 | OCP Microscaling（MXFP4/6/8） | 制定 block-scaled 浮点行业标准，将 per-block 共享指数与 per-element 尾数结合，成为低比特浮点的事实规范 |
| 2024 | FP6 / FP4 硬件扩展（MI300, H200） | AMD 与 NVIDIA 新一代硬件扩展低比特浮点支持，FP6 与 FP4 从研究提案进入工程部署阶段 |

时间线揭示了一个清晰的演进脉络：1985–2016 年是"范围优先"阶段，BF16 的成功证明训练稳定性主要取决于动态范围而非尾数精度；2018–2022 年是"硬件驱动"阶段，FP8 的出现标志着低比特浮点首次获得原生 GEMM 加速；2023–2024 年则是"极限压缩"阶段，FP4 与 Microscaling 的结合正在挑战学习型量化器（如 GPTQ、AWQ）在 4-bit 区间的统治地位。

---

## 3. 核心机制

### 3.1 浮点格式的数学本质

一个二进制浮点数的通用表示为：

```
value = (-1)^sign × 2^(exponent - bias) × 1.mantissa
```

其中：
- **sign bit**：符号位，0 为正，1 为负
- **exponent**：无符号整数，决定数量级（order of magnitude）
- **bias**：偏移量，使指数可以表示负值（如 FP32 的 bias = 127）
- **mantissa**（或 significand）：尾数位，决定该数量级内的精度

浮点格式的核心特征在于：**指数位创建了一个分段非均匀的数值网格**。在接近零的区域（小 exponent），相邻可表示数之间的间距极小；在远离零的区域（大 exponent），间距按幂次放大。这种"近密远疏"的分布天然契合神经网络权重与激活的统计特性——它们通常呈现重尾分布（heavy-tailed），大量数值集中在零附近，少数 outlier 散布在远端。

此外，浮点格式通过 subnormal（非规格化）数进一步扩展了接近零的可表示范围。当 exponent 全为零时，隐含的 leading 1 变为 0，允许表示比最小 normal 数更小的值，从而避免在零附近出现"精度断崖"。

### 3.2 主流格式对比

| Format | Bits | E | M | Bias | Max Value | Min Normal | Min Subnormal | 典型用例 |
|---|---|---|---|---|---|---|---|---|
| FP32 | 32 | 8 | 23 | 127 | ~3.4×10³⁸ | ~1.2×10⁻³⁸ | ~1.4×10⁻⁴⁵ | 通用训练与推理 |
| FP16 | 16 | 5 | 10 | 15 | 65504 | 6.1×10⁻⁵ | 6.0×10⁻⁸ | 推理与部分训练 |
| BF16 | 16 | 8 | 7 | 127 | ~3.4×10³⁸ | ~1.2×10⁻³⁸ | ~9.2×10⁻⁴¹ | 训练（范围优先） |
| FP8 (E4M3) | 8 | 4 | 3 | 7 | 448 | 2⁻⁶ ≈ 1.6×10⁻² | 2⁻⁹ ≈ 1.9×10⁻³ | 推理权重（精度优先） |
| FP8 (E5M2) | 8 | 5 | 2 | 15 | 57344 | 2⁻¹⁴ ≈ 6.1×10⁻⁵ | 2⁻¹⁶ ≈ 1.5×10⁻⁵ | 推理激活（范围优先） |
| FP4 (E2M1) | 4 | 2 | 1 | 1 | 6.0 | 2⁻¹ = 0.5 | 2⁻³ = 0.125 | 极限压缩 |

从上表可以提炼出若干关键洞察：

- **BF16 的"范围等价性"**：BF16 与 FP32 拥有完全相同的指数位宽（8 bit）与 bias（127），因此二者的动态范围几乎一致。BF16 的精度损失仅来自尾数从 23 bit 压缩到 7 bit。这一设计基于一个经验观察：深度神经网络训练对数值范围敏感（梯度下溢会导致训练崩溃），但对尾数精度相对鲁棒。因此 BF16 无需 loss scaling 即可稳定训练，而 FP16 在训练大模型时往往需要精细的 scaling 调参。

- **FP8 的"双格式策略"**：NVIDIA 在 Hopper 架构中同时定义了 E4M3 与 E5M2 两种 FP8 格式，并非随意为之，而是源于对权重与激活分布差异的深刻认识。权重通常分布更紧凑、更接近零，因此需要更多尾数位（E4M3 的 3 bit mantissa）来保留局部精度；激活则因 outlier 存在而更分散，需要更多指数位（E5M2 的 5 bit exponent）来避免溢出。这种"格式分工"本质上是一种手工设计的混合精度策略。

- **FP4 的"极简主义"**：E2M1 格式仅有 4 bit，总共只能编码 16 个不同值（包含 0、正负无穷、NaN 等特殊值）。这意味着其有效表示能力极其有限——正常数值仅有约 10 个离散点。然而，LLM-FP4 等研究表明，即便在如此粗粒度的网格上，通过精细的 per-channel 或 per-block scaling，FP4 仍能在 LLM 权重量化中达到接近 INT4 甚至部分学习型方法的精度。这一结果挑战了"浮点必须保留一定精度才可用"的直觉，证明分布匹配比绝对精度更重要。

### 3.3 Block Scaling 与 Microscaling

低比特浮点面临的核心挑战是：**per-tensor 的单一 exponent 无法适配张量内部高度异质的数值分布**。例如，一个 LLM 权重张量中，某些 channel 的数值集中在 [-0.1, 0.1]，而另一些 channel 分布在 [-10, 10]。若用全局 exponent 覆盖后者，前者的有效尾数将被极度压缩；若适配前者，后者则大量溢出。

Microscaling（MX）格式的解决方案是 **block scaling**：将张量划分为固定大小的 block（如 32 或 64 个连续元素），每个 block 共享一个 exponent，而 block 内的每个元素保留自己的 mantissa。具体而言：

- **MXFP8**：每个元素 8 bit（E4M3 或 E5M2），每 32 个元素共享一个 8-bit block exponent
- **MXFP4**：每个元素 4 bit（E2M1），每 32 个元素共享一个 8-bit block exponent
- **MXFP6**：每个元素 6 bit（E3M2 或 E2M3），每 32 个元素共享一个 8-bit block exponent

从量化理论的角度审视，block scaling 是一种**混合结构**：在 block 层面，它类似于 uniform quantization（所有元素共享相同的数量级缩放）；在元素层面，它又保留了浮点格式的非均匀特性（mantissa 在局部呈对数均匀分布）。这种"双层结构"在硬件效率与表示灵活性之间取得了精巧平衡——共享 exponent 减少了存储开销，per-element mantissa 保留了局部精度。

OCP（Open Compute Project）于 2023 年将 Microscaling 标准化，使其成为业界首个获得广泛认可的低比特浮点规范。NVIDIA、AMD、Intel 等主流硬件厂商均在其新一代加速器中支持或计划支持 MX 格式。这标志着低比特浮点从"研究提案"正式迈入"工业标准"阶段。

---

## 4. 与 VQ / PLQ 主线的连接

### 4.1 FP 作为隐式 PLQ

浮点格式 **IS** 一个分段非均匀量化器（piecewise non-uniform quantizer），其分段断点由 exponent 的离散取值预先固定。具体而言：

- 每个 exponent 值定义一个"数量级段"（decade segment），段内是均匀分布的（由 mantissa 决定步长）
- 段与段之间的边界严格位于 2 的幂次上（如 1.0, 2.0, 4.0, 8.0...）
- 段内的步长随 exponent 增大而倍增，形成非均匀覆盖

PLQ 的核心思想正是"分段 + 每段独立缩放"，区别在于 PLQ 的 breakpoints 与 scales 是**学习得到**的（通过校准数据优化），而 FP 的 breakpoints 与 scales 是**预先编码在格式定义中**的（由 E 和 M 的位宽决定）。因此：

```
PLQ: breakpoints = argmin_{b} reconstruction_error(data; b, s)
FP:  breakpoints = {2^k | k ∈ Z}  (固定)
```

当数据分布恰好与 FP 的幂次网格对齐时（如近似对数均匀分布），FP 无需学习即可达到接近最优的量化效果；当数据分布偏离这一假设时（如双峰分布、截断高斯、或具有特定结构的人造分布），PLQ 通过学习 breakpoints 可以获得显著更优的精度。

### 4.2 FP 与 PLQ 的优劣边界

| 维度 | FP（低比特浮点） | PLQ（学习型分段量化） |
|---|---|---|
| 硬件支持 | 原生 Tensor Core / CUDA 支持，无需自定义 kernel | 通常需要自定义 kernel 或查找表（LUT） |
| 部署复杂度 | 极低：只需指定格式（如 FP8、MXFP4） | 较高：需存储 breakpoints、scales、可能还有 codebook |
| 分布适配性 | 固定网格，仅适配幂次对齐的分布 | 灵活网格，可适配任意分布 |
| 压缩极限 | 受限于标准格式（最低 FP4） | 理论上可达任意低比特（1-bit、2-bit 自定义网格） |
| 训练成本 | 零：无需校准或训练 | 中到高：需要校准数据与优化过程 |

- **FP 胜出场景**：当硬件原生支持时（如 H100 的 FP8 Tensor Core），FP 无需任何软件开销即可获得加速。对于需要快速部署、跨平台兼容、或缺乏校准数据的场景，FP 是默认选择。
- **PLQ 胜出场景**：当数据分布显著偏离 FP 的幂次网格时（例如经过特定正交变换后的权重矩阵，或具有强双峰结构的激活分布），PLQ 通过学习最优 breakpoints 可以挖掘额外的精度空间。在 3-bit 及以下的极端压缩区间，PLQ 的灵活性优势尤为明显。

### 4.3 Microscaling 作为桥梁

Microscaling（MX）格式在 FP 与 PLQ 之间架设了一座桥梁：

- **MX 的 block exponent** 类似于 PLQ 的 per-segment scale：每个 block 独立决定其数值范围，从而局部适配数据分布
- **MX 的 per-element mantissa** 保留了 FP 的非均匀结构，避免了纯 uniform quantization（如 INT4）在零附近的精度浪费
- 与 PLQ 相比，MX 的"段"是固定的（block 大小由标准规定），且段内仍遵循 FP 的幂次网格；与纯 FP 相比，MX 增加了局部缩放能力，缓解了 per-tensor 量化的异质性难题

因此，MX 可以被视为一种**受限的 PLQ**：breakpoints 仍在 2 的幂次上，但 scaling 是局部自适应的（通过 block exponent）。这种"半学习、半固定"的结构在工程上极具吸引力——它既保留了 FP 的硬件友好性，又获得了部分 PLQ 的分布适配能力。

### 4.4 与具体方法的连接

- **LLM-FP4**：该工作系统评估了 FP4（E2M1）在 LLM 权重量化中的表现，发现通过 per-channel scaling 与 outlier-aware 的 clipping 策略，FP4 可以达到与部分学习型 INT4 方法（如 RTN、GPTQ 的简化版本）相当的困惑度（perplexity）。这一结果直接证明：在分布匹配的前提下，固定网格的 FP 可以逼近学习型量化器的性能。

- **PWLQ（Piece-Wise Linear Quantization）**：PWLQ 明确学习 breakpoints 与每段的 linear mapping，与 FP 形成鲜明对比。PWLQ 的 breakpoints 可以位于任意位置，不受 2 的幂次约束；其代价是需要存储 breakpoints 与 scales 的元数据，并依赖自定义推理 kernel。PWLQ 与 FP 的关系是"通用 vs 专用"：PWLQ 是通用逼近器，FP 是固定参数的特化逼近器。

- **MX 与 PLQ 的 scale 机制**：PLQ 中每段的 scale 通常通过校准数据的统计量（如最小二乘拟合）确定；MX 中每个 block 的 exponent 则通过该 block 内元素的最大绝对值确定（即 block 的 shared exponent = floor(log2(max|x|))）。二者在"局部缩放"的哲学上一致，但 MX 的缩放规则是硬件硬编码的，PLQ 的缩放规则是数据驱动的。

### 4.5 趋势判断

当前产业界与研究界呈现出"双向收敛"的态势：

- **产业界**：通过标准化低比特 FP 格式（OCP MX、NVIDIA FP8/FP4、AMD FP6）降低部署门槛，将 FP 量化的收益从"实验室"推向"生产线"
- **研究界**：继续探索 PLQ/VQ 在极限压缩（2-bit、1-bit）下的潜力，以及将学习机制融入 FP 框架（如 learned block scaling、adaptive format selection）

未来最可能的演进方向是**混合范式**：在硬件支持的层使用标准 FP/MX 格式以获取加速，在硬件不支持的层或极端压缩场景使用学习型 PLQ/VQ 以挖掘精度潜力。理解 FP 的隐式 PLQ 本质，有助于在两种范式之间做出理性的工程权衡。

---

## 5. 速查与延伸阅读

### 速查表

| 概念 | 一句话定义 |
|---|---|
| Bias | 浮点指数中的偏移量，用于将无符号指数映射到正负范围 |
| Subnormal | 指数全零时的特殊表示，leading 1 变为 0，扩展近零精度 |
| E4M3 / E5M2 | FP8 的两种变体：4-bit exponent + 3-bit mantissa（精度优先）vs 5-bit exponent + 2-bit mantissa（范围优先） |
| Block Scaling | 将张量分块，每块共享一个 exponent，元素保留独立 mantissa |
| Microscaling (MX) | OCP 标准，定义 MXFP4/6/8 等 block-scaled 浮点格式 |
| Implicit PLQ | FP 格式作为固定 breakpoints 的分段非均匀量化器 |

### 延伸阅读

1. **IEEE Standard for Floating-Point Arithmetic (IEEE 754-2019)** — 浮点计算的权威标准文档，涵盖 FP16、FP32、FP64 的完整规范，以及舍入模式、异常处理等底层机制。

2. **Micikevicius et al., "Mixed Precision Training", ICLR 2018** — 系统提出 FP16 训练的三要素（FP16 前向/反向、FP32 master weights、loss scaling），奠定了混合精度训练的方法论基础。

3. **"FP8 Formats for Deep Learning" (NVIDIA Whitepaper, 2022)** — 详细阐述 E4M3 与 E5M2 的设计 rationale，包括为什么权重与激活需要不同格式，以及 FP8 Tensor Core 的硬件实现细节。

4. **"Open Compute Project Microscaling Formats Specification" (OCP, 2023)** — MXFP4/6/8 的工业标准文档，定义 block 大小、shared exponent 编码、与标准 FP 格式的互操作规则。

5. **"LLM-FP4: 4-Bit Floating-Point Quantized Transformers" (2023)** — 首次系统评估 FP4 在 LLM 量化中的可行性，提出 per-channel scaling 与 outlier clipping 策略，证明 FP4 可匹配部分学习型 INT4 方法。

6. **"FP6-LLM: Efficiently Serving Large Language Models Through FP6 Quantization" (2024)** — 探索 FP6（E3M2 / E2M3）在 LLM 推理中的精度-效率权衡，提出针对 FP6 的硬件友好 kernel 设计。
