# 深度学习中的低精度浮点格式综述：FP8、FP6、FP4

> **Authors**: 综合 NVIDIA (Micikevicius et al., 2022)、OCP (2023)、AMD、Intel、以及 FP6-LLM / LLM-FP4 等后续工作
> **Venue / Year**: Survey / 2024
> **Link**: [arXiv:2209.05433](https://arxiv.org/abs/2209.05433); [OCP OFP8 Rev 1.0](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1); [OCP MX Spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
> **一句话定位**: FP8 已成为大模型训练与推理的事实标准，FP6 与 FP4 则在硬件加速与精度之间开辟新的帕累托前沿；理解这些格式的 bit 布局、动态范围与 PLQ 本质，是低精度量化系统设计的基石。

## 1. 背景与动机

深度学习对算力与显存带宽的指数级需求，持续推动数值表示向更低 bit-width 演进。从 FP32 到 FP16/BF16，再到 INT8，每次精度减半都带来约 2x 的 throughput 提升与显存节省。然而，**整数格式（INT）在低 bit 区域面临动态范围不足的问题**：权重与激活的分布通常呈钟形，outlier 会迫使 scale 放大，导致大量小值被量化为零（underflow）。

浮点格式（floating-point, FP）通过为不同数量级分配可变精度，天然更适合表示动态范围宽广的神经网络张量。2022 年，NVIDIA、Intel 与 Arm 联合提出 FP8 格式，并在 Hopper 架构（H100）中实现硬件支持。2023 年，Open Compute Project（OCP）将其标准化为 OFP8。随后，FP6 与 FP4 作为更激进的压缩方案进入工业界视野，分别由 AMD CDNA 4（MI350）与 NVIDIA Blackwell（B200）提供原生硬件加速。

本文档系统梳理 FP8（E4M3 / E5M2）、FP6（E3M2）与 FP4（E2M1）的格式规范、设计权衡、硬件生态，以及它们与 Piecewise Linear Quantization（PLQ）的内在联系。

## 2. 核心思想 (Intuition)

低精度浮点格式的核心直觉可以概括为"**按需分配精度**"：

1. **指数域决定动态范围**：更多的 exponent bit 可以表示更大或更小的数量级，适合梯度（gradient）等动态范围极大的张量。
2. **尾数域决定局部精度**：更多的 mantissa bit 可以在同一数量级内提供更精细的分辨率，适合权重（weight）与激活（activation）等对微小差异敏感的张量。
3. **subnormal 数填补零附近的空隙**：通过隐式前导零（而非正常的隐式前导一），subnormal 数将可表示范围向零延伸，减少小梯度或稀疏激活的精度损失。

基于这一直觉，FP8 采用**双格式策略**：E4M3（4 exponent + 3 mantissa）用于前向传播，E5M2（5 exponent + 2 mantissa）用于反向传播。当 bit-width 进一步压缩到 6 或 4 时，格式设计必须在范围与精度之间做出更激进的取舍，并依赖 block-level scaling（microscaling）来补偿。

## 3. 数学表述

### 符号约定

| 符号 | 含义 |
|------|------|
| $S$ | sign bit，$S \in \{0, 1\}$ |
| $E$ | exponent 域的无符号整数值 |
| $M$ | mantissa 域的无符号整数值 |
| $m$ | mantissa bit 数 |
| $\text{bias}$ | exponent 偏移量 |
| $e$ | 实际指数，$e = E - \text{bias}$ |

### 数值解码公式

对于正常数（$E > 0$）：

$$
v = (-1)^S \cdot 2^{E - \text{bias}} \cdot \left(1 + 2^{-m} \cdot M\right)
$$

对于 subnormal 数（$E = 0$ 且 $M > 0$）：

$$
v = (-1)^S \cdot 2^{1 - \text{bias}} \cdot \left(0 + 2^{-m} \cdot M\right)
$$

对于零（$E = 0$ 且 $M = 0$）：$v = 0$。

### 关键推导：E4M3 的最大值

OCP FP8 规范对 E4M3 做了关键偏离 IEEE 754 的设计：**不保留 infinity 编码**，将最大 exponent 域（$1111_2$）用于正常数。因此：

- 最大 exponent 域 $E_{\max} = 15$，对应实际指数 $e = 15 - 7 = 8$
- 最大 mantissa 域 $M_{\max} = 110_2 = 6$，对应尾数因子 $1 + 6/8 = 1.75$
- 最大值为 $1.75 \times 2^8 = 448$

若遵循 IEEE 754 惯例（如 Intel Gaudi 2 的早期实现），$E = 15$ 需保留给 NaN/Inf，则最大值降至 $240$。现代硬件（Hopper、Blackwell、MI300、Gaudi 3）均采用 OCP 规范的 $448$。

## 4. 格式对比与算法步骤

### 4.1 格式规格总表

| 格式 | 总 bit | S | E | M | bias | max normal | min normal | min subnormal | 动态范围（binades） |
|------|--------|---|---|---|------|------------|------------|---------------|---------------------|
| FP8-E4M3 | 8 | 1 | 4 | 3 | 7 | $\pm 448$ | $\pm 2^{-6}$ | $\pm 2^{-9}$ | 18 |
| FP8-E5M2 | 8 | 1 | 5 | 2 | 15 | $\pm 57\,344$ | $\pm 2^{-14}$ | $\pm 2^{-16}$ | 32 |
| FP6-E3M2 | 6 | 1 | 3 | 2 | 3 | $\pm 28$ | $\pm 2^{-2}$ | $\pm 2^{-4}$ | 6 |
| FP4-E2M1 | 4 | 1 | 2 | 1 | 1 | $\pm 6$ | $\pm 2^{0}$ | $\pm 2^{-1}$ | 4 |

注：FP6 与 FP4 通常不单独使用，而是与 block-level E8M0 scale 结合构成 MXFP6 / MXFP4，此时有效动态范围由 scale 决定，可覆盖 FP32 全范围。

### 4.2 FP8 混合精度训练流程

NVIDIA Transformer Engine 的 FP8 训练流程如下：

1. **前向传播**：权重与激活量化为 FP8-E4M3。per-tensor scaling factor $s$ 通过历史最大值动态计算，确保张量充分利用 $[-448, 448]$ 范围。
2. **矩阵乘法**：FP8 Tensor Core 执行 $C = A \times B$，中间结果以 FP16 或 FP32 累加，防止精度损失。
3. **反向传播**：激活梯度与权重梯度量化为 FP8-E5M2，利用其 $\pm 57\,344$ 的宽动态范围容纳极端梯度值。
4. **权重更新**：优化器状态（如 Adam 的一阶/二阶矩）保持 FP16 或 FP32，仅计算与通信使用 FP8。

### 4.3 FP4/FP6 推理量化流程

对于超低精度推理，流程增加 block-scaling 步骤：

1. **Block 划分**：将权重/激活张量沿 channel/hidden 维度划分为 32 元素（MXFP）或 16 元素（NVFP4）的 block。
2. **Scale 计算**：每个 block 计算一个 E8M0（MXFP）或 E4M3（NVFP4）scale factor $s_b = 2^{e_b}$。
3. **局部量化**：block 内元素量化为 FP6-E3M2 或 FP4-E2M1，存储值为 $q_i = \text{round}\left(\frac{x_i}{s_b}\right)$。
4. **硬件解码**：Tensor Core 在运算时将 FP4/FP6 展开为更高精度（FP8/FP16），乘以 block scale 后执行乘加。

## 5. 关键创新点

1. **双格式 FP8 策略**：E4M3 与 E5M2 的分工并非事后补救，而是基于前向/反向传播张量统计特性的先验设计。E4M3 牺牲范围换取精度，匹配权重/激活的集中分布；E5M2 牺牲精度换取范围，防止梯度溢出。这一设计被 OCP 标准化，成为跨厂商兼容的基石。

2. **OCP E4M3 的 Infinity 回收**：通过将 IEEE 754 中保留给 Infinity/NaN 的最大 exponent 编码重新分配给正常数，E4M3 的动态范围扩展了约 1.87x（从 240 到 448）。这一折中在深度学习场景下完全合理——训练中的数值异常通常通过 loss scaling 或 gradient clipping 处理，而非依赖 Inf 传播。

3. **Subnormal 数的渐进下溢**：FP8-E4M3 的 min subnormal 为 $2^{-9} \approx 1.95 \times 10^{-3}$，E5M2 为 $2^{-16} \approx 1.53 \times 10^{-5}$。与直接截断到 min normal 相比，subnormal 提供了渐进下溢（gradual underflow），显著减少了小值区域的量化误差，对稀疏激活与早期训练阶段的小梯度尤为重要。

4. **FP6 作为精度-效率的"甜点"**：FP6-E3M2 在 6 bit 下保留了 3 bit exponent 与 2 bit mantissa，其独立表示能力已接近 FP8 的 70%，而带宽与显存占用再降 25%。研究表明 FP6-LLM 在多种模型家族上可达到与 FP16 几乎无损的精度，使其成为推理场景的有力候选。

## 6. 实验结果概要

| 工作 / 硬件 | 格式 | 场景 | 关键结果 |
|------------|------|------|----------|
| Micikevicius et al. (2022) | FP8 (E4M3+E5M2) | 训练（GPT-3 175B） | 与 FP16 baseline 相比无精度损失，throughput 提升约 30–40% |
| NVIDIA H100 | FP8 | 训练/推理 | 2x FP16 throughput，2x 显存节省 |
| AMD MI300X | FP8 | 训练/推理 | 峰值 2.61 PFLOPS（FP8），结构化稀疏下 5.22 PFLOPS |
| AMD MI350X | FP6/FP4 | 推理 | 原生 MFMA 支持，FP6/FP4 峰值达 20 PFLOPS |
| NVIDIA Blackwell B200 | FP4 (NVFP4) | 推理 | ~7,700 TFLOPS，2x FP8 throughput，配合两级 scaling |
| FP6-LLM (Xia et al., 2024) | FP6-E3M2 | LLM 推理 | 在 GPT/Llama 家族上接近 FP16 精度，集成 DeepSpeed-FastGen |
| Intel Gaudi 3 | FP8 | 训练/推理 | 峰值 ~1,835 TFLOPS（FP8），E4M3 扩展至 ±448 |

## 7. 优缺点与局限

**优点**：
- **动态范围自适应**：浮点格式天然适应神经网络张量的宽动态范围，低 bit 下优于整数格式。
- **硬件生态成熟**：FP8 已获得 NVIDIA（Hopper/Blackwell）、AMD（MI300/MI350）、Intel（Gaudi 2/3）的广泛支持。
- **无缝集成**：Transformer Engine、DeepSpeed、vLLM 等主流框架均提供 FP8/FP6/FP4 的自动混合精度支持。

**局限**：
- **FP4 精度瓶颈**：E2M1 仅有 16 个编码值，独立表示能力极弱，必须依赖 block-scaling 或 per-channel 策略才能维持模型质量。
- **缺乏统一标准**：FP6 与 FP4 的格式细节（E3M2 vs E2M3、block size、scale 格式）在不同厂商间尚未完全统一，MXFP 与 NVFP4 并存。
- **计算-存储不对称**：部分硬件（如 MI300）仅支持 FP8 原生计算，FP6/FP4 需软件模拟或解量化到 FP8/FP16，引入额外开销。
- **Subnormal 的硬件成本**：支持 subnormal 的乘法器与加法器需要额外的前导零检测与移位逻辑，面积与延迟开销高于仅支持 normal 数的实现。

## 8. 后续影响

FP8 的工业落地标志着深度学习数值格式从"研究探索"进入"标准化基础设施"阶段。其影响沿三个方向延伸：

1. **向更低精度推进**：NVIDIA Blackwell 的 NVFP4 与 AMD CDNA 4 的 FP4/FP6 MFMA 表明，4–6 bit 正在从研究概念转变为硬件原生支持的推理格式。未来 3 bit 甚至 2 bit 浮点格式的探索也已出现（如 ternary floating-point）。

2. **Microscaling 成为标配**：FP4/FP6 的可用性完全依赖于 block-level scaling。OCP Microscaling（MX）格式已被 AMD、Intel、Meta、Microsoft、Qualcomm 等联盟成员采纳，成为 sub-8-bit 浮点的实际标准。

3. **与 PLQ 的融合**：FP 格式本质上是**隐式的分段非均匀量化器**（implicit piecewise non-uniform quantizer）。与显式 PLQ（如 learned codebook、adaptive breakpoints）相比，FP 的量化间隔由固定的 $2^e$ 幂次决定，无法针对特定分布优化。未来的研究方向包括：将 PLQ 的 adaptive breakpoint 思想融入低精度浮点格式设计，或在 FP 量化前后叠加显式的 piecewise linear 映射以进一步压缩 bit-width。

## 9. 参考实现

- **NVIDIA Transformer Engine**: [github.com/NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine) — FP8/FP4 混合精度训练与推理的参考实现，支持 PyTorch、JAX、TensorFlow。
- **Intel Gaudi Transformer Engine**: [docs.habana.ai](https://docs.habana.ai/en/latest/PyTorch/PyTorch_FP8_Training/index.html) — 针对 Gaudi 架构优化的 FP8 训练库。
- **AMD ROCm FP8**: [rocm.docs.amd.com](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.2/reference/fp8_numbers.html) — MI300/MI350 的 FP8/FP6/FP4 支持文档与内核示例。
- **DeepSpeed-FastGen (FP6-LLM)**: [github.com/microsoft/DeepSpeed](https://github.com/microsoft/DeepSpeed) — FP6 推理的算法-系统协同设计实现。

## 10. 延伸阅读

- [2023-MX-microscaling.md](2023-MX-microscaling.md) — block-scaled microscaling 格式的详细解析，MXFP4/6/8 的规范与硬件映射。
- `../../context/mixed-precision-and-fp.md` — 混合精度训练与推理的上下文：从 FP16/BF16 到 FP8/FP4 的演进脉络。
- `../../context/hardware-cost.md` — 硬件厂商（NVIDIA、AMD、Intel）对低精度格式的支持矩阵与性能对比。

---

*示意图，非论文原图。*

![FP 格式 bit 布局对比](figs/2024-FP-formats/core.svg)

*图中展示了 FP8-E4M3、FP8-E5M2、FP6-E3M2 与 FP4-E2M1 的 bit 分配（sign / exponent / mantissa）以及各自的主要应用场景。*
