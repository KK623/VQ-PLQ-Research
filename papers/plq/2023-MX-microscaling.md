# Microscaling (MX) Formats

> **Authors**: Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, Dhruv Choudhary, Marius Cornea, Eric Dellinger, Kristof Denolf, Dusan Stosic, Venmugil Elango, Maximilian Golub, Alexander Heinecke, Phil James-Roxby, Dharmesh Jani, Gaurav Kolhe, Martin Langhammer, Ada Li, Levi Melnick, Maral Mesmakhosroshahi, Andres Rodriguez, Michael Schulte, Rasoul Shafipour, Lei Shao, Michael Siu, Pradeep Dubey, Paulius Micikevicius, Maxim Naumov, Colin Verrilli, Ralph Wittig, Doug Burger, Eric Chung
> **Venue / Year**: arXiv:2310.10537, 2023; Open Compute Project (OCP) Specification v1.0, September 2023
> **Link**: [arXiv:2310.10537](https://arxiv.org/abs/2310.10537); [OCP MX Spec v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
> **一句话定位**: 通过 block-level shared exponent 将 per-tensor 与 per-element scaling 折中，MXFP4/6/8 以极低成本实现了 sub-8-bit 训练与推理的工业级精度，是 PLQ 思想在低精度浮点领域的标准化落地。

## 1. 背景与动机

深度学习模型对 memory bandwidth 与 compute 的渴求持续推动低精度数值格式的演进。从 FP32 到 FP16/BF16，再到 INT8/FP8，每次精度减半都带来接近 2x 的 throughput 提升与 memory 节省。然而当 bit-width 进一步压缩到 4--6 bit 时，传统方案面临两难：

- **per-tensor scaling**（如 INT8/FP8 的 per-tensor scale）：单个 scale 无法兼顾 tensor 内部不同区域的动态范围，outlier 会迫使 scale 放大，导致大量小值被量化为零（underflow）。
- **per-element scaling**（如 block floating-point 的逐元素指数）：每个元素自带完整 exponent，存储与计算开销过高，4 bit 元素中若含 2--3 bit exponent，有效 mantissa 仅剩 1--2 bit，精度严重不足。

Microscaling (MX) 的核心洞察是：**在 tensor 内部以固定大小的 block（如 32 个元素）共享一个 scale，既保留了局部自适应能力，又将 scale 的存储开销摊薄到可忽略**。这一设计本质上是一种 piecewise linear quantization（PLQ）：不同 block 拥有不同的 effective scale，形成分段线性的量化映射。

## 2. 核心思想 (Intuition)

MX 格式的直觉可以概括为"**分而治之，共享指数**"：

1. **Block 划分**：将 tensor 沿最后一个维度（通常是 channel 或 hidden dimension）划分为大小为 $K$（标准值为 32）的连续 block。
2. **共享 scale**：每个 block 计算一个共享的 E8M0（8-bit exponent-only）scale factor，该 scale 为 power-of-two，即 $s = 2^e$。
3. **局部 mini-float**：block 内每个元素仅存储 sign + 少量 exponent/mantissa bit（如 E2M1），解码时乘以共享 scale 恢复真实值。

![MX microscaling 示意图](figs/2023-MX-microscaling/core.svg)

*示意图，非论文原图。图中展示了一个 tensor 被划分为 32 元素的 block，每个 block 配有一个共享的 E8M0 scale（绿色），block 内元素使用紧凑的 mini-float（橙色）。右侧对比了 per-tensor scaling（单一全局 scale，精度受限）与 per-block scaling（多尺度局部适应，更灵活）。*

与 per-tensor scaling 相比，block scaling 的粒度更细，能更好地适应 tensor 内部的动态范围变化；与 per-element scaling 相比，scale 的存储开销从每元素若干 bit 降至每 32 元素 8 bit（等效 0.25 bit/element），几乎不影响有效带宽。

## 3. 数学表述

### 符号约定

| 符号 | 含义 |
|------|------|
| $x_i$ | 第 $i$ 个待量化的原始浮点值 |
| $K$ | block size，标准值为 32 |
| $s_b$ | 第 $b$ 个 block 的共享 scale |
| $q_i$ | 第 $i$ 个元素的量化后 mini-float 值 |
| $\hat{x}_i$ | 反量化后的重构值 |
| $\mathcal{E}$ | mini-float 的表示集合（如 E2M1 的 16 个可表示值） |
| $e_{\max}$ | block 内最大绝对值的指数 |

### 目标函数

对于第 $b$ 个 block（包含元素索引集合 $\mathcal{B}_b$），MX 量化流程如下：

**Step 1：计算共享 scale**

$$
s_b = 2^{e_b}, \quad e_b = \text{clip}\left(\left\lceil \log_2 \frac{\max_{i \in \mathcal{B}_b} |x_i|}{C} \right\rceil,\ -127,\ 127\right)
$$

其中 $C$ 为 mini-float 可表示的最大幅度（如 E2M1 的 $C = 6$），clip 将指数限制在 E8M0 的 $[-127, 127]$ 范围内。

**Step 2：元素级量化**

$$
q_i = Q_{\mathcal{E}}\left(\frac{x_i}{s_b}\right), \quad i \in \mathcal{B}_b
$$

其中 $Q_{\mathcal{E}}(\cdot)$ 表示向 mini-float 集合 $\mathcal{E}$ 的最近邻舍入。

**Step 3：反量化**

$$
\hat{x}_i = s_b \cdot q_i = 2^{e_b} \cdot q_i
$$

### 关键推导：有效动态范围

MX 格式的有效动态范围由共享 scale 与 mini-float 的乘积决定。以 MXFP4（E2M1 + E8M0）为例：

- E2M1 可表示的非零值集合：$\{\pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$
- E8M0 scale 范围：$2^{-127}$ 到 $2^{127}$

因此单个 block 的有效表示范围为：

$$
|x| \in [2^{-127} \times 0.5,\ 2^{127} \times 6] \approx [2^{-128},\ 6 \times 2^{127}]
$$

该范围与 FP32 的动态范围（$\approx 2^{-126}$ 到 $2^{127}$）相当，远超同等 bit-width 的 linear quantization。

### 与 PLQ 的联系

从 PLQ 视角看，MX 是一种特殊的 piecewise linear quantizer：
- 每个 block 对应一个"piece"（分段）。
- 同一块内所有元素共享相同的 scale $s_b$，因此映射 $x \mapsto \hat{x}$ 在该块内是线性的（仅含舍入非线性）。
- 不同 block 的 scale $s_b$ 独立计算，形成分段常数 scale 场，这正是 PLQ 的典型特征。

## 4. 算法步骤 / 伪代码

```
输入: 张量 X ∈ R^{N}, block size K=32, mini-float 格式 F
输出: 量化后张量 X_hat, 共享 scale 张量 S

1. 将 X 划分为 B = ceil(N / K) 个 block: X_1, ..., X_B

2. 对每个 block b = 1, ..., B:
   a. 计算 block 最大幅度:
      x_max = max_{i in block b} |X[i]|

   b. 计算共享 scale (E8M0):
      e_b = clip(ceil(log2(x_max / C_F)), -127, 127)
      S[b] = 2^{e_b}

   c. 块内元素量化:
      for i in block b:
          q_i = round_to_F( X[i] / S[b] )
          X_hat[i] = q_i

3. 返回 X_hat, S

# 反量化
for each block b:
    for i in block b:
        X_rec[i] = S[b] * X_hat[i]
```

**硬件友好性**：由于 $S[b]$ 是 power-of-two，乘/除法可退化为 bit shift，避免了通用浮点乘法器的面积与功耗开销。

## 5. 关键创新点

1. **Block-shared exponent 的标准化**：首次将 block floating-point 的思想系统性地引入深度学习数值格式，并通过 OCP 标准固定 block size=32、scale=E8M0，为跨厂商硬件互操作奠定基础。

2. **PLQ 思想在低精度浮点的落地**：MX 不是传统意义上的均匀量化，而是通过 per-block 独立 scale 实现了分段线性的非均匀映射，在 4--6 bit 下仍能保持与 FP32 接近的精度。

3. **训练与推理的统一格式**：MXFP6 被证明可作为 sub-8-bit 训练格式（weights/activations/gradients 全部 6 bit），而 MXFP4 weights + MXFP6 activations 的组合可实现仅轻微精度损失的端到端低精度训练。

4. **工业级硬件协同设计**：MX 格式从设计之初就考虑了硬件实现——E8M0 的 power-of-two 限制简化了 scaler 电路，固定的 block size=32 与 SIMD 宽度对齐，使得 NVIDIA Blackwell、AMD 等主流平台能够原生支持。

## 6. 实验结果概要

Rouhani et al. (2023) 在多个模型与任务上评估了 MX 格式，核心结论如下：

| 格式 | 应用场景 | 关键结果 |
|------|----------|----------|
| **MXINT8** | 直接 cast 推理（PTQ） | 作为 FP32 的 drop-in 替代，几乎无损精度，无需 finetuning |
| **MXFP6** | 推理（QAT 后） | 与 FP32 精度相当，首次实现 sub-8-bit 生成式语言模型推理 |
| **MXFP6** | 训练（W6A6G6） | 端到端训练不损失精度，突破 8-bit 训练壁垒 |
| **MXFP4** | 训练（W4A6G6） | 仅轻微精度下降，memory 与 compute 收益最大 |

具体而言：
- **MXINT8**：在 ResNet-50、BERT-Large 等模型上直接 cast 即可达到 FP32 的 99%+ 精度，是低摩擦部署的理想选择。
- **MXFP6**：经过 quantization-aware finetuning 后，在 GPT-style 生成模型上的 perplexity 与 FP32 差距小于 1%，且支持端到端训练。
- **MXFP4**：作为 weight-only 格式时，配合 MXFP6 activations 可实现训练；作为 W4A4 格式时，需要额外的 outlier 处理（如 rotation、asymmetric scaling）才能保持精度。

## 7. 优缺点与局限

| 优点 | 局限 |
|------|------|
| Block scale 提供局部自适应能力，outlier 影响被限制在局部 | MXFP4 纯对称量化对 activation outlier 敏感，需配合 rotation 或 asymmetric scaling |
| E8M0 power-of-two scale 使乘除法退化为 bit shift，硬件极简 | E8M0 仅支持 power-of-two，scale 粒度较粗，量化误差高于 fractional scale（如 NVFP4 的 E4M3 scale） |
| 动态范围与 FP32 相当，远胜同等 bit-width 的 linear quant | Block size=32 为固定值，某些 tensor shape 下无法整除，需 padding 或变长处理 |
| 标准化格式（OCP v1.0），跨平台兼容性好 | 4-bit 以下（如 MXFP4）的 mantissa 仅 1--2 bit，表示值稀疏，对需要精细权重的 layer 不友好 |
| 有效 bit-width 仅增加 0.25 bit/element（scale 开销） | 与 per-channel 或 per-token scaling 相比，block=32 的粒度仍偏粗 |

## 8. 后续影响

MX 格式自 2023 年发布以来，已成为低精度深度学习领域的事实标准之一：

- **NVIDIA Blackwell (B100/B200/GB200)**：Tensor Core 原生支持 MXFP8、MXFP6、MXFP4，标志着 MX 从学术提案进入主流商用硬件。
- **AMD**：后续架构（如 MI300 系列之后）加入对 MXFP8 与 MXFP4 的硬件支持。
- **MX+ (Lee et al., MICRO 2025)**：提出 block-max 元素回收未使用的 exponent bit 作为额外 mantissa，将 block 量化误差降低至多 4x，仅增加 <0.25 bit/element 开销。
- **AMXFP4 (ACL 2025 Findings)**：在 MXFP4 基础上引入 dual shared scales（正负独立缩放），无需校准即可处理 activation 的 group-wise 不对称性。
- **FP4 All the Way (2025)**：探索 MXFP4 在 fully quantized training（W4A4G4）中的极限，配合精心设计的 scaling recipe 可实现 LLM 预训练。

从历史脉络看，MX 格式是 PLQ 思想在浮点量化领域最成功的工业落地：它用固定的 block 结构换取了硬件可实现性，用 shared exponent 换取了动态范围，为后续所有 sub-8-bit 训练与推理工作提供了基准格式。

## 9. 参考实现 (可选)

MX 格式的参考实现可从以下渠道获取：

- **OCP 官方规范**：包含完整的格式定义、舍入规则、异常处理（NaN/Inf/subnormal）行为描述 [来源：OCP MX Spec v1.0]。
- **NVIDIA Transformer Engine**：支持 MXFP8/6/4 的 PyTorch/ JAX 训练与推理库，集成于 NVIDIA 软件栈。
- **QuTLASS (IST-DASLab)**：基于 CUTLASS 的 MXFP4 W4A4 推理内核实现 [来源：GitHub IST-DASLab/qutlass]。
- **社区复现**：搜索 "microscaling pytorch" 或 "MXFP4 implementation" 可找到多个第三方参考实现 [未核实]。

## 10. 延伸阅读

- **浮点格式全景**：`2024-FP-formats.md`（同目录，待建）—— 从 FP16/BF16 到 FP4/FP6 的完整格式演进 survey，包含 MX 与 NVFP4、OFP8 的对比。
- **FP4 for LLMs**：`2023-LLM-FP4.md`（同目录，待建）—— 专门讨论 4-bit 浮点在 LLM 量化中的挑战与解决方案，与 MXFP4 形成互补视角。
- **硬件成本分析**：[`../../context/hardware-cost.md`](../../context/hardware-cost.md) —— 系统分析 block scaling、bit-shift、E8M0 scale unit 在 GPU/ASIC 上的面积、功耗与延迟。
- **混合精度背景**：[`../../context/mixed-precision-and-fp.md`](../../context/mixed-precision-and-fp.md) —— 混合精度训练的历史脉络，理解 MX 在 FP8/FP6/FP4 演进中的位置。
- **前作（ISCA 2023）**："With Shared Microexponents, A Little Shifting Goes a Long Way" (Rouhani et al., ISCA 2023, DOI: [10.1145/3579371.3589351](https://doi.org/10.1145/3579371.3589351)) —— MX 的思想前身，首次提出 shared microexponent 概念。

---

**参考文献**

- B. D. Rouhani et al., "Microscaling Data Formats for Deep Learning," arXiv:2310.10537, Oct. 2023. [Online]. Available: [https://arxiv.org/abs/2310.10537](https://arxiv.org/abs/2310.10537)
- Open Compute Project, "OCP Microscaling Formats (MX) Specification, Version 1.0," Sep. 2023. [Online]. Available: [https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- B. D. Rouhani et al., "With Shared Microexponents, A Little Shifting Goes a Long Way," in *Proc. ISCA*, Orlando, FL, USA, Jun. 2023, pp. 1--13. DOI: [10.1145/3579371.3589351](https://doi.org/10.1145/3579371.3589351)
- S. Lee et al., "MX+: Pushing the Limits of Microscaling Formats for Efficient Large Language Model Serving," in *Proc. MICRO*, 2025. DOI: [10.1145/3725843.3756118](https://doi.org/10.1145/3725843.3756118)
