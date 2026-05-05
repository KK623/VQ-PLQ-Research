# Additive Powers-of-Two Quantization: An Efficient Non-uniform Discretization for Neural Networks

> **Authors**: Yuhang Li, Xin Dong, Wei Wang
> **Venue / Year**: ICLR 2020
> **Link**: [arXiv:1909.13144](https://arxiv.org/abs/1909.13144) / [OpenReview](https://openreview.net/forum?id=BkgXT24tDS)
> **一句话定位**: 将单一 power-of-2 扩展为多个 power-of-2 的加性组合，在保持硬件 bit-shift 友好性的同时实现非均匀量化，是 INQ 向 general piecewise 量化过渡的关键桥梁。

## 1. 背景与动机

神经网络权重的分布通常呈**钟形长尾**（bell-shaped and long-tailed）：大量权重集中在零附近，少数 outlier 分布在远端。Uniform quantization 用等间距网格覆盖整个动态范围，导致零附近的量化步长过粗，而 outlier 区域又浪费了大量量化电平。这一矛盾在 low bit-width（2–4 bit）下尤为突出。

Power-of-2（PoT）量化（如 INQ）通过将权重约束到 $\{\pm 2^k\}$ 网格，使乘法退化为 bit-shift，硬件成本极低。但单一 PoT 网格过于稀疏：相邻可表示值之间的比值恒为 2，在 $[2^{-1}, 2^0]$ 等关键区间内仅有寥寥数个电平，表达能力严重不足。

APoT 的核心动机是：**能否在保持 PoT 硬件优势的前提下，通过加性组合增加网格密度，从而更好地匹配权重分布？**

## 2. 核心思想 (Intuition)

APoT 的直觉可概括为"**多个稀疏网格的叠加产生致密网格**"：

1. **单一 PoT 太稀疏**：INQ 的每个权重只能是 $0$ 或单个 $\pm 2^k$，可表示值呈几何级数分布，相邻间隔巨大。
2. **加性组合填隙**：若允许每个权重表示为多个 PoT 项之和（如 $2^{-1} + 2^{-3}$），则新的可表示值出现在原有网格的间隙中，密度显著提升。
3. **硬件仍友好**：每个 PoT 项对应一次 bit-shift，几项之和仅需几次 shift-and-add，远快于通用乘法器。

![APoT 量化网格示意图](figs/2019-APoT-Li/core.svg)

*示意图，非论文原图。上图：INQ 单一 power-of-2 网格（稀疏）；中图：APoT 2 项加性组合（密度提升）；下图：APoT 输出非均匀量化网格。*

## 3. 数学表述

### 符号约定

| 符号 | 含义 |
|------|------|
|$b$|总 bit-width |
|$k$|每个 additive term 的 bit-width |
|$n$|additive term 的数量，满足 $b = kn$ |
|$\alpha$|clipping threshold（最大量化电平） |
|$\gamma$|缩放系数，确保最大电平恰好等于 $\alpha$ |
|$Q^a(\alpha, kn)$|APoT 量化电平集合 |
|$\Pi_{Q}(\cdot)$|到量化集合 $Q$ 的投影算子 |
|$\hat{W}$|量化后的权重 |

### 量化电平集合

APoT 的所有量化电平均由 $n$ 个 PoT 项加性组合而成：

$$Q^a(\alpha, kn) = \gamma \times \left\{ \sum_{i=0}^{n-1} p_i \right\}$$

其中每一项 $p_i$ 取自一个独立的 PoT 子网格：

$$p_i \in \left\{ 0, \frac{1}{2^i}, \frac{1}{2^{i+n}}, \frac{1}{2^{i+2n}}, \ldots, \frac{1}{2^{i+(2^k-2)n}} \right\}$$

缩放系数 $\gamma$ 的选取使得 $\max(Q^a) = \alpha$。

### 具体示例：4-bit APoT ($k=2, n=2$)

- $p_0 \in \{0, 2^0, 2^{-2}, 2^{-4}\} = \{0, 1, 0.25, 0.0625\}$
- $p_1 \in \{0, 2^{-1}, 2^{-3}, 2^{-5}\} = \{0, 0.5, 0.125, 0.03125\}$

两项之和（未缩放前）产生 16 个不同电平，例如：

$$0,\; 0.03125,\; 0.0625,\; 0.09375,\; 0.125,\; 0.15625,\; 0.1875,\; 0.25,\; \ldots,\; 1.53125$$

经 $\gamma$ 缩放后映射到 $[-\alpha, \alpha]$ 区间。这些电平在零附近密集、向两端稀疏，恰好匹配神经网络权重的分布特征。

### Reparameterized Clipping Function (RCF)

优化 clipping threshold $\alpha$ 时，传统 Straight-Through Estimator (STE) 在 $|W| \leq \alpha$ 区域内对 $\alpha$ 的梯度为 0，导致阈值学习困难。RCF 通过重参数化解决这一问题：

$$\hat{W} = \alpha \cdot \Pi_{Q(1,b)}\left[\frac{W}{\alpha}, 1\right]$$

即先将权重缩放到 $[-1, 1]$，执行量化投影，再缩放回原区间。此时 $\alpha$ 的梯度为：

$$\frac{\partial \hat{W}}{\partial \alpha} = \begin{cases} \text{sign}(W) & \text{if } |W| > \alpha \\ \Pi_{Q(1,b)}\left(\frac{W}{\alpha}\right) - \frac{W}{\alpha} & \text{if } |W| \leq \alpha \end{cases}$$

关键改进：被 clip 到边界内的权重现在也对 $\alpha$ 产生非零梯度，使阈值优化更加稳定。

### 前向传播完整公式

结合 Weight Normalization（WN）与 RCF，APoT 量化层的前向过程为：

1. 权重归一化：$\tilde{W} = \text{WN}(W)$
2. 权重量化：$\hat{W} = \alpha_W \cdot \Pi_{Q^a(1,b)}\left[\frac{\tilde{W}}{\alpha_W}, 1\right]$
3. 激活均匀量化：$\hat{X} = \alpha_X \cdot \Pi_{Q^u(1,b)}\left[\frac{X}{\alpha_X}, 1\right]$
4. 卷积计算：$Y = \text{Conv}(\hat{W}, \hat{X})$

其中 $Q^u$ 表示 uniform quantization 电平集合。

## 4. 算法步骤 / 伪代码

```
Algorithm 1: APoT Quantization-Aware Training

Input:
  - 训练数据与标签 (X, Y)
  - 预训练全精度模型
  - 目标 bit-width b，分解参数 (k, n) 满足 b = kn
  - 初始 clipping thresholds {α_W, α_X}

Output:
  - APoT 量化模型

1: 构造 APoT 电平集合 Q^a(1, kn)  // 按公式预计算所有 2^b 个电平
2: 对每层权重应用 Weight Normalization
3: for each training iteration do
4:     // 前向传播
5:     for each layer l do
6:         W̃_l ← WN(W_l)
7:         Ŵ_l ← α_W · Π_Q^a[W̃_l / α_W, 1]   // APoT 量化权重
8:         X̂_l ← α_X · Π_Q^u[X_l / α_X, 1]   // Uniform 量化激活
9:         Y_l ← Conv(Ŵ_l, X̂_l)
10:    end for
11:    计算损失 L = Loss(Y_out, Y)
12:
13:    // 反向传播
14:    计算 ∂L/∂Ŵ, ∂L/∂X̂
15:    通过 STE 回传梯度到 W, X
16:    按 RCF 公式更新 α_W, α_X
17: end for
18: return 量化模型
```

**训练细节**：
- 权重与激活均量化，但权重用 APoT、激活用 uniform（因激活分布较规则）。
- 所有量化操作在 forward 中执行，backward 使用 STE 绕过不可导的投影算子。
- $\alpha_W, \alpha_X$ 作为可学习参数与网络权重联合优化。

## 5. 关键创新点

1. **Additive Powers-of-Two 量化网格**：首次系统地将单一 PoT 扩展为多个 PoT 项的加性组合。该网格兼具非均匀分布（匹配权重统计特性）与硬件友好性（乘法退化为 shift-and-add），是连接 INQ（纯 PoT）与 PWLQ（general piecewise）的关键中间形态。

2. **Reparameterized Clipping Function (RCF)**：通过将 clipping 操作重参数化为缩放-量化-反缩放三步，解决了非均匀量化中 clipping threshold 梯度消失的问题。RCF 使被 clip 到边界内的权重也能贡献梯度，显著提升了低 bit-width 下的训练稳定性。

3. **Weight Normalization + APoT 联合训练**：在量化前对权重做归一化，使各层分布趋于一致，从而可用统一的 $\alpha$ 策略处理不同层。这一预处理与 APoT 的非均匀网格形成互补：WN 负责"对齐分布"，APoT 负责"精细离散化"。

## 6. 实验结果概要

实验在 ImageNet ILSVRC 2012 上进行，使用 PyTorch 框架。主要结果如下：

### ImageNet 分类（ResNet 系列）

| Model | Bit-width (W/A) | Top-1 Accuracy | Top-5 Accuracy | vs. FP32 |
|-------|-----------------|----------------|----------------|----------|
| ResNet-34 FP32 | 32/32 | 73.3% | 91.4% | — |
| **ResNet-34 APoT** | **3/3** | **~73.0%** | **~91.2%** | **-0.3% / -0.2%** |
| ResNet-50 FP32 | 32/32 | 76.8% | 93.2% | — |
| **ResNet-50 APoT** | **4/4** | **76.6%** | **93.1%** | **-0.2% / -0.1%** |

> 注：ResNet-34 3-bit 结果来自论文 Table 1；ResNet-50 4-bit 结果来自论文 Table 2。具体数值以原始论文为准。

### 与同期方法对比（ResNet-50, W4/A4）

| Method | Top-1 Accuracy |
|--------|---------------|
| LQ-Nets | 75.1% |
| PACT | 76.5% |
| **APoT** | **76.6%** |
| LSQ | 76.7% |

APoT 在精度上与 LSQ 等 SOTA 方法持平，但具备后者所没有的硬件 shift-add 优势。

### 硬件效率

- **计算成本**：相比 uniform quantization 降低 **22%** [来源：Li et al., ICLR 2020]。
- **乘法加速**：APoT 乘法可实现约 **2× speed-up**（通过 bit-shift 替代通用乘法器）[来源：Li et al., ICLR 2020]。

## 7. 优缺点与局限

**优点**：
- 4-bit 下精度几乎无损（ResNet-50 仅降 0.2%），在低 bit-width 量化中表现优异。
- 非均匀网格天然匹配权重分布，零附近量化更精细。
- 硬件极度友好：所有乘法退化为 shift-and-add，适合 FPGA/ASIC 部署。
- RCF 与 WN 的组合使 QAT 训练稳定，无需复杂的渐进式 schedule。

**局限**：
- **激活仍用 uniform**：论文中激活值采用 uniform quantization，未将 APoT 的非均匀优势扩展到激活，存在精度提升空间。
- **网格结构固定**：APoT 的加性结构虽比单一 PoT 灵活，但仍受限于 $p_i$ 的特定指数序列，无法像 PWLQ 那样自由调整分段形状。
- **高 bit-width 收益递减**：当 $b \geq 6$ 时，APoT 与 uniform quantization 的精度差距缩小，而 shift-add 的硬件优势也被更复杂的加法链部分抵消。
- **分解参数 $(k, n)$ 需手动选择**：不同网络架构对 $(k, n)$ 的敏感度不同，缺乏自动化的最优分解策略。

## 8. 后续影响

APoT 是 power-of-2 量化向 general non-uniform 演进的重要节点：

- **PWLQ (Fang et al., 2020)**：将 APoT 的特定加性网格进一步泛化为 general piecewise linear mapping，保留了非均匀优势但解除了 PoT 结构约束。APoT 可视为 PWLQ 的一个特例（grid 由 PoT 和定义）。
- **LCQ (Learnable Companding Quantization, 2021)**：沿 APoT 的非均匀路线，引入可学习的 companding 函数，在相同 bit-width 下取得相近精度。
- **FP-XINT 等后续工作**：将 APoT 的 shift-add 思想扩展到更一般的级数基函数表示。
- **硬件实现**：APoT 的 shift-add 乘法被多家 FPGA 加速器工作直接采用，作为降低乘法器开销的标准方案之一。

## 9. 参考实现

- **官方 PyTorch 实现**：[yhhhli/APoT_Quantization](https://github.com/yhhhli/APoT_Quantization)

## 10. 延伸阅读

- **主文档对应卷次**：本项目 `papers/plq/` 目录下的 PLQ 方法综述。
- **Theory 相关章节**：
  - [`../../theory/rate-distortion.md`](../../theory/rate-distortion.md) —— Bennett's integral 与最优 point density $\lambda^* \propto p^{1/3}$ 解释了为何非均匀网格（如 APoT）在匹配 bell-shaped 分布时优于 uniform quantization。
- **Hardware 视角**：
  - [`../../context/hardware-cost.md`](../../context/hardware-cost.md) —— APoT 的 shift-add 操作在硬件成本上远低于标准整数乘法，与 INQ 共享相同的 bit-shift 优势。
- **同期 / 前作 / 后作**：
  - [`2017-INQ.md`](./2017-INQ.md) —— INQ 是 APoT 的直接前驱，采用单一 power-of-2 网格；APoT 将其扩展为加性组合。
  - [`2020-PWLQ-Fang.md`](./2020-PWLQ-Fang.md) —— PWLQ 将 APoT 的特定加性网格泛化为 general piecewise linear mapping，是 APoT 的自然后作。
