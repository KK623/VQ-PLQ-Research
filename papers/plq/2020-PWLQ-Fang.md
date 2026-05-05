# Post-training Piecewise Linear Quantization for Deep Neural Networks

> **Authors**: Jun Fang, Ali Shafiee, Hamzah Abdel-Aziz, David Thorsley, Georgios Georgiadis, Joseph Hassoun
> **Venue / Year**: ECCV 2020
> **Link**: [arXiv:2002.00104](https://arxiv.org/abs/2002.00104)
> **一句话定位**: PTQ 场景下 piecewise linear 量化的奠基之作——用单一切分点将权重分为两段 affine 映射，在零附近分配更细的量化步长，4-bit 权重下仍能保持接近全精度的准确率。

## 1. 背景与动机

深度神经网络在端侧部署时，量化是降低存储与计算开销的核心手段。传统 uniform affine quantization（即单一段的 scale + zero-point 映射）在 8-bit 时表现良好，但在 4–6 bit 的 low bit-width 下精度急剧下降。

根本原因在于：神经网络权重呈**钟形长尾分布**（bell-shaped and long-tailed）——大量权重集中在零附近，少数 outlier 分布在远端。Uniform quantization 用等间距网格覆盖整个动态范围，导致零附近本应有的精细分辨能力被浪费，而尾部 outlier 又占用了过多量化电平。这一矛盾在 PTQ（post-training quantization）场景下尤为突出，因为 PTQ 不允许通过 retraining 来适应量化后的分布。

PWLQ 的核心动机是：**能否在不改变网络结构、不重新训练的前提下，通过非均匀的量化网格更好地匹配权重的统计特性？**

## 2. 核心思想 (Intuition)

PWLQ 的直觉可概括为"**一段变两段，密疏各不同**"：

1. **单段 affine 太粗**：uniform quantization 用同一条直线映射整个动态范围，步长 $s = m / (2^b - 1)$ 由最大绝对值 $m$ 决定。当 $m$ 被 outlier 拉大时，零附近的有效分辨率急剧下降。
2. **两段 piecewise 更适配**：在零附近（概率密度高）使用更细的步长，在尾部（概率密度低）使用更粗的步长。两段各自有独立的 scale，通过一个 breakpoint $p$ 切分。
3. **PTQ 友好**：breakpoint 和 scales 均可从少量校准数据上直接估计，无需训练。

![PWLQ 量化示意图](figs/2020-PWLQ-Fang/core.svg)

*示意图，非论文原图。上图展示了钟形分布上 uniform affine（蓝色虚线，等间距）与 piecewise linear（绿色实线，零附近更密）的决策边界对比。橙色竖线为 breakpoint $\pm p$。*

## 3. 数学表述

### 符号约定

| 符号 | 含义 |
|------|------|
| $b$ | 总 bit-width |
| $m$ | 张量最大绝对值，量化范围为 $[-m, m]$ |
| $p$ | breakpoint，满足 $0 < p < m/2$ |
| $R_1$ | 中心区域（center），范围 $[-p, p]$ |
| $R_2$ | 尾部区域（tail），范围 $[-m, -p) \cup (p, m]$ |
| $s_1, s_2$ | 两段各自的 scale |
| $C(b)$ | uniform quantization 误差常数，$C(b) = \frac{1}{12(2^b - 1)^2}$ |
| $f(r), F(r)$ | 权重分布的 PDF 与 CDF |

### 量化映射公式

对于对称分布，PWLQ 将 $b$ bit 分为两段，每段各用 $b-1$ bit 的量化电平：

**中心区域 $R_1$（finer granularity）：**

$$
s_1 = \frac{2p}{2^{b-1} - 1}, \quad q = \text{round}\left(\frac{r}{s_1}\right), \quad \hat{r} = s_1 \cdot q
$$

**尾部区域 $R_2$（coarser granularity）：**

$$
s_2 = \frac{m - p}{2^{b-1} - 1}
$$

$$
q = \text{sign}(r) \cdot \left(2^{b-1} + \text{round}\left(\frac{|r| - p}{s_2}\right)\right)
$$

$$
\hat{r} = \text{sign}(q) \cdot \left(p + s_2 \cdot (|q| - 2^{b-1})\right)
$$

### 最优 Breakpoint 的 MSE 优化

对于对称 PDF $f(r)$ 在 $[-m, m]$ 上，PWLQ 的期望平方量化误差为：

$$
E(\varepsilon_{pw}^2; b, m, p) = C(b-1)\left\{(m-p)^2 + m(2p-m)[2F(p)-1]\right\}
$$

最优 breakpoint 通过最小化该误差得到：

$$
p^* = \arg\min_{p \in (0, m/2)} E(\varepsilon_{pw}^2; b, m, p)
$$

对 $p$ 求导并令其为零，得到一阶最优性条件：

$$
2mF(p^*) = 2m - p^* + m(m - 2p^*)f(p^*)
$$

该目标函数关于 $p$ 是**凸的**，因此存在唯一全局最优解 [来源：Fang et al., ECCV 2020, Sec. 3.2]。

### 快速近似公式

为避免迭代优化，论文给出了 Gaussian 与 Laplacian 假设下的闭式近似：

- **Gaussian**：$\displaystyle\frac{p^*}{m} = \ln(0.8614m + 0.6079)$
- **Laplacian**：$\displaystyle\frac{p^*}{m} = 0.8030\sqrt{m} - 0.3167$

实验表明，近似公式与梯度下降优化在 MSE 和模型准确率上几乎无差异 [来源：Fang et al., ECCV 2020, Supp. Table 1]。

### 误差上界

PWLQ 的最优误差严格小于 uniform quantization 的误差：

$$
E(\varepsilon_{pw}^2; b, m, p^*) < \frac{9}{16} \, E(\varepsilon_{uni}^2; b, -m, m)
$$

即理论上至少降低约 44% 的量化误差 [来源：Fang et al., ECCV 2020, Sec. 3.2]。

## 4. 算法步骤 / 伪代码

```
Algorithm 1: PWLQ Post-Training Quantization

Input:
  - 预训练全精度模型
  - 小批量校准数据（calibration set）
  - 目标 bit-width b（通常 4–8）
  - 分布假设：Gaussian 或 Laplacian

Output:
  - 量化后的模型（权重 per-channel PWLQ，激活 per-layer uniform 8-bit）

1: for each weight tensor W do
2:     m <- max(|W|)
3:     // 计算最优 breakpoint
4:     if distribution == "gaussian" then
5:         p <- m * ln(0.8614 * m + 0.6079)
6:     else if distribution == "laplacian" then
7:         p <- m * (0.8030 * sqrt(m) - 0.3167)
8:     else
9:         p <- gradient_descent_optimize(E, b, m)
10:    end if
11:    p <- clamp(p, 0.01*m, 0.49*m)
12:
13:    // 计算两段 scale
14:    levels <- 2^(b-1) - 1
15:    s1 <- p / levels
16:    s2 <- (m - p) / levels
17:
18:    // 逐元素量化
19:    for each w in W do
20:        if |w| <= p then
21:            q <- round(w / s1)   // R1: center
22:        else
23:            q <- sign(w) * (2^(b-1) + round((|w| - p) / s2))  // R2: tail
24:        end if
25:    end for
26:
27:    // Bias Correction（可选，低 bit-width 推荐）
28:    mu_q <- mean(W - dequantize(quantize(W)))
29:    fold bias correction into batch norm or next layer
30: end for
31:
32: // 激活统一用 per-layer 8-bit uniform quantization
33: for each activation tensor do
34:    uniform_quantize_to_8bit()
35: end for
```

**实现细节**：
- 权重采用 **per-channel** PWLQ，激活采用 **per-layer** uniform 8-bit quantization。
- 低 bit-width（4-bit、5-bit）时建议配合 **bias correction**，补偿量化引入的均值漂移。
- 论文推荐仅使用**单一切分点**（one breakpoint），以控制硬件开销。

## 5. 关键创新点

1. **Piecewise Linear 量化框架**：首次将 piecewise affine mapping 系统性地引入 PTQ 场景。不同于此前非均匀量化方法（如 LogQuant、APoT）对网格结构的强约束，PWLQ 的两段 linear 映射保留了硬件友好性（无需 lookup table），同时实现了对 bell-shaped 分布的精细适配。

2. **凸优化保证的最优 breakpoint**：从 MSE 最小化出发，证明了期望误差关于 breakpoint $p$ 的凸性，确保了全局最优解的存在与唯一性。并推导了 Gaussian/Laplacian 假设下的闭式近似，使 PTQ 场景下的 breakpoint 确定变为 $O(1)$ 操作。

3. **Bias Correction + Per-channel 的实用组合**：将 PWLQ 与 per-channel 量化和 bias correction 结合，在 4-bit 权重下仍能将 ResNet-50 的 ImageNet Top-1 精度保持在 74.28%（无 bias correction）和 75.62%（有 bias correction），显著优于 uniform 量化的 65.48% / 72.45%。

## 6. 实验结果概要

实验在 ImageNet ILSVRC 2012（分类）、Pascal VOC（语义分割与目标检测）上进行。权重 per-channel PWLQ，激活 per-layer uniform 8-bit。

### ImageNet 分类（权重量化，激活 8-bit）

| Network | FP32 | Uniform 8-bit | PWLQ 8-bit | Uniform 4-bit | PWLQ 4-bit | Uniform 4+BC | PWLQ 4+BC |
|---------|------|---------------|------------|---------------|------------|--------------|-----------|
| Inception-v3 (77.49) | — | 77.53 | **77.52** | 44.28 | **75.72** | 62.46 | **76.45** |
| ResNet-50 (76.13) | — | 76.10 | **76.10** | 65.48 | **74.28** | 72.45 | **75.62** |
| MobileNet-v2 (71.88) | — | 71.35 | **71.59** | 11.37 | **54.34** | 41.80 | **69.22** |

> 注：数值来自论文 Table 2。BC = Bias Correction。

**关键发现**：
- **6-bit + BC**：PWLQ 在所有网络上达到接近全精度（差距 $< 0.30\%$），无需 retraining。
- **4-bit + BC**：MobileNet-v2 从 uniform 的 41.80% 跃升至 69.22%，提升 **27.42%**；ResNet-50 从 72.45% 提升至 75.62%。
- **8-bit**：PWLQ 与 uniform 基本持平，说明在充足 bit-width 下非均匀优势减弱。

### 语义分割（DeepLab-v3+ / MobileNet-v2, Pascal VOC）

| Method | W/A | mIoU |
|--------|-----|------|
| FP32 | 32/32 | 70.81% |
| Uniform 4/8 | 4/8 | 50.05% (-20.76) |
| **PWLQ 4/8** | 4/8 | **67.66% (-3.15)** |

### 目标检测（SSD-Lite / MobileNet-v2, Pascal VOC）

| Method | W/A | mAP |
|--------|-----|-----|
| FP32 | 32/32 | 68.70% |
| Uniform 4/8 | 4/8 | 64.79% (-3.91) |
| **PWLQ 4/8** | 4/8 | **68.32% (-0.38)** |

### 硬件开销

PWLQ 的硬件代价极低：单一切分点仅需每个 MAC 单元增加 **3 个累加器**（2 段 $\to$ 3 次累加），存储开销仅为每个通道额外保存一个 breakpoint $p$ 和两个 scale [来源：Fang et al., ECCV 2020, Sec. 5.1]。

## 7. 优缺点与局限

| 优点 | 局限 |
|------|------|
| PTQ 场景下 4–6 bit 精度显著优于 uniform quantization | 激活仍用 uniform，未将 PWLQ 优势扩展到激活 |
| 无需改变网络结构，无需 retraining | 多切分点（$\geq 2$）时硬件累加器线性增长 |
| Breakpoint 有闭式近似，校准速度极快 | 对非对称分布（如 ReLU 后的激活）需额外处理 |
| 硬件友好：无 lookup table，计算位宽不变 | 高 bit-width（$\geq 8$）时与 uniform 差距缩小，收益递减 |
| Bias correction 进一步提升低 bit 表现 | 仅验证了 CNN，对 Transformer 的适用性未在原文中讨论 |

## 8. 后续影响

PWLQ 是 piecewise linear 量化方向的奠基工作，后续影响深远：

- **非均匀 PTQ 的基准**：大量后续 PTQ 方法（如 BRECQ、AdaRound 的对比实验）将 PWLQ 作为非均匀量化的标准 baseline。
- **向多段扩展**：论文本身给出了 $n$ 个 breakpoints 的 MSE 公式推广，但出于硬件复杂度考虑推荐单点切分。后续工作如 Learnable Companding Quantization (LCQ) 沿此路线继续探索更灵活的映射函数。
- **Outlier-aware 量化**：PWLQ 的"中心细、尾部粗"思想与后续 outlier-aware 方法（如 OCS、SpQR）在哲学上一致，但 PWLQ 不修改网络结构即可实现类似效果。
- **硬件实现**：PWLQ 的累加器级联结构被后续加速器工作引用，作为支持非均匀量化的低 overhead 方案。

## 9. 参考实现

以下是一个基于 NumPy 的 2-segment PWLQ 参考实现：

```python
import numpy as np

def pwlq_quantize(x, bit_width, m=None, distribution="gaussian"):
    """
    2-segment Piecewise Linear Quantization (PWLQ).

    Parameters
    ----------
    x : np.ndarray
        输入 FP32 张量（权重）。
    bit_width : int
        目标 bit-width b。
    m : float, optional
        量化范围上限（若 None，自动取 max(|x|)）。
    distribution : str
        "gaussian" 或 "laplacian"，决定 breakpoint 近似公式。

    Returns
    -------
    q : np.ndarray
        量化后的整数值。
    metadata : dict
        包含 m, p, s1, s2, levels 的字典，用于反量化。
    """
    if m is None:
        m = float(np.max(np.abs(x)))

    # 1. 计算最优 breakpoint p
    if distribution == "gaussian":
        p = m * np.log(0.8614 * m + 0.6079)
    elif distribution == "laplacian":
        p = m * (0.8030 * np.sqrt(m) - 0.3167)
    else:
        raise ValueError("distribution must be 'gaussian' or 'laplacian'")

    p = np.clip(p, 0.01 * m, 0.49 * m)

    # 2. 计算两段 scale
    levels = (1 << (bit_width - 1)) - 1  # 2^(b-1) - 1
    s1 = p / levels
    s2 = (m - p) / levels

    # 3. 量化
    q = np.zeros_like(x, dtype=np.int32)
    abs_x = np.abs(x)

    # R1: center region [-p, p]
    mask_r1 = abs_x <= p
    q[mask_r1] = np.round(x[mask_r1] / s1).astype(np.int32)

    # R2: tail regions [-m, -p) U (p, m]
    mask_r2 = ~mask_r1
    sign_x = np.sign(x[mask_r2])
    tail_q = np.round((abs_x[mask_r2] - p) / s2).astype(np.int32)
    q[mask_r2] = (sign_x * (levels + 1 + tail_q)).astype(np.int32)

    metadata = {"m": m, "p": p, "s1": s1, "s2": s2, "levels": levels}
    return q, metadata


def pwlq_dequantize(q, metadata):
    """
    PWLQ 反量化。

    Parameters
    ----------
    q : np.ndarray
        量化后的整数值。
    metadata : dict
        pwlq_quantize 返回的元数据。

    Returns
    -------
    x_hat : np.ndarray
        反量化后的 FP32 张量。
    """
    p = metadata["p"]
    s1 = metadata["s1"]
    s2 = metadata["s2"]
    levels = metadata["levels"]

    x_hat = np.zeros_like(q, dtype=np.float32)
    abs_q = np.abs(q)

    # R1: center region
    mask_r1 = abs_q <= levels
    x_hat[mask_r1] = q[mask_r1].astype(np.float32) * s1

    # R2: tail regions
    mask_r2 = ~mask_r1
    sign_q = np.sign(q[mask_r2].astype(np.float32))
    tail_val = (abs_q[mask_r2].astype(np.float32) - levels) * s2
    x_hat[mask_r2] = sign_q * (p + tail_val)

    return x_hat


# 使用示例
if __name__ == "__main__":
    np.random.seed(0)
    w = np.random.normal(loc=0.0, scale=0.5, size=1000).astype(np.float32)
    w = np.clip(w, -3.0, 3.0)

    q, meta = pwlq_quantize(w, bit_width=4, distribution="gaussian")
    w_hat = pwlq_dequantize(q, meta)

    mse = np.mean((w - w_hat) ** 2)
    print(f"PWLQ 4-bit MSE: {mse:.6f}")
    print(f"Breakpoint p = {meta['p']:.4f}, s1 = {meta['s1']:.6f}, s2 = {meta['s2']:.6f}")
```

## 10. 延伸阅读

- **主文档对应卷次**：本项目 `papers/plq/` 目录下的 PLQ 方法综述。
- **Theory 相关章节**：
  - [`../../theory/rate-distortion.md`](../../theory/rate-distortion.md) —— Bennett's integral 与最优 point density $\lambda^* \propto p^{1/3}$ 从理论上解释了为何非均匀量化在 bell-shaped 分布上优于 uniform quantization。
- **Context 相关**：
  - [`../../context/ptq-vs-qat.md`](../../context/ptq-vs-qat.md) —— PWLQ 是典型的 PTQ 方法，无需 retraining。
  - [`../../context/outlier-aware-quant.md`](../../context/outlier-aware-quant.md) —— heavy-tailed 分布是 PWLQ 采用 piecewise 结构的核心动机。
- **同期 / 前作 / 后作**：
  - [`1957-LloydMax.md`](./1957-LloydMax.md) —— Lloyd-Max 最优标量量化理论，PWLQ 的 MSE 最小化是其思想在分段 affine 约束下的具体实现。
  - [`2019-APoT-Li.md`](./2019-APoT-Li.md) —— APoT 通过加性 power-of-2 组合实现非均匀网格，是 PWLQ 之前另一条非均匀量化路线；PWLQ 解除了 PoT 结构约束，更灵活。

---

**参考文献**

- J. Fang et al., "Post-training piecewise linear quantization for deep neural networks," in *Computer Vision -- ECCV 2020: 16th European Conference, Glasgow, UK, August 23--28, 2020, Proceedings, Part II*, vol. 12347 of *LNCS*. Springer, 2020, pp. 69--86. arXiv: [2002.00104](https://arxiv.org/abs/2002.00104)
