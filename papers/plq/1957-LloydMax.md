# Lloyd-Max Quantization / Least Squares Quantization in PCM

> **Authors**: Stuart P. Lloyd; Joel Max
> **Venue / Year**: Bell Labs Technical Report (1957); *IRE Transactions on Information Theory* 6(1):7-12 (1960)
> **Link**: Lloyd (1982 repub.) DOI: [10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489); Max DOI: [10.1109/TIT.1960.1057548](https://doi.org/10.1109/TIT.1960.1057548)
> **一句话定位**: 标量非均匀量化的理论原点——通过交替迭代优化判决边界与重建电平，为所有后续非均匀量化（包括 PLQ）奠定了数学基础。

## 1. 背景与动机

在 1950 年代的脉冲编码调制（PCM）系统中，模拟信号需要被转换为离散数字码流。当时的 quantizer 大多采用**均匀量化**（uniform quantization）：无论信号幅值大小，所有量化区间宽度相同。然而，语音和通信信号的幅度分布通常集中在零附近（近似 Gaussian 或 Laplacian），均匀量化在信号出现概率高的区域浪费了精度，而在概率低的尾部又过度分配了码点。

Lloyd 和 Max 分别独立地提出了同一个核心问题：**给定信源的概率分布和固定数量的量化电平，如何设计 quantizer 使得平均失真最小？** 两人从不同的路径得到了同一组最优性条件，构成了今天所称的 **Lloyd-Max algorithm**。

## 2. 核心思想 (Intuition)

Lloyd-Max 算法的直觉非常清晰：一个最优的 scalar quantizer 必须同时满足两个互相耦合的条件——

1. **每个重建电平必须是其对应区间的概率质心**（centroid）。如果重建电平偏离质心，该区间的均方误差就会增大。
2. **每个判决边界必须位于相邻两个重建电平的中点**。这样每个输入值都会被映射到距离它最近的重建电平，即 squared-error 意义下的 Voronoi 划分。

这两个条件互相依赖：知道边界才能算质心，知道质心才能算边界。因此算法采用**交替迭代**的方式求解——先固定其中一个，优化另一个，再交换角色，直到收敛。

对于 Gaussian 这类对称分布，最优 quantizer 也是对称的：零附近的区间更窄（finer quantization），尾部的区间更宽（coarser quantization），因为概率质量集中在均值附近。

![Lloyd-Max 量化示意图](figs/1957-LloydMax/core.svg)

*示意图，非论文原图。图中展示了 Gaussian 概率密度曲线上的非均匀量化：零附近的 decision boundary 更密集（finer），尾部更稀疏（coarser），reconstruction level（橙色圆点）位于各区间质心。*

## 3. 数学表述

### 符号约定

| 符号 | 含义 |
|------|------|
| $M$ | 量化电平数（reconstruction levels 的数量） |
| $\{b_0, b_1, \ldots, b_M\}$ | decision boundaries（判决边界），$b_0 = -\infty$, $b_M = +\infty$ |
| $\{y_1, y_2, \ldots, y_M\}$ | reconstruction levels（重建电平） |
| $f_X(x)$ | 信源随机变量 $X$ 的概率密度函数 |
| $D$ | 平均失真（distortion），通常取 MSE |

### 目标函数

Quantizer 的目标是最小化均方误差：

$$
D = \mathbb{E}\left[ (X - Q(X))^2 \right] = \sum_{i=1}^{M} \int_{b_{i-1}}^{b_i} (x - y_i)^2 \, f_X(x) \, dx
$$

### 关键推导：最优性条件

对 $D$ 分别关于 $b_i$ 和 $y_i$ 求偏导并令其为零，得到两组**必要条件**：

#### 条件一：Nearest-Neighbor Condition（边界条件）

$$
b_i = \frac{y_i + y_{i+1}}{2}, \quad i = 1, 2, \ldots, M-1
$$

**含义**：每个判决边界是相邻两个 reconstruction levels 的中点。这保证了每个输入值被量化到距离最近的 reconstruction level。

#### 条件二：Centroid Condition（质心条件）

$$
y_i = \mathbb{E}[X \mid X \in [b_{i-1}, b_i]] = \frac{\displaystyle\int_{b_{i-1}}^{b_i} x \, f_X(x) \, dx}{\displaystyle\int_{b_{i-1}}^{b_i} f_X(x) \, dx}
$$

**含义**：每个 reconstruction level 必须等于其对应 quantization cell 内信源分布的条件期望（概率质心）。当边界固定时，质心位置使该 cell 内的 MSE 最小。

对于标准正态分布 $X \sim \mathcal{N}(0, 1)$，质心条件有闭式表达：

$$
y_i = \frac{\phi(b_{i-1}) - \phi(b_i)}{\Phi(b_i) - \Phi(b_{i-1})}
$$

其中 $\phi(\cdot)$ 和 $\Phi(\cdot)$ 分别为标准正态的 PDF 和 CDF。此式利用了恒等式 $\int_a^b x\phi(x)\,dx = \phi(a) - \phi(b)$。

## 4. 算法步骤 / 伪代码

```
输入: 量化电平数 M，信源 PDF f_X(x)
输出: 最优 decision boundaries {b_i} 和 reconstruction levels {y_i}

1. 初始化 reconstruction levels {y_1, ..., y_M}
   （例如均匀分布在信源取值范围内）

2. 重复直到收敛:
   a. 边界更新 (Nearest-Neighbor Condition):
      b_i = (y_i + y_{i+1}) / 2,   i = 1, ..., M-1
      b_0 = -∞,  b_M = +∞

   b. 质心更新 (Centroid Condition):
      y_i = ∫_{b_{i-1}}^{b_i} x·f_X(x)dx / ∫_{b_{i-1}}^{b_i} f_X(x)dx,
      i = 1, ..., M

3. 返回 {b_i} 和 {y_i}
```

**收敛性**：每一步迭代都不增加总 distortion，因此算法保证收敛到局部最优。对于 log-concave 分布（如 Gaussian、Laplacian），最优 quantizer 是唯一的，Lloyd-Max 算法收敛到**全局最优**。

## 5. 关键创新点

1. **非均匀量化的系统理论**：首次从数学上严格证明了最优 scalar quantizer 必须满足 centroid + midpoint 两组条件，将量化设计从工程经验提升为优化理论。

2. **交替迭代求解框架**：提出的"固定一类变量、优化另一类变量"的交替优化策略，成为后续大量算法（包括 LBG vector quantization、k-means）的模板。

3. **与信源统计特性匹配**：明确揭示了最优 quantizer 的结构与信源 PDF 的关系——概率密度高的区域分配更细的量化区间，直接启发了自适应量化和熵编码量化。

## 6. 实验结果概要

Max (1960) 在论文中给出了 Gaussian 和 Laplacian 分布下不同 $M$（2, 4, 8, 16 等）的数值解表格。核心发现包括：

- **Gaussian 信源**：reconstruction levels 不是均匀分布的。以 $M=8$ 为例，零附近的区间宽度约为尾部的 $1/3$ 到 $1/4$。
- **SNR 增益**：与相同 $M$ 的 uniform quantizer 相比，Lloyd-Max quantizer 在高斯信源上的 SNR 提升约为 1-3 dB（取决于 $M$）。
- **Laplacian 信源**：由于 Laplacian 的尾部更重，非均匀量化的优势比 Gaussian 更明显。

## 7. 优缺点与局限

| 优点 | 局限 |
|------|------|
| 数学严谨，有明确的最优性条件 | 需要已知信源 PDF，实际中往往只能估计 |
| 对 log-concave 分布保证全局最优 | 仅适用于 scalar quantization；高维扩展需要 VQ 方法 |
| 算法简单，易于实现 | 对非 log-concave 分布可能收敛到局部最优 |
| 是后续所有非均匀量化的理论基准 | 高 rate 下与 uniform quantizer + 熵编码的差距缩小 |

## 8. 后续影响

Lloyd-Max 算法的影响远超 scalar quantization 本身：

- **k-means 聚类**：Lloyd 的迭代框架与 1967 年 MacQueen 提出的 k-means 算法在数学上等价（一维情形下的 empirical version）。
- **Vector Quantization**：Linde-Buzo-Gray (LBG, 1980) 将 Lloyd 的迭代框架推广到高维，成为 VQ 的标准训练算法。
- **神经网络量化**：现代 LLM 量化中的 non-uniform clipping、learned codebook 等方法本质上都是在高维或参数化空间中重新实现 Lloyd-Max 思想。
- **Rate-Distortion 理论**：Lloyd-Max 的最优性条件是理解 rate-distortion 函数 $R(D)$ 在有限字母表约束下的具体实现形式。

**历史注记**：Lloyd 的原始论文写于 1957 年的 Bell Labs 内部技术备忘录，未公开发表，仅在研究圈内小范围流传。Max 于 1960 年独立推导出几乎相同的条件并发表。直到 1982 年，Lloyd 的论文才在 *IEEE Transactions on Information Theory* 上正式刊出。因此学术界长期将此方法称为 "Max-Lloyd" 或 "Lloyd-Max"，以反映这段独立发现的历史。

## 9. 参考实现 (可选)

以下是一个基于 NumPy 的 Lloyd-Max 算法参考实现（Gaussian 信源）：

```python
import numpy as np
from scipy.stats import norm

def lloyd_max(M, tol=1e-6, max_iter=1000):
    """Lloyd-Max quantizer for standard normal N(0,1)."""
    # 初始化：均匀分布的 reconstruction levels
    y = np.linspace(-3, 3, M)
    for _ in range(max_iter):
        # Step 1: 更新边界（中点条件）
        b = np.concatenate([[-np.inf], (y[:-1] + y[1:]) / 2, [np.inf]])
        # Step 2: 更新质心
        y_new = np.array([
            (norm.pdf(b[i]) - norm.pdf(b[i+1])) /
            (norm.cdf(b[i+1]) - norm.cdf(b[i]))
            for i in range(M)
        ])
        if np.max(np.abs(y_new - y)) < tol:
            break
        y = y_new
    return b, y
```

## 10. 延伸阅读

- **Rate-Distortion 理论**：Lloyd-Max 最优性条件是 rate-distortion 理论在有限重建电平约束下的具体实现。详见 [`../../theory/rate-distortion.md`](../../theory/rate-distortion.md)。
- **高维量化理论**：当标量量化扩展到高维时，lattice quantization 提供了另一种最优性路径。详见 [`../../theory/lattice-and-high-dim.md`](../../theory/lattice-and-high-dim.md)。
- **对数量化**：[`2016-LogQuant-Miyashita.md`](2016-LogQuant-Miyashita.md) 将非均匀量化的思想扩展到对数域，用更少的参数实现类似 Lloyd-Max 的非均匀间距。
- **分段线性量化 (PLQ)**：[`2020-PWLQ-Fang.md`](2020-PWLQ-Fang.md) 将 Lloyd-Max 的非均匀区间思想推广到分段线性映射，在硬件效率与量化精度之间取得平衡。
- **浮点格式作为非均匀量化器**：IEEE 754 浮点数的尾数+指数结构本质上是一种非均匀 quantizer。详见 [`../../context/mixed-precision-and-fp.md`](../../context/mixed-precision-and-fp.md)。

---

**参考文献**

- S. P. Lloyd, "Least squares quantization in PCM," *IEEE Transactions on Information Theory*, vol. 28, no. 2, pp. 129-137, Mar. 1982. (Original Bell Labs technical report, Sept. 1957) DOI: [10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)
- J. Max, "Quantizing for minimum distortion," *IRE Transactions on Information Theory*, vol. 6, no. 1, pp. 7-12, Mar. 1960. DOI: [10.1109/TIT.1960.1057548](https://doi.org/10.1109/TIT.1960.1057548)
- A. Gersho and R. M. Gray, *Vector Quantization and Signal Compression*. Springer, 1992. (Ch. 5-6)
- R. M. Gray and D. L. Neuhoff, "Quantization," *IEEE Transactions on Information Theory*, vol. 44, no. 6, pp. 2325-2383, Oct. 1998.
