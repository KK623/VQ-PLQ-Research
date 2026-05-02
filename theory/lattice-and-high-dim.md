# Lattice Quantization 与高维几何

## 1. 直觉与问题陈述

### 1.1 什么是 Lattice？

**Lattice**（格点）是欧几里得空间 $\mathbb{R}^n$ 中一种高度规则的点集结构。最直观的例子是整数网格 $\mathbb{Z}^n$：在二维平面上，它就是横平竖直排列的无穷多个格点；在三维空间中，它对应于简单立方晶格。数学上，一个 lattice 是 $\mathbb{R}^n$ 的一个**离散子群**，且作为拓扑群与 $\mathbb{Z}^n$ 同构。

更形式化地说，给定一个满秩的 $n \times n$ **生成矩阵**（generator matrix）$G$，lattice $\Lambda$ 定义为：

$$\Lambda = \{ G \cdot z : z \in \mathbb{Z}^n \}$$

这意味着 lattice 中的每个点都是生成矩阵列向量的整数线性组合。不同的生成矩阵可以描述同一个 lattice（只要它们之间相差一个幺模整数矩阵），因此 lattice 的本质是其几何结构，而非特定的生成矩阵。

### 1.2 为什么 Lattice 对 Quantization 重要？

Quantization 的本质是**用离散的点来近似连续的空间**。一个自然的想法是：如果这些离散点排列得足够"聪明"，就能用最少的点覆盖最大的空间，同时保证每个空间区域到最近点的距离尽可能小。

Lattice 恰好提供了这种"聪明"的排列方式：

1. **周期性**（periodicity）：Lattice 的局部结构在所有位置都相同，这使得分析和实现都大大简化。
2. **空间填充性**（space-filling）：Lattice 的 Voronoi cell 可以无重叠、无缝隙地铺满整个 $\mathbb{R}^n$。
3. **对称性**（symmetry）：高对称性的 lattice（如 $E_8$）具有大量等距自同构，可以设计出极高效的 nearest-neighbor 解码算法。

在通信理论中，lattice 同时扮演着两个互补的角色：
- **信源编码**（source coding / quantization）：作为 quantizer 的 codebook，最小化 reconstruction error。
- **信道编码**（channel coding）：作为 signal constellation，最大化码字间的最小距离以抵抗噪声。

这两个目标分别对应于 lattice 的 **covering** 性质和 **packing** 性质——我们将在下一节详细讨论。

### 1.3 高维悖论：球体填充问题

高维空间有着许多反直觉的几何性质，其中最著名的是**球体填充问题**（sphere packing problem）。

考虑 $n$ 维单位球 $B_n(r) = \{ x \in \mathbb{R}^n : \|x\|_2 \leq r \}$ 的体积：

$$V_n(r) = \frac{\pi^{n/2}}{\Gamma(n/2 + 1)} r^n$$

随着维度 $n$ 增加，单位球的体积先增大（$n=5$ 时达到峰值），然后迅速衰减到零。更惊人的是，在极高维度下，单位球体积相对于其外接立方体 $[-1,1]^n$（体积为 $2^n$）的比例趋于零。这意味着高维空间中的"体积"高度集中在立方体的角落，而非中心。

**对 Quantization 的启示**：如果我们用立方体 cell（即 $Z^n$ lattice）来量化高维空间，每个 cell 的体积很大，但内切球的体积却很小。大量的空间区域位于球体之外——这些区域的量化误差会非常大。因此，在高维空间中，立方体 grid 是一种非常劣质的 quantizer。

Lattice 的价值恰恰在于：某些特殊 lattice（如 $E_8$、Leech lattice）的 Voronoi cell 形状远比立方体更接近球体，从而在高维空间中仍能保持合理的量化性能。

### 1.4 直观例子：二维 Honeycomb

在二维平面上，最直观的 lattice 比较发生在**正方形 grid**（$Z^2$）和**六边形 honeycomb**（$A_2$ lattice）之间。

- **$Z^2$（正方形 grid）**：每个 Voronoi cell 是正方形。内切圆半径为 $1/2$，外接圆半径为 $\sqrt{2}/2$。正方形与圆之间的"角落"区域造成了额外的量化误差。
- **$A_2$（六边形 lattice）**：每个 Voronoi cell 是正六边形。六边形比正方形更接近圆形——它有更小的外接圆/内切圆比值，更少的"角落"区域。

定量来看，$A_2$ 的 normalized second moment $G(A_2) \approx 0.0802$，而 $Z^2$ 的 $G(Z^2) = 1/12 \approx 0.0833$。这意味着在相同 cell 体积下，六边形 lattice 的均方量化误差比正方形 grid 低约 3.7%。虽然这个差距看起来不大，但随着维度增加，最优 lattice 与平凡 grid 之间的差距急剧扩大。

---

## 2. 经典结果

### 2.1 Lattice 的正式定义

**定义（Lattice）**：设 $G \in \mathbb{R}^{n \times n}$ 为一个满秩矩阵。由 $G$ 生成的 lattice $\Lambda$ 定义为：

$$\Lambda = \{ G z : z \in \mathbb{Z}^n \}$$

$G$ 称为 $\Lambda$ 的**生成矩阵**（generator matrix）。$\Lambda$ 的**基本平行体**（fundamental parallelepiped）为：

$$\mathcal{P}(G) = \{ G x : x \in [0,1)^n \}$$

其体积 $\det(\Lambda) = |\det(G)|$ 称为 $\Lambda$ 的**协体积**（covolume），表示每个 lattice point "拥有"的空间体积。

### 2.2 Voronoi Cell

**定义（Voronoi Cell）**：Lattice $\Lambda$ 在原点处的 **Voronoi cell** 定义为：

$$\mathcal{V}(\Lambda) = \{ x \in \mathbb{R}^n : \|x\|_2 \leq \|x - \lambda\|_2, \; \forall \lambda \in \Lambda, \lambda \neq 0 \}$$

即所有到原点比到任何其他 lattice point 更近的点的集合。

**关键性质**：
- $\mathcal{V}(\Lambda)$ 是一个中心对称的凸多面体（convex polytope）。
- 所有平移副本 $\{ \mathcal{V}(\Lambda) + \lambda : \lambda \in \Lambda \}$ 无重叠地铺满（tile）整个 $\mathbb{R}^n$。
- $\text{Vol}(\mathcal{V}(\Lambda)) = \det(\Lambda)$。
- Voronoi cell 的边界由一族超平面决定：对于每个非零 $\lambda \in \Lambda$，垂直平分 $\lambda$ 和原点的超平面 $H_\lambda = \{ x : x \cdot \lambda = \|\lambda\|^2 / 2 \}$ 可能是 Voronoi cell 的一个面（facet）。

### 2.3 Packing Density

**定义（Packing Density）**：设 $r$ 为以 lattice points 为中心的非重叠球体的最大半径（即 $r = \frac{1}{2} \min_{\lambda \neq 0} \|\lambda\|_2$，称为 **packing radius**）。**Packing density** $\Delta(\Lambda)$ 定义为这些球体所占空间的比例：

$$\Delta(\Lambda) = \frac{V_n(r)}{\det(\Lambda)}$$

其中 $V_n(r)$ 是 $n$ 维半径为 $r$ 的球的体积。

**意义**：Packing density 衡量 lattice 作为**信道编码**（channel code）的效率。$\Delta$ 越高，意味着在相同最小距离下，码字可以更密集地排列，从而在给定信噪比下支持更高的传输速率。

**对于 $Z^n$**：
- 最近非零点的距离为 1，因此 packing radius $r = 1/2$。
- $\Delta(Z^n) = V_n(1/2) = \frac{\pi^{n/2}}{2^n \, \Gamma(n/2 + 1)}$。
- 随着 $n$ 增加，$\Delta(Z^n)$ 迅速衰减到零。

### 2.4 Covering Density

**定义（Covering Radius 与 Covering Density）**：**Covering radius** $R$ 是最小的半径，使得以所有 lattice points 为中心、半径为 $R$ 的球覆盖整个 $\mathbb{R}^n$：

$$R = \max_{x \in \mathcal{V}(\Lambda)} \|x\|_2$$

即 Voronoi cell 中离原点最远的点的距离。**Covering density**（也称 covering thickness）$\Theta(\Lambda)$ 定义为：

$$\Theta(\Lambda) = \frac{V_n(R)}{\det(\Lambda)}$$

**意义**：Covering density 衡量 lattice 作为**信源编码**（source code / quantizer）的 worst-case 性能。$\Theta$ 越低，意味着空间中的任意点到最近 lattice point 的最大距离越小，从而最大量化误差越小。

注意：$\Theta \geq 1$ 恒成立（因为 Voronoi cell 包含于半径为 $R$ 的球，而球的体积不小于 cell 体积当且仅当 cell 本身就是球——这在 lattice 中不可能）。

### 2.5 Normalized Second Moment

对于 quantization，最重要的指标是 **normalized second moment**（NSM），它直接衡量了 lattice quantizer 的 average-case MSE 性能。

**定义（Normalized Second Moment）**：设 $X$ 在 Voronoi cell $\mathcal{V}(\Lambda)$ 上均匀分布。Lattice $\Lambda$ 的 normalized second moment 定义为：

$$G(\Lambda) = \frac{1}{n} \cdot \frac{\mathbb{E}[\|X - Q(X)\|^2]}{\det(\Lambda)^{2/n}}$$

其中 $Q(X)$ 将 $X$ 量化到最近的 lattice point（即原点，因为 $X \in \mathcal{V}(\Lambda)$）。由于 $Q(X) = 0$ 对 $X \in \mathcal{V}(\Lambda)$ 成立，上式简化为：

$$G(\Lambda) = \frac{1}{n} \cdot \frac{\int_{\mathcal{V}(\Lambda)} \|x\|^2 \, dx}{\det(\Lambda)^{1 + 2/n}}$$

**意义**：$G(\Lambda)$ 表示**单位体积下每维的均方量化误差**。它消除了 lattice 尺度（scaling）的影响——将 lattice 放大 $c$ 倍，cell 体积变为 $c^n$ 倍，MSE 变为 $c^2$ 倍，比值 $G(\Lambda)$ 保持不变。因此 $G(\Lambda)$ 是 lattice 几何形状的纯度量。

**关键性质**：
- $G(\Lambda)$ 越小，quantizer 的性能越好。
- 对于 $Z^n$：$G(Z^n) = 1/12 \approx 0.083333$（所有维度相同）。
- 最优 lattice 的 $G$ 值随维度增加而单调递减，趋近于 Shannon lower bound $1/(2\pi e) \approx 0.0585$。

### 2.6 关键 Lattice 的比较

下表汇总了最重要的几个 lattice 的核心参数。这些 lattice 在各自的维度上（或接近）达到最优的 sphere packing 和/或 quantization 性能。

| Lattice | Dimension $n$ | Packing Density $\Delta$ | $G(\Lambda)$ | 意义 |
|---------|--------------|--------------------------|--------------|------|
| $Z^n$ | $n$ | $V_n(1/2)$，随 $n$ 递减 | $1/12 \approx 0.0833$ | 简单整数网格，worst-case benchmark |
| $A_2$（hexagonal） | 2 | $\pi/(2\sqrt{3}) \approx 0.907$ | $5/(36\sqrt{3}) \approx 0.0802$ | 最优 2D packing，已证明最优 quantizer |
| $D_4$ | 4 | $\pi^2/16 \approx 0.617$ | $\approx 0.0766$ | 最优 4D packing |
| $E_8$ | 8 | $\pi^4/384 \approx 0.254$ | $\approx 0.0717$ | 最优 8D packing（Viazovska 证明），用于 QuIP# |
| $\Lambda_{24}$（Leech） | 24 | $\pi^{12}/12! \approx 0.00193$ | $\approx 0.0658$ | 最优 24D packing，exceptional object |

**关于 $E_8$ 的数学地位**：$E_8$ 是数学中最非凡的结构之一。Maryna Viazovska 在 2016 年证明了 $E_8$ 是 8 维空间中最密的 sphere packing，这项工作为她赢得了 2022 年的 Fields Medal。$E_8$ 与 Lie 代数、弦论、模形式等深层数学结构有着深刻联系。

**关于 Leech Lattice**：$\Lambda_{24}$（Leech lattice）是 24 维空间中的 exceptional object——它是唯一一个没有长度 $\sqrt{2}$ 向量的 even unimodular lattice。Cohn、Kumar、Miller、Radchenko 和 Viazovska 在 2017 年证明了它是最优的 24 维 sphere packing。Leech lattice 同时是已知最优的 24 维 quantizer，其 $G \approx 0.0658$ 对应约 1.03 dB 的 shaping gain。

### 2.7 Lattice Quantization vs. k-means VQ

在 VQ 实践中，最广泛使用的方法是 **k-means**（LBG 算法）——通过迭代优化学习一个 data-dependent codebook。然而，在高维空间中，lattice quantizer 具有 k-means 无法比拟的结构优势。

**存储复杂度**：
- **k-means VQ**：存储 $N$ 个 $n$ 维 codevectors，需要 $O(N \cdot n)$ 空间。若 rate 为 $R$ bit/dimension，则 $N = 2^{nR}$，存储量随维度指数增长。
- **Lattice VQ**：Codebook 是 lattice 本身（无限集，但实际截断）。不需要存储 codevectors——只需要存储生成矩阵 $G$ 和（可能的）截断边界。存储量为 $O(n^2)$，与 rate 无关。

**解码复杂度**：
- **Unstructured VQ**（k-means）：Nearest-neighbor 搜索需要 $O(N) = O(2^{nR})$ 时间，或借助 tree/ANN 结构做到次线性但仍随 $N$ 增长。
- **Lattice VQ**：对于许多重要 lattice（如 $Z^n$、$D_4$、$E_8$），存在**多项式时间甚至常数时间**的 nearest-neighbor 解码算法。例如，$E_8$ 可以通过查表（LUT）在 $O(1)$ 时间内完成每维解码。

**最优性**：
- **k-means**：Data-dependent，对特定训练集最优，但可能过拟合；需要训练数据。
- **Lattice**：Data-independent， universally optimal for i.i.d. Gaussian sources at high rate（由 Zador's formula 和 Gersho's conjecture 支持）。

### 2.8 Nearest-Neighbor Decoding 的复杂性

对于 unstructured VQ，nearest-neighbor decoding 本质上是**最近点搜索问题**（closest point problem）：给定查询点 $x \in \mathbb{R}^n$，在 codebook $\mathcal{C} = \{c_1, \ldots, c_N\}$ 中找到距离最近的码字。暴力搜索需要 $O(N \cdot n)$ 时间。

对于 lattice quantizer，问题转化为 **closest vector problem**（CVP）：给定 $x \in \mathbb{R}^n$，找到 lattice point $\lambda \in \Lambda$ 使得 $\|x - \lambda\|_2$ 最小。

CVP 在一般 lattice 上是 NP-hard 的。但对于具有丰富代数结构的 lattice，存在高效算法：

- **$Z^n$**：逐维四舍五入，$O(n)$ 时间。
- **$D_n$**：先量化到 $Z^n$，再调整奇偶性，$O(n)$ 时间。
- **$E_8$**：利用 $E_8 \cong D_8 \cup (D_8 + (1/2)^8)$ 的分解，结合预计算 LUT，可在 $O(1)$ 时间内完成 8 维向量的解码（QuIP# 的实现方式）。
- **Leech lattice**：利用其基于 Golay code 的构造，存在高效的解码算法（但比 $E_8$ 复杂得多）。

这一结构性优势是 lattice quantization 在硬件实现上极具吸引力的根本原因。

---

## 3. 与 VQ / PLQ 实践的连接

### 3.1 Lattice 作为结构化 VQ

从 VQ 的角度看，lattice quantizer 是一种**结构化 VQ**（structured VQ）。它的 codebook 不是从数据中学习的，而是由数学结构生成的。

**核心优势**：
1. **无需训练**：Lattice 是 universally optimal 的（对 i.i.d. Gaussian 源），不需要训练数据或迭代优化。
2. **无限 codebook**：Lattice 是无限点集，可以根据需要截断到任意范围。这避免了固定 codebook size 的限制。
3. **高效解码**：如 §2.8 所述，结构化 lattice 支持快速 nearest-neighbor 搜索。

**核心劣势**：
1. **分布适配性**：Lattice 对非 Gaussian、非 i.i.d. 的源是 suboptimal 的。如果实际数据分布与 Gaussian 相差甚远，data-dependent 的 k-means 可能更好。
2. **截断效应**：实际实现中必须在有限范围内截断 lattice，边界处的 cell 不再是完整的 Voronoi cell，导致性能下降。
3. **维度限制**：目前已知的高效 lattice 主要集中在特定维度（2, 4, 8, 24）。对于其他维度，要么没有已知的好 lattice，要么解码算法不够高效。

### 3.2 QuIP#：$E_8$ Lattice 在 LLM 量化中的应用

**QuIP#**（Tseng et al., ICML 2024）是当前最先进的 post-training quantization（PTQ）方法之一，能够在 2 bit/weight 的极端压缩率下保持接近原生的模型性能。其核心创新之一就是使用了 **$E_8$ lattice codebook**。

#### 为什么选 $E_8$？

QuIP# 的设计流程如下：

1. **Incoherence Processing**：通过 **Randomized Hadamard Transform（RHT）** 对权重矩阵进行预处理。RHT 将原本可能具有复杂相关结构的权重转化为近似 i.i.d. sub-Gaussian 分布，且其分布形状接近球形（ball-shaped）。

2. **分块 VQ**：将权重分成 8 维的向量块。由于 RHT 后的权重近似 i.i.d. Gaussian，8 维向量在 $\mathbb{R}^8$ 中近似均匀分布于一个球内。

3. **$E_8$ Lattice 量化**：对每个 8 维向量，使用 $E_8$ lattice 进行 nearest-neighbor 量化。

**选择 $E_8$ 的理由**：
- **最优 8D packing**：$E_8$ 是 8 维空间中最密的 sphere packing（Viazovska 证明）。对于球内均匀分布的源，最优 packing 对应最优 quantization。
- **出色的 $G$ 值**：$G(E_8) \approx 0.0717$，相比 $Z^8$ 的 $1/12 \approx 0.0833$ 有约 0.65 dB 的 shaping gain。
- **高效解码**：$E_8$ 的高对称性使得可以用仅 ~1 KB 的 LUT 实现快速解码，codebook 完全 fits in L1 cache。

#### E8P 与 E8P12 Codebook

QuIP# 并非直接使用完整的 $E_8$ lattice（那是无限集），而是构造了一个精心设计的有限 codebook：

- **E8P**（$E_8$ Padded）：基于 $D_8$ lattice 的构造，结合对称性压缩，最终 codebook 大小为 $2^{16} = 65{,}536$ 个 codewords。
- **E8P12**：在 E8P 基础上优化，限制最大 norm 为 $\sqrt{12}$，是 QuIP# 推荐的 2-bit codebook。
- **编码效率**：利用 $E_8$ 的 even 奇偶性约束，8 个符号的 sign 信息只需 7 bit 存储（最后一个 sign 由 parity 推断），实现了额外的压缩。

#### 性能

QuIP# 在 Llama-2 系列模型上取得了当时的 SOTA 结果：
- 2-bit Llama-2-7B：Wiki perplexity 接近 4-bit  competitors，推理速度达 176 tok/s（RTX 6000 ADA）。
- 首次观察到 **3-bit 模型的 scaling 优于 4-bit** 的现象——突破了传统 PTQ 的 scaling 瓶颈。

### 3.3 Lattice VQ vs. LBG/k-means VQ

| 特性 | LBG/k-means VQ | Lattice VQ |
|------|----------------|------------|
| Codebook 来源 | Data-dependent，从训练数据学习 | Data-independent，数学构造 |
| 训练需求 | 需要大量训练数据和迭代优化 | 无需训练 |
| 存储开销 | $O(2^{nR} \cdot n)$，随维度指数增长 | $O(n^2)$（生成矩阵），与 rate 无关 |
| 解码复杂度 | $O(2^{nR})$ 或借助 ANN | $O(1)$ 到 $O(n)$（取决于 lattice） |
| 最优性 | 对训练分布最优 | 对 i.i.d. Gaussian universally optimal |
| 泛化能力 | 可能过拟合训练分布 | 对任意分布都是"合理"的 |
| 灵活性 | 可适配任意维度 | 高效 lattice 仅限特定维度 |

**何时选择 lattice VQ？**
- 数据分布接近 i.i.d. Gaussian（或可通过预处理如 RHT 转化为该分布）。
- 维度匹配已知高效 lattice（2, 4, 8, 24）。
- 对解码速度和存储有严格要求（如边缘设备部署）。
- 没有足够的数据或计算资源来训练 k-means codebook。

**何时选择 k-means VQ？**
- 数据分布明显非 Gaussian 且无法 whitening。
- 需要针对特定数据分布压榨最后一丝性能。
- 维度不对应已知高效 lattice，且可以承受训练和存储开销。

### 3.4 Lattice 与 PLQ 的关系

PLQ（Piecewise Linear Quantization）本质上是**一维**的非均匀量化方案：在 1D 中，最优的 lattice 就是 $Z$（整数格），对应于均匀量化。PLQ 通过分段线性映射将非均匀分布的输入"压平"，然后在压平后的域上进行均匀量化。

**联系**：
- 在 $k=1$ 时，lattice quantization 退化为 $Z$（均匀量化），这是 PLQ 的一个特例（单段、无压缩函数）。
- 在 $k > 1$ 时，lattice quantization 将 PLQ 的"分段"思想推广到了**高维几何**：Voronoi cell 的边界就是"分段"的决策面，而 lattice 的对称性保证了这些决策面具有高度规则的结构。
- 从 Gersho's conjecture 的角度看，最优 high-rate quantizer 的 cell 应该是最优 space-filling 多面体——这正是 lattice Voronoi cell 所追求的目标。

**区别**：
- PLQ 处理的是**标量**的非均匀性（输入分布的形状），通过 compressor function 来适配。
- Lattice VQ 处理的是**向量**的几何结构，通过高维 cell 的形状来减少量化误差。
- 两者可以结合：先用 PLQ 对每个维度做非均匀变换（适配边缘分布），再用 lattice VQ 处理向量块（利用联合分布的几何结构）。

### 3.5 实践限制：Incoherence Processing 的必要性

Lattice quantization 的一个关键前提是：输入数据需要近似 **i.i.d. Gaussian**。然而，神经网络权重的原始分布往往远非如此：

- 不同层的权重分布差异巨大。
- 权重矩阵内部存在强相关性（特别是相邻参数）。
- 存在 outlier（异常大值）。

QuIP# 通过 **incoherence processing** 解决这一问题：

1. **Randomized Hadamard Transform（RHT）**：将权重矩阵 $W$ 乘以一个随机 Hadamard 矩阵 $H$（及随机对角符号矩阵 $D$）：$W' = W \cdot D \cdot H$。

2. **效果**：RHT 是一种正交变换，保持 $L_2$ 范数不变，但将权重的相关性"打散"。理论上，RHT 后的权重近似 i.i.d. sub-Gaussian，且其分布趋近于球对称。

3. **量化**：在变换后的域上进行 $E_8$ lattice quantization。

4. **逆变换**：推理时，将量化后的权重逆变换回原始空间。

这一"whitening + lattice quantization"的范式是 lattice quantization 在神经网络中成功应用的关键。没有 incoherence processing，直接在原始权重上应用 lattice quantization 会因为分布不匹配而性能极差。

---

## 4. 速查表

| 概念 | 定义 / 公式 | 关键性质 |
|------|------------|---------|
| Lattice | $\Lambda = \{ G z : z \in \mathbb{Z}^n \}$ | Periodic, discrete subgroup of $\mathbb{R}^n$ |
| Voronoi cell | $\mathcal{V}(\Lambda) = \{ x : \|x\| \leq \|x - \lambda\|, \, \forall \lambda \neq 0 \}$ | Tiles $\mathbb{R}^n$；凸多面体 |
| Packing density $\Delta$ | $V_n(r) / \det(\Lambda)$，$r = \frac{1}{2}\min\|\lambda\|$ | $\leq 1$；越高 = 更密 packing |
| Covering density $\Theta$ | $V_n(R) / \det(\Lambda)$，$R = \max_{x \in \mathcal{V}} \|x\|$ | $\geq 1$；越低 = 更好 covering |
| Normalized 2nd moment $G(\Lambda)$ | $\displaystyle\frac{1}{n} \frac{\int_{\mathcal{V}} \|x\|^2 dx}{\det(\Lambda)^{1+2/n}}$ | 越低 = 更好 quantization |
| $Z^n$ 的 $G$ | $1/12 \approx 0.0833$ | 所有维度相同；worst benchmark |
| $A_2$ 的 $G$ | $5/(36\sqrt{3}) \approx 0.0802$ | 最优 2D；已证明最优 quantizer |
| $D_4$ 的 $G$ | $\approx 0.0766$ | 最优 4D packing |
| $E_8$ 的 $G$ | $\approx 0.0717$ | 最优 8D packing；QuIP# 使用 |
| Leech $\Lambda_{24}$ 的 $G$ | $\approx 0.0658$ | 最优 24D；~1.03 dB shaping gain |
| 极限 $G_\infty$ | $1/(2\pi e) \approx 0.0585$ | Shannon lower bound；高维极限 |
| $E_8$ packing density | $\pi^4 / 384 \approx 0.254$ | 8D 最优（Viazovska 证明） |
| Leech packing density | $\pi^{12} / 12! \approx 0.00193$ | 24D 最优 |
| k-means 存储 | $O(2^{nR} \cdot n)$ | 随维度指数增长 |
| Lattice 存储 | $O(n^2)$ | 仅生成矩阵，与 rate 无关 |
| $E_8$ 解码复杂度 | $O(1)$ per 8-dim block（LUT） | 高对称性带来的硬件效率 |
| QuIP# codebook | E8P12，$2^{16}$ codewords | ~1 KB，fits L1 cache |
| Shaping gain | $10 \log_{10}(1/(12G))$ dB | 相对 $Z^n$ 的 SNR 提升 |

---

## 5. 进一步阅读

### 经典教材与综述

1. **J.H. Conway & N.J.A. Sloane**, *Sphere Packings, Lattices and Groups*, 3rd ed., Springer, 1999.
   > Lattice 理论的权威参考书。涵盖了大量与 quantization 相关的 lattice 构造、Voronoi cell 计算、packing/covering/quantizing 的详细表格。第 2、21 章尤其与量化相关。

2. **A. Gersho & R.M. Gray**, *Vector Quantization and Signal Compression*, Kluwer, 1992.
   > VQ 领域的标准教材。第 10–11 章专门讲解 lattice quantization 和 trellis-coded quantization。

3. **G.D. Forney Jr. & G. Ungerboeck**, "Modulation and coding for linear Gaussian channels", *IEEE Transactions on Information Theory*, 44(6):2384–2415, 1998.
   > 从信息论角度系统阐述了 lattice 在通信中的双重角色（source coding + channel coding），以及 shaping gain 与 coding gain 的关系。

### Lattice Quantization 核心理论

4. **R. Zamir & M. Feder**, "On lattice quantization noise", *IEEE Transactions on Information Theory*, 42(4):1152–1159, 1996.
   > 证明了高维 lattice quantizer 的量化噪声在分布上趋近于 white Gaussian，为 lattice quantization 在高维下的最优性提供了理论支撑。

5. **E. Agrell et al.**, "Closest point search in lattices", *IEEE Transactions on Information Theory*, 48(8):2201–2214, 2002.
   > Lattice 最近点搜索（CVP）算法的权威综述。涵盖了 $Z^n$、$D_n$、$E_8$、Leech lattice 等的高效解码算法。

6. **J.H. Conway & N.J.A. Sloane**, "Voronoi regions of lattices, second moments of polytopes, and quantization", *IEEE Transactions on Information Theory*, 28(2):211–226, 1982.
   > 计算了多种重要 lattice 的 Voronoi cell 和 normalized second moment 的原始论文。

7. **E. Agrell & T. Eriksson**, "On the best lattice quantizers", *arXiv:2202.09605*, 2022.
   > 综述了已知最优 lattice quantizer 的最新结果，包含精确的 $G$ 值表格。

### Sphere Packing 的突破性工作

8. **M.S. Viazovska**, "The sphere packing problem in dimension 8", *Annals of Mathematics*, 185(3):991–1015, 2017.
   > 证明了 $E_8$ 是 8 维最优 sphere packing。Viazovska 因此获得 2022 年 Fields Medal。

9. **H. Cohn et al.**, "The sphere packing problem in dimension 24", *Annals of Mathematics*, 185(3):1017–1033, 2017.
   > 证明了 Leech lattice 是 24 维最优 sphere packing。

### 神经网络中的 Lattice Quantization

10. **A. Tseng et al.**, "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks", *ICML 2024*. arXiv:2402.04396.
    > 首次将 $E_8$ lattice codebook 应用于 LLM 权重量化，结合 RHT incoherence processing 实现了 2-bit SOTA。

11. **J. Chee et al.**, "QuIP: Quantization with Incoherence Processing", *NeurIPS 2023*.
    > QuIP# 的前置工作，提出了 incoherence processing + lattice quantization 的基本范式。

12. **S. Ashkboos et al.**, "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs", *NeurIPS 2024*.
    > 将 Hadamard 变换思想扩展到 activation quantization，与 QuIP# 的权重量化形成互补。

13. **A. Tseng et al.**, "QTIP: Quantization with Trellis-Coded Quantization In Product", 2024.
    > QuIP# 的后续工作，用 trellis-coded quantization 替代 explicit lattice codebook，进一步提升了量化质量。

14. **Leech Lattice Vector Quantization for Efficient LLM Compression**, arXiv:2603.11021, 2025.
    > 将 lattice quantization 从 $E_8$（8维）扩展到 Leech lattice（24维），探索更高维度带来的量化增益。
