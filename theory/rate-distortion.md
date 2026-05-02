# Rate-Distortion Theory 与 Quantization 基础

## 1. 直觉与问题陈述

### 1.1 什么是 Rate-Distortion Tradeoff？

想象你正在用手机拍摄一张风景照片。原始图像可能占用 10 MB 的存储空间——每个像素用 24 bit 表示 RGB 三个通道。如果你把这张照片通过微信发送给朋友，微信会自动将其压缩到几百 KB。压缩后的图像在肉眼看来"几乎一样"，但文件大小缩小了几十倍。这个过程中发生了什么？

**信息论的核心洞察**：任何有损压缩都涉及一个根本性的 tradeoff——用更少的 bit（更低的 rate）来表示数据，必然引入某种程度的失真（distortion）。我们无法在零失真的前提下实现零 rate，正如我们无法在不丢失任何信息的情况下把一本书压缩成一句话。

Rate-distortion theory 正是研究这一 tradeoff 的数学理论。它回答两个互为镜像的问题：

- **给定失真预算 $D$**：能够实现的最低编码速率是多少？记为 $R(D)$。
- **给定速率预算 $R$**：能够达到的最小失真是多少？记为 $D(R)$。

这两个函数互为反函数（在适当的正则条件下），统称为 **rate-distortion function**。

### 1.2 为什么零 Rate 下无法完美重建？

这一结论看似违反直觉——既然我们只是在"存储"数据，为什么不能原样保存？答案在于 **Shannon 的信息论基本极限**：

> 要无失真地表示一个连续随机变量，需要无限多的 bit。

连续随机变量的取值是不可数的。例如，一个服从高斯分布 $N(0,1)$ 的随机变量可以取 $(-\infty, +\infty)$ 中的任意实数值。要用有限个 bit 精确指定一个实数，我们必须将其映射到有限个离散的代表值（reconstruction levels）上——这个过程就是 **quantization**。一旦量化，信息就不可逆地丢失了。

即使是离散源，如果其熵 $H(X)$ 大于可用信道容量，也无法实现无损传输。Rate-distortion theory 将这一思想推广到了有损场景：给定我们可以容忍的失真水平，最少需要多少 bit？

### 1.3 具体例子

**图像压缩（JPEG / WebP）**：一张 $1024 \times 1024$ 的灰度图像有 $2^{20}$ 个像素。如果每个像素用 8 bit 表示，总数据量为 1 MB。JPEG 通过 DCT 变换将能量集中到少数低频系数上，然后对高频系数进行更粗的量化（丢弃"不重要"的信息），可以把文件压缩到 50 KB 以下。这里的 distortion 是块效应和细节丢失，rate 是压缩后的文件大小。

**音频压缩（MP3 / AAC）**：人耳对某些频率不敏感（心理声学模型）。MP3 利用这一点，在编码时对这些"感知上不重要"的频带分配更少的 bit，甚至完全丢弃。Distortion 是听觉上的质量下降，rate 是比特率（如 128 kbps vs 320 kbps）。

**神经网络权重量化**：现代 LLM 有数百亿参数，每个参数用 32-bit float 存储需要数十 GB 显存。将其量化为 4-bit 整数可以节省 8 倍空间，但会引入量化误差，可能影响模型输出质量。这里的 distortion 是模型性能下降（perplexity 增加、准确率下降），rate 是每个参数的平均 bit 数。

### 1.4 形式化定义

设信源为随机变量 $X \sim p(x)$，重建值为 $\hat{X}$，失真度量 $d(x, \hat{x})$（最常用的是 squared error $d(x, \hat{x}) = (x - \hat{x})^2$）。**Rate-distortion function** 定义为：

$$R(D) = \min_{p(\hat{x}|x): \mathbb{E}[d(X, \hat{X})] \leq D} I(X; \hat{X})$$

其中 $I(X; \hat{X})$ 是 $X$ 与 $\hat{X}$ 之间的互信息（mutual information），表示编码 $\hat{X}$ 所需的最小 bit 数。$R(D)$ 是在所有满足平均失真约束的条件分布 $p(\hat{x}|x)$ 中，互信息的最小值。

---

## 2. 经典结果

### 2.1 Rate-Distortion Function $R(D)$ —— 高斯信源

对于方差为 $\sigma^2$ 的高斯信源 $X \sim N(0, \sigma^2)$，在 MSE distortion 下的 rate-distortion function 有闭式解：

$$R(D) = \begin{cases} \dfrac{1}{2} \log_2 \dfrac{\sigma^2}{D}, & 0 < D \leq \sigma^2 \\[8pt] 0, & D > \sigma^2 \end{cases}$$

等价地，distortion-rate function 为：

$$D(R) = \sigma^2 \cdot 2^{-2R}$$

**含义**：每增加 1 bit 的 rate，distortion（MSE）下降为原来的 $1/4$，即 SNR 提高 $6\ \text{dB}$。这就是著名的 **"6 dB per bit" 规则**——高 rate 下，量化器的信噪比每增加 1 bit 提升约 6 dB。当 $D \geq \sigma^2$ 时，$R(D) = 0$，意味着如果我们允许的重构误差已经大于信源本身的方差，那么根本不需要传输任何信息——直接输出 0 即可达到该失真水平。

**来源**：Shannon (1948, 1959); Cover & Thomas, "Elements of Information Theory", Ch. 13.

---

### 2.2 Lloyd-Max Optimality Conditions

对于具有 $M$ 个 reconstruction levels 的 scalar quantizer，设 decision boundaries（判决边界）为 $\{b_0, b_1, \ldots, b_M\}$（其中 $b_0 = -\infty$, $b_M = +\infty$），reconstruction levels（重建电平）为 $\{y_1, y_2, \ldots, y_M\}$。该 quantizer 在 MSE 意义下最优，当且仅当满足以下两个条件：

#### 条件一：Nearest-Neighbor Condition（边界条件）

$$b_i = \frac{y_i + y_{i+1}}{2}, \quad i = 1, 2, \ldots, M-1$$

**含义**：每个判决边界必须位于相邻两个 reconstruction levels 的中点。这保证了每个输入值都被量化到距离它最近的 reconstruction level——在 squared error 意义下最优的划分就是 Voronoi 划分。

#### 条件二：Centroid Condition（质心条件）

$$y_i = \mathbb{E}[X \mid X \in [b_{i-1}, b_i]] = \frac{\displaystyle\int_{b_{i-1}}^{b_i} x \, p(x) \, dx}{\displaystyle\int_{b_{i-1}}^{b_i} p(x) \, dx}$$

**含义**：每个 reconstruction level 必须是其对应 quantization cell 内信源分布的条件期望（即概率质心）。当边界固定时，将 reconstruction level 设在质心可以最小化该 cell 内的 MSE。

这两个条件是耦合的——知道边界才能算质心，知道质心才能算边界。因此 Lloyd (1957) 和 Max (1960) 提出了交替迭代算法（即 **Lloyd-Max algorithm** 或 **Lloyd's Algorithm**）：

1. 初始化 reconstruction levels $\{y_i\}$
2. 固定 $\{y_i\}$，按中点规则更新边界 $\{b_i\}$
3. 固定 $\{b_i\}$，按质心规则更新 $\{y_i\}$
4. 重复步骤 2–3 直至收敛

每一步都不增加总 distortion，因此算法保证收敛到局部最优。对于 log-concave 分布（如 Gaussian、Laplacian），最优 quantizer 是唯一的，因此 Lloyd-Max 算法收敛到全局最优。

**来源**：Lloyd (1957), "Least squares quantization in PCM"; Max (1960), "Quantizing for minimum distortion".

---

### 2.3 Bennett's High-Resolution Approximation

在高 rate  regime（即 quantization levels $N$ 很大）下，Bennett (1948) 给出了 scalar quantizer MSE 的渐近近似。

#### 均匀量化器（Uniform Quantizer）

对于步长为 $\Delta$ 的均匀 scalar quantizer，输入分布足够平滑时：

$$D \approx \frac{\Delta^2}{12}$$

这就是著名的 **"$\Delta^2/12$" 公式**，它将量化噪声建模为在 $[-\Delta/2, +\Delta/2]$ 上均匀分布的随机变量，其方差恰为 $\Delta^2/12$。

#### 非均匀量化器（Non-uniform Quantizer）—— Bennett's Integral

对于非均匀 scalar quantizer，设 point density function 为 $\lambda(x)$（描述 reconstruction points 的局部密度），则高 rate 下的 MSE 为：

$$D \approx \frac{1}{12N^2} \int_{-\infty}^{+\infty} \frac{p(x)}{\lambda(x)^2} \, dx$$

在所有满足 $\int \lambda(x)\,dx = 1$ 的 point density 中，最优的 point density 满足著名的 **"cube root law"**：

$$\lambda^*(x) \propto p(x)^{1/3}$$

即 reconstruction points 的密度应与信源概率密度的 $1/3$ 次方成正比。将最优 point density 代回 Bennett's integral，得到最小 MSE：

$$D^* \approx \frac{1}{12N^2} \left[ \int_{-\infty}^{+\infty} p(x)^{1/3} \, dx \right]^3$$

**含义**：最优非均匀 quantizer 应该在概率密度高的区域放置更多的 reconstruction levels（更细的量化），在概率密度低的区域放置更少的 levels（更粗的量化）。量化步长 $\Delta(x) \propto p(x)^{-1/3}$ 与概率密度的 $-1/3$ 次方成正比。

**来源**：Bennett (1948), "Spectra of quantized signals"; 亦见 Gersho & Gray (1992), Ch. 5.

---

### 2.4 Zador's Formula（高维量化）

Zador (1963, 1982) 将高 rate 量化理论从 scalar 推广到了 $k$ 维 vector quantization。这是理解 VQ 相对于 scalar quantization 优势的核心结果。

#### 固定 Rate VQ（Fixed-Rate VQ）

对于 $k$ 维 VQ，在 high rate $R$（每维 bit 数）下，distortion 的渐近表达式为：

$$D_k(R) \approx C(k) \cdot 2^{-2R} \cdot \|p\|_{k/(k+2)}$$

其中：
- $C(k)$ 是仅依赖于维度 $k$ 和 lattice 结构的常数（与信源分布无关）
- $\|p\|_{k/(k+2)} = \left[ \int p(x)^{k/(k+2)} \, dx \right]^{(k+2)/k}$ 是信源密度 $p$ 的 $L^{k/(k+2)}$ 范数
- $R$ 是每维的 rate（bit per dimension）

更常见的写法（Gersho-Gray 形式）：

$$\delta_k(R) \approx M_k \cdot \beta_k \cdot \sigma^2 \cdot 2^{-2R}$$

其中 $M_k$ 是 Gersho's constant（最优 tessellating cell 的归一化惯性矩），$\beta_k$ 是 Zador's factor（依赖于信源分布）。

#### 关键洞察：维度增益（Dimensionality Gain）

Zador's formula 揭示了 VQ 的核心优势。将 $k$ 维 VQ 与 $k$ 次独立的 scalar quantization 比较：

- 独立 scalar quantization 的总 distortion：$D_{\text{scalar}} \propto k \cdot 2^{-2R}$（每维 $2^{-2R/k}$）
- $k$ 维 VQ 的 distortion：$D_{\text{VQ}} \propto 2^{-2R} \cdot \|p\|_{k/(k+2)}$

对于 correlated 信源，$\|p\|_{k/(k+2)}$ 显著小于独立 scalar 的情况。这是因为 VQ 能够利用维度间的统计相关性，将 reconstruction points 放置在数据实际出现的流形附近，而不是填满整个 $k$ 维空间。

**来源**：Zador (1963), PhD thesis, Stanford; Zador (1982), IEEE Trans. Information Theory. 严格证明见 Graf & Luschgy (2000).

---

### 2.5 Gersho's Conjecture

Gersho (1979) 提出了关于最优量化器 cell 形状的一个深刻猜想：

> **Gersho's Conjecture**：当 rate 足够高时，最优 $k$ 维 quantizer 的所有 cell 都趋近于同一个基本凸多面体（convex polytope）的缩放副本，该多面体能够以最小的归一化二阶矩（normalized moment of inertia）铺满（tessellate）整个 $k$ 维空间。

#### 已知结果

| 维度 $k$ | 最优 Cell 形状 | Lattice | 状态 |
|---------|--------------|---------|------|
| 1 | 等长区间 | 整数格 $\mathbb{Z}$ | **已证明** |
| 2 | 正六边形 | 三角格 $A_2$ | **已证明** (Fejes Tóth 等) |
| 3 | 截角八面体 (truncated octahedron) | BCC 格 $D_3^*$ | 未严格证明，但有强数值证据 |
| $\geq 4$ | 未知 | 未知 | 开放问题 |

#### 与高维极限的联系

Gersho's conjecture 的一个重要推论涉及 $k \to \infty$ 时的极限行为：

$$\lim_{k \to \infty} M_k = \frac{1}{2\pi e}$$

其中 $M_k$ 是 Gersho's constant。将此极限代入 Zador's formula，高维 VQ 的 distortion-rate function 趋近于：

$$\lim_{k \to \infty} D_k(R) = \frac{\sigma^2}{2\pi e} \cdot 2^{2h(X_{\text{normalized}})} \cdot 2^{-2R}$$

这恰好等于 **Shannon lower bound** 在高 rate 下的形式！也就是说，随着维度增加，最优 lattice quantizer 的 performance 趋近于 Shannon 的理论极限。

**来源**：Gersho (1979), "Asymptotically optimal block quantization", IEEE Trans. Information Theory.

---

### 2.6 Shannon Lower Bound（SLB）

对于任意连续信源 $X$，其 differential entropy 为 $h(X)$，在 MSE distortion 下的 rate-distortion function 满足：

$$R(D) \geq h(X) - \frac{1}{2}\log_2(2\pi e D)$$

等价地写成 distortion-rate 形式：

$$D(R) \geq \frac{1}{2\pi e} \cdot 2^{2h(X)} \cdot 2^{-2R}$$

**含义**：Shannon lower bound 给出了在给定失真 $D$ 下任何编码方案都必须满足的最小 rate。它表明，最佳有损压缩的极限由信源的 differential entropy 和允许的失真共同决定。对于 Gaussian 信源，SLB 是紧的（tight）——即 $R(D)$ 恰好等于 SLB。对于非高斯信源，SLB 通常是一个下界，但在高 rate（$D \to 0$）时渐近紧（asymptotically tight）。

**证明思路**：由 $R(D)$ 的定义和 $I(X; \hat{X}) = h(X) - h(X|\hat{X})$，利用条件作用不增熵（conditioning reduces entropy）以及 Gaussian 分布在给定方差下最大化熵的性质，可得：

$$h(X - \hat{X} | \hat{X}) \leq h(X - \hat{X}) \leq \frac{1}{2}\log_2(2\pi e \cdot \mathbb{E}[(X-\hat{X})^2]) \leq \frac{1}{2}\log_2(2\pi e D)$$

**渐近紧性**：Linder & Zamir (1994) 和 Koch (2015) 证明了对于所有具有有限 differential entropy 且整数部分具有有限熵的信源，当 $D \to 0$ 时 SLB 是渐近紧的。

**来源**：Shannon (1959); Linder & Zamir (1994), "On the asymptotic tightness of the Shannon lower bound"; Koch (2015), "The Shannon lower bound is asymptotically tight".

---

## 3. 与 VQ / PLQ 实践的连接

### 3.1 VQ 的优势：为什么 Vector Quantization 优于 Scalar Quantization？

Rate-distortion theory 为 VQ 的优势提供了严格的数学解释。

#### 理论解释：Zador's Formula 中的维度增益

从 Zador's formula 可以看出，$k$ 维 VQ 的 distortion 以 $2^{-2R}$ 的速率衰减（$R$ 是总 rate per vector），而 $k$ 个独立 scalar quantizer 的总 distortion 以 $k \cdot 2^{-2R/k}$ 衰减。对于 correlated 信源，VQ 的优势更大：

- **Scalar quantization**：独立处理每个维度，无法利用维度间的统计依赖
- **Vector quantization**：联合处理 $k$ 个维度，reconstruction points 可以分布在数据实际聚集的低维流形附近

具体而言，对于 i.i.d. Gaussian 信源，$k$ 维 VQ 相对于 scalar quantization 的理论增益约为：

$$\text{Gain}(k) = \frac{D_{\text{scalar}}}{D_{\text{VQ}}} \approx \frac{M_1 \cdot \beta_1}{M_k \cdot \beta_k}$$

其中 $M_1 = 1/12$（均匀量化的归一化惯性矩），$M_k$ 随 $k$ 增加而减小。例如，对于 $k=2$，六边形 lattice 的 $M_2 \approx 0.0802$，相比 $M_1 = 1/12 \approx 0.0833$ 已有小幅改进；随着 $k$ 增大，$M_k$ 趋近于 $1/(2\pi e) \approx 0.0585$，对应约 1.53 dB（0.255 bit/sample）的理论极限增益。

#### 实践中的相关性利用

在实际信号中，维度间的相关性无处不在：

- **图像**：相邻像素高度相关（空间冗余）
- **音频**：相邻采样点相关（时间冗余）
- **神经网络权重**：同一层内的权重、同一卷积核的不同通道间存在结构相关性

VQ 通过将 correlated 的维度打包到一个 vector 中联合量化，能够捕获这些依赖关系。例如，在图像压缩中，将 $2 \times 2$ 的像素块（4 维 vector）联合量化，比独立量化每个像素能获得显著更好的 rate-distortion performance。

### 3.2 PLQ 的定位：Piecewise Linear Quantization 与最优 Scalar Quantization

PLQ（Piecewise Linear Quantization）是一种非均匀 scalar quantization 方案，其本质是用分段线性函数来近似最优的 non-uniform quantizer。

#### 从 Lloyd-Max 到 PLQ

Lloyd-Max 条件告诉我们，最优 scalar quantizer 的 reconstruction levels 应该位于各 cell 的质心，边界应该位于相邻质心的中点。然而：

1. **计算成本高**：Lloyd-Max quantizer 需要对每个目标分布单独求解
2. **存储成本高**：非均匀的 decision boundaries 和 reconstruction levels 需要额外存储
3. **硬件不友好**：非均匀查找表在硬件实现上效率低下

PLQ 的解决思路是：

> 用少量（如 2–4 段）线性片段来近似最优的 non-linear compressor function，每段内部使用 uniform quantization。

这等价于在信源空间中将概率密度分成几个区间，每个区间内使用不同步长的 uniform quantizer。从 Bennett's integral 的角度看，PLQ 的 point density $\lambda(x)$ 是分段常数函数，近似最优的 $\lambda^*(x) \propto p(x)^{1/3}$。

#### PLQ 与 Rate-Distortion 最优性的关系

对于 1D 信源，非均匀 scalar quantization 在 rate-distortion 意义下是最优的 scalar 方案（受限于不能利用维度间相关性）。PLQ 通过分段线性的方式，在以下两者之间取得平衡：

- **Uniform quantization**：实现简单，但对非均匀分布效率低
- **Lloyd-Max quantizer**：理论上最优，但实现复杂

PLQ 的 distortion 介于 uniform quantizer 和 Lloyd-Max quantizer 之间，但其硬件效率（可以用简单的 shift-and-add 实现）使其在深度学习模型部署中极具吸引力。

### 3.3 理论在神经网络量化中的失效

经典 rate-distortion theory 基于若干理想化假设，这些假设在神经网络权重量化场景中往往不成立：

#### 假设 1：信源是 i.i.d. 的

**现实**：神经网络权重不是 i.i.d. 的。不同层的权重分布差异巨大——例如：
- 第一层卷积核通常接近 Gaussian
- 深层 BN 层的 scale 参数呈偏态分布
- Attention 层的 query/key 权重具有特定的结构模式

#### 假设 2：失真度量是 MSE

**现实**：对于神经网络，我们关心的不是权重的 MSE，而是量化后模型的 task performance（如分类准确率、语言模型的 perplexity）。权重空间的 MSE 与模型性能之间没有单调关系——某些权重对输出更敏感（salient weights），对这些权重量化误差应更小。

#### 假设 3：信源分布已知且平稳

**现实**：权重分布依赖于训练数据、初始化、优化轨迹。即使知道分布，它也是高维且复杂的，难以用简单的参数化模型描述。

#### 假设 4：量化是独立作用于每个样本的

**现实**：神经网络中的激活值是动态计算的，其分布依赖于输入数据。Activation quantization 必须处理 outlier（异常值）问题，这在经典理论中没有考虑。

### 3.4 为什么 Learned Quantization（VQ, PLQ）能超越理论最优 Uniform Quantizer？

尽管经典理论为 uniform quantizer 提供了优美的分析框架，但在神经网络场景中，learned quantization 方法（包括 VQ-based 和 PLQ-based）能够显著超越理论最优 uniform quantizer：

1. **Data-driven codebook design**：VQ 的 codebook 是通过在真实权重数据上优化得到的，自动适应了实际分布，而不需要假设任何参数化形式。

2. **Outlier handling**：PLQ 可以通过增加分段数，在 outlier 区域使用更细的量化步长，而 uniform quantizer 必须用一个全局步长覆盖所有取值范围。

3. **Task-aware optimization**：现代量化方法（如 QAT, Quantization-Aware Training）直接在 end-to-end task loss 上优化量化参数，而不是最小化 MSE。

4. **Group-wise / Channel-wise 量化**：对不同 channel 或 layer 使用独立的量化参数，相当于对每个子空间单独设计 quantizer，这比全局 uniform quantizer 更接近理论最优。

### 3.5 理论预测：VQ 应在什么 bit-width 下超越 Scalar Quantization？

高分辨率量化理论给出了一个实用的经验法则：

> **对于具有显著维度间相关性的高维数据，VQ 通常在 $\leq$ 3–4 bit 的 low-rate regime 下开始显著优于 scalar quantization。**

这一预测的来源：

- 在高 rate 下，scalar quantization 的 "6 dB per bit" 效率已经很高，VQ 的额外增益有限
- 在 low rate 下（如 1–3 bit），scalar quantizer 的 reconstruction levels 太少，无法有效表示高维数据分布；而 VQ 可以用 $2^{kR}$ 个 codevectors 在 $k$ 维空间中形成更高效的划分
- 对于图像 patch（如 $4 \times 4 = 16$ 维）或特征向量（如 256 维），即使每维只有 1–2 bit，VQ codebook 中的 $2^{16}$ 或 $2^{512}$ 个 codevectors 也能形成对数据分布的合理近似

这一预测与深度学习中的观察一致：在 4-bit 及以下权重量化中，VQ-based 方法（如 VQ-VAE 的 codebook、product quantization）通常比 per-channel uniform quantization 获得更好的 accuracy–compression tradeoff。

---

## 4. 速查表

| Formula | Expression | Applies When | Source |
|---------|-----------|--------------|--------|
| Rate-distortion (Gaussian) | $R(D) = \frac{1}{2}\log_2\frac{\sigma^2}{D}$ | Gaussian source, MSE distortion | Shannon (1948, 1959) |
| Lloyd-Max condition (boundary) | $b_i = \frac{y_i + y_{i+1}}{2}$ | Optimal scalar quantizer, MSE | Lloyd (1957), Max (1960) |
| Lloyd-Max condition (centroid) | $y_i = \mathbb{E}[X \mid X \in [b_{i-1}, b_i]]$ | Optimal scalar quantizer, MSE | Lloyd (1957), Max (1960) |
| Bennett's integral (uniform) | $D \approx \frac{\Delta^2}{12}$ | High-rate uniform scalar quantization | Bennett (1948) |
| Bennett's integral (optimal non-uniform) | $D \approx \frac{1}{12N^2}\left[\int p(x)^{1/3}\,dx\right]^3$ | High-rate optimal scalar quantization | Bennett (1948) |
| Optimal point density | $\lambda^*(x) \propto p(x)^{1/3}$ | High-rate scalar quantization | Panter & Dite (1951) |
| Zador's formula (fixed-rate VQ) | $D \approx C(k) \cdot 2^{-2R} \cdot \|p\|_{k/(k+2)}$ | High-rate $k$-dim VQ | Zador (1963, 1982) |
| Zador-Gersho function | $\delta_k(R) \approx M_k \cdot \beta_k \cdot \sigma^2 \cdot 2^{-2R}$ | High-rate VQ, alternative form | Gersho (1979) |
| Gersho's constant limit | $\lim_{k\to\infty} M_k = \frac{1}{2\pi e}$ | High-dim lattice quantization | Gersho (1979) |
| Shannon lower bound | $R(D) \geq h(X) - \frac{1}{2}\log_2(2\pi e D)$ | Continuous source, MSE | Shannon (1959) |
| SLB (distortion-rate form) | $D(R) \geq \frac{1}{2\pi e} \cdot 2^{2h(X)} \cdot 2^{-2R}$ | Continuous source, MSE | Shannon (1959) |
| "6 dB per bit" rule | SNR increases $6\ \text{dB}$ per additional bit | High-rate quantization | Bennett (1948) |
| Gaussian $D(R)$ | $D(R) = \sigma^2 \cdot 2^{-2R}$ | Gaussian source, MSE | Shannon (1948) |

---

## 5. 进一步阅读

### 经典教材

1. **A. Gersho & R.M. Gray**, *Vector Quantization and Signal Compression*, Kluwer Academic Publishers, 1992.
   > VQ 领域的权威参考书。第 5–6 章详细讲解了高分辨率量化理论、Bennett's integral、Zador's formula 和 Gersho's conjecture。第 10–11 章涵盖 lattice quantization 和 trellis-coded quantization。

2. **T. Berger**, *Rate Distortion Theory: A Mathematical Basis for Data Compression*, Prentice-Hall, 1971.
   > Rate-distortion theory 的奠基性教材。系统阐述了 $R(D)$ 的数学性质、计算方法和各种信源下的闭式解。

3. **T.M. Cover & J.A. Thomas**, *Elements of Information Theory*, 2nd ed., Wiley, 2006. 第 13 章.
   > 信息论标准教材。第 13 章 "Rate Distortion Theory" 给出了 $R(D)$ 的完整定义、高斯信源的计算、以及 Shannon lower bound 的推导。

4. **R.M. Gray & D.L. Neuhoff**, "Quantization", *IEEE Transactions on Information Theory*, 44(6):2325–2383, 1998.
   > 量化领域的里程碑式综述。涵盖了从 scalar quantization 到 VQ 的全部理论，包括高分辨率理论的历史发展、Zador's theorem 的严格表述、以及大量实际应用。

5. **S.P. Lloyd**, "Least squares quantization in PCM", *IEEE Transactions on Information Theory*, 28(2):129–137, 1982. (Original: 1957 Bell Labs memo)
   > Lloyd-Max algorithm 的原始论文。虽然 Max (1960) 独立发表了类似结果，但 Lloyd 的工作更早（1957 年 Bell Labs 内部备忘录，1982 年正式发表）。

6. **J. Max**, "Quantizing for minimum distortion", *IRE Transactions on Information Theory*, 6(1):7–12, 1960.
   > 与 Lloyd 独立推导了最优 scalar quantizer 的必要条件，并给出了 Gaussian 和 Laplacian 分布下最优 quantizer 的数值表。

### 高分辨率理论关键论文

7. **W.R. Bennett**, "Spectra of quantized signals", *Bell System Technical Journal*, 27(3):446–472, 1948.
   > Bennett's integral 的原始论文，奠定了高分辨率量化分析的基础。

8. **P.L. Zador**, "Development and evaluation of procedures for quantizing multivariate distributions", PhD thesis, Stanford University, 1963. (正式发表: *IEEE Trans. IT*, 28(2):139–149, 1982.)
   > Zador's formula 的原始来源。证明了高维量化 distortion 的渐近公式，区分了 fixed-rate 和 variable-rate 两种情况。

9. **A. Gersho**, "Asymptotically optimal block quantization", *IEEE Transactions on Information Theory*, 25(4):373–380, 1979.
   > 提出 Gersho's conjecture，将 Zador's formula 中的未知常数与最优 space-filling polytope 联系起来。

10. **R.M. Gray, T. Linder, & J. Li**, "A Lagrangian formulation of Zador's entropy-constrained quantization theorem", *IEEE Transactions on Information Theory*, 48(3):695–707, 2002.
    > 用 Lagrangian 方法重新表述 Zador's theorem，统一了 fixed-rate 和 entropy-constrained 两种情况。

### Shannon Lower Bound 相关

11. **C.E. Shannon**, "Coding theorems for a discrete source with a fidelity criterion", *IRE National Convention Record*, Part 4:142–163, 1959.
    > Rate-distortion theory 的奠基论文，首次定义了 $R(D)$ 并证明了基本性质。

12. **T. Linder & R. Zamir**, "On the asymptotic tightness of the Shannon lower bound", *IEEE Transactions on Information Theory*, 40(6):2026–2031, 1994.
    > 证明了 Shannon lower bound 在 $D \to 0$ 时的渐近紧性。

13. **T. Koch**, "The Shannon lower bound is asymptotically tight", *IEEE Transactions on Information Theory*, 62(1):615–647, 2016. (arXiv:1504.08245, 2015.)
    > 在更一般的条件下证明了 SLB 的渐近紧性，包括具有有限 differential entropy 的广泛信源类。

### Lattice Quantization

14. **J.H. Conway & N.J.A. Sloane**, *Sphere Packings, Lattices and Groups*, 3rd ed., Springer, 1999.
    > 格点理论（lattice theory）的权威参考书，包含大量与量化相关的格点构造和最优性结果。

15. **R. Zamir & M. Feder**, "On lattice quantization noise", *IEEE Transactions on Information Theory*, 42(4):1152–1159, 1996.
    > 证明了高维 lattice quantizer 的噪声在分布上趋近于 white Gaussian，支持了 Gersho's conjecture 在高维下的正确性。

### 神经网络量化（现代应用）

16. **Y. Bengio, N. Léonard, & A. Courville**, "Estimating or propagating gradients through stochastic neurons for conditional computation", *arXiv:1308.3432*, 2013.
    >  Straight-through estimator (STE) 的提出，使得量化操作可以在神经网络中端到端训练。

17. **A. Gholami et al.**, "A survey of quantization methods for efficient neural network inference", *arXiv:2103.13630*, 2021.
    > 神经网络量化方法的全面综述，涵盖了从 uniform quantization 到 VQ、binary neural network 的各种方案。
