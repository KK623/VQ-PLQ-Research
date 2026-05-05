# VQ + PLQ 知识库总纲：双时间线阅读指南

> 本文档是整个知识库的叙事骨架。它将 Vector Quantization（VQ，向量量化）与 Piecewise Linear Quantization（PLQ，分段线性量化）两条看似独立的研究脉络编织成一幅统一的历史图景，并为不同目标的读者提供入口指引。

---

## §0 引言

### 0.1 为什么将 VQ 与 PLQ 放在一起读

神经网络量化领域在过去七十年中分化出两条核心技术路线。**VQ** 从信息论中的向量量化出发，将高维空间划分为 Voronoi cell，用 codebook 中的代表向量逼近原始数据，其核心优势在于利用维度间的统计相关性，在低码率（low-rate） regime 下逼近 Shannon 率失真极限。**PLQ** 则从标量非均匀量化演化而来，通过在标量轴上设置分段断点（breakpoints），在不同区域分配不同密度的量化网格，以极低的硬件代价适配重尾（heavy-tailed）分布。

将二者并置阅读的价值在于：它们回答了同一问题的两个互补侧面——**如何在有限比特预算下，用最少的离散符号最忠实地表示连续张量**。VQ 的答案是"联合编码多个维度"；PLQ 的答案是"在不同区域使用不同粒度"。在 LLM 时代，这两条路线正以前所未有的方式交汇：outlier-aware 预处理（如 Hadamard 旋转）同时利好 VQ 的 codebook 效率与 PLQ 的分段精度；而硬件厂商对低精度浮点（FP4/FP6/FP8）的标准化，又使 PLQ 思想以"隐式分段非均匀量化器"的形式进入工业主流。

### 0.2 阅读地图

| 你的目标 | 建议起点 | 关键交叉阅读 |
|---|---|---|
| 快速了解历史脉络 | 本文档 §1–§6 | 按需跳转到对应论文子文档 |
| 做技术选型决策 | `comparison.md` §8 场景决策矩阵 | `context/hardware-cost.md` |
| 深入理解率失真理论 | `theory/rate-distortion.md` | `theory/lattice-and-high-dim.md` |
| 研究 LLM 量化前沿 | §5 第四卷 + §6 第五卷 | `context/outlier-aware-quant.md` |
| 设计硬件加速器 | `context/hardware-cost.md` + `context/mixed-precision-and-fp.md` | `papers/plq/2023-MX-microscaling.md` |

### 0.3 统一符号约定

本文档及所有子文档采用以下符号体系，数学公式使用 GitHub 兼容的 LaTeX：

- $R$：码率（bit per dimension / bit per weight）
- $D$：失真（通常指 MSE 或任务级性能退化）
- $k$：VQ 的向量维度
- $N = 2^{kR}$：VQ codebook 大小
- $J$：PLQ 的分段数
- $b_j$：第 $j$ 个 breakpoint
- $s_j$：第 $j$ 段的 scale
- bpw：bits per weight

### 0.4 范围声明

**本文档明确不覆盖以下内容**：
- 二值/三值网络（BNN / TWN）—— 属于极端量化子领域，与 VQ/PLQ 的方法论差异过大
- 混合精度搜索（如 HAWQ、AutoQ）—— 属于 NAS 范畴，非 quantizer 设计本身
- QAT 训练算法细节（如 STE、LSQ、PACT）—— 仅在与 PTQ 对比时提及，详见 `context/ptq-vs-qat.md`
- KV-cache 量化 —— 属于推理系统优化，非权重/激活 quantizer 设计
- FAISS 等向量检索系统的工程实现 —— 仅讨论其核心的 PQ/OPQ/AQ 算法
- 独立基准测试 —— 所有精度数值均来自已发表论文，本文档不做原始实验

---

## §1 第零卷 (1957–2009)：经典时代

### 1.1 Lloyd-Max 最优标量量化 (1957)

1957 年，Stuart P. Lloyd 在 Bell Labs 的内部备忘录中提出了标量最优量化的迭代算法；1960 年，Joel Max 独立发表了几乎相同的结果。Lloyd-Max 算法的核心洞察是：**最优标量量化器必须同时满足两个条件**——每个重建电平位于其对应区间的概率质心（centroid condition），每个判决边界位于相邻重建电平的中点（nearest-neighbor condition）。对于高斯或拉普拉斯分布，这意味着零附近的量化区间更细、尾部更粗，直接奠定了所有非均匀标量量化的理论基础。

详见 [`papers/plq/1957-LloydMax.md`](papers/plq/1957-LloydMax.md)。

### 1.2 LBG 向量量化 (1980)

1980 年，Linde、Buzo 和 Gray 将 Lloyd 的标量迭代推广到 $k$ 维向量空间，提出了 LBG 算法。该算法在向量空间中交替执行"最近邻分配"与"质心更新"，保证收敛到局部最优码本。LBG 是 k-means 聚类的直接前身，也是后续所有 VQ 方法（PQ、AQ、AQLM）在 codebook 训练阶段的算法基石。论文在语音编码场景下验证了 VQ 相对于标量量化的 2–4 dB 失真增益。

详见 [`papers/vq/1980-LBG.md`](papers/vq/1980-LBG.md)。

### 1.3 率失真直觉

Rate-distortion theory 为量化提供了信息论的上界。对于方差为 $\sigma^2$ 的高斯信源，Shannon 证明了 $D(R) = \sigma^2 \cdot 2^{-2R}$，即每增加 1 bit，MSE 下降为原来的 $1/4$（"6 dB per bit" 规则）。Zador (1963) 进一步将这一结果推广到 $k$ 维 VQ，揭示了 VQ 的核心优势：对于相关信源，$k$ 维 VQ 的失真以 $2^{-2R}$ 衰减，而 $k$ 次独立标量量化的失真以 $k \cdot 2^{-2R/k}$ 衰减。这一"维度增益"是 VQ 在极低码率下不可替代的理论根源。

详见 [`theory/rate-distortion.md`](theory/rate-distortion.md)。

### 1.4 交汇点：Scalar vs Vector —— 为什么标量主导了五十年？

Shannon 的源编码定理明确指出：向量量化在理论上优于标量量化。然而从 1957 年到 2007 年，标量量化（后来的 PLQ 前身）几乎完全主导了实际系统。这一悖论的根本原因并非理论缺陷，而是**工程约束的压倒性力量**。

第一，**存储与搜索成本**。LBG 算法的 codebook 规模 $N = 2^{kR}$ 随维度指数增长。在 1980 年代的语音编码中，8 维 VQ 的 codebook 已需数千条目；在图像压缩中，16 维 VQ 的 codebook 规模达到数百万，存储与最近邻搜索均不可行。相比之下，标量量化器仅需存储 $M$ 个重建电平，解码时无需查表。

第二，**硬件生态的锁定效应**。PCM 系统、JPEG、MPEG 等标准在诞生之初就选择了标量量化，数十年的硬件投资（DSP 芯片、ASIC 编解码器）形成了强大的路径依赖。即使 VQ 在理论上更优，替换整个硬件生态的成本也使其难以渗透。

第三，**高维数据的缺失**。在 2000 年之前，大多数信号处理应用处理的是一维语音或二维图像 patch，维度本身就不高，VQ 的理论增益有限。真正的高维数据（如 128 维 SIFT 特征、4096 维深度特征）直到 2010 年后才大规模出现——而这正是 VQ 复兴的契机。

因此，1957–2009 年的"标量时代"并非理论选择的产物，而是**维度灾难、硬件锁定与数据形态**三重约束下的历史必然。VQ 的潜力一直被封存，等待高维数据与计算能力的共同成熟。

---

## §2 第一卷 (2010–2014)：VQ 的黄金时代

### 2.1 Product Quantization (PQ, 2010)

2010 年，Jegou、Douze 和 Schmid 提出了 Product Quantization，通过 product structure 将高维向量压缩为极短码本索引，并配合 Asymmetric Distance Computation (ADC) 实现十亿级向量的亚秒级近似最近邻搜索。PQ 的核心创新是将 $D$ 维向量分解为 $M$ 个低维子空间，每个子空间独立训练 codebook，从而避免了全维码本的指数爆炸。在 $M=8, K=256$ 配置下，128 维 float 向量被压缩为 8 字节，压缩比达 64 倍，Recall@1 超过 95%。PQ 迅速成为大规模图像检索的事实标准。

详见 [`papers/vq/2010-PQ-Jegou.md`](papers/vq/2010-PQ-Jegou.md)。

### 2.2 Optimized Product Quantization (OPQ, 2013)

2013 年，Ge、He、Ke 和 Sun 在 PQ 之前加入了一个可学习的正交旋转矩阵 $R$，通过去相关化让 PQ 的"子空间独立"假设更接近真实数据分布。OPQ 的交替优化框架（k-means 更新 codebooks + Procrustes 更新旋转）保证了目标函数单调不增，recall@1 相比 PQ 提升 5–15%。OPQ 已成为 FAISS 等工业 ANN 库的默认预处理选项。

详见 [`papers/vq/2013-OPQ.md`](papers/vq/2013-OPQ.md)。

### 2.3 Additive Quantization (AQ, 2014)

2014 年，Babenko 和 Lempitsky 突破了 PQ 的子空间独立性限制，提出 Additive Quantization：使用 $M$ 个全 $D$ 维 codebook，重建时将选中的码字相加而非拼接。AQ 的表达能力随 $M$ 线性增长，在相同压缩率下 recall 提升约 10–20%。编码通过迭代坐标下降近似求解 NP-hard 的组合优化问题，训练过程有解析解，收敛稳定。AQ 是 AQLM (2024) 的直接理论前身。

详见 [`papers/vq/2014-AQ-Babenko.md`](papers/vq/2014-AQ-Babenko.md)。

### 2.4 交汇点：为什么这一时期 PLQ 几乎沉默？

2010–2014 年是 VQ 在计算机视觉领域大放异彩的五年，而 PLQ（作为神经网络量化工具）几乎完全缺席。这一不对称并非偶然，而是**问题性质与社区关注点的错位**所致。

在 CNN 时代（2012–2015），深度学习模型的参数量仅为数十 MB 到数百 MB，存储与带宽并非瓶颈。AlexNet 的 240 MB 以 FP32 存储，在当时的 GPU 上已能流畅推理；VGG-16 的 552 MB 虽显庞大，但尚未触及部署极限。更重要的是，**CNN 的权重分布相对规则**——卷积核参数近似高斯，批量归一化层稳定了激活动态范围，8-bit 均匀量化在多数场景下几乎无损。既然 uniform INT8 已足够好用，社区自然缺乏探索非均匀量化的动力。

PLQ 的真正舞台需要两个前提：一是模型大到 uniform 量化在 4-bit 及以下失效；二是权重/激活分布呈现强烈的非均匀性（如重尾、outlier）。这两个条件在 2015 年后才逐渐成熟——Deep Compression 首次将量化推到极限压缩区间，而 Transformer 的 LayerNorm + 残差连接则在 2017 年后制造了前所未有的激活 outlier。因此，PLQ 的沉默并非技术落后，而是**问题尚未成熟**。

与此同时，VQ 在 ANN 检索领域的成功得益于一个完全不同的应用场景：高维特征向量的紧凑表示。这里的"高维"（128–960 维）与"紧凑"（8–16 字节）之间的矛盾，恰好是 VQ 的甜点区。PQ、OPQ、AQ 的相继出现，本质上是 VQ 社区在回答"如何高效索引十亿级高维向量"——这一问题与神经网络压缩无关，却为后来的 LLM VQ 量化储备了全套算法工具箱。

---

## §3 第二卷 (2015–2019)：深度学习的量化觉醒

### 3.1 Deep Compression：VQ 进入神经网络 (2015)

2015 年，Han 等人提出了 Deep Compression，首次将 pruning、quantization 与 Huffman coding 三阶段系统性地串联，在 AlexNet/VGG-16 上实现了 35–49 倍压缩且精度不降。其量化阶段采用 1D k-means weight sharing——对每层权重做 k-means 聚类，相近权重共享同一个 centroid 值，存储时仅保留 cluster index 与极小的 codebook。这一思想直接催生了后续所有基于 VQ 的神经网络量化方法，从 AQLM 到 GPTVQ，底层逻辑均可追溯至此。

详见 [`papers/vq/2015-DeepCompression.md`](papers/vq/2015-DeepCompression.md)。

### 3.2 Log Quantization：PLQ 的先声 (2016)

2016 年，Miyashita 等人首次系统性地将 base-2 对数量化应用于 CNN 的权重与激活，证明 3–4 bit 非均匀量化即可逼近 FP32 精度。Log quantization 的核心直觉是：对 heavy-tailed 数据，对数网格比线性网格更高效——零附近更密、远处更疏，天然匹配神经网络权重的统计特性。此外，power-of-2 量化使乘法退化为 bit shift，硬件成本极低。Base-$\sqrt{2}$ 扩展进一步将粒度提升一倍，VGG-16 5-bit 权重仅损失 0.5% top-5 精度。

详见 [`papers/plq/2016-LogQuant-Miyashita.md`](papers/plq/2016-LogQuant-Miyashita.md)。

### 3.3 INQ：渐进式 Power-of-Two 量化 (2017)

2017 年，Zhou 等人提出 Incremental Network Quantization，通过"先固化重要权重、再让剩余权重补偿"的渐进策略，将 CNN 权重全部转为 power-of-2 且实现无损甚至提精。INQ 的增量冻结机制（50% → 75% → 87.5% → 100%）有效避免了 catastrophic forgetting，在 ResNet-50 5-bit 上提升 top-1 精度 1.59%。INQ 是 power-of-2 量化方向的里程碑，其硬件友好的 bit-shift 乘法被后续 FPGA 加速器广泛采用。

详见 [`papers/plq/2017-INQ.md`](papers/plq/2017-INQ.md)。

### 3.4 交汇点：VQ 用于存储压缩 vs PLQ 用于推理加速 —— 分歧之始

2015–2019 年是 VQ 与 PLQ 两条路线首次在神经网络领域同时登场，但它们的应用场景与目标从一开始就分道扬镳，这种分歧深刻影响了后续十年的研究格局。

**VQ 的定位是"存储压缩"**。Deep Compression 的三阶段流水线（prune → quantize → Huffman）追求的是模型体积的最小化，而非推理速度的最大化。k-means weight sharing 将权重压缩到 2–5 bit，但推理时仍需将索引解码为浮点值再参与计算——解码开销与稀疏矩阵的 irregular memory access 使其在硬件上难以加速。因此，VQ 在 CNN 时代的价值主要体现在移动端存储节省（OTA 更新、片上存储），而非推理吞吐提升。

**PLQ 的定位则是"推理加速"**。Log quantization 与 INQ 的 power-of-2 约束从一开始就以硬件友好为设计目标：乘法退化为 bit shift，可在 FPGA/ASIC 上消除数字乘法器。APoT (2019) 进一步将单一 power-of-2 扩展为加性组合，在保持 shift-add 优势的同时提升了表达能力。这些方法的优化目标不是压缩比，而是"在固定硬件预算下最大化精度"。

这一分歧的根源在于**量化器形式与硬件执行的映射关系**。PLQ 的 dequantization 仅需一次乘加（scale × quant + zero_point），可与 GEMM 天然融合；VQ 的查表-重构流程则需要独立的 kernel launch 与不规则内存访问。在 CNN 时代，batch size 通常较大（compute-bound），PLQ 的低开销优势显著；而 VQ 的高压缩比只有在 memory-bound 场景（如 batch=1 的 LLM 推理）中才能转化为速度优势——这一场景在 2019 年尚未成为主流。

因此，2015–2019 年的"分歧"本质上是**目标函数的差异**：VQ 优化 $\min \text{model\_size}$，PLQ 优化 $\max \text{throughput}$。两条路线各自演化，直到 2022 年后 LLM 的内存瓶颈将它们重新拉回到同一战场。

---

## §4 第三卷 (2019–2022)：PLQ 的成熟期

### 4.1 APoT：加性 Power-of-Two (2019)

2019 年，Li 等人提出 Additive Powers-of-Two Quantization，将 INQ 的单一 power-of-2 扩展为多个 power-of-2 的加性组合。APoT 的直觉是"多个稀疏网格的叠加产生致密网格"：每个权重可表示为 $n$ 个 PoT 项之和，新的可表示值出现在原有网格的间隙中，密度显著提升，同时每个 PoT 项仍对应一次 bit-shift，硬件极度友好。APoT 在 ResNet-50 W4A4 上达到 76.6% top-1，仅比 FP32 低 0.2%，是连接 INQ 与 general piecewise 量化的关键桥梁。

详见 [`papers/plq/2019-APoT-Li.md`](papers/plq/2019-APoT-Li.md)。

### 4.2 PWLQ：分段线性量化的奠基 (2020)

2020 年，Fang 等人提出 Post-training Piecewise Linear Quantization，首次将 piecewise affine mapping 系统性地引入 PTQ 场景。PWLQ 用单一切分点将权重分为两段：中心区域 $[-p, p]$ 使用细步长，尾部使用粗步长。论文从 MSE 最小化出发证明了期望误差关于 breakpoint $p$ 的凸性，确保全局最优解存在且唯一，并推导了 Gaussian/Laplacian 假设下的闭式近似。在 ResNet-50 W4A8 上，PWLQ 将 top-1 从 uniform 的 65.48% 提升至 74.28%，配合 bias correction 进一步达到 75.62%。

详见 [`papers/plq/2020-PWLQ-Fang.md`](papers/plq/2020-PWLQ-Fang.md)。

### 4.3 AdaRound 与 BRECQ：校准与舍入的精细化 (2019–2021)

PWLQ 解决的是"量化网格如何设计"，而 AdaRound (Nagel et al., 2020) 与 BRECQ (Li et al., 2021) 解决的是"网格确定后如何最优舍入"。AdaRound 为每个权重学习一个二进制变量决定向上或向下舍入，通过 soft mask 连续优化后硬化；BRECQ 引入块级重构与 Fisher 信息，在 PTQ 中实现接近 QAT 的精度。这些方法属于 PTQ 的"秘密调料"，与 PLQ 的 breakpoint 设计形成互补。

详见 [`context/calibration-and-rounding.md`](context/calibration-and-rounding.md)。

### 4.4 交汇点：为什么 VQ 在 DNN 领域沉寂了五年？

2015 年 Deep Compression 之后，VQ 在神经网络量化领域进入了长达五年的相对沉寂期。直到 2023 年 QuIP 的出现，VQ 才重新成为 LLM 量化的前沿方向。这五年的"真空"并非偶然，而是**高维 codebook 在 DNN 推理硬件上的结构性困境**所致。

第一，**codebook 规模的维度灾难**。Deep Compression 的 1D k-means 仅处理标量权重，codebook 规模可控（$k=16 \sim 256$）。但当 VQ 试图联合编码多维权重时，codebook 条目数随维度指数增长。对于 4 维 VQ 且每维 2 bit，codebook 已有 $2^8 = 256$ 个 4 维向量；对于 8 维 VQ，codebook 达 $2^{16} = 65536$ 个 8 维向量。在 2015–2019 年的 CNN 场景中，这种存储与查表开销难以被当时的硬件（ARM NEON、NVIDIA Pascal/Volta）高效支持。

第二，**GEMM 融合的根本障碍**。CNN 的推理核心是卷积/GEMM 运算。PLQ（包括 uniform quantization）的权重在逻辑上仍是规则网格上的标量，Tensor Core 可以直接处理；而 VQ 的权重以"索引 + codebook"的间接表示存在，必须先重构为稠密 FP16 矩阵才能送入 GEMM。这一重构步骤破坏了计算的流水线连续性，在 batch size 较大的 CNN 推理中，重构开销远超带宽收益。

第三，**问题性质的错配**。CNN 时代的量化需求是"在移动端实现实时推理"，核心矛盾是**算力不足**（compute-bound）。此时 4×–8× 的压缩比已足够（INT8/INT4），VQ 的 16×–32× 压缩是过度设计。而 LLM 时代的核心矛盾是**内存带宽不足**（memory-bound），VQ 的极限压缩比才成为刚需。这一转变发生在 2022 年前后，正是 VQ 重新崛起的时机。

因此，VQ 的五年沉寂不是技术失败，而是**硬件生态与问题性质的暂时错配**。当 LLM 将推理瓶颈从算力推向带宽，VQ 的高压缩比终于获得了转化为速度优势的舞台。

---

## §5 第四卷 (2022–2024)：LLM 量化爆发

### 5.1 Outlier-Aware 标量方法：GPTQ、SmoothQuant、AWQ

2022–2023 年，LLM 量化领域涌现出一类专门处理 outlier 的方法。GPTQ (Frantar et al., 2022) 基于 OBS 框架逐层更新权重，通过逆 Hessian 信息补偿量化误差；SmoothQuant (Xiao et al., 2022) 通过 per-channel scaling 将量化难度从激活迁移到权重；AWQ (Lin et al., 2023) 识别与大幅激活相连的 salient weight channel 并进行缩放保护。这些方法不修改 quantizer 形式（仍用 uniform INT4/INT8），而是通过预处理让数据适配 uniform grid，构成了与 VQ/PLQ 并列的第三条主线。

详见 [`context/outlier-aware-quant.md`](context/outlier-aware-quant.md)。

### 5.2 VQ 复兴：QuIP → QuIP# → AQLM → GPTVQ → VPTQ

2023 年，QuIP 首次通过 incoherence processing（随机 Hadamard 变换）配合 adaptive rounding，实现了 LLM 2-bit 量化且保持可用 perplexity。2024 年，VQ 方法呈爆发态势：

- **QuIP#** (Tseng et al., ICML 2024)：在 QuIP 基础上引入 $E_8$ lattice 向量量化，将 8 维权重组映射到最优 lattice 格点，4-bit 下接近 FP16 无损。
- **AQLM** (Egiazarian et al., ICML 2024)：将 2014 年的 Additive Quantization 首次成功应用于 LLM，通过 layer-specific codebook 与 end-to-end 优化，在 2-bit 下达到当时最优 perplexity。
- **GPTVQ** (van Baalen et al., ICML 2024)：将 GPTQ 的逐列框架扩展至非均匀向量量化，通过 Hessian 感知的 EM 初始化与逐通道 codebook，在单次 PTQ 中实现与 AQLM 竞争的性能，且速度快一个数量级。
- **VPTQ** (Liu et al., EMNLP 2024)：将二阶优化显式引入 VQ 全流程，通过 channel-independent 加权聚类与分解式 codebook 初始化，在 2-bit 下以 AQLM 10–20% 的量化时间达到 SOTA 精度。

详见 [`papers/vq/2023-QuIP.md`](papers/vq/2023-QuIP.md)、[`papers/vq/2024-QuIP-sharp.md`](papers/vq/2024-QuIP-sharp.md)、[`papers/vq/2024-AQLM.md`](papers/vq/2024-AQLM.md)、[`papers/vq/2024-GPTVQ.md`](papers/vq/2024-GPTVQ.md)、[`papers/vq/2024-VPTQ.md`](papers/vq/2024-VPTQ.md)。

### 5.3 PLQ 现代变体：MX / Microscaling、FP4、FP8

与此同时，PLQ 思想以低精度浮点格式的形式进入工业主流。MX (Microscaling) 格式通过 block-level shared exponent 将 per-tensor 与 per-element scaling 折中，MXFP4/6/8 以极低成本实现了 sub-8-bit 训练与推理的工业级精度。LLM-FP4 首次将 LLM 的权重与激活同时量化到 4-bit floating-point，核心创新在于将 per-channel activation scaling 重参数化为 weight 的指数偏置。FP8 (E4M3/E5M2) 已成为大模型训练的事实标准，获 NVIDIA Hopper/Blackwell、AMD MI300 等原生支持。

详见 [`papers/plq/2023-MX-microscaling.md`](papers/plq/2023-MX-microscaling.md)、[`papers/plq/2023-LLM-FP4.md`](papers/plq/2023-LLM-FP4.md)、[`papers/plq/2024-FP-formats.md`](papers/plq/2024-FP-formats.md)、[`context/mixed-precision-and-fp.md`](context/mixed-precision-and-fp.md)。

### 5.4 校准与舍入的共同进化

无论 VQ 还是 PLQ，现代 LLM 量化都离不开精细的校准与舍入策略。AdaRound 将取整决策从启发式提升为可优化问题；GPTQ 的 OBS 重构框架是 quantizer-agnostic 的，可直接套用于 PLQ 或 VQ；AQLM 的交替优化（codebook 更新 + 索引分配）与 AdaRound 的"soft 到 hard"思路异曲同工。这些 PTQ 技术的成熟，为 VQ 与 PLQ 在 LLM 上的成功提供了共同的方法论基础。

详见 [`context/calibration-and-rounding.md`](context/calibration-and-rounding.md)、[`context/ptq-vs-qat.md`](context/ptq-vs-qat.md)。

### 5.5 交汇点：Outlier-Aware 标量与向量量化为何殊途同归？

2022–2024 年的 LLM 量化 landscape 呈现出一种深刻的收敛趋势：outlier-aware 标量方法（GPTQ、SmoothQuant、AWQ、QuaRot）与 VQ 方法（QuIP、QuIP#、AQLM、GPTVQ）虽然技术路径迥异，却在底层洞察上达成了惊人的一致——**one size does not fit all**。

Outlier-aware 标量方法的核心洞见是：transformer 的激活存在极端 outlier，uniform quantization 的全局网格无法同时覆盖 outlier 与保护正常数值。因此，它们通过 scaling、rotation 或 selective protection 对数据分布进行预处理，使 uniform grid 在局部区域获得有效的非均匀粒度。SmoothQuant 的 per-channel scaling 等价于给每个 channel 分配独立的 scale；AWQ 的 salient weight 保护等价于给重要权重分配更精细的量化步长；QuaRot 的 Hadamard 旋转则将 outlier 能量分散到所有维度，使每个维度上的 uniform grid 都能更高效地工作。

VQ 方法则从另一个方向抵达了同一终点。QuIP 的 incoherence processing 通过 Hadamard 旋转将权重"打散"为近似 i.i.d. 高斯分布，消除了结构化 outlier；QuIP# 的 $E_8$ lattice 在高维空间中用最优 packing 覆盖球状分布；AQLM 的 layer-specific codebook 自动学习每层的权重分布形状，在 outlier 区域自然分配更稀疏的码字、在密集区域分配更密集的码字。这些机制都不需要显式检测 outlier——codebook 的自适应分布本身就是对非均匀性的最优响应。

**殊途同归的深层原因**在于：两条路线都认识到，LLM 权重与激活的分布具有强烈的**结构性非均匀性**（structured non-uniformity），这种非均匀性无法被单一全局参数捕捉。Outlier-aware 方法通过预处理将非均匀性"压平"，再交给 uniform quantizer；VQ 方法通过高维联合编码直接拥抱非均匀性。二者在哲学上互补：前者更轻量、更针对 LLM 的特定结构；后者更通用、更逼近信息论极限。未来的最优方案很可能是二者的融合——如 rotation 预处理 + VQ/PLQ 量化 + 混合精度保护的层次化组合。

---

## §6 第五卷 (2024–2026)：当下与前沿

### 6.1 QTIP：Trellis-Coded Quantization (2024)

2024 年，Tseng 等人提出 QTIP，将 1990 年代的 Trellis-Coded Quantization (TCQ) 与 incoherence processing 结合，用 Viterbi 算法实现超高维（>100D）量化。QTIP 的核心洞察是：trellis 的维度增益来自状态约束的"记忆"效应，而非显式高维 codebook，因此可以在保持 tractable 编码/解码复杂度的同时处理远超 lattice VQ 的维度。在 2-bit LLaMA-2 上，QTIP 将 perplexity gap 相比 QuIP# 大致减半，codebook 大小仅 2 KiB（可放入 L1 cache）。QTIP 标志着"数学量化"（mathematical quantization）在 LLM 压缩中的新高峰。

详见 [`papers/vq/2024-QTIP.md`](papers/vq/2024-QTIP.md)。

### 6.2 PV-Tuning 与量化-微调融合

当前社区正探索将量化与参数高效微调（PEFT）融合的方向。VQ 的 codebook 结构与 LoRA 的低秩更新存在天然张力：若基础权重以索引 + codebook 形式存储，LoRA 增量需作用于重构后的稠密权重，或需更新 codebook 条目。PLQ 的 per-channel scale 与 LoRA 则更为兼容，工业部署中常见"PLQ 基础权重 + FP16 LoRA adapter"的混合方案。将量化与微调统一为端到端优化问题，是 2025–2026 年的重要前沿。

详见 [`context/ptq-vs-qat.md`](context/ptq-vs-qat.md) §4.5。

### 6.3 混合标量-向量方案

当前文献中尚未出现系统性的"VQ + PLQ"混合量化方案，但理论上是可行的。潜在方向包括：粗粒度 VQ + 细粒度 PLQ 残差修正；PLQ 预处理（如 PWLQ 非均匀变换）+ lattice VQ 联合编码；或对 outlier 严重的层使用 VQ、对分布平滑的层使用 PLQ 的分层混合策略。这些方向的研究空白既是挑战也是机遇。

详见 `comparison.md` §9.2。

### 6.4 开放问题

1. **硬件友好型 VQ**：NVIDIA Blackwell 支持 MXFP4/6/8，但尚未原生支持任何 VQ 格式。如何设计类似 QTIP bitshift trellis 的硬件友好型 VQ 编码，是算法-硬件协同设计的关键问题。
2. **训练感知型 PLQ**：低比特训练（W4A4G4、W6A6G6）主要围绕 PLQ/FP 格式展开，VQ 在训练中的角色几乎空白。能否设计端到端可微分的 VQ 训练方案？
3. **极限压缩的理论边界**：2-bit 已接近可用，1-bit 是否可能？VQ 的维度增益在 1-bit 下是否仍能抵消标量量化的信息损失？
4. **跨架构泛化**：当前 VQ/PLQ 方法主要针对 Transformer，对 Mamba、RWKV 等新架构的适用性尚未充分探索。

---

## §7 总结

### 7.1 两条路线的历史轨迹

- **VQ**：1957 Lloyd-Max（标量原点）→ 1980 LBG（向量推广）→ 2010 PQ（ANN 检索）→ 2014 AQ（叠加编码）→ 2015 Deep Compression（DNN 存储压缩）→ 2023 QuIP（LLM 2-bit）→ 2024 AQLM/GPTVQ/VPTQ/QuIP#/QTIP（LLM VQ 爆发）
- **PLQ**：1957 Lloyd-Max（非均匀标量）→ 2016 LogQuant（对数网格）→ 2017 INQ（power-of-2）→ 2019 APoT（加性组合）→ 2020 PWLQ（分段线性 PTQ）→ 2023 MX/LLM-FP4（工业标准化）→ 2024 FP8/FP6/FP4（硬件原生支持）

### 7.2 核心结论

1. **比特宽度决定范式**：VQ 的甜点区在 $\leq$ 3 bit（尤其 2 bit），PLQ 的甜点区在 4–8 bit。详见 `comparison.md` §3。
2. **预处理是共同关键**：Hadamard 旋转 / incoherence processing 同时利好 VQ 与 PLQ，是 LLM 时代量化的"通用基础设施"。
3. **硬件成本不可忽视**：PLQ 胜在 kernel 成熟度与通用性，VQ 胜在极限压缩与带宽节省。选择取决于 batch size、序列长度与目标平台。详见 `comparison.md` §5 与 `context/hardware-cost.md`。
4. **PTQ 已成为主流**：LLM 时代重新训练成本过高，VQ 与 PLQ 的成功均取决于其作为 PTQ 技术的成熟度。详见 `context/ptq-vs-qat.md`。

### 7.3 下一步阅读建议

- **想快速做技术决策**：直接阅读 `comparison.md` §8 场景决策矩阵。
- **想理解率失真理论**：阅读 `theory/rate-distortion.md` §2 经典结果，重点关注 Zador's formula 与 Bennett's integral。
- **想深入某篇论文**：所有论文子文档均遵循统一模板（背景→直觉→数学→算法→实验→影响），可直接跳转。
- **想了解硬件部署**：阅读 `context/hardware-cost.md` §3–§4，重点关注 GEMM fusion 与盈亏平衡点分析。

---

## 附录

### A. 符号表

| 符号 | 含义 | 首次出现 |
|------|------|---------|
| $R$ | 码率（bit/dimension 或 bit/weight） | §0.3 |
| $D$ | 失真（MSE 或任务性能退化） | §0.3 |
| $k$ | VQ 向量维度 | §0.3 |
| $N$ | Codebook 大小，$N = 2^{kR}$ | §1.2 |
| $J$ | PLQ 分段数 | §0.3 |
| $b_j$ | 第 $j$ 个 breakpoint | §0.3 |
| $s_j$ | 第 $j$ 段的 scale | §0.3 |
| bpw | bits per weight | §0.3 |
| $\Delta$ | Packing density | `theory/lattice-and-high-dim.md` |
| $G(\Lambda)$ | Lattice normalized second moment | `theory/lattice-and-high-dim.md` |
| RHT | Randomized Hadamard Transform | `papers/vq/2023-QuIP.md` |
| TCQ | Trellis-Coded Quantization | `papers/vq/2024-QTIP.md` |

### B. 缩略语表

| 缩略语 | 全称 | 说明 |
|--------|------|------|
| VQ | Vector Quantization | 向量量化 |
| PLQ | Piecewise Linear Quantization | 分段线性量化 |
| PQ | Product Quantization | 乘积量化 |
| OPQ | Optimized Product Quantization | 优化乘积量化 |
| AQ | Additive Quantization | 加性量化 |
| AQLM | Additive Quantization for Large Language Models | LLM 加性量化 |
| GPTVQ | GPTQ + Vector Quantization | 逐列 VQ 量化 |
| VPTQ | Vector Post-Training Quantization | 极端低比特 VQ |
| QTIP | Quantization with Trellises and Incoherence Processing | 网格编码量化 |
| INQ | Incremental Network Quantization | 渐进网络量化 |
| APoT | Additive Powers-of-Two | 加性二次幂量化 |
| PWLQ | Piece-Wise Linear Quantization | 分段线性量化 |
| MX | Microscaling | 微缩放格式 |
| PTQ | Post-Training Quantization | 训练后量化 |
| QAT | Quantization-Aware Training | 量化感知训练 |
| FP | Floating-Point | 浮点格式 |
| ADC | Asymmetric Distance Computation | 非对称距离计算 |
| ANN | Approximate Nearest Neighbor | 近似最近邻 |
| STE | Straight-Through Estimator | 直通估计器 |
| OBS | Optimal Brain Surgeon | 最优脑外科医生 |
| MSE | Mean Squared Error | 均方误差 |
| SNR | Signal-to-Noise Ratio | 信噪比 |
| SLB | Shannon Lower Bound | Shannon 下界 |

### C. 关键参考文献

1. S. P. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Information Theory*, 1982 (orig. 1957). — 标量最优量化原点
2. Y. Linde, A. Buzo, R. M. Gray, "An algorithm for vector quantizer design," *IEEE Trans. Communications*, 1980. — LBG 算法，VQ 基石
3. H. Jegou et al., "Product quantization for nearest neighbor search," *IEEE TPAMI*, 2011. — PQ，十亿级 ANN 检索标准
4. S. Han et al., "Deep compression," *ICLR*, 2016. — VQ 进入神经网络
5. D. Miyashita et al., "CNNs using logarithmic data representation," *arXiv*, 2016. — Log quantization，PLQ 先声
6. A. Zhou et al., "Incremental network quantization," *ICLR*, 2017. — INQ，渐进 power-of-2 量化
7. Y. Li et al., "Additive powers-of-two quantization," *ICLR*, 2020. — APoT
8. J. Fang et al., "Post-training piecewise linear quantization," *ECCV*, 2020. — PWLQ，PLQ 奠基
9. E. Frantar et al., "GPTQ," *ICLR*, 2023. — OBS 逐层量化，PTQ 强 baseline
10. J. Chee et al., "QuIP," *NeurIPS*, 2023. — Incoherence processing + 2-bit LLM
11. V. Egiazarian et al., "AQLM," *ICML*, 2024. — AQ 首次应用于 LLM
12. A. Tseng et al., "QuIP#," *ICML*, 2024. — $E_8$ lattice + LLM 量化
13. A. Tseng et al., "QTIP," *NeurIPS*, 2024. — Trellis-coded quantization
14. B. D. Rouhani et al., "Microscaling formats," *arXiv*, 2023. — MXFP 工业标准
15. A. Gersho & R. M. Gray, *Vector Quantization and Signal Compression*, Kluwer, 1992. — VQ 经典教材
