# Calibration 与 Rounding：PTQ 的"秘密调料"

## 1. 这个主题为什么存在

Post-training quantization（PTQ）的核心承诺是：无需重新训练，仅用少量 calibration 数据即可将预训练模型压缩到低位宽。然而，即便 scale 与 zero_point 已经通过 calibration 确定，**rounding（舍入）决策**仍然是一个被低估的瓶颈。

考虑一个简单例子：某个权重经缩放后为 `2.4`，round-to-nearest 得到 `2`；另一个权重为 `2.6`，得到 `3`。单独看每个权重，这都是局部最优决策。但当这些舍入后的权重乘以输入激活并求和时，**局部最优的舍入组合未必是全局最优的**。两个权重各自舍入到最近整数，可能导致层输出的误差相互叠加而非抵消，最终使模型精度显著下降。

因此，现代 PTQ 的研究实际上在两个维度上并行推进：

1. **Calibration（标定）**：如何根据少量数据确定每个张量的量化参数（scale、zero_point、分段断点）。
2. **Rounding（舍入）**：在量化参数已定的前提下，如何做出全局最优的舍入决策，甚至通过调整未量化权重来补偿已量化权重引入的误差。

这两个方向共同构成了 PTQ 的"secret sauce"——也是 VQ 与 PLQ 方法在实际部署中能否达到理论精度的关键分水岭。

## 2. 关键工作时间线

| Year | Method | Type | Key Idea |
|---|---|---|---|
| 2019 | OMSE | Calibration | 以最优均方误差（MSE）为目标求解 clipping range，替代简单的 min-max |
| 2020 | AdaRound | Rounding | 为每个权重学习一个二进制变量，决定"向上舍入还是向下舍入"，通过 soft mask 连续优化后硬化 |
| 2020 | Percentile | Calibration | 采用 99.99% 分位数作为动态范围上限，主动忽略极端 outlier，提升对异常值的鲁棒性 |
| 2021 | BRECQ | Rounding | 以 block 为单位进行 reconstruction，利用 Fisher 信息指导权重更新，实现块级误差补偿 |
| 2022 | QDrop | Rounding | 在 calibration 阶段随机 drop 量化激活，引入正则化效果，缓解低位宽下的过拟合 |
| 2022 | GPTQ | Rounding | 将 Optimal Brain Surgeon（OBS）应用于 PTQ：逐权重量化后，用解析公式更新剩余未量化权重以补偿误差 |
| 2023 | AWQ | Calibration | 在小规模 calibration set 上进行网格搜索，寻找最优的 per-channel scaling factor，保护"salient weight" |
| 2024 | QuIP | Rounding | 先对权重进行 incoherence processing（随机正交变换打散相关性），再执行 adaptive rounding，降低量化误差的结构性影响 |

这条时间线清晰展示了 PTQ 从"简单统计标定"到"精细舍入优化"再到"重构补偿"的演进脉络。OMSE 与 Percentile 解决了"范围怎么定"的问题；AdaRound 与 BRECQ 解决了"定了范围之后怎么舍入"的问题；GPTQ 与 QuIP 则进一步将问题拓展为"舍入后如何用剩余自由度补偿误差"。

## 3. 核心机制

PTQ 的优化可以归纳为三个递进的层次：标定范围、舍入策略、误差重构。

### 3.1 Calibration：确定量化范围

Calibration 的本质是：在模型前向传播过程中收集激活统计量，进而为每个待量化张量确定动态范围。

常见的标定策略包括：

- **Min-max**：直接使用观测到的最小值与最大值作为量化范围。实现最简单，但对 outlier 极度敏感——一个异常大的激活值即可将整个范围的精度拉低。
- **Percentile**：采用 99.9% 或 99.99% 分位数作为范围上限，主动截断极端 outlier。这是工业界最广泛使用的策略之一，在精度与鲁棒性之间取得了良好平衡。
- **MSE-optimal（如 OMSE）**：求解区间 `[a, b]`，使得量化后的张量与原张量之间的 MSE 最小。这通常通过直方图搜索或解析近似完成，比 min-max 更精细，但计算开销也更高。

对于 PLQ（Piecewise Linear Quantization），calibration 的职责更进一步：它不仅需要确定整体范围，还需要确定**分段断点（breakpoints）**。这些断点通常基于激活分布的百分位数或聚类结果来放置——outlier 越稀疏的区域，断点间隔越大；数据密集的区域，断点间隔越小。断点的选择直接决定了 PLQ 的表达能力：过多的分段会增加硬件实现复杂度与存储开销，过少的分段则无法有效覆盖长尾分布中的 outlier。因此，PLQ 的 calibration 本质上是一个在"精度收益"与"硬件成本"之间的联合优化问题。

### 3.2 Rounding：舍入策略

标准舍入是 round-to-nearest：对缩放后的值 `x/s` 取最近整数。AdaRound 的核心洞见在于：**这个局部最优决策可以且应该被全局优化**。

AdaRound 为每个权重引入一个二进制变量 `v_i ∈ {0, 1}`，实际舍入操作为：

```
round(x_i / s + v_i)
```

其中 `v_i = 0` 表示"向下舍入"，`v_i = 1` 表示"向上舍入"。优化目标是在 calibration 数据上最小化层输出的 MSE。

关键 trick 在于：优化过程中将 `v_i` 松弛为连续变量 `[0, 1]`，配合一个温度系数逐渐退火的 soft mask（类似 Gumbel-softmax 的思想），使得整个问题可以通过梯度下降求解。优化结束后再将 `v_i` 硬化为 `0` 或 `1`。值得注意的是，AdaRound 的优化仅作用于 rounding 决策，而不改变 scale 与 zero_point——这意味着它可以在任何已标定的量化器之上作为后处理步骤叠加使用，无需重新收集激活统计量。

**数学形式化**：给定权重矩阵 `W`、scale `s`、calibration 激活 `X`，AdaRound 求解：

$$\min_{V} \|W_{\text{orig}} X - \text{round}(W/s + V) \cdot s \cdot X\|_F^2$$

其中 `V` 是 rounding 决策矩阵（元素为 `0` 或 `1`），`X` 是从 calibration set 收集的输入激活。这个目标函数直接度量了"原始层输出"与"量化后层输出"之间的 Frobenius 范数差异，将 rounding 问题转化为一个以校准数据为监督的优化问题。

### 3.3 Reconstruction：补偿误差

Rounding 解决的是"如何最优地舍入"，而 reconstruction 解决的是"舍入后如何弥补损失"。

- **BRECQ** 将模型划分为若干 block（如一个 residual block），先量化整个 block 的权重，然后固定这些量化值，通过最小化 block 输出误差来重构 block 内尚未量化的权重。它引入 Fisher 信息作为权重重要性的度量，优先保护对输出影响大的权重。
- **GPTQ** 采用更激进的策略：逐行（或逐列）量化权重矩阵，每次量化一个权重 `w_i` 后，立即用 Optimal Brain Surgeon（OBS）的解析公式更新该行中所有尚未量化的权重。核心洞察是：量化 `w_i` 引入的误差可以被同一行中其他权重的调整所"吸收"。

GPTQ 的优势在于它是**quantizer-agnostic**的——无论底层使用 uniform quantization、PLQ 还是 VQ，OBS 的补偿框架都可以直接套用。这也是 GPTQ 能在 GPT 系列大模型上迅速普及的原因之一。从计算复杂度来看，GPTQ 的 OBS 更新是解析形式的，每行仅需一次矩阵求逆（或利用逆矩阵的递推公式避免重复计算），因此即使面对数百亿参数的模型，也能在单张 GPU 上于数小时内完成全部权重的量化与重构。

## 4. 与 VQ / PLQ 主线的连接

### PLQ 与 Calibration

PLQ 的 calibration 负担比 uniform quantization 更重。以 PWLQ 为代表的方法需要同时确定：

1. **分段断点**：通常基于 activation 分布的百分位数或聚类结果。
2. **每段的 scale 与 zero_point**：在断点确定后，对每一段独立执行标准标定流程。

Percentile 方法对 PLQ 尤为重要，因为 outlier 的分布直接决定了断点应该放在哪里。如果 outlier 集中在尾部，PLQ 可以在尾部设置较宽的分段，而在数据密集区设置较细的分段，从而在不增加总 bit-width 的前提下显著降低量化误差。此外，PLQ 的 calibration 还需要考虑各分段之间的连续性约束：相邻分段的量化函数在断点处应保证输出一致，否则会在推理过程中引入额外的分段边界误差。这一约束使得 PLQ 的标定问题比 uniform quantization 的标定问题更具结构性。

### VQ 与 Calibration

VQ（Vector Quantization）方法的 calibration 目标与标量量化有本质不同：VQ 不是为每个标量找 scale，而是为**向量码本（codebook）**优化。以 AQLM 为例，其 calibration 过程是一个交替优化：

1. 固定 codebook，为每个权重向量分配最优码字（assignment）。
2. 固定 assignment，以 closed-form 更新 codebook 条目。

这个过程与 AdaRound 的"soft 到 hard"思路异曲同工：AQLM 在优化 codebook 时允许连续的中间状态，最终收敛到离散的码字分配。

### Rounding 在 PLQ 与 VQ 中的差异

- **PLQ 中的 rounding**：在每个分段内部，PLQ 通常仍使用 round-to-nearest。理论上，AdaRound 可以扩展到 PLQ（即为每个分段内的每个权重学习独立的 rounding 决策），但文献中很少这样做，主要原因是 PLQ 的分段结构已经显著降低了舍入误差，进一步优化的收益递减。从另一个角度看，PLQ 的分段边界本身已经提供了一种"粗粒度rounding"：权重根据大小被分配到不同分段，再在段内执行细粒度舍入，这种两级结构在多数场景下已足够高效。
- **VQ 中的 rounding**：VQ 没有传统意义上的"rounding"，取而代之的是 **assignment**（将权重向量映射到最近的 codebook 条目）。AdaRound 的 VQ 类比物将是：先学习"soft assignment"（如用注意力权重混合多个码字），然后在最后硬化为单一码字分配。这正是一些近期 VQ 方法的探索方向。与 PLQ 不同，VQ 的 assignment 决策空间更大：每个向量可以选择码本中的任意条目，而非仅仅"向上或向下"两个方向，因此 VQ 的 soft-to-hard 优化通常需要更复杂的松弛策略（如 straight-through estimator 或 Gumbel-softmax）。

### GPTQ 的通用性

GPTQ 的 OBS 重构框架与量化器的具体形式无关。对于 PLQ，GPTQ 可以在每一段量化后更新该段内未量化的权重；对于 VQ，GPTQ 可以在每次向量量化后更新同一行中尚未量化的向量。这种通用性使 GPTQ 成为连接 uniform PTQ、PLQ 与 VQ 的桥梁技术。

## 5. 速查与延伸阅读

### 核心论文

- Nagel et al., "Up or Down? Adaptive Rounding for Post-Training Quantization", ICML 2020. AdaRound 的原始论文，提出了 per-tensor rounding 的 soft optimization 框架。
- Li et al., "BRECQ: Pushing the Limit of Post-Training Quantization", ICLR 2021. 将 block-wise reconstruction 与 Fisher 信息结合，系统性地提升了 PTQ 精度天花板。
- Wei et al., "QDrop: Regularly Dropping Quantization for Extremely Low-bit Post-Training Quantization", ICLR 2022. 通过随机 drop 量化激活引入正则化，在 2-bit 及更低设置下取得突破。
- Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", 2022. 将 OBS 引入 PTQ，成为大模型量化的标配后处理步骤。

### 速查要点

| 概念 | 一句话定义 |
|---|---|
| Calibration | 用少量数据收集统计量，确定量化参数（scale、zero_point、断点） |
| Min-max | 用观测到的实际极值作为范围，简单但对 outlier 敏感 |
| Percentile | 用高分位数（如 99.99%）作为范围上限，主动忽略极端值 |
| AdaRound | 为每个权重学习二进制舍入决策，通过 soft mask 连续优化 |
| BRECQ | 以 block 为单位量化并重构，利用 Fisher 信息保护重要权重 |
| GPTQ | 逐权重量化 + OBS 更新未量化权重，quantizer-agnostic 的重构方法 |
| Soft 到 Hard | AdaRound 与 VQ 共用的优化技巧：先连续松弛，再离散硬化 |
| Quantizer-agnostic | GPTQ 的特性：不依赖具体量化形式（uniform / PLQ / VQ 均可） |

### 与 VQ/PLQ 的交叉阅读

- 若关注 PLQ 的断点选择策略，可延伸阅读 `context/outlier-aware-quant.md` 中关于 outlier 处理与分段设计的讨论。
- 若关注 VQ 的码本优化与 assignment 机制，可结合 `context/ptq-vs-qat.md` 中关于 PTQ 与 QAT trade-off 的分析，理解为什么 VQ 方法通常需要更复杂的 calibration 流程。
- 若关注 GPTQ 的 OBS 公式推导与实现细节，建议直接阅读 Frantar et al. 的原始论文，其中详细说明了如何利用逆矩阵的递推更新将每行复杂度控制在 O(d^2)，其中 d 为输入维度。
