# Additive Quantization for Extreme Vector Compression (AQ)

> **Authors**: Artem Babenko, Victor Lempitsky
> **Venue / Year**: CVPR 2014
> **Link**: [IEEE Xplore](https://ieeexplore.ieee.org/document/6909639)
> **一句话定位**: 突破 Product Quantization 的子空间独立性限制，将多个全维 codebook 的码字相加而非拼接，在相同压缩率下获得显著更优的重建质量，是 VQ 从"拼接"走向"叠加"的关键转折。

## 1. 背景与动机

Product Quantization (PQ) 将高维向量切分为 $M$ 个互不重叠的子空间，在每个子空间内独立训练一个 codebook。其重建方式为拼接：

$$\hat{x} = \big[ c_{1}[i_1] \;|\; c_{2}[i_2] \;|\; \cdots \;|\; c_{M}[i_M] \big]$$

其中每个 $c_j[i_j] \in \mathbb{R}^{D/M}$，最终拼接成一个 $D$ 维向量。这一设计的根本局限在于：**每个原始维度仅被一个 codebook 量化**，不同子空间之间的相关性被完全丢弃。当数据维度之间存在强 correlation 时，PQ 的重建质量受到根本性的限制——无论子空间内如何精细量化，跨子空间的结构信息都无法被捕捉。

以图像特征为例：SIFT 描述子的不同维度对应不同位置的梯度，相邻位置之间天然存在空间相关性。PQ 的硬切分将相关维度割裂，导致量化失真增大。OPQ 通过旋转去相关缓解了这一矛盾，但并未改变 PQ "拼接"的本质结构。一个自然的问题由此浮现：能否让每个 codebook 都作用于全 $D$ 维空间，通过叠加而非拼接来重建原始向量？AQ 正是对这一问题的回答。

## 2. 核心思想 (Intuition)

AQ 的核心洞察极其简洁：**不再将向量切分为子空间，而是使用 $M$ 个全 $D$ 维的 codebook，重建时将所有选中的码字相加**。即：

$$\hat{x} = c_{1}[i_1] + c_{2}[i_2] + \cdots + c_{M}[i_M]$$

其中每个 $c_j[i_j] \in \mathbb{R}^D$。这一改变带来了根本性的表达能力提升：

- **PQ 的拼接**：$M$ 个 codebook 各负责 $D/M$ 维，总自由度为 $M \cdot K \cdot (D/M) = K \cdot D$；
- **AQ 的叠加**：$M$ 个 codebook 各负责 $D$ 维，总自由度为 $M \cdot K \cdot D$。

更重要的是，叠加使每个 codebook 都能影响所有维度，从而**捕捉跨维度的相关性**。例如，codebook 1 可以学习"整体亮度偏移"，codebook 2 学习"边缘方向模式"，codebook 3 学习"纹理细节"——这些模式天然地分布在所有维度上，无法被局限于某个子空间。

代价是编码复杂度急剧上升：PQ 的编码是 $M$ 个独立的最近邻搜索（每个在 $D/M$ 维），而 AQ 需要在 $K^M$ 种组合中找到最优解，这是 NP-hard 的。AQ 的解决之道是**迭代坐标下降**（iterative coordinate descent）：固定 $M-1$ 个 codebook 的选择，仅优化剩余一个，循环直至收敛。这一近似策略在实践中被证明足够高效且有效。

## 3. 数学表述

设 $M$ 个 codebooks 为 $\{C_j\}_{j=1}^M$，每个 codebook 包含 $K$ 个 $D$ 维码字：

$$C_j = \{c_{j,1}, c_{j,2}, \ldots, c_{j,K}\} \subset \mathbb{R}^D$$

**重建公式**：

$$\hat{x}(i_1, i_2, \ldots, i_M) = \sum_{j=1}^{M} c_{j, i_j}$$

**编码目标**（NP-hard）：

$$\min_{i_1, \ldots, i_M} \; \left\| x - \sum_{j=1}^{M} c_{j, i_j} \right\|^2$$

**近似编码——迭代坐标下降**：
固定除第 $j$ 个 codebook 外的所有索引 $\{i_m\}_{m \neq j}$，定义 residual：

$$r_j = x - \sum_{m \neq j} c_{m, i_m}$$

则最优的 $i_j$ 为：

$$i_j = \arg\min_{k \in [K]} \| c_{j,k} - r_j \|^2$$

循环遍历 $j = 1, \ldots, M$ 直至收敛。也可采用 **beam search**：在每一步保留 top-$B$ 个部分解，以可控的复杂度换取更优的编码质量。

**Codebook 优化（训练）**：
固定所有编码分配，对每个 codebook 中的每个码字 $c_{j,k}$，收集所有使用该码字的向量，更新为最小二乘最优解：

$$c_{j,k} = \frac{1}{|\{i : i_j = k\}|} \sum_{i : i_j = k} \left( x_i - \sum_{m \neq j} c_{m, i_m^{(i)}} \right)$$

即：将该码字负责的所有向量的 residual 取平均。训练过程在"编码（固定 codebooks）"与"更新 codebooks（固定编码）"之间交替进行，直至收敛。

## 4. 算法步骤 / 伪代码

```python
import numpy as np

def aq_encode(x, codebooks, max_iter=10):
    """
    x: (D,) query vector
    codebooks: list of M (K, D) arrays
    Returns: indices (M,) minimizing reconstruction error
    """
    M = len(codebooks)
    K = codebooks[0].shape[0]
    indices = np.random.randint(0, K, M)
    
    for _ in range(max_iter):
        for j in range(M):
            # Fix all other codebooks, compute residual
            residual = x.copy()
            for m in range(M):
                if m != j:
                    residual -= codebooks[m][indices[m]]
            # Find closest codeword in codebook j
            dists = np.linalg.norm(codebooks[j] - residual, axis=1)
            indices[j] = np.argmin(dists)
    
    return indices

def aq_train(X, M, K, max_iter=50):
    """
    X: (N, D) training data
    M: number of codebooks
    K: codewords per codebook
    """
    N, D = X.shape
    # Initialize codebooks (small random or via PQ pre-training)
    codebooks = [np.random.randn(K, D).astype(np.float32) * 0.01 for _ in range(M)]
    
    for t in range(max_iter):
        # Encode all vectors
        codes = [aq_encode(X[i], codebooks) for i in range(N)]
        codes = np.stack(codes)
        
        # Update each codebook via least squares
        for j in range(M):
            for k in range(K):
                mask = codes[:, j] == k
                if mask.any():
                    residuals = []
                    for i in np.where(mask)[0]:
                        r = X[i] - sum(
                            codebooks[m][codes[i, m]] for m in range(M) if m != j
                        )
                        residuals.append(r)
                    codebooks[j][k] = np.mean(residuals, axis=0)
    
    return codebooks
```

坐标下降编码每轮需 $M$ 次在 $K$ 个 $D$ 维码字中搜索最近邻，复杂度为 $O(M \cdot K \cdot D)$，通常 5-10 轮即可收敛。Codebook 更新的最小二乘步骤有 closed-form 解，无需迭代优化器。

## 5. 关键创新点

1. **全维 codebook 叠加**：突破 PQ 子空间切分的限制，让每个 codebook 作用于完整的 $D$ 维空间。叠加操作使所有 codebook 共同影响每个维度，从而捕捉跨维度相关性，表达能力随 $M$ 线性增长而非被 $D/M$ 限制。

2. **迭代坐标下降编码**：将 NP-hard 的组合优化问题分解为一系列可精确求解的单变量子问题。固定 $M-1$ 个 codebook 仅优化一个，循环直至收敛。该策略在编码质量与计算成本之间取得了良好平衡，也可扩展为 beam search 以进一步提升质量。

3. **Closed-form codebook 更新**：固定编码分配后，每个码字的最优值有解析解（residual 的均值），训练过程在编码与更新之间交替，目标函数单调不增，收敛可靠。这一"离散-连续交替优化"范式影响了后续大量量化工作。

## 6. 实验结果概要

- **数据集**：SIFT1M（128 维图像局部特征）、GIST1M（960 维全局图像描述子）、以及 1B SIFT 大规模数据集。
- **指标**：recall@1 / recall@100 / recall@1000，以 ADC（Asymmetric Distance Computation）作为检索方式。
- **主要结论**：
  - AQ 在所有设置下均稳定优于 PQ 和 OPQ，recall 提升约 10-20%，且压缩率越高（codebook 数量越少），相对优势越明显；
  - 在相同 bit-rate 下，AQ 的重建误差显著低于 PQ，验证了全维叠加在表达能力上的根本优势；
  - 1B SIFT 上的大规模实验表明 AQ 的扩展性良好，编码和检索的额外开销在可接受范围内；
  - 编码时间高于 PQ（迭代坐标下降 vs. 直接子空间查找），但训练后的编码仍可离线完成，在线检索阶段仅涉及查表与求和，速度差距不大。

## 7. 优缺点与局限

**优点**：
- 表达能力显著强于 PQ：相同压缩率下重建质量更高，nearest neighbor search 的 recall 提升明显；
- 叠加结构保留了距离计算的高效性：重建向量仅需查表求和，ADC 距离计算仍可分解为预计算表 lookup；
- 训练过程有解析解，无需调参，收敛稳定。

**缺点**：
- 编码阶段为迭代过程，速度显著慢于 PQ 的直接子空间最近邻查找，在线编码场景可能成为瓶颈；
- 训练需要 careful 初始化，通常先用 PQ 初始化 codebooks 再精调，纯随机初始化容易陷入劣质局部最优；
- Codebook 存储开销为 $M \cdot K \cdot D$ 个浮点数，而 PQ 仅需 $M \cdot K \cdot (D/M) = K \cdot D$，AQ 的存储是 PQ 的 $M$ 倍。

**局限**：
- 坐标下降编码是近似算法，无法保证找到全局最优组合；beam search 可改善但增加计算成本；
- 随着 $M$ 增大，编码复杂度线性增长，对于需要极低延迟的在线应用，$M$ 的取值受到限制；
- 论文主要关注欧氏距离下的向量压缩，对于内积相似度等其他度量形式的直接适配需要额外推导。

## 8. 后续影响

AQ 是 VQ 发展史上的关键节点，它证明了**全维 codebook 叠加**可以在保持可扩展性的同时显著提升量化质量。其直接影响包括：

- **Composite Quantization (CQ, ICML 2014)**：Zhang 等人将 AQ 的叠加思想与正交约束结合，提出码字之间满足近正交条件，进一步降低编码复杂度；
- **Stacked Quantization 系列**：多层叠加结构，将残差逐层分解，类似深度网络中的残差学习；
- **AQLM (2024)**：将 additive quantization 直接应用于 LLM 权重量化，使用 AQ 叠加多个低维 codebook 来近似巨大的权重矩阵，在 2-4 bit 压缩下达到 state-of-the-art 的 perplexity，是 AQ 思想在十一年后的大模型复兴；
- **Residual 思想的跨领域迁移**：AQ "将目标分解为多个基元之和"的思想与深度学习中的残差网络 (ResNet) 有概念上的呼应，都通过叠加修正项来提升表达能力。

## 9. 参考实现

```python
import numpy as np

def aq_encode_greedy(x, codebooks, n_iter=5):
    """Greedy coordinate descent encoding for Additive Quantization."""
    M = len(codebooks)
    K = codebooks[0].shape[0]
    indices = np.zeros(M, dtype=np.int32)
    
    # Initialize: encode with each codebook independently
    for j in range(M):
        dists = np.linalg.norm(codebooks[j] - x, axis=1)
        indices[j] = np.argmin(dists)
    
    # Refine: coordinate descent
    for _ in range(n_iter):
        for j in range(M):
            residual = x.copy()
            for m in range(M):
                if m != j:
                    residual -= codebooks[m][indices[m]]
            indices[j] = np.argmin(np.linalg.norm(codebooks[j] - residual, axis=1))
    
    return indices

def reconstruct_aq(indices, codebooks):
    """Reconstruct vector from AQ indices."""
    return sum(codebooks[j][indices[j]] for j in range(len(codebooks)))

# Example usage
if __name__ == "__main__":
    D, M, K = 128, 8, 256
    X = np.random.randn(1000, D).astype(np.float32)
    codebooks = [
        np.random.randn(K, D).astype(np.float32) * 0.1
        for _ in range(M)
    ]
    
    x = X[0]
    indices = aq_encode_greedy(x, codebooks)
    x_recon = reconstruct_aq(indices, codebooks)
    error = np.linalg.norm(x - x_recon)
    print(f"Reconstruction error: {error:.4f}")
```

## 10. 延伸阅读

- `papers/vq/2013-OPQ.md` — PQ 的重要改进，通过旋转去相关提升子空间独立性，AQ 的常见初始化来源
- `papers/vq/2015-DeepCompression.md` — 将量化与剪枝、哈夫曼编码结合，神经网络压缩的代表性工作
- `papers/vq/2024-AQLM.md` — AQ 的直接后裔，将 additive quantization 应用于 LLM 权重量化，在极低 bit-rate 下达到 SOTA
- Zhang et al., "Composite Quantization for Approximate Nearest Neighbor Search", ICML 2014 — 与 AQ 同期的相关工作，在叠加基础上引入正交约束

---

![AQ 核心思想示意图](figs/2014-AQ-Babenko/core.svg)

*示意图，非论文原图。左：PQ 将向量切分为 3 个子空间，每个子空间独立量化后拼接重建，无法捕捉跨子空间相关性；右：AQ 使用 3 个全维 codebook，码字相加重建原始向量，每个 codebook 影响所有维度，从而捕捉全局结构。*
