# Product Quantization for Nearest Neighbor Search

> **Authors**: Herve Jegou, Matthijs Douze, Cordelia Schmid
> **Venue / Year**: IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 33(1):117-128, 2011 (arXiv preprint 2010)
> **Link**: https://doi.org/10.1109/TPAMI.2010.57
> **一句话定位**: 通过 product structure 将高维向量压缩为极短码本索引，并配合 asymmetric distance computation (ADC) 实现十亿级向量的亚秒级近似最近邻搜索，成为大规模图像检索的事实标准。

## 1. 背景与动机

高维空间中的精确最近邻搜索 (exact nearest neighbor search) 在最坏情况下时间复杂度为 $O(N)$，当数据库规模 $N$ 超过 $10^9$ 时，线性扫描 (linear scan) 在内存和计算上都不可行。维度灾难 (curse of dimensionality) 使得传统的树形结构（如 kd-tree、R-tree）在高维空间中迅速退化，其性能与线性扫描无异。

在 PQ 出现之前，近似最近邻 (ANN) 领域的主要方向包括：
- **Locality Sensitive Hashing (LSH)**：通过哈希碰撞概率保留近邻关系，但需要大量哈希表才能维持可接受的召回率，内存开销巨大；
- **Spectral Hashing**：基于谱图理论学习二进制编码，但对数据分布的假设较强，且汉明距离对向量间真实欧氏距离的保留能力有限；
- **直接向量压缩**：如标量量化或全维 k-means，但前者失真大，后者的码本大小随维度指数增长，不可扩展。

因此，领域亟需一种方法，能够同时满足三个目标：(1) 将向量压缩到极短代码（如每个向量仅数个字节）；(2) 在压缩表示上保留可计算的近似距离；(3) 搜索速度比线性扫描快一到两个数量级。Product Quantization (PQ) 正是为解决这一三重矛盾而提出的。

## 2. 核心思想 (Intuition)

PQ 的核心直觉是：**将一个 $D$ 维向量的量化问题分解为 $M$ 个低维子空间的独立量化问题**，从而避免全维码本的指数爆炸。

具体而言：
1. **子空间分解**：将向量 $x \in \mathbb{R}^D$ 均分为 $M$ 个互不重叠的 sub-vector，每个 sub-vector 维度为 $D/M$。例如，一个 128 维向量可拆为 8 段，每段 16 维。
2. **独立码本训练**：对每个子空间单独运行 k-means，得到 $M$ 个小型 codebook。若每个子空间使用 $K=256$ 个 centroid，则每个 sub-vector 仅需 1 字节 (8 bits) 存储其最近 centroid 的索引。
3. **紧凑编码**：整向量的编码是 $M$ 个子空间索引的拼接，总存储为 $M$ 字节。上例中 128 维 float 向量（原始 512 字节）被压缩为 8 字节，压缩比达 64 倍。
4. **非对称距离计算 (Asymmetric Distance Computation, ADC)**：查询向量 $x$ 本身**不**被量化，仅对数据库向量 $y$ 做量化。距离 $\|x - y\|^2$ 被近似为 $x$ 的各 sub-vector 到 $y$ 对应 centroid 的距离之和。由于 $x$ 保持原始精度，ADC 的近似误差显著小于对称量化方案 (SDC)。
5. **查表加速**：对给定查询，预先计算每个子空间中查询 sub-vector 到该子空间所有 $K$ 个 centroid 的平方距离，形成 lookup table。随后，计算任意数据库向量的近似距离仅需 $M$ 次查表和 $M-1$ 次加法，可在现代 CPU 上极快执行。

## 3. 数学表述

设向量 $x \in \mathbb{R}^D$，将其分解为 $M$ 个 sub-vector：
$$
x = [x_1, x_2, \dots, x_M], \quad x_j \in \mathbb{R}^{D/M}
$$

对第 $j$ 个子空间，定义 codebook $C_j = \{c_{j,1}, c_{j,2}, \dots, c_{j,K}\}$，其中每个 $c_{j,i} \in \mathbb{R}^{D/M}$。子空间量化器为：
$$
q_j(x_j) = \arg\min_{i \in \{1,\dots,K\}} \|x_j - c_{j,i}\|^2
$$

**Product quantizer** 是各子空间量化器的笛卡尔积：
$$
q(x) = \bigl[q_1(x_1), q_2(x_2), \dots, q_M(x_M)\bigr]
$$

其隐含的完整码本大小为 $K^M$，但实际存储和训练仅需 $M \times K$ 个 centroid，这是 product structure 的关键优势。

**存储开销**：每个向量存储 $M$ 个索引，共 $M \cdot \log_2 K$ bits。取 $K=256$ 时即为 $M$ 字节。

**Asymmetric distance**  between 查询 $x$ 和数据库向量 $y$：
$$
d(x, y) = \sum_{j=1}^{M} \|x_j - c_{j, q_j(y_j)}\|^2
$$

**ADC 查表预计算**：对查询 $x$，为每个子空间 $j$ 预先计算 lookup table：
$$
T_j[i] = \|x_j - c_{j,i}\|^2, \quad i = 1, \dots, K
$$

于是任意数据库向量的近似距离退化为纯查表：
$$
d(x, y) = \sum_{j=1}^{M} T_j\bigl[q_j(y_j)\bigr]
$$

整个过程仅需 $M \cdot K$ 次距离预计算（与 $N$ 无关），以及对 $N$ 个向量各做 $M$ 次查表和 $M$ 次加法。

## 4. 算法步骤 / 伪代码

```python
def product_quantize(X, M, K):
    """
    X: (N, D) database vectors
    M: number of subspaces
    K: number of centroids per subspace (typically 256)
    Returns: codebooks (list of M codebooks), codes (N, M) integer indices
    """
    D = X.shape[1]
    d = D // M
    codebooks = []
    codes = np.zeros((N, M), dtype=np.uint8)
    
    for m in range(M):
        X_m = X[:, m*d:(m+1)*d]
        # Train k-means on subspace m
        centroids, labels = kmeans(X_m, K)
        codebooks.append(centroids)
        codes[:, m] = labels
    
    return codebooks, codes

def adc_search(query, codebooks, codes, k=10):
    """
    query: (D,) vector
    codebooks: list of M (K, d) arrays
    codes: (N, M) uint8 indices
    Returns: top-k nearest neighbors
    """
    M = len(codebooks)
    K = codebooks[0].shape[0]
    N = codes.shape[0]
    
    # Precompute lookup tables
    tables = []
    for m in range(M):
        d = codebooks[m].shape[1]
        q_m = query[m*d:(m+1)*d]
        # table[i] = ||q_m - codebook[m][i]||^2
        table = np.sum((codebooks[m] - q_m)**2, axis=1)
        tables.append(table)
    
    # Compute all distances via table lookups
    dists = np.zeros(N)
    for m in range(M):
        dists += tables[m][codes[:, m]]
    
    return np.argsort(dists)[:k]
```

## 5. 关键创新点

1. **Product structure 分解**：将高维量化问题拆解为多个低维独立子问题，避免了全维码本大小随维度指数增长的灾难。每个子空间码本仅 $K$ 个 centroid，总训练复杂度为 $O(M \cdot K)$ 而非 $O(K^M)$。

2. **Asymmetric Distance Computation (ADC)**：查询向量保持原始精度、仅数据库向量被量化。这种非对称设计在相同压缩比下显著优于对称距离计算 (SDC)，因为它避免了查询量化的二次失真。

3. **与 Inverted File (IVF) 的无缝结合 (IVFADC)**：PQ 可与粗粒度量化器（coarse quantizer）及倒排索引结合，先将数据库向量按 coarse centroid 分桶，再在每个桶内使用 ADC 精确排序。该组合使得单机上十亿级向量的搜索时间降至约 100 ms。

## 6. 实验结果概要

论文在多个标准数据集上进行了系统评估：

- **SIFT1M**：128 维 SIFT 描述子，100 万向量；
- **GIST1M**：960 维 GIST 描述子，100 万向量；
- **BILLION**：128 维 SIFT，$10^9$ 向量。

**压缩效果**：128 维 float 向量（512 字节）在 $M=8, K=256$ 配置下压缩为 8 字节，压缩比 64 倍；若 $M=16$，则为 16 字节，压缩比 32 倍。

**搜索精度**：在 SIFT1M 上，8 字节配置（$M=8$）的 Recall@1 超过 95%，16 字节配置（$M=16$）接近 99%。GIST1M 上因维度更高，相同 $M$ 下精度略降，但仍保持实用水平。

**搜索速度**：ADC 在单核 CPU 上比线性扫描快 10-100 倍，且极易并行化。IVFADC 在 BILLION 数据集上实现约 100 ms 的单查询响应时间，成为当时十亿级 ANN 搜索的最快方案之一。

## 7. 优缺点与局限

**优点**：
- 极高的压缩比与可接受的精度权衡，$M$ 字节即可编码高维向量；
- ADC 搜索仅依赖查表和加法，CPU 实现简单高效，易于 SIMD 并行；
- 与倒排索引结合后可扩展至十亿级规模；
- 算法结构清晰，实现门槛低，成为后续研究的基准方法。

**缺点**：
- 假设各子空间统计独立，若维度间存在强相关性，量化效率下降；
- 子空间划分是固定的（通常按维度顺序均分），未针对数据分布优化；
- 需要代表数据分布的训练集来构建 codebook，对分布偏移敏感；
- 在极低码率（如每向量 $\leq$ 2 字节）下，精度急剧恶化。

**局限**：PQ 的设计目标是大规模 ANN 搜索，而非神经网络权重量化。虽然 Deep Compression 等工作借鉴了类似思想，但 PQ 的失真度量（欧氏距离）和码本结构并不直接适用于深度学习场景。

## 8. 后续影响

PQ 自发表后迅速成为十亿级图像检索和 ANN 搜索的事实标准方法，其影响可从以下几个维度观察：

- **工业界落地**：Facebook AI Similarity Search (FAISS) 库将 PQ 作为核心组件之一，支持 GPU 加速和多级索引，被广泛应用于推荐系统、图像去重、语义搜索等场景。

- **算法演进**：
  - **OPQ (Optimized Product Quantization, 2013)**：在 PQ 之前学习一个旋转矩阵，将数据投影到使子空间独立性更强的坐标系，显著缓解维度相关性问题；
  - **AQ (Additive Quantization, 2014)**：放弃 product structure，使用全维码本的加性组合，在相同码率下精度更高，但计算更复杂；
  - **LOPQ (Locally Optimized PQ)**、**PQ with Norm Encoding** 等变体进一步优化了边界情况。

- **深度学习时代**：PQ 的思想被迁移到神经网络激活与权重的压缩中，product quantization of deep features 和 learned quantization 至今仍是活跃研究方向。

## 9. 参考实现

以下提供一份完整、可直接运行的 NumPy 实现，包含子空间 k-means 训练、PQ 编码与 ADC 搜索。

```python
import numpy as np


def kmeans(X, K, max_iter=20, seed=None):
    """Simple k-means for subspace quantization."""
    if seed is not None:
        np.random.seed(seed)
    N, d = X.shape
    centroids = X[np.random.choice(N, K, replace=False)].copy()
    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        for k in range(K):
            mask = labels == k
            if mask.any():
                centroids[k] = X[mask].mean(axis=0)
    return centroids, labels


def train_pq(X, M, K=256, seed=None):
    """Train product quantization codebooks.
    
    Args:
        X: (N, D) database vectors.
        M: number of subspaces.
        K: number of centroids per subspace (default 256).
        seed: random seed for reproducibility.
    
    Returns:
        codebooks: list of M arrays, each (K, D/M).
        codes: (N, M) uint8 indices.
    """
    D = X.shape[1]
    assert D % M == 0, f"D={D} must be divisible by M={M}"
    d = D // M
    codebooks = []
    codes = np.zeros((len(X), M), dtype=np.uint8)
    for m in range(M):
        centroids, labels = kmeans(X[:, m*d:(m+1)*d], K, seed=seed)
        codebooks.append(centroids)
        codes[:, m] = labels
    return codebooks, codes


def adc_distance(query, codebooks, codes):
    """Compute ADC distances between query and all encoded vectors.
    
    Args:
        query: (D,) query vector.
        codebooks: list of M (K, d) arrays.
        codes: (N, M) uint8 indices.
    
    Returns:
        dists: (N,) approximate squared distances.
    """
    M = len(codebooks)
    N = len(codes)
    dists = np.zeros(N, dtype=np.float32)
    for m in range(M):
        d = codebooks[m].shape[1]
        q_m = query[m*d:(m+1)*d]
        table = np.sum((codebooks[m] - q_m) ** 2, axis=1)
        dists += table[codes[:, m]]
    return dists


if __name__ == "__main__":
    N, D, M = 10000, 128, 8
    X = np.random.randn(N, D).astype(np.float32)
    codebooks, codes = train_pq(X, M, K=256, seed=42)
    query = np.random.randn(D).astype(np.float32)
    dists = adc_distance(query, codebooks, codes)
    top5 = np.argsort(dists)[:5]
    print(f"Top-5 nearest neighbors: {top5}")
```

## 10. 延伸阅读

- `papers/vq/2013-OPQ.md`：OPQ 通过可学习的旋转矩阵优化子空间分解，缓解 PQ 对维度相关性的假设缺陷。
- `papers/vq/2014-AQ-Babenko.md`：Additive Quantization 放弃 product structure，使用全维加性码本，在相同压缩率下进一步提升精度。
- `papers/vq/1980-LBG.md`：LBG 算法奠定了 k-means 迭代训练码本的数学基础，是 PQ 子空间码本训练的直接前身。
- Jegou et al., "Searching in One Billion Vectors: Re-rank with Source Coding", ACM Multimedia 2011：同一团队关于 IVFADC 在十亿级数据集上系统实现的配套论文。

---

![示意图,非论文原图](figs/2010-PQ-Jegou/core.svg)
