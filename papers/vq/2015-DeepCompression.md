# Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding

> **Authors**: Song Han, Huizi Mao, William J. Dally
> **Venue / Year**: ICLR 2016
> **Link**: https://arxiv.org/abs/1510.00149
> **一句话定位**: 首次将 pruning、quantization、Huffman coding 三阶段系统性地串联，在 AlexNet/VGG-16 上实现了 35-49 倍压缩且精度不降，奠定了神经网络权重共享量化的经典范式。

## 1. 背景与动机

深度神经网络 (DNN) 的参数量在 2012 年后呈指数级增长：AlexNet 达到 240 MB，VGG-16 更是高达 552 MB。这样的体积对移动设备与边缘端部署构成了三重瓶颈：

- **存储瓶颈**：手机、嵌入式设备的片上存储有限，无法直接加载百兆级模型；
- **带宽瓶颈**：云端下载或 OTA 更新大模型消耗大量流量与时间；
- **能耗瓶颈**：DRAM 访问是移动端能耗的主要来源，大模型意味着高功耗、短续航。

在 Deep Compression 之前，学界已有两类独立探索：
- **Pruning**（剪枝）：移除绝对值较小的权重，使网络稀疏化；
- **Quantization**（量化）：将 32-bit float 权重压缩到更低 bitwidth。

然而，这两类方法此前并未被系统性地整合到一条 pipeline 中，也缺乏对压缩后模型进行重新训练 (retraining) 以恢复精度的意识。Han 等人的核心问题是：**如果把 pruning、quantization、Huffman coding 三阶段串联，并在每阶段后重新训练，能否在保持精度的前提下实现数量级的压缩？**

## 2. 核心思想 (Intuition)

Deep Compression 的核心是一条 **三阶段流水线 (three-stage pipeline)**：

$$
\text{Dense Model} \xrightarrow{\text{Prune}} \text{Sparse Model} \xrightarrow{\text{Quantize}} \text{Shared-Weight Model} \xrightarrow{\text{Huffman}} \text{Compressed Bitstream}
$$

**Stage 1: Pruning（剪枝）**
设定一个阈值，将绝对值低于该阈值的权重置零，得到稀疏权重矩阵；随后用 mask 固定零值位置，重新训练网络以恢复被剪枝损失的精度。

**Stage 2: Quantization（k-means weight sharing）**
对每层剩余的权重做 k-means 聚类，将相近的权重归入同一簇，簇内所有权重共享同一个 centroid 值。存储时只需保留：
- 每个权重的 cluster index（低 bitwidth，例如 2-5 bits）；
- 一个极小的 codebook（k 个 float 值）。

**Stage 3: Huffman coding**
对 cluster indices 进行 Huffman 编码：出现频率高的簇用短码，出现频率低的簇用长码，再额外获得 10-20% 的压缩收益。

关键洞察在于：**三阶段不是简单叠加，而是协同增效**——pruning 减少了需要量化的非零权重数量；quantization 将权重值域压缩到有限集合，为 Huffman 编码提供了高频符号；Huffman 则进一步压榨索引分布的熵冗余。

## 3. 数学表述

### 3.1 Pruning

设某层权重矩阵为 $W \in \mathbb{R}^{n \times m}$，定义二值 mask 矩阵：

$$
M_{ij} = \begin{cases}
1 & \text{if } |W_{ij}| > \tau \\
0 & \text{otherwise}
\end{cases}
$$

其中 $\tau$ 为剪枝阈值。剪枝后的权重为：

$$
W_{\text{pruned}} = M \odot W
$$

### 3.2 Quantization (k-means weight sharing)

对第 $l$ 层的权重 $W_l$（已剪枝后的非零元素集合），执行 1D k-means 聚类：

$$
\{C_1, C_2, \dots, C_k\} = \text{k-means}(W_l, k)
$$

量化后的权重为：

$$
\tilde{W}_l[i,j] = c_{q(W_l[i,j])}
$$

其中 $q(\cdot)$ 将每个权重映射到其所属簇的 centroid $c_k$。有效存储 bitwidth 为 $\log_2(k)$ bits/weight，外加一个大小为 $k$ 的 codebook。

### 3.3 Huffman coding

设索引的 empirical 分布为 $P(i)$，Huffman 编码为每个簇索引 $i$ 分配变长码字 $L(i)$，满足：

$$
\sum_i P(i) \cdot |L(i)| \approx H(P) + 1
$$

其中 $H(P)$ 为索引分布的 Shannon 熵。由于 k-means 聚类后索引分布通常高度不均匀（大量权重集中在少数簇），Huffman 编码可进一步压缩 1.2-1.5 倍。

## 4. 算法步骤 / 伪代码

```python
def deep_compress(model, pruning_threshold, k_clusters):
    """Three-stage deep compression pipeline."""
    # Stage 1: Prune
    masks = {}
    for layer in model.layers:
        mask = np.abs(layer.weight) > pruning_threshold
        masks[layer.name] = mask
        layer.weight *= mask
    
    # Retrain with masks (fix zero positions)
    retrain(model, masks)
    
    # Stage 2: Quantize (k-means weight sharing)
    codebooks = {}
    indices = {}
    for layer in model.layers:
        w = layer.weight.flatten()
        centroids, labels = kmeans(w, k_clusters)
        codebooks[layer.name] = centroids
        indices[layer.name] = labels.reshape(layer.weight.shape)
        layer.weight = centroids[labels].reshape(layer.weight.shape)
    
    # Fine-tune with shared weights
    fine_tune(model)
    
    # Stage 3: Huffman encode indices
    huffman_trees = {}
    for layer in model.layers:
        huffman_codes = build_huffman(indices[layer.name])
        encoded = huffman_encode(indices[layer.name], huffman_codes)
        huffman_trees[layer.name] = huffman_codes
        # Store: codebook + encoded indices + huffman tree
    
    return codebooks, indices, huffman_trees
```

## 5. 关键创新点

1. **三阶段协同流水线 (Prune + Quantize + Huffman)**
   首次将剪枝、量化、熵编码三条技术路线系统性地串联，证明其协同效果远超单独使用任一技术。

2. **k-means weight sharing**
   用简单的 1D k-means 对权重聚类，实现 weight sharing。该方法不依赖权重结构假设，实现极简，却能在有效 bitwidth 仅为 2-5 bits 时保持精度。

3. **每阶段后重新训练 (retraining / fine-tuning)**
   剪枝后和量化后分别进行 retrain / fine-tune，使网络适应新的稀疏结构和共享权重，从而在不牺牲精度的情况下实现极端压缩。

## 6. 实验结果概要

| 模型 | 原始大小 | 压缩后 | 压缩比 | 精度变化 |
|------|---------|--------|--------|---------|
| AlexNet | 240 MB | 6.9 MB | **35x** | top-1: 57.2% -> 57.4% (微升) |
| VGG-16 | 552 MB | 11.3 MB | **49x** | 精度保持 |
| LeNet-300-100 | 1070 KB | 27 KB | **40x** | 精度保持 |
| LeNet-5 | 1720 KB | 44 KB | **39x** | 精度保持 |

各阶段贡献拆解（以 AlexNet 为例）：
- **Pruning**：8-16x 压缩（稀疏化）；
- **Quantization**：4-8x 压缩（weight sharing）；
- **Huffman coding**：1.2-1.5x 压缩（熵编码）。

值得注意的是，AlexNet 在 35x 压缩后 top-1 精度反而略有提升——作者归因于 pruning 起到了正则化作用。

![Deep Compression 三阶段流水线示意图](figs/2015-DeepCompression/core.svg)
*示意图，非论文原图*

## 7. 优缺点与局限

**优点：**
- 压缩比极高（35-49x），且精度不降反升；
- 技术组合简单直观（pruning + k-means + Huffman），无需复杂硬件支持即可理解；
- 对 CNN 在 ImageNet 上的验证充分，实验扎实。

**缺点：**
- 需要 retraining，属于 QAT (quantization-aware training) 范式，不是纯 PTQ (post-training quantization)；
- k-means 采用随机初始化，未利用权重矩阵的结构信息（如通道间相关性），聚类质量有提升空间；
- Huffman 解码在推理时引入额外开销，且 codebook 逐层存储带来一定管理复杂度；
- 稀疏矩阵的存储需要 CSR/CSC 等格式支持，硬件友好性不如稠密低 bitwidth 量化。

**局限：**
- 论文主要针对 CNN 与 ImageNet 场景设计；现代 LLM（Transformer 架构、千亿级参数、attention 机制）的压缩需求与约束（如 KV-cache 压缩、推理吞吐、TP/PP 并行）与此文时代差异巨大，方法无法直接迁移。

## 8. 后续影响

Deep Compression 是神经网络压缩领域的奠基性工作之一，其影响深远：

- **证明了 10-50x 压缩的可行性**：打破了"深度模型必然庞大"的刻板印象，推动了移动端 AI 的落地；
- **weight sharing 量化的源头**：k-means weight sharing 的思想直接催生了后续所有基于 VQ 的神经网络量化方法；
- **启发了大量 follow-up**：包括 Deep Fried Convnets、HashedNets、SqueezeNet、EIE (Efficient Inference Engine) 等；
- **现代 VQ 量化的先祖**：从 AQLM (2024) 到 GPTVQ，其底层思想——将权重聚类到有限 codebook 并用索引表示——均可追溯到本文的 k-means weight sharing；
- **pruning + quantization 联合优化的先驱**：后续大量工作（如 Lottery Ticket Hypothesis、SparseGPT）都在其基础上扩展。

## 9. 参考实现

以下给出 k-means weight sharing 与 Huffman coding 的最小可运行 numpy 实现：

```python
import numpy as np
from collections import Counter
import heapq


def kmeans_1d(X, K, max_iter=20):
    """1D k-means for weight sharing."""
    centroids = np.linspace(X.min(), X.max(), K)
    for _ in range(max_iter):
        dists = np.abs(X[:, None] - centroids[None])
        labels = np.argmin(dists, axis=1)
        for k in range(K):
            mask = labels == k
            if mask.any():
                centroids[k] = X[mask].mean()
    return centroids, labels


class HuffmanNode:
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq = freq
        self.symbol = symbol
        self.left = left
        self.right = right
    def __lt__(self, other):
        return self.freq < other.freq


def build_huffman_tree(symbols):
    """Build Huffman tree from symbol frequencies."""
    freqs = Counter(symbols)
    heap = [HuffmanNode(f, s) for s, f in freqs.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, HuffmanNode(a.freq + b.freq, left=a, right=b))
    return heap[0]


def deep_compress_weights(weights, K=16):
    """
    weights: 1D numpy array of layer weights
    K: number of clusters
    Returns: codebook, indices, huffman_root
    """
    # Stage 1: k-means quantization
    codebook, indices = kmeans_1d(weights, K)
    
    # Stage 2: Huffman coding of indices
    huffman_root = build_huffman_tree(indices)
    
    return codebook, indices, huffman_root


# Example usage
if __name__ == "__main__":
    weights = np.random.randn(10000).astype(np.float32)
    codebook, indices, huffman = deep_compress_weights(weights, K=16)
    
    original_bytes = weights.nbytes
    quantized_bytes = indices.nbytes + codebook.nbytes
    print(f"Original: {original_bytes} bytes")
    print(f"Quantized: {quantized_bytes} bytes")
    print(f"Compression: {original_bytes / quantized_bytes:.1f}x")
```

## 10. 延伸阅读

- `papers/vq/1980-LBG.md` — k-means / LBG 算法的理论基础
- `papers/vq/2014-AQ-Babenko.md` — Additive Quantization，用多个 codebook 的加和替代单一 k-means，提升量化精度
- `papers/vq/2024-AQLM.md` — 现代 VQ 方法在 LLM 上的应用，继承并扩展了 weight sharing 思想
- Han et al., "Learning both Weights and Connections for Efficient Neural Networks", NIPS 2015 — Deep Compression 的剪枝前置工作
- Chen et al., "Compressing Neural Networks with the Hashing Trick", ICML 2015 — 同期基于哈希的权重共享方法
