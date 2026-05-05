# GPTVQ: The Blessing of Dimensionality for LLM Quantization

> **Authors**: Mart van Baalen*, Andrey Kuzmin*, Markus Nagel, Peter Couperus, Cedric Bastoul, Eric Mahurin, Tijmen Blankevoort, Paul Whatmough (*equal contribution)
> **Venue / Year**: ICML 2024
> **Link**: https://arxiv.org/abs/2402.15319
> **一句话定位**: 将 GPTQ 的逐列量化框架扩展至非均匀向量量化，通过 Hessian 感知的 EM 初始化与逐通道 codebook，在单次 PTQ 中实现与 AQLM 竞争的低比特性能，且速度快一个数量级。

## 1. 背景与动机

LLM 权重量化领域在 2023–2024 年经历了从标量量化到向量量化的范式迁移。GPTQ 作为 4-bit 均匀量化的标杆方法，在 2-bit 极端压缩下因表达能力不足而迅速退化；AQLM 首次将 Additive Quantization 引入 LLM，通过 layer-specific codebook 与端到端优化在 2-bit 下取得突破，但其迭代训练过程量化一个 70B 模型需要数十小时。

与此同时，向量量化 (VQ) 的理论优势长期被"维度灾难"的阴影笼罩——高维空间中 codebook 规模随维度指数增长，搜索与存储成本令人望而却步。然而，GPTVQ 提出了一个反直觉的洞察：**在 LLM 权重量化场景中，提高量化维度（从 1D 标量到 2D、4D 向量）反而能改善 size–accuracy trade-off**。这一现象被作者称为"维度赐福"(blessing of dimensionality)，其根源在于高维 VQ 能更好地捕捉权重列之间的局部相关性，且非均匀 codebook 可自适应匹配权重的经验分布。

GPTVQ 的核心问题意识是：**能否在保持 GPTQ 一次性 PTQ 效率的前提下，引入非均匀 VQ 的表达优势，同时避免 AQLM 的迭代训练开销？**

## 2. 核心思想 (Intuition)

GPTVQ 继承 GPTQ 的逐列量化框架，但在三个关键维度上做了根本性升级：

**升级一：从均匀标量到非均匀向量量化**

传统 GPTQ 对每个权重元素独立执行均匀 round-to-nearest，量化电平呈等间距分布。真实 LLM 权重的经验分布并非均匀——存在显著的 outlier 和重尾特征。GPTVQ 将每 $d$ 个相邻列的权重片段视为一个 $d$ 维向量，使用非均匀分布的 codebook centroid 进行量化。codebook 的"格子"不再等距排列，而是根据数据分布自适应聚集，从而在相同码率下降低重建误差。

**升级二：Hessian 感知的 codebook 初始化**

VQ 的 codebook 质量直接决定量化性能。GPTVQ 不采用随机初始化或标准 k-means，而是利用 GPTQ 框架中已有的 Hessian 信息——具体为 per-layer 输出重建 MSE 的 Hessian $H = X X^\top$——指导 codebook 学习。这相当于对量化误差进行"重要性加权"：对输出影响更大的权重方向分配更精细的 codebook 资源。

**升级三：逐通道 (per-channel) 处理与快速 error propagation**

GPTVQ 沿 GPTQ 的逐列处理顺序推进，每量化 $d$ 列后，立即用 GPTQ 的更新规则将量化误差传播到剩余未量化列。与 AQLM 的全局迭代优化不同，GPTVQ 是**一次性前向过程**：从左到右扫描一遍即可完成量化，无需反向迭代。这使得量化速度比 AQLM 快一个数量级（30 分钟 vs. 35 小时 for Llama-2-7B）。

## 3. 数学表述

设某一层待量化的权重矩阵为 $W \in \mathbb{R}^{r \times c}$，calibration activations 为 $X \in \mathbb{R}^{c \times n_{\text{cal}}}$。GPTQ/GPTVQ 框架中，per-layer 输出重建 MSE 的 Hessian 为：

$$H = X X^\top \in \mathbb{R}^{c \times c}$$

其逆矩阵 $H^{-1}$ 的对角元 $[H^{-1}]_{qq}$ 刻画了第 $q$ 列权重对输出的敏感度。

### 3.1 GPTQ 的误差更新规则

对第 $q$ 列量化后，GPTQ 将量化误差传播到剩余列：

$$\delta = -\frac{W_{:,q} - \text{quant}(W_{:,q})}{[H^{-1}]_{qq}} \cdot H^{-1}_{:,(q+1):}$$

GPTVQ 沿用此规则，但将 $\text{quant}(\cdot)$ 从均匀标量量化替换为向量量化。

### 3.2 Hessian 感知的 VQ 目标函数

将权重矩阵按列划分为 $d$ 维向量（$d=1,2,4$ 等）。对第 $i$ 个 $d$ 维权重组 $x^{(i)} \in \mathbb{R}^d$，其对应的 $d \times d$ Hessian 子矩阵记为 $H^{(i)}$。Codebook 包含 $k$ 个 $d$ 维 centroid $\{c^{(m)}\}_{m=1}^k$。

**最优分配规则**：

$$j = \arg\min_{m} \; (x^{(i)} - c^{(m)})^\top H^{(i)} (x^{(i)} - c^{(m)})$$

当 $H^{(i)} = I$ 时退化为标准欧氏距离 k-means；当 $H^{(i)}$ 为对角阵 $\text{diag}(1/[H^{-1}]_{11}, \ldots, 1/[H^{-1}]_{dd})$ 时，各维度按敏感度加权。

### 3.3 EM 算法初始化 Codebook

**目标函数**（Hessian 加权聚类）：

$$\min_{\{I_m\}, \{c^{(m)}\}} \sum_{m=1}^{k} \sum_{i \in I_m} (x^{(i)} - c^{(m)})^\top H^{(i)} (x^{(i)} - c^{(m)})$$

**E-step**：固定 centroid，按 Hessian 加权距离分配每个向量到最近 centroid。

**M-step**：固定分配，更新 centroid 为加权最小二乘解：

$$c^{(m)} = \left(\sum_{i \in I_m} H^{(i)}\right)^{+} \left(\sum_{i \in I_m} H^{(i)} x^{(i)}\right)$$

其中 $(\cdot)^{+}$ 表示 Moore-Penrose 伪逆。实践中，使用 $H^{(i)}$ 的对角近似即可达到与完整 $d \times d$ 子阵相当的性能 [van Baalen et al., 2024]。

### 3.4 有效码率 (Bits Per Value)

GPTVQ 的总存储由索引与 codebook 两部分组成：

$$\text{bpv} = \frac{\log_2 k}{d} + \frac{k \cdot d \cdot b_c}{l}$$

其中：
- $k$：codebook 中 centroid 数量
- $d$：VQ 维度（每 $d$ 列共享一个 codebook）
- $b_c$：codebook 值的比特宽度（经整数量化后）
- $l$：group size（共享同一 codebook 的权重总数）

第一项为索引开销：每 $d$ 个权重元素仅需 $\log_2 k$ 个比特存储索引；第二项为 codebook 摊销开销。通过 SVD 压缩与整数量化，codebook 本身的存储可被显著压缩。

## 4. 算法步骤 / 伪代码

```python
def gptvq_quantize_layer(W, X_cal, d=2, k=256, l=None, B=128):
    """
    W: (r, c) weight matrix
    X_cal: (c, n_cal) calibration activations
    d: VQ dimensionality (columns quantized together)
    k: number of centroids per codebook
    l: group size (weights sharing one codebook)
    B: block size for column-wise processing
    """
    r, c = W.shape
    H = X_cal @ X_cal.T          # Hessian
    H_inv = compute_cholesky_inv(H)  # Inverse Hessian via Cholesky
    
    Q = np.zeros_like(W)         # quantized output
    E = np.zeros_like(W)         # error accumulator
    
    # Number of codebooks = total weight groups
    N_g = (r * c) // l if l else r * c // (d * r)
    codebooks = []
    
    for g in range(N_g):
        # Extract d-dimensional vectors for this group
        group_weights = extract_group(W, g, d)  # (n_vectors, d)
        
        # Initialize codebook with Hessian-aware EM
        H_sub = extract_subhessian(H_inv, g, d)
        codebook = hessian_em_init(group_weights, H_sub, k)
        
        # Greedy column-wise quantization with error propagation
        for col_start in range(0, group_weights.shape[0], B):
            cols = slice(col_start, col_start + B)
            vectors = group_weights[cols]
            
            # Assign each vector to nearest centroid
            for i, x in enumerate(vectors):
                dists = [(x - c).T @ H_sub @ (x - c) for c in codebook]
                idx = np.argmin(dists)
                q = codebook[idx]
                
                # Update quantized output and error
                Q[cols][i] = q
                err = x - q
                
                # Propagate error to remaining columns (GPTQ rule)
                if col_start + B < group_weights.shape[0]:
                    update_remaining(W, H_inv, err, col_start, d)
        
        # Compress codebook: integer quant + SVD
        codebook = compress_codebook(codebook)
        codebooks.append(codebook)
    
    return Q, codebooks

def hessian_em_init(vectors, H_sub, k, n_iter=20):
    """Initialize codebook with Hessian-weighted EM."""
    # Initialize centroids (e.g., random subset or k-means++)
    centroids = vectors[np.random.choice(len(vectors), k, replace=False)]
    
    for _ in range(n_iter):
        # E-step: assign vectors to nearest centroid
        assignments = []
        for x in vectors:
            dists = [(x - c).T @ H_sub @ (x - c) for c in centroids]
            assignments.append(np.argmin(dists))
        assignments = np.array(assignments)
        
        # M-step: update centroids
        for m in range(k):
            mask = assignments == m
            if mask.any():
                H_sum = H_sub * mask.sum()
                x_sum = (vectors[mask].T @ H_sub).T
                centroids[m] = np.linalg.pinv(H_sum) @ x_sum
    
    return centroids
```

## 5. 关键创新点

1. **非均匀 VQ 与 GPTQ 框架的融合**：GPTVQ 首次将向量量化嵌入 GPTQ 的逐列误差传播框架，既保留了 GPTQ 的一次性 PTQ 效率，又获得了 VQ 在低比特下的表达优势。与 AQLM 的全局迭代优化不同，GPTVQ 的量化过程是单向扫描，无需反复迭代。

2. **Hessian 感知的 EM codebook 初始化**：利用 GPTQ 已有的逆 Hessian 信息指导 codebook 学习，使 codebook 的"格子"分布自动适配权重的重要性结构。对输出敏感度高的权重方向获得更精细的量化粒度，这是标准 k-means 无法实现的。

3. **"维度赐福"的实证发现**：论文系统性地展示了在 LLM 权重量化中，提高 VQ 维度（$d=1 \to 2 \to 4$）持续改善 size–accuracy trade-off。例如，在 Mistral-7B 的 2.25 bpv 设置下，VQ-4D 的 zero-shot 平均准确率（64.44）显著优于 VQ-1D（44.86）和 VQ-2D（56.14），验证了高维 VQ 的理论优势在实践中的可实现性。

4. **Codebook 后压缩与移动部署优化**：codebook 经整数量化与 SVD 压缩后，配合 ARM TBL（Table Lookup）指令可在移动 CPU 上实现高效的 VQ 解压。论文实测显示，2D VQ 在移动 CPU 上的推理延迟优于 4-bit 整数基线，打破了"VQ 只适合服务器"的偏见。

## 6. 实验结果概要

GPTVQ 在 Llama-v1/v2（7B、13B、70B）、Mistral-7B 和 Mixtral-8x7B 上进行了系统评估。

**与 AQLM 的直接对比**（Llama-v2-7B，2-bit，无 block fine-tuning）：
- GPTVQ：WikiText-2 perplexity **7.11**
- AQLM（无 BFT）：WikiText-2 perplexity **7.49**
- GPTVQ 量化时间：**30 分钟–3 小时**（单 H100）
- AQLM 量化时间：**35 小时**（单 H100）

**Mistral-7B @ 2.125 bpv（W2@g128）zero-shot 任务平均准确率**：
- FP16 基线：约 75.7
- GPTQ：41.9
- GPTVQ VQ-1D：44.9
- GPTVQ VQ-2D：**57.3**

**Mistral-7B @ 2.25 bpv（W2@g64）**：
- GPTVQ VQ-4D：zero-shot 平均 **64.4**，接近 FP16 水平

**Llama-v2-70B @ 2.25 bpv**：
- GPTVQ：WikiText-2 perplexity **4.25**，C4 perplexity **6.90**

**量化速度**：Llama-v2-70B 在单 H100 上仅需 **3–11 小时**（取决于配置），显著快于 AQLM 的数十小时。

## 7. 优缺点与局限

**优点**：
- 一次性 PTQ，无需迭代训练，速度比 AQLM 快一个数量级；
- 非均匀 VQ codebook 自适应匹配权重分布，低比特下显著优于均匀量化；
- Hessian 感知初始化使 codebook 自动感知权重重要性；
- 移动 CPU 推理延迟优于 4-bit 整数基线，具备实际部署价值；
- 开源实现与预训练量化模型可用。

**缺点**：
- 2-bit 极端压缩下，短 vector length 与逐列误差累积导致性能显著退化（Mistral-7B @ 2.25 bpv 的 perplexity 从 FP16 的 5.25 恶化至 8.20）；
- 需要自定义推理 kernel（ARM TBL 或 CUDA lookup）实现高效 VQ 解压，标准框架（vLLM、TensorRT）不原生支持；
- Codebook 存储虽经 SVD 压缩，但在 $k$ 较大时仍不可忽视。

**局限**：
- 聚焦 weight-only quantization，activation 量化需额外处理；
- VQ 维度 $d$ 与 centroid 数 $k$ 的选择需要权衡：更大的 $d$ 提升质量但增加 codebook 存储与解压计算；
- EM 初始化是近似算法，对初始化敏感，可能陷入局部最优；
- 对 calibration data 分布敏感，若数据与部署分布差异大，性能可能退化。

## 8. 后续影响

GPTVQ 的发表进一步巩固了 VQ 在 LLM 量化主流中的地位，并开辟了若干新方向：

- **VPTQ (2024)**：在 GPTVQ 的 Hessian-weighted VQ 基础上引入更精细的 codebook 结构与分组策略，在 2-bit 下进一步逼近 FP16；
- **PCDVQ (2025)**：将极坐标解耦引入 VQ，在 Llama-3 和 Mistral 上超越 GPTVQ；
- **Leech Lattice VQ (2025)**：将 24 维 Leech lattice 用于 LLM 量化，延续"高维 VQ 优于低维"的洞察；
- GPTVQ 证明了一次性 PTQ 也能实现与迭代方法竞争的低比特性能，激发了社区对"快速量化"方法的兴趣。

## 9. 参考实现

```python
import numpy as np

def gptvq_vq_assign(x, codebook, H_sub):
    """
    Assign d-dimensional vector x to nearest centroid in codebook
    using Hessian-weighted distance.
    
    x: (d,) weight vector
    codebook: (k, d) centroids
    H_sub: (d, d) Hessian sub-matrix (or diagonal approximation)
    """
    k = len(codebook)
    dists = np.zeros(k)
    for m in range(k):
        diff = x - codebook[m]
        dists[m] = diff.T @ H_sub @ diff
    return np.argmin(dists)

def gptvq_reconstruct(indices, codebook):
    """Reconstruct weight vectors from VQ indices."""
    return codebook[indices]

# Example: 2D VQ with Hessian-weighted assignment
if __name__ == "__main__":
    d, k = 2, 16
    n_vectors = 1000
    
    # Random weights and codebook
    vectors = np.random.randn(n_vectors, d).astype(np.float32)
    codebook = np.random.randn(k, d).astype(np.float32) * 0.1
    
    # Diagonal Hessian approximation (sensitivity per dimension)
    H_sub = np.diag([2.0, 0.5])  # dim 0 more sensitive than dim 1
    
    # Assign all vectors
    indices = np.array([gptvq_vq_assign(v, codebook, H_sub) for v in vectors])
    reconstructed = gptvq_reconstruct(indices, codebook)
    
    error = np.mean(np.linalg.norm(vectors - reconstructed, axis=1))
    print(f"Mean reconstruction error: {error:.4f}")
```

官方实现：https://github.com/qualcomm-ai-research/gptvq

## 10. 延伸阅读

- `papers/vq/2024-AQLM.md` — 同期 VQ 方法，采用 Additive Quantization 与全局迭代优化，与 GPTVQ 形成"速度 vs. 极致精度"的 trade-off；
- `papers/vq/2023-QuIP.md` / `papers/vq/2024-QuIP-sharp.md` — 通过 incoherence processing 与 E8 lattice 实现低比特量化，与 GPTVQ 的"数据驱动 codebook"路径互补；
- `papers/vq/2014-AQ-Babenko.md` — Additive Quantization 的理论源头，AQLM 与 GPTVQ 的共同 predecessor；
- `../../theory/rate-distortion.md` — rate-distortion 理论，解释为何 VQ 在 low-rate regime 优于标量量化；
- `../../context/ptq-vs-qat.md` — 一次性 PTQ 与量化感知训练 (QAT) 的方法论对比；
- `../../context/outlier-aware-quant.md` — LLM 权重分布中的 outlier 问题与处理策略。

---

**图示**：GPTVQ 核心思想示意图见 `papers/vq/figs/2024-GPTVQ/core.svg`（示意图，非论文原图）。
