# 硬件成本视角下的 VQ 与 PLQ：为什么压缩比不等于加速比

## 1. 这个主题为什么存在

神经网络量化的终极目的并非单纯追求低比特表示，而是**在真实硬件上实现更快的推理速度与更低的内存占用**。一个量化方案即便在数学上优雅、在精度上无损，若无法映射到高效的硬件执行，则其工程价值将大打折扣。因此，理解不同量化范式在硬件层面的真实成本，是连接"算法设计"与"部署落地"的关键桥梁。

在 VQ（Vector Quantization）与 PLQ（Piecewise Linear Quantization）的研究主线中，硬件成本的差异尤为显著。PLQ 及其特例——uniform quantization（如 INT4/INT8）——的硬件友好性已得到工业界数十年的验证：从早期的 ARM NEON 指令集到现代的 NVIDIA Tensor Cores，uniform 量化始终享有原生的硬件加速支持。其 dequantization 过程仅需一次乘加运算（multiply-add, MAC），且可与 GEMM（General Matrix Multiply）操作天然融合，几乎不引入额外开销。

相比之下，VQ 的硬件路径则复杂得多。VQ 的核心操作是**查表（LUT lookup）**与**重构（reconstruction）**：给定一组索引，从 codebook 中取出对应的向量片段，再通过拼接或累加恢复原始权重。这一过程涉及非规则的内存访问模式、额外的计算步骤，以及难以与标准 GEMM kernel 融合的重建逻辑。在 GPU 上，这意味着需要自定义 CUDA kernel；在 NPU（Neural Processing Unit）上，则往往缺乏固定功能单元（fixed-function unit）的支持。

然而，LLM（Large Language Model）时代的到来改变了成本方程。当前主流 GPU（如 NVIDIA A100、H100）的算力已超过 300 TFLOPS，但内存带宽仅维持在 1–2 TB/s 量级。对于 batch size 较小的推理场景（如对话式 AI 服务），系统瓶颈从"算力不足"转变为"内存带宽不足"——即**memory-bound** 而非 **compute-bound**。在这一背景下，VQ 凭借其远高于 uniform 量化的压缩比（8×–32× 对比 4×–8×），能够显著减少权重数据的读取量，从而直接提升推理吞吐量。这使得 VQ 从"硬件不友好但压缩率高"的边缘方案，一跃成为 LLM 量化研究的前沿方向。

理解这一硬件成本图景，对于在 VQ 与 PLQ 之间做出合理的工程选择至关重要：PLQ 胜在 kernel 成熟度与通用性，VQ 胜在极限压缩与带宽节省。二者的取舍并非绝对，而是取决于 batch size、序列长度、GPU 代际以及目标部署平台。

---

## 2. 关键工作时间线

| Year | 发展 | 硬件影响 |
|---|---|---|
| 2015 | INT8 推理在移动端普及（ARM NEON） | 相比 FP32 实现约 4× 速度提升，奠定 uniform quantization 的硬件基础 |
| 2017 | NVIDIA Tensor Cores（Volta V100） | 引入混合精度 GEMM 加速，支持 FP16 × FP16 → FP32 累加，开启数据中心级量化推理 |
| 2020 | 专用 NPU 芯片成熟（Apple Neural Engine、Qualcomm Hexagon） | 在固定功能硬件中内建 INT8/INT4 支持，uniform quantization 成为边缘部署事实标准 |
| 2022 | LLM 推理瓶颈被系统性识别 | 研究表明：当 batch size = 1 时，推理吞吐量受限于内存带宽而非算力，量化收益从"减少 FLOPs"转向"减少字节搬运" |
| 2023 | VQ 推理 kernel 出现（AQLM、GPTVQ） | 针对 additive quantization（AQ）与 product quantization（PQ）开发自定义 CUDA kernel，实现 LUT 查找与重构的 GPU 加速 |
| 2024 | FP8 Tensor Cores（Hopper H100） | 原生支持 FP8 × FP8 → FP16/FP32 GEMM，进一步降低 uniform 量化的硬件门槛，同时压缩了低精度 uniform 与 VQ 之间的精度差距 |

时间线揭示了一个清晰的演进脉络：2015–2020 年是 uniform quantization 的硬件红利期，专用指令集与固定功能单元使其在移动端与边缘端占据绝对优势；2022 年后，LLM 的内存瓶颈将研究重心拉回压缩率本身，VQ 因此重新获得关注；2023–2024 年则是 VQ 硬件适配的追赶期，自定义 kernel 与新型 Tensor Core 的出现正在缩小两种范式之间的硬件效率差距。

---

## 3. 核心机制

### 3.1 PLQ / Uniform Quantization 的硬件成本

Uniform quantization（以及作为其扩展的 PLQ）的硬件成本极低，根源在于其 dequantization 过程的数学简洁性。

**Dequantization 公式：**

```
x_dequant = (x_quant - zero_point) * scale
```

对于每个量化后的元素，恢复浮点值仅需**一次减法与一次乘法**——在硬件上对应一个 MAC 操作。更关键的是，这一操作可以**与 GEMM 融合（fusion）**：无需在 GEMM 之前将权重预先 dequant 到 FP16/BF16，而是在 GEMM 完成后，对累加器（accumulator）乘以 scale 并减去 zero_point 的贡献。这种"后缩放"策略避免了中间张量的物化（materialization），从而节省内存带宽与显存占用。

在 NVIDIA Tensor Cores 上，INT8 GEMM 的执行路径如下：
1. 权重与激活以 INT8 格式读入 Tensor Core；
2. 执行 INT8 × INT8 → INT32 的矩阵乘法；
3. 将 INT32 累加结果转换为 FP32/FP16；
4. 应用 per-channel 或 per-tensor 的 scale 与 zero_point。

步骤 3 与 4 通常由 CUDA compiler 自动融合到 GEMM kernel 中，开发者无需手动干预。这一成熟路径使得 INT8/INT4 uniform quantization 在 cuDNN、CUTLASS、TensorRT 等主流库中均有开箱即用的实现。

**内存收益：** 将 FP16 权重压缩为 INT4 或 INT8，可实现 4× 至 8× 的存储压缩，直接减少模型加载时间与权重读取带宽。

### 3.2 VQ 的硬件成本

VQ 的硬件成本结构远比 uniform quantization 复杂，其核心开销来源于三个环节：**查表（LUT lookup）**、**重构（reconstruction）**与**GEMM 融合难度**。

**查表：** VQ 解码的第一步是根据索引从 codebook 中检索向量片段。对于 product quantization（PQ），输入向量被划分为 $m$ 个子空间，每个子空间独立索引一个子 codebook：

```
x = c1[i1] || c2[i2] || ... || cm[im]   // PQ：拼接子 codebook 条目
```

对于 additive quantization（AQ），则是将各子空间的条目相加：

```
x = c1[i1] + c2[i2] + ... + cm[im]      // AQ：累加子 codebook 条目
```

查表操作的硬件效率高度依赖 codebook 的内存位置。若 codebook 足够小（例如数百至数千个条目，每个条目为 32–256 维向量），则可完全驻留在 GPU 的 L1/L2 cache 中，查找延迟极低。然而，若 codebook 过大或访问模式不规则（如不同线程读取不同子 codebook），则可能导致 cache miss，退化为全局内存访问，带宽开销显著上升。

**重构：** PQ 的重构成本主要是 $m$ 次向量拼接（逻辑上无算术开销，但涉及寄存器 shuffle 与内存重排）；AQ 的重构成本则是 $m$ 次向量加法。对于典型的 $m = 8$ 或 $m = 16$ 配置，每个元素需要 7 至 15 次浮点加法。虽然单次加法的 FLOPs 远低于 GEMM，但在 memory-bound 场景下，任何额外的计算都会增加延迟。

**GEMM 融合：** VQ 的最大硬件挑战在于难以与标准 GEMM kernel 融合。Uniform quantization 的权重在逻辑上仍是规则网格上的标量，Tensor Core 可以直接处理；而 VQ 的权重以"索引 + codebook"的间接表示存在，必须先重构为稠密 FP16/BF16 矩阵才能送入 GEMM。这一重构步骤通常需要独立的 kernel launch，破坏了计算的流水线连续性，并引入额外的 kernel 间同步开销。

AQLM 等近期工作通过自定义 CUDA kernel 部分缓解了这一问题：它们将查表、重构与 GEMM 打包为单个融合 kernel，在寄存器层面完成重构后立即送入 GEMM，避免了中间张量的全局内存写回。然而，这类 kernel 的通用性较差，通常需要针对特定矩阵维度与 GPU 架构手工调优，维护成本远高于标准 cuDNN/CUTLASS kernel。

### 3.3 带宽与算力的权衡

现代 GPU 的算力与带宽之间存在数量级的不匹配。以 NVIDIA A100 为例：
- 峰值 FP16 Tensor Core 算力：312 TFLOPS
- 峰值 HBM 带宽：1.6 TB/s = 1,600 GB/s

假设一个 LLM 前向传播的权重读取量为 $W$ bytes，计算量为 $C$ FLOPs。若 $C / W < \text{算力} / \text{带宽} \approx 195$ FLOPs/byte，则推理受限于内存带宽；反之则受限于算力。对于典型的 transformer 层，这一比值远低于 195，因此**小 batch 推理必然是 memory-bound**。

这一事实的量化解释了量化为何能加速推理：量化并不减少计算量（GEMM 的 FLOPs 不变），而是减少了权重数据的搬运量。INT4 量化将权重读取量压缩为 FP16 的 1/4，在 memory-bound  regime 下，理论吞吐量可提升近 4×。VQ 若实现 16× 压缩，则理论上可将吞吐量提升 16×——前提是重构开销不抵消带宽收益。

### 3.4 实用对比表

| 维度 | Uniform / PLQ | VQ（PQ / AQ） |
|---|---|---|
| Dequantization 成本 | 1 MAC / element | $m$ 次 LUT lookup + $(m-1)$ 次加法 |
| GEMM 融合难度 | 低（原生支持） | 高（需自定义 kernel） |
| 内存压缩比 | 4×（INT8）– 8×（INT4） | 8× – 32× |
| 标准 kernel 支持 | 广泛（cuDNN、CUTLASS、TensorRT） | 有限（AQLM 等自定义实现） |
| NPU 兼容性 | 普遍支持 | 几乎不支持 |
| Cache 友好性 | 高（顺序访问） | 中（依赖 codebook 大小与访问模式） |
| 重构中间张量 | 无 | 有（需物化 FP16/BF16 权重） |

上表清晰地展示了两种范式的互补性：Uniform / PLQ 在硬件生态成熟度上占据绝对优势，适合追求"即插即用"部署的场景；VQ 在压缩比上遥遥领先，适合内存瓶颈极端突出、愿意承担工程复杂度的场景。

---

## 4. 与 VQ / PLQ 主线的连接

### 4.1 为什么 PLQ 主导了实际部署

从硬件成本视角审视，PLQ（以及 uniform quantization）之所以成为工业部署的主流，根本原因在于其**与现有硬件生态的零摩擦集成**。无论是移动端的 ARM NEON、数据中心的 NVIDIA Tensor Cores，还是专用 NPU 的固定功能单元，uniform quantization 的 dequantization 逻辑（scale × (x - zero_point)）都可以被编译器或驱动层自动融合到 GEMM 中。这意味着：
- 算法研究员无需编写自定义 kernel；
- 部署工程师无需针对特定 GPU 架构调优；
- 硬件厂商只需支持一种低精度格式（INT8/INT4/FP8）即可覆盖绝大多数量化模型。

PLQ 的 piecewise 扩展（如 PWLQ）在硬件成本上与 uniform 几乎等价：每个元素仅需判断落入哪个分段，然后应用对应段的 scale 与 zero_point。对于 2-segment 的 PWLQ，这等价于一次分支判断加一次 MAC，在现代 GPU 的 predicated execution 机制下，分支开销可被有效掩盖。因此，PWLQ 在获得更高表达能力的同时，几乎没有牺牲硬件友好性。

### 4.2 为什么 VQ 在 LLM 时代重新崛起

VQ 的复兴并非源于硬件突破，而是源于**问题性质的变化**。在 CNN 时代，模型参数量通常为数十 MB 到数百 MB，即便以 FP32 存储，也可轻松装入移动设备的内存。此时，4× 或 8× 的压缩带来的带宽收益有限，而 VQ 的查表与重构开销反而成为瓶颈。

LLM 改变了这一平衡。一个 70B 参数的模型以 FP16 存储需 140 GB 显存，远超单卡容量；即便以 INT4 压缩，仍需约 35 GB。当 batch size = 1 时，每生成一个 token 都需要从 HBM 中读取全部权重，带宽压力极大。此时，VQ 的 16× 甚至 32× 压缩比意味着权重读取量减半再减半，其带宽收益可能远超重构的计算开销。AQLM 在 2023 年的实验表明，在 NVIDIA A100 上，其 2-bit AQ 方案（等效压缩比约 8×–16×）在 batch=1 时的推理延迟已优于同精度的 GPTQ（uniform INT4）。

### 4.3 盈亏平衡点（Break-Even Point）

VQ 与 PLQ 的优劣并非绝对，而是取决于一个动态的**盈亏平衡点**，其核心变量包括：

- **Batch size**：batch=1 时，推理为 memory-bound，VQ 的高压缩比占优；batch 增大时，计算密度上升，逐步转为 compute-bound，PLQ 的低重构开销占优。
- **Sequence length**：长序列会增加 activation 的内存占用与计算量，可能改变带宽与算力的相对瓶颈位置。
- **GPU 代际**：新一代 GPU（如 H100）的带宽增长慢于算力增长，memory-bound 的区间进一步扩大，有利于 VQ；但若 Tensor Core 新增了对间接索引或 LUT 操作的原生支持，则 VQ 的 compute-bound 劣势将被缩小。

粗略的经验法则是：**对于 batch ≤ 4 的交互式 LLM 服务，VQ 通常更快；对于 batch ≥ 16 的离线批处理，PLQ 通常更快**。这一法则的精确边界需通过 profiling 确定，因为不同模型架构（LLaMA、GPT、Mistral）的权重矩阵维度与层间比例会影响 kernel 的实际效率。

### 4.4 与具体方法的连接

- **GPTQ**：属于 weight-only uniform quantization，dequantization 成本极低（per-channel scale），可与任意 GEMM kernel 无缝融合。其硬件优势是部署简单，劣势是压缩比受限于 INT4（4×）。
- **AQLM**：additive quantization 的代表，依赖自定义 CUDA kernel 实现 fast reconstruction。其硬件成本集中在查表与累加，但通过 kernel fusion 将重构与 GEMM 打包，在 batch=1 时实现了优于 GPTQ 的端到端延迟。
- **PWLQ**：piecewise linear quantizer，硬件成本与 uniform 几乎相同（2 个 segment = 2 条分支），但表达能力更强。在硬件成本曲线上，PWLQ 位于 uniform 与 VQ 之间，是"精度-效率"权衡的中间地带。

---

## 5. 速查与延伸阅读

### 5.1 核心概念速查

| 术语 | 含义 |
|---|---|
| GEMM fusion | 将 dequantization / reconstruction 与矩阵乘法合并为单个 kernel，避免中间张量写回全局内存 |
| Memory-bound | 系统性能受限于内存带宽，增加算力无法提升吞吐量 |
| Compute-bound | 系统性能受限于算力，增加带宽无法提升吞吐量 |
| LUT lookup | 根据索引从 codebook 中检索向量片段，是 VQ 的核心操作 |
| Kernel fusion | 将多个操作合并为单个 GPU kernel，减少 launch overhead 与内存搬运 |
| Fixed-function unit | NPU 中专门用于特定操作（如 INT8 MAC）的硬件电路，无法编程 |

### 5.2 延伸阅读

1. **NVIDIA TensorRT 量化文档**：系统介绍 uniform quantization 在 TensorRT 中的实现细节，包括 calibration、scale 计算与 GEMM fusion 策略。是理解工业级量化部署的首选参考。
2. **AQLM 论文（Egiazarian et al., 2024）第 4 节 "Efficient Inference"**：详细描述了 additive quantization 的自定义 CUDA kernel 设计，包括 codebook 布局、寄存器级重构与 GEMM 打包技术。是 VQ 硬件优化的标杆案例。
3. **"LLM Inference Performance Engineering"（AnyScale、Together AI 等技术博客）**：从系统工程角度分析 LLM 推理的瓶颈，包括带宽 bound 与 compute bound 的判定方法、KV cache 管理、以及量化对吞吐量的实际影响。
4. **"Memory Bandwidth is All You Need"（Kipply 等社区分析）**：非正式但极具洞察力的分析，通过 roofline model 解释为何 LLM 推理的瓶颈是内存带宽而非 FLOPs，以及不同压缩比对实际延迟的量化预测。
5. **NVIDIA Hopper Architecture Whitepaper**：介绍 H100 FP8 Tensor Core 的硬件细节，包括 FP8 的 E4M3/E5M2 格式、累加精度与混合精度支持，有助于理解新一代硬件如何改变 uniform 与 VQ 的竞争格局。
