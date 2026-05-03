# PTQ vs QAT：神经网络量化的两大范式

## 1. 这个主题为什么存在

神经网络量化（Neural Network Quantization）的目标是将浮点权重与激活值映射到低比特整数表示，以降低推理时的计算开销与内存占用。然而，量化过程本身会引入信息损失——将连续值强行离散化到有限的整数网格上，必然导致精度下降。为了应对这一挑战，研究社区在过去十年中逐渐分化出两条技术路线：**Post-Training Quantization（PTQ，训练后量化）**与**Quantization-Aware Training（QAT，量化感知训练）**。理解这一二分法（dichotomy）是阅读任何量化论文的前提，因为几乎所有工作都可以归入其中一个阵营，或试图在两者之间寻找折中。

PTQ 的核心假设是：模型已经训练完毕，我们无法或不愿重新训练。此时，量化参数的确定完全依赖于一小部分校准数据（calibration data）。PTQ 的优势在于**零训练成本**与**部署速度**——给定一个预训练模型，只需几分钟到几小时的校准即可产出可部署的量化模型。这一特性在大型语言模型（LLM）时代变得尤为关键：当模型参数量达到数十亿甚至千亿级别时，重新训练（retraining）的算力开销已不再是"昂贵"，而是"不可能"。此外，校准数据通常廉价易得（例如从预训练语料中抽取数千条样本），使得 PTQ 成为 LLM 部署的事实标准。

QAT 则采取相反的策略：在训练阶段就模拟量化效应，让模型主动学习适应量化噪声的权重。通过在计算图中插入 fake quantization ops，并在反向传播中使用 Straight-Through Estimator（STE）绕过不可导的取整操作，QAT 能够收敛到对量化更友好的权重分布。QAT 的代价是**显著的训练开销**——通常需要在完整训练数据上微调数个 epoch。因此，QAT 主要适用于对精度极度敏感且模型规模可控的场景，例如边缘设备（edge devices）上的视觉模型或小型语音模型。当 PTQ 的精度损失无法接受时（例如 4-bit 以下的极端压缩），QAT 仍是恢复精度的终极手段。

值得强调的是，PTQ 与 QAT 的优劣并非一成不变。在 CNN 时代，4-bit PTQ 通常会带来 2%–5% 的精度损失，而 QAT 可以将损失压缩到 1% 以内；但在 LLM 时代，随着 AdaRound、GPTQ、AWQ 等先进 PTQ 算法的涌现，PTQ 在 4-bit 甚至 3-bit 设置下已能接近甚至达到 QAT 的精度水平。这一趋势深刻影响了当前的研究格局：**LLM 量化几乎被 PTQ 垄断**，而 QAT 的研究重心逐渐转向小型模型或特定硬件约束下的极致优化。

从方法论角度看，PTQ 与 QAT 的分野本质上反映了"优化自由度"与"计算成本"之间的权衡。PTQ 将量化视为一个离线推断问题：给定固定的权重与有限的校准数据，推断最优的量化参数或取整策略。这一定位使得 PTQ 算法可以大量借鉴统计信号处理与数值优化的成熟工具，例如最小二乘重构、Hessian 感知敏感度分析、以及基于概率模型的贝叶斯推断。相比之下，QAT 将量化嵌入端到端的随机梯度下降框架，其优势在于让网络整体适应量化噪声，而非孤立地优化每层参数；但其代价是必须承担完整训练流程的复杂度，包括超参数调优、学习率调度、以及分布式训练的工程开销。理解这一底层权衡，有助于在阅读具体论文时快速判断其技术选择背后的动机。

## 2. 关键工作时间线

| Year | Method | Type | Key Contribution |
|---|---|---|---|
| 2016 | DoReFa-Net (Zhou et al.) | QAT | 首次实现可扩展的低比特（1-bit/2-bit/6-bit）训练框架，统一了权重、激活与梯度的量化策略 |
| 2017 | PACT (Choi et al.) | QAT | 提出参数化裁剪激活（Parameterized Clipping Activation），将激活截断阈值变为可学习参数，缓解 ReLU 导致的量化动态范围过大问题 |
| 2018 | QAT (Jacob et al.) | QAT | Google 提出的 INT8 推理标准方案，系统整合 STE 与 simulated quantization，成为 TensorFlow Lite 的量化基石 |
| 2019 | LSQ (Esser et al.) | QAT | 提出逐层可学习的步长（Learned Step Size），将 scale 作为可训练参数，显著优于固定均匀量化 |
| 2020 | AdaRound (Nagel et al.) | PTQ | 将取整决策（rounding decision）建模为可优化问题，通过局部重构损失学习每层权重的最优取整方式，无需反向传播整个网络 |
| 2021 | BRECQ (Li et al.) | PTQ | 引入块级重构（Block Reconstruction）与二阶信息，在 PTQ 中实现接近 QAT 的精度，缩小了两者差距 |
| 2021 | Nagel et al. Survey | PTQ/QAT | 发布《A White Paper on Neural Network Quantization》，系统梳理量化数学基础、PTQ 与 QAT 方法论，成为领域标准参考 |
| 2022 | GPTQ (Frantar et al.) | PTQ | 将 Optimal Brain Surgeon (OBS) 框架应用于层重量化，通过逐列更新与逆 Hessian 信息实现高效 3-bit/4-bit LLM 压缩 |
| 2022 | SmoothQuant (Xiao et al.) | PTQ | 发现 LLM 中激活的异常值（outliers）是量化难点，通过逐通道缩放将量化难度从激活迁移到权重，实现 INT8 无损推理 |
| 2023 | AWQ (Lin et al.) | PTQ | 提出保护显著权重（salient weights）的策略，基于激活幅度识别重要通道并降低其量化精度损失，无需反向传播 |
| 2023 | QuIP (Chee et al.) | PTQ | 引入不相干性处理（Incoherence Processing），通过随机正交变换消除权重矩阵中的相干结构，首次实现 2-bit PTQ 下 LLM 的可接受精度 |
| 2023 | QuIP# (Tseng et al.) | PTQ | QuIP 的后续工作，结合 LDLQ（Layer-wise Dual Approximation）与 incoherence processing，进一步降低 2-bit 与 3-bit 下的困惑度（perplexity） |
| 2024 | SpinQuant (Liu et al.) | PTQ | 通过学习正交旋转矩阵（learnable rotation matrices）而非随机变换来优化不相干性，在保持 PTQ 零训练成本的同时逼近 QAT 精度 |

上表清晰地展示了 2016–2024 年间量化领域的范式转移：2016–2019 年是 QAT 的黄金时期，核心突破集中在如何让低比特训练稳定收敛；2020 年后，PTQ 迅速崛起，AdaRound 与 BRECQ 证明了"不训练也能做好量化"，而 2022–2024 年的 LLM 量化浪潮则几乎完全由 PTQ 方法主导。

值得注意的是，时间线中 2022 年后出现的 PTQ 方法（GPTQ、AWQ、QuIP、SpinQuant）几乎都针对 Transformer 架构设计，充分利用了自注意力层与 FFN 层的结构特性。例如，GPTQ 的逐列更新策略适配了线性层权重的矩阵排列方式；SmoothQuant 的逐通道缩放利用了激活在通道维度上的分布不均；AWQ 的显著权重保护则基于激活幅度的通道级统计。这种"架构感知"的设计思路是 LLM 时代 PTQ 方法区别于早期 CNN 时代 PTQ 的关键特征，也为 VQ 与 PLQ 在 LLM 场景下的设计提供了重要启示：量化算法必须与目标架构的统计特性深度耦合，而非追求通用的分布拟合。

## 3. 核心机制

### 3.1 PTQ Pipeline

PTQ 的标准流程可分为五个阶段：

1. **收集校准数据（Collect Calibration Data）**：从训练集或预训练语料中抽取 $N$ 条代表性样本（通常 $N = 128 \sim 2048$），用于估计激活分布。对于 LLM，通常使用预训练阶段的连续文本片段作为校准序列。

2. **计算统计量（Compute Statistics）**：运行前向传播，记录每层激活的最小值、最大值、直方图分布或协方差结构。对于权重，统计量可直接从静态参数计算。

3. **确定量化参数（Determine Quantization Parameters）**：根据统计量计算 scale $s$、zero-point $z$ 或 piecewise breakpoints $\{b_k\}$。常见策略包括：
   - **Min-Max**：$s = \frac{\max - \min}{2^b - 1}$，简单但对 outliers 敏感；
   - **Entropy Calibration（KL 散度）**：通过最小化原始分布与量化后分布的 KL 散度来确定最优截断范围；
   - **MSE 最优**：寻找使 $\mathbb{E}[(x - \hat{x})^2]$ 最小的 $s$ 与 $z$。

4. **量化权重与激活（Quantize Weights/Activations）**：应用确定的参数执行取整操作：
   $$
   x_{\text{int}} = \text{round}\left(\frac{x}{s}\right) + z, \quad \hat{x} = s \cdot (x_{\text{int}} - z)
   $$

5. **可选：微调取整决策（Fine-tune Rounding Decisions）**：AdaRound 及其后续工作将取整操作松弛为可学习概率，通过最小化层输出重构误差来优化每个权重的取整方向（向上或向下），而**不更新权重本身的值**。这一步是 PTQ 向 QAT 借鉴的关键思想，但仍局限于局部重构。

### 3.2 QAT Pipeline

QAT 的训练流程同样可分为四个阶段：

1. **插入 Fake Quantization Ops**：在计算图中每个需要量化的位置（卷积/线性层前后）插入伪量化节点。该节点在前向传播中模拟量化-反量化过程：
   $$
   y = f(\text{dequantize}(\text{quantize}(x)))
   $$
   从而让网络在训练时就暴露于量化噪声。

2. **使用 STE 传播梯度**：取整函数 $\text{round}(x)$ 的导数几乎处处为零，无法直接反向传播。Bengio 等人提出的 Straight-Through Estimator 在反向传播中将取整操作视为恒等映射：
   $$
   \frac{\partial \hat{x}}{\partial x} \triangleq 1
   $$
   这一近似在经验上极其有效，使 QAT 能够在标准深度学习框架中实现。

3. **收敛到量化友好权重**：由于量化噪声在每次前向传播中都被引入，网络被迫学习对取整操作鲁棒的权重分布。例如，权重会趋向于聚集在量化网格点附近，而非均匀分布在网格之间。

4. **导出量化模型**：训练完成后，fake quantization ops 被替换为真正的整数运算节点，导出为 TensorFlow Lite、ONNX 或自定义推理引擎格式。

### 3.3 The STE Trick 的深层分析

STE 的成功是一个经验现象，其理论解释仍在发展中。从数学上看，STE 本质上是用一个次梯度（subgradient）替代了真实的零梯度。Bengio (2013) 的原始动机是：在离散变量的梯度估计中，直接传递梯度虽然是有偏的（biased），但方差远低于 REINFORCE 等无偏估计器。

在实际应用中，STE 的有效性依赖于以下因素：
- **量化比特数**：比特数越高（如 INT8），量化网格越密，$\text{round}(x) \approx x$，STE 的近似误差越小；在 2-bit 或 1-bit 场景下，STE 的偏差会显著增大；
- **学习率调度**：QAT 通常需要在训练末期使用极小的学习率，以避免权重在网格点之间震荡；
- **Batch Normalization 的交互**：BN 层的统计量更新与量化噪声耦合，需要特殊处理（如冻结 BN 统计量）。

近年来也有工作尝试改进 STE，例如使用饱和 STE（saturated STE）或引入随机舍入（stochastic rounding），但这些变体在主流框架中的采用仍然有限。

此外，STE 的隐式假设是量化噪声的梯度与原始梯度方向一致，这在深层网络中并不严格成立。随着网络深度增加，量化噪声在前向传播中的累积效应会导致 STE 传递的梯度与真实损失曲面逐渐偏离。实践中的缓解策略包括：在 QAT 初期使用较高的比特宽度（如 INT8）让网络先适应粗粒度离散化，再逐步降低至目标比特（bit-width annealing）；或在训练过程中动态调整量化网格的粒度，使网络始终面对"可学习"的噪声水平。这些技巧虽然缺乏系统的理论分析，但在工程实现中被广泛验证有效。

### 3.4 PTQ vs QAT 精度差距的动态演变

精度差距并非固定常数，而是随模型架构、比特宽度和任务类型变化：

- **CNNs on ImageNet**：在 4-bit 权重 + 4-bit 激活（W4A4）设置下，PTQ 通常导致 2%–5% 的 top-1 精度损失，而 QAT 可控制在 1% 以内。差距在 8-bit 时几乎消失（<0.5%）。
- **Transformers / LLMs**：在 4-bit 权重（W4A16）设置下，先进 PTQ 方法（GPTQ、AWQ）的困惑度损失已接近 QAT 水平。但在极低比特（W2A16 或 W2A2）下，QAT 仍保持显著优势。
- **生成任务 vs 判别任务**：生成模型（如 LLM 的文本生成）对量化误差更敏感，因为误差会在自回归过程中累积；判别任务（如图像分类）的单步决策对量化噪声相对鲁棒。

## 4. 与 VQ / PLQ 主线的连接

### 4.1 PTQ + PLQ

Piecewise Linear Quantization（PLQ，分段线性量化）天然属于 PTQ 范式。以 PWLQ（Piece-Wise Linear Quantization）为代表的方法，其核心流程完全符合 PTQ pipeline：使用校准数据估计权重/激活的分布，基于分布特征确定分段断点（breakpoints），然后在每个分段内应用线性量化。**无需任何重新训练**。PLQ 的优势在于通过非均匀分段更好地拟合实际分布（尤其是重尾分布或混合高斯分布），但其断点优化完全依赖于校准阶段的统计量，无法通过反向传播调整。

这一连接意味着：阅读 PLQ 论文时，应将其置于 PTQ 的框架下理解——它的竞争对手不是 QAT，而是其他 PTQ 方法（如均匀 PTQ、KL 校准 PTQ、AdaRound）。PLQ 的核心创新在于"如何用分段线性函数更好地逼近原始分布"，而非"如何通过训练适应量化"。

### 4.2 PTQ + VQ

Vector Quantization（VQ，向量量化）在模型压缩领域的应用（如 GPTVQ、AQLM、QuIP）同样属于 PTQ 阵营。这些方法将权重矩阵分块为向量（或子矩阵），然后使用码本（codebook）中的有限个码字（codewords）进行近似。关键观察是：

- **GPTVQ**：在 GPTQ 的框架下引入向量量化，通过逐列贪心搜索与逆 Hessian 指导的码本分配，实现高效的 VQ 压缩；
- **AQLM**：将层重量化建模为加性量化（Additive Quantization），通过期望最大化（EM）风格的交替优化来更新码本与分配；
- **QuIP / QuIP#**：在 PTQ 前对权重矩阵施加随机正交变换（incoherence processing），破坏权重中的相干结构，使 VQ 码本更容易逼近。

这些方法的共同点是：**它们都假设模型权重不可更新，所有优化都集中在码本设计与分配策略上**。这与 VQ-VAE 中的 VQ 形成鲜明对比——后者是可微分的生成模型组件。

### 4.3 QAT + PLQ

理论上，PLQ 的断点可以作为可学习参数纳入 QAT 框架：在前向传播中使用当前断点执行分段量化，在反向传播中通过 STE 将梯度传递给断点位置。然而，**这在实践中极为罕见**。原因包括：
- 分段函数的不可导性比均匀量化更严重，断点附近的梯度估计极不稳定；
- 断点数量增加会导致优化 landscape 更加非凸；
- 对于 LLM，即使断点可学习，完整训练的算力开销仍然不可接受。

因此，PLQ 在文献中几乎总是以 PTQ 形式出现。如果未来出现"QAT-PLQ"的工作，它更可能应用于小型 CNN 或边缘设备模型，而非 LLM。

### 4.4 QAT + VQ

VQ 与 QAT 的结合在模型压缩领域并不常见，但在生成模型领域有经典案例：**VQ-VAE**（van den Oord et al., 2017）使用 VQ 将连续潜在空间离散化为码本索引，通过 commitment loss 与 STE 实现端到端训练。然而，VQ-VAE 的目标是学习有意义的离散表示（用于图像/音频生成），而非压缩已有模型。

在模型压缩语境下，QAT + VQ 的挑战在于：码本分配是离散的组合优化问题，STE 只能传递梯度到码向量（codewords），而无法直接优化分配索引。AQLM 等 PTQ 方法通过交替优化规避了这一问题，但在 QAT 中实现真正的端到端 VQ 训练仍然是开放问题。

### 4.5 关键洞察：PTQ-Only 的现代趋势

当前 LLM 量化的研究格局可以用一句话概括：**PTQ-only 已成为主流，因为重新训练的成本超过了精度恢复的边际收益**。这一趋势对 VQ 与 PLQ 研究具有深远影响：

- **对于 PLQ**：研究重心应放在"如何设计更优的断点选择算法"（基于校准数据的统计推断），而非"如何让断点可学习"；
- **对于 VQ**：研究重心应放在"如何设计更高效的码本搜索与分配算法"（如结合二阶信息、不相干性处理），而非"如何将 VQ 纳入训练循环"。

换言之，VQ 与 PLQ 在 LLM 时代的成功，取决于它们作为 PTQ 技术的成熟度，而非与 QAT 的融合。

## 5. 速查与延伸阅读

### 经典文献

- **Nagel et al.**, "A White Paper on Neural Network Quantization", 2021.  
  量化领域的标准综述，系统覆盖 PTQ 与 QAT 的数学基础、算法分类与评估协议。必读。

- **Jacob et al.**, "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.  
  Google 的 QAT 奠基之作，定义了 simulated quantization 与 STE 在工业界的实现方式。

- **Esser et al.**, "LEARNED STEP SIZE QUANTIZATION", ICLR 2020.  
  LSQ 的完整版本，证明逐层可学习步长可以统一权重与激活的量化策略，且显著优于固定量化参数。

### PTQ 进阶

- **Nagel et al.**, "Up or Down? Adaptive Rounding for Post-Training Quantization", ICML 2020.  
  AdaRound 的原始论文，将取整决策从启发式规则提升为可优化问题。

- **Frantar et al.**, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023.  
  LLM PTQ 的里程碑，将 OBS 框架成功应用于千亿参数模型。

- **Lin et al.**, "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024.  
  从激活幅度出发保护显著权重，展示了硬件-算法协同设计的 PTQ 思路。

### QAT 进阶

- **Zhou et al.**, "DoReFa-Net: Training Low Bitwidth Convolutional Neural Networks with Low Bitwidth Gradients", arXiv 2016.  
  低比特 QAT 的早期系统性工作。

- **Choi et al.**, "PACT: Parameterized Clipping Activation for Quantized Neural Networks", arXiv 2018.  
  可学习截断阈值的开创性工作，对后续激活量化研究影响深远。

- **Bengio et al.**, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation", arXiv 2013.  
  STE 的理论起源，虽非针对量化，但为所有离散节点的梯度估计奠定了基础。

### 速查表

| 场景 | 推荐方案 | 理由 |
|---|---|---|
| LLM 部署（>1B 参数） | PTQ（GPTQ / AWQ / QuIP） | 无法重新训练，校准数据廉价 |
| 边缘设备 CNN（4-bit） | PTQ（AdaRound / BRECQ）或轻量 QAT | PTQ 通常足够，QAT 可作为备选 |
| 边缘设备 CNN（<4-bit） | QAT（LSQ / PACT） | PTQ 精度损失过大，必须训练适应 |
| 需要整数-only 推理 | QAT（Jacob et al.） | PTQ 难以保证全链路整数运算 |
| 研究新型量化函数（如 PLQ） | 先 PTQ，再评估是否需要 QAT | PTQ 是基线，QAT 是增量 |
