# Convolutional Neural Networks using Logarithmic Data Representation

> **Authors**: Daisuke Miyashita, Edward H. Lee, Boris Murmann
> **Venue / Year**: arXiv:1603.01025, 2016
> **Link**: [https://arxiv.org/abs/1603.01025](https://arxiv.org/abs/1603.01025)
> **一句话定位**: 首次系统性地将 base-2 logarithmic quantization 应用于 CNN 的 weights 与 activations，证明 3–4 bit 非均匀量化即可逼近 FP32 精度，且乘法可被 bit shift 取代。

## 1. 背景与动机

2016 年前后，CNN 的量化研究主要集中在 uniform（线性）fixed-point 表示。当时已知 8-bit linear quantization 对 inference 几乎无损，但进一步压缩到 3–4 bit 时，linear grid 的等距划分与神经网络 weights、activations 的 heavy-tailed 分布严重失配，导致精度急剧下降。

Miyashita 等人观察到两个关键现象：
1. 训练后的 weights 与 post-ReLU activations 呈非均匀分布，大量数值集中在零附近，而 tail 延伸极宽；
2. 若将数值映射到 log domain，则乘法运算可转化为加法，而 power-of-2 的表示更可进一步将乘法简化为 bit shift。

基于这两点，作者提出用 base-2（及 base-$\sqrt{2}$）logarithmic 数据表示来同时解决"低 bit 精度损失"与"硬件乘法开销"两个问题。

## 2. 核心思想 (Intuition)

Log quantization 的核心直觉是：**对 heavy-tailed 数据，logarithmic grid 比 linear grid 更高效**。

- Linear grid：无论数值大小，相邻 quantization level 的间距恒定为 $\Delta$。这导致在零附近过度密集（浪费编码空间），而在大数值区域过度稀疏（截断严重）。
- Log grid：相邻 level 的间距随数值增大而指数增长，天然匹配 heavy-tailed 分布——零附近更密（保留细微信号），远处更疏（覆盖大动态范围）。

此外，若所有参与运算的数都是 $2^k$ 的形式，则乘法 $2^a \times 2^b = 2^{a+b}$ 在硬件上仅需一次整数加法控制 bit shift，彻底消除了数字乘法器（digital multiplier）的面积与功耗开销。

![示意图，非论文原图](figs/2016-LogQuant-Miyashita/core.svg)

## 3. 数学表述

### 3.1 符号约定

| 符号 | 含义 |
|------|------|
| $x$ | 待量化的输入（weight 或 activation） |
| $b$ | bit-width |
| $\text{FSR}$ | Full Scale Range，控制量化范围的超参数 |
| $\tilde{x}$ | log domain 中的量化索引（整数） |
| $\hat{x}$ | 量化后的重构值 |

### 3.2 Log Quantization 公式

对于 $x \neq 0$：

$$
\hat{x} = \begin{cases}
0 & x = 0 \\
2^{\tilde{x}} & \text{otherwise}
\end{cases}
$$

其中

$$
\tilde{x} = \text{Clip}\left(\text{Round}\left(\log_2|x|\right),\ \text{FSR} - 2^{b-1},\ \text{FSR}\right)
$$

$\text{Clip}$ 将索引限制在有效范围内，$\text{FSR}$ 作为全局 scale 参数决定输出的动态范围。实际实现中，由于 ReLU 后的 activation 非负，可省略 sign bit；weights 则保留 sign bit。

### 3.3 与 Linear Quantization 的对比

Linear quantization（用于对比实验）定义为：

$$
\hat{x}_{\text{lin}} = \text{Clip}\left(\text{Round}\left(\frac{x}{\text{step}}\right) \times \text{step},\ 0,\ 2^{\text{FSR}}\right)
$$

其中 $\text{step} = 2^{\text{FSR} - b}$。可见 linear 的 step size 固定，而 log 的相对分辨率（relative resolution）恒定。

### 3.4 Base-$\sqrt{2}$ 扩展

对于 convolutional layer 的 weights，作者发现纯 base-2 的粒度（相邻 level 相差 $2\times$）过粗。引入 base-$\sqrt{2}$ 后，量化 level 变为 $(\sqrt{2})^k = 2^{k/2}$，间距缩小为 $\sqrt{2} \approx 1.414$ 倍，等效于在同样 bit-width 下分辨率翻倍。

Rounding 规则：取 MSB 后 $m$ 位作为小数 $F$，若 $F \geq \sqrt{2} - 1 \approx 0.414$ 则向上取整，否则向下取整。

### 3.5 Log-Domain 点积

当 weights $w_i$ 与 activations $x_i$ 均被量化为 power-of-2 时：

$$
w^T x \approx \sum_{i=1}^{n} w_i \cdot 2^{\tilde{x}_i} = \sum_{i=1}^{n} \text{BitShift}(w_i,\ \tilde{x}_i)
$$

即 MAC（multiply-accumulate）退化为 bit shift + integer addition，硬件面积与功耗大幅下降。

## 4. 算法步骤 / 伪代码

```
# Log Quantization (Inference)
Input: 张量 X, bit-width b, full-scale range FSR
Output: 量化后张量 X_hat

for each x in X:
    if x == 0:
        x_hat = 0
    else:
        log_val = log2(abs(x))
        idx     = round(log_val)
        idx     = clip(idx, FSR - 2^(b-1), FSR)
        x_hat   = sign(x) * 2^idx
return X_hat
```

**End-to-End Training（Log-5b）**：
1. Forward pass：weights 用 5-bit signed log 量化，activations 用 4-bit unsigned log 量化；
2. Backward pass：gradients 同样用 5-bit signed log 量化；
3. 优化器在 log domain 中更新整数索引，再映射回 linear domain。

关键发现：log representation 允许 gradients 被量化而不损失收敛性；linear 5-bit 则必须保留 FP32 gradients 才能收敛 [来源：论文 Section 4.2]。

## 5. 关键创新点

1. **首个系统性的 CNN log quantization 方案**：将 weights、activations、gradients 统一纳入 base-2 log 表示，证明 3–4 bit 即可在 VGG-16 上逼近 FP32 精度。
2. **Multiplier-free 推理**：通过 power-of-2 量化将 MAC 转化为 bit shift + add，为后续硬件加速器设计奠定了算法基础。
3. **Base-$\sqrt{2}$ 的引入**：发现 convolutional weights 用 base-$\sqrt{2}$ 量化后，5-bit 精度远超 base-2 与 linear，VGG-16 仅损失 0.5% top-5 accuracy。
4. **End-to-end 低精度训练**：首次展示 5-bit log 量化 gradients 仍可实现稳定训练，而同等条件下的 linear quantization 必须保留 FP32 gradients。

## 6. 实验结果概要

### 6.1 Activation Quantization（ImageNet, Top-5）

| Model | Float32 | Log 3b | Log 4b | Linear 3b | Linear 4b |
|-------|---------|--------|--------|-----------|-----------|
| AlexNet | 78.3% | 76.9% | 76.9% | 77.1% | 77.6% |
| VGG-16 | 89.8% | 89.2% | **89.8%** | 83.0% | 89.4% |

- VGG-16 的 4-bit log activation **零损失**（89.8% = Float32）。
- VGG-16 的 3-bit log 比 3-bit linear **高 6.2%**，说明 log 表示对深层网络尤为关键。

### 6.2 Convolutional Weight Quantization（ImageNet, Top-5）

| Model | Float32 | Linear 5b | Base-2 Log 5b | Base-$\sqrt{2}$ Log 5b |
|-------|---------|-----------|---------------|------------------------|
| AlexNet | 76.8% | 73.6% | 70.6% | **75.1%** |
| VGG-16 | 89.5% | 85.1% | 83.4% | **89.0%** |

Base-$\sqrt{2}$ 显著优于纯 base-2，VGG-16 仅损失 0.5%。

### 6.3 End-to-End Training（CIFAR-10）

| 方法 | Test Accuracy | Gradients |
|------|---------------|-----------|
| Log-5b | **93.79%** | 5-bit 量化 |
| Linear-5b | 92.53% | FP32（必须） |
| BinaryNet | 88.62% | FP32 |

Log-5b 不仅 gradients 可量化，最终精度还高于保留 FP32 gradients 的 Linear-5b。

## 7. 优缺点与局限

**优点**：
- 非均匀 grid 完美匹配 heavy-tailed 分布，低 bit 下精度显著优于 linear。
- 乘法变 bit shift，硬件面积、功耗、延迟均大幅下降（详见 [../../context/hardware-cost.md](../../context/hardware-cost.md)）。
- 动态范围覆盖能力极强，FSR 可调三个数量级而精度稳定。

**局限**：
- **无法表示零**：$\log_2(0)$ 无定义，需单独处理 zero 分支，增加控制逻辑。
- **无法表示非 power-of-2 数值**：两个相邻 level 之间（如 1 与 2 之间）无任何可表示值，对需要细粒度的 layer 可能引入系统误差。
- **FSR 为手工超参数**：不同网络、不同 layer 需独立调优，缺乏自动化机制 [未核实：后续 ALigN、ASLog 等工作尝试解决此问题]。
- **加法不封闭**：log domain 中加法需先转回 linear domain（$\log(a+b) \neq \log a + \log b$），因此 activation 的累加仍需额外转换逻辑。

## 8. 后续影响

Miyashita et al. 2016 是 DNN 非均匀量化领域的奠基性工作之一，直接启发了多条研究线索：

- **LogNet (Lee et al., 2017)**：基于 bit-shift 的专用硬件加速器，将 log quantization 从算法推向芯片级实现。
- **INQ (Zhou et al., 2017)**：Incremental Network Quantization，将 weights 逐步量化为 power-of-2，继承了 log quant 的 hardware-friendly 思想。
- **APoT (Li et al., 2019)**：Additive Powers-of-Two，用多个 power-of-2 之和逼近任意 weight，可视为 log quantization 的"多基"扩展。
- **DeepShift (Elhoushi et al., 2019)**：完全消除乘法器的 CNN，通过 sign flip 与 bit shift 实现卷积。
- **ALigN / ASLog (2021–2023)**：自动搜索 per-layer / per-channel 的 log scale，缓解 FSR 手工调参问题。

从历史视角看，本文开创了"非均匀量化 + 硬件协同设计"的先河，是 PLQ（Piecewise Linear Quantization）研究主线中连接算法与电路的关键节点。

## 9. 参考实现 (可选)

原始论文未发布官方代码。社区复现可参考：
- PyTorch 自定义 quantization 层：继承 `torch.autograd.Function`，在 forward 中实现 `log2 -> round -> clip -> 2^` 映射。
- 开源实现片段：搜索 "log quantization pytorch miyashita" 可找到多个第三方复现 [未核实]。

## 10. 延伸阅读

- **理论基石**: [1957-LloydMax.md](1957-LloydMax.md) —— optimal scalar quantization 理论，log quant 可视为针对 heavy-tailed 分布的非均匀 Lloyd-Max 特例。
- **同期/后作**: [2017-INQ.md](2017-INQ.md) —— incremental power-of-2 quantization，将 log quant 思想扩展到渐进式训练。
- **同期/后作**: [2019-APoT-Li.md](2019-APoT-Li.md) —— additive powers-of-two，用多基 power-of-2 逼近 weight，突破单基 log 的粒度限制。
- **硬件视角**: [../../context/hardware-cost.md](../../context/hardware-cost.md) —— 系统分析 bit-shift 操作在 GPU/FPGA/ASIC 上的真实成本与收益。
