# VQ + PLQ 调研知识库

本项目是一个以中文为主、保留英文技术术语的综合性知识库，系统梳理 Vector Quantization（VQ，向量量化）与 Piecewise Linear Quantization（PLQ，分段线性量化）两条研究主线。内容覆盖从 1957 年 Lloyd-Max 最优标量量化到 2024 年 LLM 极端低比特量化的完整历史脉络，包含 19 篇里程碑论文、2 篇理论文档、5 篇交叉主题上下文文档、1 篇对比分析与 1 条总纲叙事，总计 29 份文档。

## 阅读路径

| 你的目标 | 推荐阅读路径 |
|---|---|
| 我想读完整故事 | [main.md](main.md) |
| 我想理解数学理论 | [theory/rate-distortion.md](theory/rate-distortion.md) → [theory/lattice-and-high-dim.md](theory/lattice-and-high-dim.md) |
| 我想知道该用哪种方法 | [comparison.md](comparison.md) §8 决策矩阵 |
| 我研究 LLM 权重量化 | [papers/vq/2023-QuIP.md](papers/vq/2023-QuIP.md) → [papers/vq/2024-AQLM.md](papers/vq/2024-AQLM.md) → [papers/vq/2024-GPTVQ.md](papers/vq/2024-GPTVQ.md) |
| 我研究部署推理优化 | [papers/plq/2020-PWLQ-Fang.md](papers/plq/2020-PWLQ-Fang.md) → [context/hardware-cost.md](context/hardware-cost.md) |
| 我想了解量化历史脉络 | [main.md](main.md) §1–§7 |
| 我关心硬件代价 | [context/hardware-cost.md](context/hardware-cost.md) → [comparison.md](comparison.md) §5 |

## 文件索引

### Theory（2）

- [theory/rate-distortion.md](theory/rate-distortion.md) — Rate-Distortion Theory 与 Quantization 基础：从 Shannon 信息论到 Lloyd-Max、Bennett、Zador 等经典结果，为理解量化极限提供数学框架。
- [theory/lattice-and-high-dim.md](theory/lattice-and-high-dim.md) — Lattice Quantization 与高维几何：介绍格点（Lattice）、Voronoi cell、packing/covering density，以及 E8、Leech lattice 在量化中的最优性。

### Context（5）

- [context/ptq-vs-qat.md](context/ptq-vs-qat.md) — PTQ vs QAT：神经网络量化的两大范式，梳理从 CNN 时代到 LLM 时代的范式转移。
- [context/outlier-aware-quant.md](context/outlier-aware-quant.md) — Outlier-Aware Quantization：LLM 量化的第三条主线，涵盖 SmoothQuant、AWQ、QuaRot、SpinQuant 等关键方法。
- [context/hardware-cost.md](context/hardware-cost.md) — 硬件成本视角下的 VQ 与 PLQ：分析为什么压缩比不等于加速比，对比 uniform/PLQ 与 VQ 的 GEMM 融合、带宽与算力权衡。
- [context/calibration-and-rounding.md](context/calibration-and-rounding.md) — Calibration 与 Rounding：PTQ 的"秘密调料"，从 OMSE、AdaRound 到 GPTQ 的误差重构。
- [context/mixed-precision-and-fp.md](context/mixed-precision-and-fp.md) — 混合精度与浮点格式：从 FP32 到 FP4 的量化光谱，解析浮点作为隐式 PLQ 的数学本质。

### VQ Papers（11）

- [papers/vq/1980-LBG.md](papers/vq/1980-LBG.md) — LBG 算法：将 Lloyd 标量最优量化迭代推广到向量空间，奠定现代 VQ 的算法基础。
- [papers/vq/2010-PQ-Jegou.md](papers/vq/2010-PQ-Jegou.md) — Product Quantization：通过 product structure 实现十亿级向量的亚秒级近似最近邻搜索，成为大规模图像检索事实标准。
- [papers/vq/2013-OPQ.md](papers/vq/2013-OPQ.md) — Optimized Product Quantization：在 PQ 前加入可学习的正交旋转矩阵，通过去相关化提升子空间独立性。
- [papers/vq/2014-AQ-Babenko.md](papers/vq/2014-AQ-Babenko.md) — Additive Quantization：突破 PQ 子空间限制，将多个全维 codebook 码字相加，是 VQ 从"拼接"走向"叠加"的关键转折。
- [papers/vq/2015-DeepCompression.md](papers/vq/2015-DeepCompression.md) — Deep Compression：首次将 pruning、quantization、Huffman coding 三阶段串联，奠定神经网络权重共享量化的经典范式。
- [papers/vq/2023-QuIP.md](papers/vq/2023-QuIP.md) — QuIP：首个通过 incoherence processing 与 adaptive rounding 实现 LLM 2-bit 量化且保持可用 perplexity 的 landmark 方法。
- [papers/vq/2024-QuIP-sharp.md](papers/vq/2024-QuIP-sharp.md) — QuIP#：在 QuIP 基础上引入 E8 lattice 向量量化，首次将高维球堆积理论中的最优 lattice 用于 LLM 权重量化。
- [papers/vq/2024-AQLM.md](papers/vq/2024-AQLM.md) — AQLM：将 Additive Quantization 首次成功应用于 LLM，通过 layer-specific codebook 在 2-bit 压缩下达到当时最优 perplexity。
- [papers/vq/2024-GPTVQ.md](papers/vq/2024-GPTVQ.md) — GPTVQ：将 GPTQ 逐列框架扩展至非均匀向量量化，通过 Hessian 感知 EM 初始化在单次 PTQ 中实现与 AQLM 竞争的性能。
- [papers/vq/2024-VPTQ.md](papers/vq/2024-VPTQ.md) — VPTQ：将二阶优化显式引入 VQ 全流程，在 2-bit 极端压缩下以 AQLM 10–20% 的量化时间达到 SOTA 精度。
- [papers/vq/2024-QTIP.md](papers/vq/2024-QTIP.md) — QTIP：将 trellis-coded quantization 与 incoherence processing 结合，用 Viterbi 算法实现超高维量化，在 2-bit LLM 压缩上显著超越 lattice 与 VQ 方法。

### PLQ Papers（8）

- [papers/plq/1957-LloydMax.md](papers/plq/1957-LloydMax.md) — Lloyd-Max Quantization：标量非均匀量化的理论原点，通过交替迭代优化判决边界与重建电平，为所有后续 PLQ 奠定数学基础。
- [papers/plq/2016-LogQuant-Miyashita.md](papers/plq/2016-LogQuant-Miyashita.md) — Log Quantization：首次系统性地将 base-2 对数量化应用于 CNN 权重与激活，证明 3–4 bit 非均匀量化即可逼近 FP32 精度。
- [papers/plq/2017-INQ.md](papers/plq/2017-INQ.md) — INQ：首个通过渐进式分组量化与冻结-微调交替策略，将 CNN 权重全部转为 power-of-2 且实现无损甚至提精的量化方法。
- [papers/plq/2019-APoT-Li.md](papers/plq/2019-APoT-Li.md) — APoT：将单一 power-of-2 扩展为多个 power-of-2 的加性组合，在保持硬件 bit-shift 友好性的同时实现非均匀量化。
- [papers/plq/2020-PWLQ-Fang.md](papers/plq/2020-PWLQ-Fang.md) — PWLQ：PTQ 场景下 piecewise linear 量化的奠基之作，用单一切分点将权重分为两段 affine 映射，4-bit 下仍能保持接近全精度的准确率。
- [papers/plq/2023-MX-microscaling.md](papers/plq/2023-MX-microscaling.md) — Microscaling (MX) Formats：通过 block-level shared exponent 将 per-tensor 与 per-element scaling 折中，MXFP4/6/8 以极低成本实现 sub-8-bit 训练与推理的工业级精度。
- [papers/plq/2023-LLM-FP4.md](papers/plq/2023-LLM-FP4.md) — LLM-FP4：首个将 LLM 权重与激活同时量化到 4-bit floating-point 并取得可用精度的 PTQ 方法，核心创新在于 per-channel activation scaling 重参数化。
- [papers/plq/2024-FP-formats.md](papers/plq/2024-FP-formats.md) — 低精度浮点格式综述：系统梳理 FP8/FP6/FP4 的格式规范、设计权衡、硬件生态，以及它们与 PLQ 的内在联系。

### Synthesis（3）

- [main.md](main.md) — VQ + PLQ 知识库总纲：双时间线阅读指南，将两条研究脉络编织成统一的历史图景。
- [comparison.md](comparison.md) — VQ vs PLQ 全面比较分析：从数学结构、误差特性、硬件成本、部署场景等维度系统对比两种量化范式。
- [README.md](README.md) — 本文件，知识库入口与导航。

## Changelog

| 日期 | 阶段 | 说明 |
|---|---|---|
| 2026-05-02 | Phase 0 | 仓库初始化 + spec 提交 |
| 2026-05-03 | Phase 1 | theory: rate-distortion + lattice-high-dim |
| 2026-05-03 | Phase 2 | context: 5 篇 cross-cutting 文档 |
| 2026-05-03–05-04 | Phase 3 | VQ papers: 11 篇完整文档 + 图表 |
| 2026-05-05 | Phase 4 | PLQ papers: 8 篇完整文档 + 图表 |
| 2026-05-05 | Phase 5 | comparison.md: VQ vs PLQ 对比分析 |
| 2026-05-05 | Phase 6 | main.md + README 完善 |

## 如何贡献

欢迎通过 Issue 或 PR 提交勘误、补充与改进。请遵循现有文档模板（背景 → 直觉 → 数学 → 算法 → 实验 → 影响），并确保引用原始论文作为 primary source。
