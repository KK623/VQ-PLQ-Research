# VQ 与 PLQ 调研项目设计 (Spec)

> **日期**:2026-05-02
> **作者**:user + Claude (brainstorming session)
> **状态**:待用户审阅
> **目标交付**:`D:\CC\VQ_PQ\` 下一份完整的中文调研材料,涵盖向量量化 (VQ) 与分段线性量化 (PLQ) 从经典到当代 LLM 时代的发展史与技术对比

---

## 1. 项目目标

调研并产出 **Vector Quantization (VQ)** 与 **Piecewise Linear Quantization (PLQ)** 两类量化技术的完整知识资产,面向应用场景:

- **主要场景**:神经网络模型压缩(LLM / CNN 权重量化为主)
- **次要场景**:跨多领域的通用理论对比(信号压缩、向量检索)

调研的最终产出是 **一份可长期回看、可独立扩展的 markdown 知识库**,而非一次性 survey 文章。

## 2. 已确认的设计决策(用户审阅基线)

| 维度 | 决策 |
|---|---|
| 应用场景 | NN 量化 + 通用理论对比(同时兼顾) |
| 交付深度 | 文献综述 (主) + 理论数学推导 (主) + 参考实现 (次) |
| 论文清单来源 | 调研者自主检索,必须涵盖领域里程碑 |
| 文档结构 | 树状(主文档 + 各论文独立子文档)+ 时间线视角 |
| 历史跨度 | 从 1957 Lloyd-Max / 1980 LBG 起 → 当下 LLM 量化 |
| 文档语言 | 中文为主,术语保留英文(codebook、quantizer、per-channel 等) |
| 文档组织方式 | **方案 A**:并列双时间线主文档 + 深度子文档(每篇一份) |
| 时代划分 | 0 卷:1957–2009 / 1 卷:2010–14 / 2 卷:2015–19 / 3 卷:2019–22 / 4 卷:2022–24 / 5 卷:2024–26 |
| 「交汇点」小节 | 仅在确实存在交汇的卷里写,不强制每卷 |
| 引言 | 加「范围外声明」:显式列出未覆盖的量化方法 |

## 3. 范围外声明 (Out of Scope)

本调研**不深入**以下主题(必要时仅作为对照引用):

- 二值化 / 三值化(BinaryConnect、XNOR-Net、TWN、TTQ 等极端低位宽)
- Mixed-precision search(AutoML 自动选位宽)
- Quantization-aware training (QAT) 训练算法本身(STE、PACT、LSQ 等仅在 context 中提及)
- KV-cache 专用量化(FlexGen、KIVI 等独立线)
- Embedding / vector database 工程实现(FAISS 内部实现细节)

**不做独立 benchmark 实验**:所有数字来自原论文报告,因此对比结论**定性为主、定量为辅**(`comparison.md` 末尾会显式声明此局限)。

## 4. 文件结构与文档树

```
D:\CC\VQ_PQ\
├── README.md                           # 项目入口 + 阅读路径建议 + Changelog
├── main.md                             # 主文档:双时间线发展史
├── theory/
│   ├── rate-distortion.md              # 率失真理论与量化误差基础
│   └── lattice-and-high-dim.md         # 高维几何与格量化(VQ 理论支撑)
├── papers/
│   ├── vq/
│   │   ├── 1980-LBG.md
│   │   ├── 2010-PQ-Jegou.md
│   │   ├── 2013-OPQ.md
│   │   ├── 2014-AQ-Babenko.md
│   │   ├── 2015-DeepCompression.md
│   │   ├── 2023-QuIP.md
│   │   ├── 2024-AQLM.md
│   │   ├── 2024-GPTVQ.md
│   │   ├── 2024-QuIP-sharp.md
│   │   ├── 2024-VPTQ.md
│   │   └── 2024-QTIP.md
│   └── plq/
│       ├── 1957-LloydMax.md
│       ├── 2016-LogQuant-Miyashita.md
│       ├── 2017-INQ.md
│       ├── 2019-APoT-Li.md
│       ├── 2020-PWLQ-Fang.md
│       ├── 2023-MX-microscaling.md
│       ├── 2023-LLM-FP4.md
│       └── 2024-FP-formats.md
├── context/
│   ├── ptq-vs-qat.md                   # 训练后/训练时量化框架
│   ├── outlier-aware-quant.md          # GPTQ / SmoothQuant / AWQ 三件套
│   ├── hardware-cost.md                # LUT vs 仿射,推理代价
│   ├── calibration-and-rounding.md     # AdaRound / BRECQ / QDrop
│   └── mixed-precision-and-fp.md       # FP 格式与混合精度简述
├── comparison.md                       # VQ vs PLQ 多维度对比
└── docs/
    └── superpowers/
        └── specs/
            └── 2026-05-02-vq-plq-research-design.md  # 本文件
```

**文件总数**:1 README + 1 main + 2 theory + 11 papers/vq + 8 papers/plq + 5 context + 1 comparison = **29 份 markdown**(不含图片资产与本 spec)。

**命名规范**:
- 论文文档:`<year>-<short-name>.md`(年份开头便于 ls 排序)
- short-name 取**论文核心方法名**而非作者长串
- 所有文件名小写连字符;目录名不嵌套大写

## 5. 主文档 `main.md` 大纲

```
0. 引言
   ├── 0.1 为什么把 VQ 和 PLQ 放在一起读
   ├── 0.2 量化的本质与统一视角(标量/向量/分段)
   ├── 0.3 阅读地图(指向 theory/ 与 papers/)
   ├── 0.4 符号约定
   └── 0.5 范围外声明(承接本 spec §3)

1. 第零卷:理论基石 (1957–2009)
   ├── 1.1 时代背景:信息论、信号压缩、语音编码
   ├── 1.2 PLQ 线:Lloyd-Max 非均匀标量量化器
   ├── 1.3 VQ 线:LBG 算法 → 树结构 VQ → 经典语音编码 VQ
   ├── 1.4 交汇点:为何 scalar+非均匀 优于均匀,vector+联合 优于 scalar
   └── 1.5 本卷小结

2. 第一卷:大规模检索时代 (2010–2014)
   ├── 2.1 时代背景:十亿级图像/embedding 检索
   ├── 2.2 VQ 线主导:PQ → OPQ → AQ → CQ
   ├── 2.3 PLQ 线进展:相对沉寂
   ├── 2.4 交汇点:VQ 在「高维 + 大规模」场景全面压倒 scalar
   └── 2.5 本卷小结

3. 第二卷:DNN 压缩起步 (2015–2019)
   ├── 3.1 时代背景:CNN 部署到端侧 → 模型压缩需求
   ├── 3.2 VQ 线:Deep Compression(权重 k-means)
   ├── 3.3 PLQ 前夜:Log/Power-of-2 (Miyashita)、INQ
   ├── 3.4 交汇点:为何 VQ-on-weights 没爆火,而非均匀标量崛起
   └── 3.5 本卷小结

4. 第三卷:PTQ 成熟期 (2019–2022)
   ├── 4.1 时代背景:训练后量化(PTQ)成为部署主流
   ├── 4.2 PLQ 线高光:PWLQ(2020)正式提出
   ├── 4.3 配套工作:AdaRound、BRECQ、QDrop
   ├── 4.4 VQ 线:基本沉寂,等待新场景
   └── 4.5 本卷小结(本卷无显式交汇点)

5. 第四卷:LLM 量化爆发 (2022–2024)
   ├── 5.1 时代背景:大模型推理成本 + 激活值 outlier 问题
   ├── 5.2 第一波(标量为主):GPTQ → SmoothQuant → AWQ
   ├── 5.3 VQ 线复兴:QuIP → AQLM → GPTVQ → VPTQ → QuIP#
   ├── 5.4 PLQ 现代变体:MX / microscaling、FP4、FP8
   ├── 5.5 交汇点:outlier-aware scalar 与 vector quant 同源 ——
   │           都是对均匀仿射量化的突破
   └── 5.6 本卷小结

6. 第五卷:当下与前沿 (2024–2026)
   ├── 6.1 Trellis-coded:QTIP
   ├── 6.2 PV-tuning:量化与微调融合
   ├── 6.3 标量与向量的混合方案
   └── 6.4 开放问题

7. 总结:VQ vs PLQ 的本质差异(导引 → comparison.md)

附录 A:符号表
附录 B:缩写表
附录 C:关键引用清单
```

**每卷内部结构**:
- 背景 200–400 字
- VQ 线发展:每篇 200–400 字摘要 + 链向 `papers/vq/<paper>.md`
- PLQ 线发展:同上
- 交汇点(若该卷有):300–600 字
- 本卷小结:100–200 字

主文档**不重复**子文档内容,只做提纲挈领的衔接和高层比较。

## 6. 论文覆盖清单

### 6.1 VQ 线(11 篇,放 `papers/vq/`)

| 年份 | 文件名 | 方法 | 里程碑意义 |
|---|---|---|---|
| 1980 | `1980-LBG.md` | LBG 算法 (Linde-Buzo-Gray) | VQ 训练奠基算法;k-means 的祖先 |
| 2010 | `2010-PQ-Jegou.md` | Product Quantization | 高维向量分块量化;十亿级 ANN 事实标准 |
| 2013 | `2013-OPQ.md` | Optimized PQ | 旋转/排列优化子空间分配 |
| 2014 | `2014-AQ-Babenko.md` | Additive Quantization | 多码本加和;启发后来 LLM 端的 AQLM |
| 2015 | `2015-DeepCompression.md` | Deep Compression | 首次把 k-means VQ 大规模用于 CNN 权重 |
| 2023 | `2023-QuIP.md` | QuIP | incoherence processing + 自适应舍入,LLM 入 2-bit |
| 2024 | `2024-QuIP-sharp.md` | QuIP# | E8 格点编码,VQ + 高维几何典范 |
| 2024 | `2024-AQLM.md` | AQLM | Additive Quantization 用到 LLM 权重,2-bit SOTA |
| 2024 | `2024-GPTVQ.md` | GPTVQ | non-uniform VQ + per-output 校准;一次过的 VQ-PTQ |
| 2024 | `2024-VPTQ.md` | VPTQ | 二阶优化 + Hessian 加权;微软极低 bit 方案 |
| 2024 | `2024-QTIP.md` | QTIP | trellis-coded quantization;较 QuIP# 进一步 |

### 6.2 PLQ 线(8 篇,放 `papers/plq/`)

| 年份 | 文件名 | 方法 | 里程碑意义 |
|---|---|---|---|
| 1957 | `1957-LloydMax.md` | Lloyd-Max 非均匀标量量化器 | 给定分布的最优 scalar quant 理论原型 |
| 2016 | `2016-LogQuant-Miyashita.md` | Logarithmic Quantization | DNN 上首批非均匀(对数)量化器 |
| 2017 | `2017-INQ.md` | Incremental Network Quantization | 权重逐步迁移到 power-of-2;非均匀离散化早期代表 |
| 2019 | `2019-APoT-Li.md` | APoT (Additive Powers-of-Two) | 多个 power-of-2 加和的非均匀网格;PWLQ 直接前作 |
| 2020 | `2020-PWLQ-Fang.md` | PWLQ (Piecewise Linear Quantization) | 本调研主角之一;首次系统给出 PLQ 框架 |
| 2023 | `2023-MX-microscaling.md` | Microscaling (MX) formats | 块级共享缩放因子;OCP 行业标准雏形 |
| 2023 | `2023-LLM-FP4.md` | LLM-FP4 | FP4 LLM 推理;FP 作为隐式分段非均匀量化 |
| 2024 | `2024-FP-formats.md` | FP8 / FP6 / FP4 综述 | NVIDIA / Graphcore / 学界 FP 低位宽汇总 |

### 6.3 Context / 横切主题(5 篇,放 `context/`)

| 文件名 | 内容 | 必要性 |
|---|---|---|
| `ptq-vs-qat.md` | 训练后量化 vs 训练时量化框架对比 | 几乎每篇 paper 的前置概念 |
| `outlier-aware-quant.md` | GPTQ / SmoothQuant / AWQ 三件套核心思想 | LLM 时代「第三条线」,与 VQ/PLQ 都有交集;**不单独建 paper 文档** |
| `hardware-cost.md` | LUT / 仿射变换 / dequant kernel 硬件代价 | 决定 VQ 在低 bit 下的工程价值 |
| `calibration-and-rounding.md` | AdaRound / BRECQ / QDrop 等舍入校准技巧 | PLQ / outlier-aware 的事实搭档 |
| `mixed-precision-and-fp.md` | 混合精度 / FP 格式简述 | 与 PLQ 思想交叉 |

### 6.4 理论文档(2 篇,放 `theory/`)

| 文件名 | 内容 |
|---|---|
| `rate-distortion.md` | 率失真函数、最优量化误差下界、High-Resolution Quantization Theory |
| `lattice-and-high-dim.md` | 高维球面/格几何、E8 / D4 格点、VQ 在高维更优的几何根据 |

## 7. 子文档模板

### 7.1 论文文档模板(`papers/vq/*.md` 与 `papers/plq/*.md` 通用)

**严格统一编号 1–10**,便于交叉对比:

```markdown
# <方法名 / 论文标题>

> **Authors**: <作者列表>
> **Venue / Year**: <NeurIPS 2024 / arXiv 2024>
> **Link**: <arxiv URL>
> **一句话定位**: <为什么这篇值得读>

## 1. 背景与动机
## 2. 核心思想 (Intuition)
## 3. 数学表述
   - 符号约定(若与主文档 §0.4 不同)
   - 目标函数(LaTeX)
   - 关键推导
## 4. 算法步骤 / 伪代码
## 5. 关键创新点(2–4 条)
## 6. 实验结果概要
## 7. 优缺点与局限
## 8. 后续影响
## 9. 参考实现 (可选)
## 10. 延伸阅读
   - 主文档对应卷次
   - theory/ 相关章节
   - 同期 / 前作 / 后作 paper 文档
```

**字数预期**:每篇 2.5K–4K 字(中文),重要论文(PQ、PWLQ、AQLM、QuIP#)可到 5–6K。代码片段不计入字数。

### 7.2 「参考实现」是否带代码

| 论文 | 必带 | 原因 |
|---|---|---|
| 2010-PQ-Jegou | ✅ | 算法不直观 |
| 2014-AQ-Babenko | ✅ | 算法不直观 |
| 2015-DeepCompression | ✅ | k-means + Huffman 经典实现 |
| 2024-AQLM | ✅ | LLM-VQ 标杆,值得最小可运行示例 |
| 2020-PWLQ-Fang | ✅ | PLQ 主角,必须有参考实现 |
| 其他 | 可选 | 视复杂度而定 |

### 7.3 数学公式风格

- 行内公式:`$x \in \mathbb{R}^d$`
- 块状公式:`$$\min_{C} \sum_i \|x_i - c_{q(x_i)}\|^2$$`
- 渲染目标:VS Code、GitHub、Obsidian 均支持

### 7.4 示意图

**每篇 paper 文档画一张「核心机制示意图」**:
- 形式:Excalidraw JSON + 同名 SVG 文件并存
  - JSON 用于后续编辑(`.excalidraw` 文件)
  - SVG 用于 markdown 嵌入(`<img src="figs/<name>.svg">`)
- 存放路径:每篇 paper 同目录的 `figs/<paper-name>/` 子目录
- 标注:caption 必须含「示意图,非论文原图」
- 图风格:统一的颜色与字号,后续可整理出 `figs/style-guide.md`

### 7.5 理论文档模板(`theory/*.md`)

```markdown
# <主题>

## 1. 直觉与问题陈述
## 2. 经典结果(定义、定理、关键边界)
## 3. 与 VQ / PLQ 实践的连接
## 4. 速查表(公式 + 适用条件)
## 5. 进一步阅读
```

字数预期:6K–10K 字(全调研可复用的资产)。

### 7.6 Context 文档模板(`context/*.md`)

```markdown
# <主题>

## 1. 这个主题为什么存在
## 2. 关键工作时间线(表格)
## 3. 核心机制(跨多篇工作的共通机制)
## 4. 与 VQ / PLQ 主线的连接(显式画箭头)
## 5. 速查与延伸阅读
```

字数预期:每篇 4K–6K 字。

## 8. 对比文档 `comparison.md` 大纲

```
0. 引言
   ├── 0.1 为什么需要这份对比
   └── 0.2 范围声明:仅 VQ vs PLQ;outlier-aware 等仅作参照

1. 数学结构对比
   ├── 1.1 量化函数形式:仿射映射 vs 查表 (LUT)
   ├── 1.2 决策边界几何:超平面盒子 vs Voronoi 胞腔
   ├── 1.3 自由度:每比特能编码的"信息形状"
   └── 1.4 关键公式并列表

2. 量化误差特性
   ├── 2.1 误差分布:uniform 假设 vs 数据相关
   ├── 2.2 偏差/方差分解
   ├── 2.3 高分辨率近似下的渐近最优性
   └── 2.4 outlier 下的失效模式

3. 比特宽度甜点区
   ├── 3.1 实证:VQ ≤ 3-bit 普遍胜出,PLQ 4–8 bit 性价比高
   ├── 3.2 理论:rate-distortion 视角下的 break-even
   └── 3.3 反例与边界情况

4. 校准与训练成本
   ├── 4.1 PLQ:小批量 + 直方图统计
   ├── 4.2 VQ:Hessian、二阶优化、迭代优化
   └── 4.3 PV-tuning 类「量化 + 微调」模糊边界

5. 推理硬件代价
   ├── 5.1 PLQ:仿射反量化,与 GEMM 融合简单
   ├── 5.2 VQ:LUT 解码 + group reconstruction,带宽友好但 kernel 复杂
   └── 5.3 当前 GPU/NPU 实测代价(引各 paper 报告数字)

6. 颗粒度对比
   ├── 6.1 per-tensor / per-channel / per-token / per-block
   └── 6.2 PLQ group-size 与 VQ codebook-size 的对偶关系

7. 与其他技术的组合性
   ├── 7.1 旋转(QuaRot / Hadamard)+ VQ vs + PLQ
   ├── 7.2 SmoothQuant 类缩放 + VQ vs + PLQ
   └── 7.3 微调(PV-tuning、LoRA-quant)兼容性

8. 场景决策矩阵(表格)
   行:LLM 2-bit / 3-bit / 4-bit、CNN INT8、向量检索、端侧 NPU
   列:推荐技术 + 理由 + 代表方法

9. 当前开放问题与混合方案
   ├── 9.1 trellis-coded(QTIP)在 VQ 与 scalar 之间的桥
   ├── 9.2 VQ + PLQ 混合的可能性
   └── 9.3 训练-推理-硬件协同设计

10. 速查总结表(一面 markdown)
   按维度索引,与 §8 按场景索引互补

11. 对比方法论局限
    显式声明:基于各 paper 报告数字,未做独立 benchmark,
    结论以定性为主,定量数字仅作参考。
```

**字数预期**:8K–12K 字(除主文档外最厚的文件)。

## 9. 调研工作流

### 9.1 阶段顺序(严格执行)

```
阶段 1: theory/  (率失真 + 高维格几何) ────── 2 篇
阶段 2: context/                       ────── 5 篇
阶段 3: papers/vq/  (按时间顺序)       ────── 11 篇
阶段 4: papers/plq/ (按时间顺序)       ────── 8 篇
阶段 5: comparison.md                  ────── 1 篇
阶段 6: main.md + README.md            ────── 2 篇
```

**顺序依据**:
- theory 先行 → 后续 paper 可直接引用,不重复推导
- context 先于 paper → 建立横切词汇(PTQ/QAT、outlier、硬件代价)
- VQ 先于 PLQ → VQ 历史更早,且 PLQ 文档会引用 VQ 概念
- comparison 在 main 之前 → 综合视角先成熟
- main 最后 → 索引 + 故事,引用所有已落地子文档,避免死链

### 9.2 单篇 paper 文档生产 SOP

```
1. 检索阶段
   - WebSearch 找 arXiv ID / 官方页面
   - WebFetch 抓 abstract + intro + method + experiments
   - 必要时 WebFetch 第三方解读做交叉验证

2. 提取阶段(在 session 内完成)
   - 提取动机、核心公式、算法、关键数字
   - 无法核实的标 [待核]

3. 写作阶段
   - 套用 §7.1 模板
   - 数学公式手工 LaTeX 化
   - 画 Excalidraw 示意图(JSON + SVG)

4. 交叉链接阶段
   - 在「延伸阅读」加链接到主文档卷、theory/、前作后作
```

### 9.3 信息源优先级

```
一手:arXiv PDF / 会议正式稿 / 官方代码 README        ← 优先
二手:作者 blog / 团队博客 / 项目主页                  ← 可用,需标注
三手:第三方解读 / 综述论文                            ← 仅交叉验证
四手:博客转载 / 知乎 / 微信公众号                      ← 不引用,仅参考
```

**所有技术声明必须可追溯到一手或二手来源**。无法核实的内容显式标 `[未核实]`。

### 9.4 不确定性处理

- **两篇 paper 数字不一致**:并列报告 + 注明各自实验配置
- **细节读不懂或来源失败**:文档中标 `> ⚠️ TODO(verify): <什么没核实>`,集中在「核实回合」处理
- **主观判断**:明确写「本节为综述者解读」,不混在 paper 原作主张里
- **示意图标注**:caption 必须含「示意图,非论文原图」

## 10. 用户检查点

| 节点 | 展示内容 | 用户确认 |
|---|---|---|
| 阶段 1 完成 | 2 篇 theory 文档 | 风格、深度、术语选择 |
| 阶段 3 前 3 篇 | LBG / PQ / OPQ 三篇样本 | 模板套用、字数节奏 |
| 阶段 3 完成 | VQ 线 11 篇清单 | 是否有遗漏 |
| 阶段 4 完成 | PLQ 线 8 篇清单 | 同上 |
| 阶段 5 完成 | comparison.md | 对比维度、决策矩阵 |
| 阶段 6 完成 | main + README | 整体验收 |

**额外原则**:任何阶段中若发现需要新增 / 删除论文、调整大纲,主动暂停告知用户。

## 11. git / 版本管理

- 工作目录(`D:\CC\VQ_PQ\`)初始化为 git 仓库(若尚未)
- 每阶段一到多个 commit,message 格式:`docs(<scope>): <action>`
  - 例:`docs(theory): add rate-distortion primer`
  - 例:`docs(papers/vq): add 2010-PQ-Jegou`
- README 末尾维护「Changelog」小节,登记每阶段完成时间
- 跨会话衔接:每次 session 开始读 `README.md` Changelog + `git log` 判断进度

## 12. 工作量估算

| 阶段 | 文件数 | 估计 turn 数 |
|---|---|---|
| 1 (theory) | 2 | 6–10 |
| 2 (context) | 5 | 12–18 |
| 3 (papers/vq) | 11 | 25–35 |
| 4 (papers/plq) | 8 | 18–25 |
| 5 (comparison) | 1 | 6–10 |
| 6 (main + README) | 2 | 4–6 |
| **合计** | **29** + 本 spec | **72–104 turns** |

**预计跨多次会话完成**。每次会话开始通过 README + git log 续接。

## 13. 风险与注意事项

| 风险 | 缓解 |
|---|---|
| 论文 PDF 抓取失败(arXiv 间歇 502 等) | 信息源优先级 + 第三方解读交叉验证 |
| 公式手工 LaTeX 化引入错误 | 写完后过一遍「公式回读」检查 |
| 跨子文档术语不一致 | 主文档 §0.4 符号约定先冻结,所有子文档遵循 |
| 调研时间过长导致主文档/对比写作时遗忘前面细节 | 子文档「一句话定位」字段是关键索引,可快速回看 |
| 作者新出 paper 改变格局 | 调研冻结时间设为 spec 撰写日 (2026-05-02);后续 paper 列入 future-work |

## 14. 验收标准 (Definition of Done)

- [ ] 29 份子文档全部写完,符合各自模板
- [ ] 每篇 paper 文档含至少一张示意图(Excalidraw JSON + SVG)
- [ ] 主文档每卷都有完整的「VQ 线 / PLQ 线 / 交汇点(若适用) / 小结」
- [ ] `comparison.md` 含 §8 场景决策矩阵 + §10 速查总结表 + §11 方法论局限声明
- [ ] README 含阅读地图与完整 changelog
- [ ] 所有技术声明可追溯到一手或二手来源
- [ ] git log 清晰反映各阶段进展
