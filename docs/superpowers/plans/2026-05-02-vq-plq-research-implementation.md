# VQ + PLQ Research Knowledge Base — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Before starting any task:** Read the spec at `docs/superpowers/specs/2026-05-02-vq-plq-research-design.md` for full context. This plan is a companion to the spec — the spec has decisions, this plan has actions.

**Goal:** Produce a complete 29-document Chinese-primary markdown knowledge base on Vector Quantization and Piecewise Linear Quantization, spanning classical theory through modern LLM quantization.

**Architecture:** Phase-gated research-and-write pipeline. Each document follows a strict template from the Reference section below. Cross-links between documents form a navigable graph. Every task ends with a git commit.

**Tech Stack:** Markdown, LaTeX (GitHub-compatible `$...$` / `$$...$$`), Excalidraw (JSON + SVG), WebSearch/WebFetch (literature research), git, Python (reference code snippets where applicable).

---

## Reference Materials (Read First)

These templates and conventions are referenced by every document task. Do not skip.

### RM1: Paper Document Template (1–10)

Applies to all files under `papers/vq/` and `papers/plq/`.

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

**Target length**: 2.5K–4K Chinese characters; critical papers (PQ, PWLQ, AQLM, QuIP#) can reach 5–6K.

### RM2: Theory Document Template (1–5)

Applies to `theory/rate-distortion.md` and `theory/lattice-and-high-dim.md`.

```markdown
# <主题>

## 1. 直觉与问题陈述
## 2. 经典结果(定义、定理、关键边界)
## 3. 与 VQ / PLQ 实践的连接
## 4. 速查表(公式 + 适用条件)
## 5. 进一步阅读
```

**Target length**: 6K–10K Chinese characters.

### RM3: Context Document Template (1–5)

Applies to all files under `context/`.

```markdown
# <主题>

## 1. 这个主题为什么存在
## 2. 关键工作时间线(表格)
## 3. 核心机制(跨多篇工作的共通机制)
## 4. 与 VQ / PLQ 主线的连接(显式画箭头)
## 5. 速查与延伸阅读
```

**Target length**: 4K–6K Chinese characters.

### RM4: Diagram Style Conventions

**Each paper document requires one diagram.**

- **Format**: Excalidraw JSON (`.excalidraw`) + SVG (`.svg`) with the same basename.
- **Location**: `figs/<paper-basename>/` directory, co-located with the paper doc.
  - Example: `papers/vq/2010-PQ-Jegou.md` → diagram files at `papers/vq/figs/2010-PQ-Jegou/core.svg` and `.excalidraw`.
- **Caption**: Every markdown reference to the diagram must include "示意图,非论文原图".
- **Style**: Keep it simple — boxes, arrows, text labels. No need for publication-quality graphics. The goal is to make the algorithm's data flow visible.
- **Color palette** (suggested for consistency):
  - Input tensor: light blue fill (`#e3f2fd`)
  - Quantizer / codebook: light green fill (`#e8f5e9`)
  - Output / reconstruction: light orange fill (`#fff3e0`)
  - Arrows / text: dark gray (`#333333`)
- **Size**: approximately 800×500 px equivalent.

### RM5: Per-Document Verification Checklist

Before committing any document, verify ALL of the following:

- [ ] File path matches spec §4 naming convention: `<year>-<short-name>.md`, lowercase, hyphen-separated.
- [ ] Document follows the correct template (RM1/RM2/RM3) — all numbered sections present.
- [ ] Math formulas use GitHub-compatible LaTeX: `$...$` inline, `$$...$$` block.
- [ ] All technical claims cite a primary or secondary source (arXiv, conference proceedings, author blog). Uncertain claims are marked `[未核实]`.
- [ ] Paper docs: at least one Excalidraw diagram exists (`.excalidraw` + `.svg` in correct location).
- [ ] All internal links point to existing files (or to files in already-completed phases). No dead links allowed.
- [ ] No placeholder text (no "TBD", "TODO", "待补充", or empty sections).
- [ ] README Changelog updated if this is the first doc of a new phase.
- [ ] Commit message follows format: `docs(<scope>): add/revise <file-name>`

### RM6: Reference Code Snippet Template (Optional)

If a paper doc includes a reference implementation, use this pattern:

```python
# papers/vq/figs/2024-AQLM/aqlm_demo.py (or inline in the .md)
import torch
import numpy as np

# Standalone demo — no external dependencies beyond PyTorch + numpy
def core_algorithm(...):
    """
    Minimal reference implementation of the key idea from this paper.
    Not optimized for performance.
    """
    ...
```

### RM7: Common Research SOP

Every document task (except setup) follows this uniform step sequence:

- **Step 1 — Research**: Use `WebSearch` and `WebFetch` to find the paper's primary source. Extract: authors, venue, arXiv URL, motivation, key equations, algorithm, experimental results. If the source is paywalled, use arXiv preprint.
- **Step 2 — Outline**: Write a 5–10 bullet point outline of what will go into each section of the template. Do not write prose yet.
- **Step 3 — Draft**: Write the full markdown document following the appropriate template (RM1/RM2/RM3). Sections should be complete sentences, not fragments.
- **Step 4 — Diagram** (paper docs only): Create the Excalidraw diagram using the conventions in RM4. Embed in the markdown with `![caption](figs/.../name.svg)`.
- **Step 5 — Verify**: Run the RM5 checklist on the document. Fix any failures.
- **Step 6 — Commit**: Stage and commit.

---

## Phase 0: Repository Setup

### Task 0.1: Create directory tree

**Files:**
- Create: `README.md` (skeleton only — full content comes in Task 6.2)
- Create: `.gitignore`

- [ ] **Step 1: Create all directories**

Run:
```bash
mkdir -p theory context papers/vq papers/plq docs/superpowers/figs papers/vq/figs papers/plq/figs
```

Verify with `ls -R` that the structure exists.

- [ ] **Step 2: Write skeleton `.gitignore`**

```gitignore
# Local editor files
*.swp
*.swo
.vscode/
.idea/

# Temporary research artifacts
*.tmp
research-notes/
```

- [ ] **Step 3: Write skeleton `README.md`**

```markdown
# VQ + PLQ 调研知识库

## 阅读路径

- 入门 → [main.md](main.md)
- 理论准备 → [theory/rate-distortion.md](theory/rate-distortion.md) 与 [theory/lattice-and-high-dim.md](theory/lattice-and-high-dim.md)
- VQ 专题 → [papers/vq/](papers/vq/)
- PLQ 专题 → [papers/plq/](papers/plq/)
- 对比分析 → [comparison.md](comparison.md)

## Changelog

| 日期 | 阶段 | 说明 |
|---|---|---|
| 2026-05-02 | Phase 0 | 仓库初始化 + spec 提交 |

```

- [ ] **Step 4: Commit**

```bash
git add README.md .gitignore
git commit -m "docs(init): create directory skeleton and README"
```

### Task 0.2: Write `figs/style-guide.md`

**Files:**
- Create: `docs/superpowers/figs/style-guide.md`

- [ ] **Step 1: Write diagram style guide**

Create `docs/superpowers/figs/style-guide.md` with the exact content of RM4 (Diagram Style Conventions) above, plus:
- A note that Excalidraw JSON files must keep the `.excalidraw` extension
- SVG files should be exported at 2x resolution for clarity

- [ ] **Step 2: Commit**

```bash
git add docs/superpowers/figs/style-guide.md
git commit -m "docs(figs): add diagram style guide"
```

---

## Phase 1: Theory Documents (2 files)

**Goal:** Establish the mathematical foundations that all later paper documents will reference.

### Task 1.1: Write `theory/rate-distortion.md`

**Files:**
- Create: `theory/rate-distortion.md`

**Template:** RM2 (Theory Document Template)

**Research sources (search terms):**
- "rate distortion quantization theory Berger" (classic textbook)
- "high resolution quantization theory Gersho Gray" (foundational results)
- "optimal quantizer design mean squared error Lloyd Max" (algorithmic foundations)
- "Shannon lower bound rate distortion" (theoretical limits)

**Key content to cover:**
- Definition of rate-distortion function R(D)
- Lloyd-Max optimality conditions for scalar quantization
- Bennett's high-resolution approximation (MSE ∝ Δ²/12 for uniform quantization)
- Gersho's conjecture and Zador's formula for high-dimensional quantization
- Connection to VQ: why VQ achieves lower distortion than scalar at the same rate
- Connection to PLQ: non-uniform scalar quantizer as a special case of rate-distortion optimal design
- Practical implications for neural network quantization (when does theory break down?)

- [ ] **Step 1: Research** (search terms above → extract key theorems and formulas)
- [ ] **Step 2: Outline** (structure the 5 theory sections)
- [ ] **Step 3: Draft** (write full document, 6K–10K Chinese characters)
- [ ] **Step 4: Verify** (RM5 checklist)
- [ ] **Step 5: Commit**

```bash
git add theory/rate-distortion.md
git commit -m "docs(theory): add rate-distortion primer"
```

### Task 1.2: Write `theory/lattice-and-high-dim.md`

**Files:**
- Create: `theory/lattice-and-high-dim.md`

**Template:** RM2

**Research sources:**
- "lattice quantization Conway Sloane" (sphere packings, lattices and groups)
- "E8 lattice quantization nearest neighbor" (practical VQ with E8)
- "high dimensional geometry curse of dimensionality quantization" (why VQ beats scalar)
- "Voronoi cell lattice quantizer" (geometric structure)

**Key content to cover:**
- What is a lattice (periodic discrete subgroup of Rⁿ)
- Common lattices: Zⁿ, D₄, E₈, Barnes-Wall
- Voronoi cells and nearest-neighbor decoding
- Covering density vs packing density
- Why lattice quantizers are asymptotically optimal in high dimensions
- Connection to QuIP# (E₈ lattice for LLM weight quantization)
- Practical limitation: nearest-neighbor search in high-dim lattices
- Comparison with k-means (data-dependent VQ) vs lattice (structure-dependent VQ)

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Verify** (RM5)
- [ ] **Step 5: Commit**

```bash
git add theory/lattice-and-high-dim.md
git commit -m "docs(theory): add lattice quantization and high-dim geometry"
```

---

## 🛑 Phase 1 Checkpoint (User Review)

**Before proceeding to Phase 2:**
- Present both theory documents to the user
- Ask for review on: terminology choices, depth, notation system
- Do not start Phase 2 until user approves

---

## Phase 2: Context Documents (5 files)

**Goal:** Establish the cross-cutting themes that paper documents will reference. These docs provide vocabulary and context.

### Task 2.1: Write `context/ptq-vs-qat.md`

**Files:**
- Create: `context/ptq-vs-qat.md`

**Template:** RM3 (Context Document Template)

**Research sources:**
- "post training quantization vs quantization aware training survey"
- "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference Jacob 2018" ( foundational QAT )
- "A White Paper on Neural Network Quantization Nagel 2021" (comprehensive survey)

**Key content:**
- PTQ: calibrate on small data → quantize → deploy (fast, may lose accuracy)
- QAT: train with simulated quantization → deploy (slow, more accurate)
- Straight-Through Estimator (STE) as the key enabler for QAT
- Where PTQ fails and QAT is needed
- Current trend in LLM quantization: PTQ dominates due to scale

- [ ] **Step 1–5**: Follow RM7 Common Research SOP
- [ ] **Step 6: Commit**

```bash
git add context/ptq-vs-qat.md
git commit -m "docs(context): add PTQ vs QAT framework"
```

### Task 2.2: Write `context/outlier-aware-quant.md`

**Files:**
- Create: `context/outlier-aware-quant.md`

**Template:** RM3

**Research sources:**
- "GPTQ accurate post training quantization for generative pre-trained transformers 2022"
- "SmoothQuant accurate and efficient post training quantization for large language models 2022"
- "AWQ activation aware weight quantization for LLM compression 2023"
- "QuaRot outlier-free 4-bit inference in rotated LLMs 2024" (optional, for completeness)

**Key content:**
- The outlier problem in LLM activations (a few channels have extreme magnitude)
- GPTQ: layer-wise quantization with optimal brain surgeon (OBS) style weight updates
- SmoothQuant: migrate quantization difficulty from activations to weights via scaling
- AWQ: protect "salient" weight channels from aggressive quantization
- Why these methods are NOT VQ and NOT PLQ, but are essential context for understanding the LLM quantization landscape
- How they connect to PLQ (both deal with non-uniform value distributions)
- How they connect to VQ (both are PTQ methods competing in the same space)

- [ ] **Step 1–5**: Follow RM7 Common Research SOP
- [ ] **Step 6: Commit**

```bash
git add context/outlier-aware-quant.md
git commit -m "docs(context): add outlier-aware quantization primer"
```

### Task 2.3: Write `context/hardware-cost.md`

**Files:**
- Create: `context/hardware-cost.md`

**Template:** RM3

**Research sources:**
- "LUT based inference quantized neural network hardware"
- "GEMM fused dequantization GPU kernel" (NVIDIA CUTLASS / TensorRT docs)
- "LLM inference bottleneck memory bandwidth vs compute"
- "codebook lookup table overhead vector quantization inference"

**Key content:**
- Uniform/PLQ quantization: dequantization is an affine transform (scale + zero_point), easily fused with GEMM
- VQ quantization: requires codebook lookup, typically adds memory bandwidth (read codebook) but reduces weight storage
- Group-wise quantization: trade-off between granularity and overhead
- Practical numbers: what's the memory bandwidth vs compute ratio on modern GPUs (A100, H100)
- When does VQ actually save wall-clock time vs just model size?
- NPU / edge hardware constraints (integer-only, no LUT support)

- [ ] **Step 1–5**: Follow RM7 Common Research SOP
- [ ] **Step 6: Commit**

```bash
git add context/hardware-cost.md
git commit -m "docs(context): add hardware cost analysis"
```

### Task 2.4: Write `context/calibration-and-rounding.md`

**Files:**
- Create: `context/calibration-and-rounding.md`

**Template:** RM3

**Research sources:**
- "AdaRound adaptive rounding for post-training quantization 2020"
- "BRECQ pushing the limit of post training quantization 2021"
- "QDrop randomly dropping quantization for extremely low-bit post-training quantization 2022"
- "BRECQ vs AdaRound comparison" (to understand the evolution)

**Key content:**
- The rounding problem: `round(x/s)` vs learned rounding decisions
- AdaRound: learn a per-tensor rounding decision with a soft mask
- BRECQ: block reconstruction with second-order information
- QDrop: random activation quantization during calibration to regularize
- How these techniques pair with PLQ (PWLQ often uses AdaRound-like strategies)
- How they differ from VQ calibration (VQ typically needs full optimization, not just rounding)

- [ ] **Step 1–5**: Follow RM7 Common Research SOP
- [ ] **Step 6: Commit**

```bash
git add context/calibration-and-rounding.md
git commit -m "docs(context): add calibration and rounding techniques"
```

### Task 2.5: Write `context/mixed-precision-and-fp.md`

**Files:**
- Create: `context/mixed-precision-and-fp.md`

**Template:** RM3

**Research sources:**
- "FP8 formats for deep learning NVIDIA H100"
- "OCP microscaling formats MXFP4 MXFP6"
- "LLM inference FP4 FP8 mixed precision"
- "BF16 vs FP16 training stability"

**Key content:**
- FP formats (FP16, BF16, FP8, FP4) as implicit piecewise non-uniform quantization
- Why FP works well for neural networks (values cluster around zero)
- Microscaling: block-level shared exponents as a bridge between uniform and non-uniform
- Comparison with explicit PLQ (PWLQ defines breakpoints explicitly; FP defines them via exponent)
- When to use FP formats vs custom PLQ grids

- [ ] **Step 1–5**: Follow RM7 Common Research SOP
- [ ] **Step 6: Commit**

```bash
git add context/mixed-precision-and-fp.md
git commit -m "docs(context): add mixed precision and FP formats overview"
```

---

## 🛑 Phase 2 Checkpoint (User Review)

**Before proceeding to Phase 3:**
- Present all 5 context documents to the user
- Ask for review on: coverage, accuracy, connections drawn to VQ/PLQ

---

## Phase 3: VQ Paper Documents (11 files)

**Goal:** Document each milestone VQ paper from LBG (1980) to QTIP (2024).

**Note on first 3 papers:** Per spec §10, after LBG + PQ + OPQ, pause for user review of template quality.

### Task 3.1: Write `papers/vq/1980-LBG.md`

**Files:**
- Create: `papers/vq/1980-LBG.md`
- Create (asset): `papers/vq/figs/1980-LBG/core.excalidraw` and `core.svg`

**Template:** RM1 (Paper Document Template)

**Research:**
- Search: "Linde Buzo Gray algorithm vector quantization 1980"
- Key source: "An Algorithm for Vector Quantizer Design" (Y. Linde, A. Buzo, R.M. Gray), IEEE Trans. COM, 1980
- Also reference Lloyd's 1957 scalar quantizer paper as direct predecessor

**Key content:**
- The LBG algorithm = Lloyd's algorithm generalized to vectors
- Iterative codebook design: nearest-neighbor assignment → centroid update
- Convergence properties (local minima, not global)
- Computational complexity: O(NK) per iteration for N samples, K codewords
- Why this matters: enables practical VQ for speech coding, images, and later neural networks
- Diagram: show the two-step iteration (assignment + update) with arrows

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: two-step Lloyd iteration visualization)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/1980-LBG.md papers/vq/figs/1980-LBG/
git commit -m "docs(papers/vq): add 1980-LBG"
```

### Task 3.2: Write `papers/vq/2010-PQ-Jegou.md`

**Files:**
- Create: `papers/vq/2010-PQ-Jegou.md`
- Create (asset): `papers/vq/figs/2010-PQ-Jegou/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Product Quantization Jegou 2010 PAMI" or "Product quantization for nearest neighbor search"
- Key source: Jegou et al., "Product Quantization for Nearest Neighbor Search", IEEE TPAMI, 2011 (often cited as 2010 because it appeared on arXiv then)

**Key content:**
- Split high-dim vector into m sub-vectors of dimension d/m
- Quantize each sub-vector independently with its own k-means codebook
- Storage: m × log₂(k) bits per vector
- Distance computation: asymmetric distance computation (ADC) using precomputed lookup tables
- Connection to theory: product quantization approximates full VQ but with O(mk) lookup cost instead of O(k^m)
- **Reference code required** (see spec §7.2): minimal PQ encoder/decoder in numpy

**Reference code snippet (to include in section 9):**

```python
import numpy as np

def train_pq(X, M, K):
    """
    X: (N, D) data matrix
    M: number of subspaces
    K: number of centroids per subspace
    Returns: list of M codebooks, each (K, D//M)
    """
    D = X.shape[1]
    assert D % M == 0
    d = D // M
    codebooks = []
    for m in range(M):
        # Naive k-means (Lloyd) on subspace m
        X_m = X[:, m*d:(m+1)*d]
        # For brevity: use random initialization + few iterations
        centroids = X_m[np.random.choice(N, K, replace=False)]
        for _ in range(20):
            dists = np.linalg.norm(X_m[:, None] - centroids[None], axis=2)
            labels = np.argmin(dists, axis=1)
            for k in range(K):
                mask = labels == k
                if mask.any():
                    centroids[k] = X_m[mask].mean(axis=0)
        codebooks.append(centroids)
    return codebooks
```

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft** (include reference code in section 9)
- [ ] **Step 4: Diagram** (Excalidraw: vector split into subspaces → independent quantization)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2010-PQ-Jegou.md papers/vq/figs/2010-PQ-Jegou/
git commit -m "docs(papers/vq): add 2010-PQ-Jegou"
```

### Task 3.3: Write `papers/vq/2013-OPQ.md`

**Files:**
- Create: `papers/vq/2013-OPQ.md`
- Create (asset): `papers/vq/figs/2013-OPQ/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Optimized Product Quantization Ge 2013"
- Key source: Ge et al., "Optimized Product Quantization", IEEE TPAMI, 2013

**Key content:**
- PQ assumes subspaces are independent — this is suboptimal when dimensions are correlated
- OPQ learns a rotation matrix R to decorrelate dimensions before PQ
- Objective: minimize quantization error ||Rx - Q_PQ(Rx)||² where Q_PQ is product quantization
- The optimization alternates between updating R (orthogonal Procrustes) and updating codebooks
- Performance: consistent improvements over PQ on standard benchmarks (SIFT1M, GIST1M)

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: original correlated space → rotation → independent subspaces)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2013-OPQ.md papers/vq/figs/2013-OPQ/
git commit -m "docs(papers/vq): add 2013-OPQ"
```

---

## 🛑 Phase 3 Sample Checkpoint (User Review)

**Before proceeding with remaining VQ papers:**
- Present LBG + PQ + OPQ to the user
- Ask: Is the template format (RM1) working? Is the depth right? Should we adjust tone, length, or code snippet policy?
- Only continue if user approves

---

### Task 3.4: Write `papers/vq/2014-AQ-Babenko.md`

**Files:**
- Create: `papers/vq/2014-AQ-Babenko.md`
- Create (asset): `papers/vq/figs/2014-AQ-Babenko/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Additive Quantization Babenko Lempitsky 2014"
- Key source: Babenko & Lempitsky, "Additive Quantization for Extreme Vector Compression", CVPR 2014

**Key content:**
- Instead of splitting into independent subspaces (PQ), use M codebooks that are ALL in the full space
- Reconstruction: x ≈ c₁[i₁] + c₂[i₂] + ... + c_M[i_M]
- This is much more expressive than PQ but harder to optimize
- The optimization uses beam search / iterative refinement
- **Reference code required** (see spec §7.2): show the additive reconstruction formula
- Direct ancestor of AQLM (2024)

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft** (include additive reconstruction formula and minimal code)
- [ ] **Step 4: Diagram** (Excalidraw: multiple full-dim codebooks summed to reconstruct vector)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2014-AQ-Babenko.md papers/vq/figs/2014-AQ-Babenko/
git commit -m "docs(papers/vq): add 2014-AQ-Babenko"
```

### Task 3.5: Write `papers/vq/2015-DeepCompression.md`

**Files:**
- Create: `papers/vq/2015-DeepCompression.md`
- Create (asset): `papers/vq/figs/2015-DeepCompression/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Deep Compression Han ICLR 2016" (published 2016 but sometimes cited as 2015)
- Key source: Han et al., "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding", ICLR 2016

**Key content:**
- Three-stage pipeline: prune → quantize (k-means) → Huffman code
- The quantization stage applies k-means clustering to weights per layer
- Shared weights: all weights in a cluster share the same value
- Store: cluster index (low bitwidth) + codebook (shared float values)
- Fine-tuning after quantization to recover accuracy
- **Reference code required**: minimal k-means weight quantization + Huffman encoding
- Significance: first major demonstration that VQ-like techniques work for CNN compression
- Why it didn't take over: k-means is data-independent (random init), doesn't exploit weight structure

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: prune → cluster → encode pipeline)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2015-DeepCompression.md papers/vq/figs/2015-DeepCompression/
git commit -m "docs(papers/vq): add 2015-DeepCompression"
```

### Task 3.6: Write `papers/vq/2023-QuIP.md`

**Files:**
- Create: `papers/vq/2023-QuIP.md`
- Create (asset): `papers/vq/figs/2023-QuIP/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "QuIP incoherence processing 2-bit quantization LLM"
- Key source: Tseng et al., "QuIP: 2-Bit Quantization of Large Language Models", NeurIPS 2023

**Key content:**
- Key insight: random orthogonal transforms (Hadamard/rotations) make weight matrices "incoherent" — entries become i.i.d. Gaussian regardless of original structure
- After incoherence processing, simple rounding quantization works surprisingly well
- Adaptive rounding: instead of round(x/s), find per-element rounding decisions that minimize layer output error
- Theoretical justification: incoherence makes the quantization problem statistically tractable
- Impact: opened the door to 2-bit LLM weights with reasonable perplexity
- Connection to lattice quantization: incoherence transforms create "nice" lattices for quantization

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: original weight matrix → Hadamard transform → round → inverse transform)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2023-QuIP.md papers/vq/figs/2023-QuIP/
git commit -m "docs(papers/vq): add 2023-QuIP"
```

### Task 3.7: Write `papers/vq/2024-QuIP-sharp.md`

**Files:**
- Create: `papers/vq/2024-QuIP-sharp.md`
- Create (asset): `papers/vq/figs/2024-QuIP-sharp/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "QuIP sharp E8 lattice quantization 2024"
- Key source: Tseng et al., "QuIP#: Outlier-Free 4-Bit Inference in Rotated LLMs", 2024 (check exact title on arXiv)

**Key content:**
- Improvement over QuIP: uses E₈ lattice instead of simple scalar rounding after incoherence
- E₈ is the densest lattice packing in 8D — gives optimal sphere-covering density
- Practical: quantize in 8D blocks using E₈ lattice points
- Achieves better quantization than scalar rounding at the same bitrate
- Direct connection to `theory/lattice-and-high-dim.md`
- Diagram should show: 8D block → nearest E₈ lattice point

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: 8D weight block → E8 lattice → quantized block)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2024-QuIP-sharp.md papers/vq/figs/2024-QuIP-sharp/
git commit -m "docs(papers/vq): add 2024-QuIP-sharp"
```

### Task 3.8: Write `papers/vq/2024-AQLM.md`

**Files:**
- Create: `papers/vq/2024-AQLM.md`
- Create (asset): `papers/vq/figs/2024-AQLM/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "AQLM additive quantization LLM 2024"
- Key source: Egiazarian et al., "Extreme Compression of Large Language Models via Additive Quantization", ICML 2024

**Key content:**
- Direct descendant of 2014 Additive Quantization, applied to LLM weights
- Key trick: codebooks are NOT shared across layers; each layer gets its own optimized codebooks
- This dramatically increases expressiveness
- Optimization: alternating between updating codebooks (closed form) and updating assignments
- Results: 2-bit quantization of Llama 2 70B with minimal perplexity loss
- **Reference code required** (spec §7.2): show the additive reconstruction with layer-specific codebooks
- Comparison with GPTQ: AQLM is better at extreme low bitwidths (2-bit), GPTQ is faster to run

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft** (include reference code)
- [ ] **Step 4: Diagram** (Excalidraw: weight matrix → multiple codebooks → sum → reconstruction)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2024-AQLM.md papers/vq/figs/2024-AQLM/
git commit -m "docs(papers/vq): add 2024-AQLM"
```

### Task 3.9: Write `papers/vq/2024-GPTVQ.md`

**Files:**
- Create: `papers/vq/2024-GPTVQ.md`
- Create (asset): `papers/vq/figs/2024-GPTVQ/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "GPTVQ vector quantization LLM 2024"
- Key source: van Baalen et al., "GPTVQ: The Blessing of Dimensionality for LLM Quantization", 2024

**Key content:**
- Non-uniform VQ specifically designed for LLM transformer weights
- Per-output-channel calibration (rather than per-tensor)
- Uses codebooks with non-uniform spacing to match the empirical weight distribution
- One-shot PTQ (no iterative training)
- Performance competitive with AQLM but with different trade-offs

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: per-channel codebook with non-uniform spacing)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2024-GPTVQ.md papers/vq/figs/2024-GPTVQ/
git commit -m "docs(papers/vq): add 2024-GPTVQ"
```

### Task 3.10: Write `papers/vq/2024-VPTQ.md`

**Files:**
- Create: `papers/vq/2024-VPTQ.md`
- Create (asset): `papers/vq/figs/2024-VPTQ/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "VPTQ vector post training quantization 2024"
- Key source: Liu et al., "VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models", 2024

**Key content:**
- Hessian-weighted VQ: accounts for error sensitivity per dimension
- Uses second-order information (Hessian diagonal approximation) to weight quantization errors
- Microsoft Research work
- Trade-off: requires Hessian computation (more expensive than simple calibration) but achieves better accuracy
- Compare with GPTVQ: both do VQ for LLM, but VPTQ uses second-order info

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: error sensitivity map → weighted quantization)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2024-VPTQ.md papers/vq/figs/2024-VPTQ/
git commit -m "docs(papers/vq): add 2024-VPTQ"
```

### Task 3.11: Write `papers/vq/2024-QTIP.md`

**Files:**
- Create: `papers/vq/2024-QTIP.md`
- Create (asset): `papers/vq/figs/2024-QTIP/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "QTIP trellis coded quantization LLM 2024"
- Key source: Tseng et al., "QTIP: Quantization with Trellises and Incoherence Processing", 2024

**Key content:**
- Combines trellis-coded quantization with incoherence processing
- Trellis coding: encode sequences using a finite state machine (trellis) to enforce constraints
- This bridges scalar quantization (simple) and VQ (powerful but complex)
- The trellis structure allows efficient exact inference via Viterbi algorithm
- Connection to classical information theory (trellis codes from channel coding)
- Compare with QuIP#: QTIP doesn't use E₈ lattice but instead uses trellis structure

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: weight sequence → trellis states → quantized path)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/vq/2024-QTIP.md papers/vq/figs/2024-QTIP/
git commit -m "docs(papers/vq): add 2024-QTIP"
```

---

## 🛑 Phase 3 Final Checkpoint (User Review)

**Before proceeding to Phase 4:**
- Confirm all 11 VQ papers are complete and committed
- Ask user: any missing VQ milestone? Any corrections?

---

## Phase 4: PLQ Paper Documents (8 files)

**Goal:** Document each milestone PLQ paper from Lloyd-Max (1957) through FP formats (2024).

### Task 4.1: Write `papers/plq/1957-LloydMax.md`

**Files:**
- Create: `papers/plq/1957-LloydMax.md`
- Create (asset): `papers/plq/figs/1957-LloydMax/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Lloyd-Max quantizer optimal scalar quantization 1957"
- Key sources: Lloyd (1957) "Least Squares Quantization in PCM", and Max (1960) "Quantizing for Minimum Distortion"

**Key content:**
- The Lloyd-Max algorithm: iterative optimization of scalar quantizer decision boundaries and reconstruction levels
- Optimality condition: decision boundary is midpoint between adjacent reconstruction levels; reconstruction level is centroid of the probability mass in its interval
- For Gaussian source: quantizer levels are not uniformly spaced (denser near zero)
- This is the theoretical prototype of all non-uniform scalar quantization, including PLQ
- Connection to rate-distortion theory (covered in `theory/rate-distortion.md`)

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: probability density → decision boundaries → reconstruction levels)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/1957-LloydMax.md papers/plq/figs/1957-LloydMax/
git commit -m "docs(papers/plq): add 1957-LloydMax"
```

### Task 4.2: Write `papers/plq/2016-LogQuant-Miyashita.md`

**Files:**
- Create: `papers/plq/2016-LogQuant-Miyashita.md`
- Create (asset): `papers/plq/figs/2016-LogQuant-Miyashita/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Miyashita log quantization deep neural network 2016"
- Key source: Miyashita et al., "Convolutional Neural Networks using Logarithmic Data Representation", arXiv 2016

**Key content:**
- First systematic use of logarithmic (base-2) quantization for CNN weights and activations
- Quantization levels are powers of 2: {..., 1/4, 1/2, 1, 2, 4, ...}
- Natural fit for neural networks: weights often have heavy-tailed distributions
- Hardware-friendly: multiplies become bit shifts
- Limitation: cannot represent zero or values between powers of 2
- Historical significance: early non-uniform quantization for DNNs, precursor to PLQ

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: linear grid vs log grid on number line)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/2016-LogQuant-Miyashita.md papers/plq/figs/2016-LogQuant-Miyashita/
git commit -m "docs(papers/plq): add 2016-LogQuant-Miyashita"
```

### Task 4.3: Write `papers/plq/2017-INQ.md`

**Files:**
- Create: `papers/plq/2017-INQ.md`
- Create (asset): `papers/plq/figs/2017-INQ/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Incremental Network Quantization Zhou 2017"
- Key source: Zhou et al., "Incremental Network Quantization: Towards Lossless CNNs with Low-Precision Weights", ICLR 2017

**Key content:**
- Key idea: progressively quantize weights to power-of-2 values in stages
- Stage 1: quantize 50% of weights to power-of-2, keep the rest full-precision
- Stage 2: quantize 75%, etc.
- After each stage, fine-tune the remaining full-precision weights to compensate
- Final result: all weights are power-of-2 with minimal accuracy loss
- Non-uniform discrete grid: the set of representable values is {±2^k} rather than linear spacing
- Compare with log quantization: INQ also uses power-of-2, but adds the incremental mechanism

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: progressive quantization stages)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/2017-INQ.md papers/plq/figs/2017-INQ/
git commit -m "docs(papers/plq): add 2017-INQ"
```

### Task 4.4: Write `papers/plq/2019-APoT-Li.md`

**Files:**
- Create: `papers/plq/2019-APoT-Li.md`
- Create (asset): `papers/plq/figs/2019-APoT-Li/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Additive Powers of Two Quantization Li ICLR 2020"
- Key source: Li et al., "Additive Powers-of-Two Quantization: An Efficient Non-uniform Discretization for Neural Networks", ICLR 2020

**Key content:**
- Represent a weight as sum of multiple power-of-2 terms: w ≈ Σᵢ sᵢ × 2^{kᵢ}
- More expressive than single power-of-2 (INQ) but still hardware-friendly
- The quantization grid is non-uniform and determined by the additive combinations
- Direct predecessor to PWLQ: both use piecewise-defined non-uniform grids
- Key difference from PLQ: APoT uses a specific grid structure (additive powers of 2), while PLQ uses general piecewise linear mapping

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: single power-of-2 vs sum of two powers-of-2 on number line)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/2019-APoT-Li.md papers/plq/figs/2019-APoT-Li/
git commit -m "docs(papers/plq): add 2019-APoT-Li"
```

### Task 4.5: Write `papers/plq/2020-PWLQ-Fang.md`

**Files:**
- Create: `papers/plq/2020-PWLQ-Fang.md`
- Create (asset): `papers/plq/figs/2020-PWLQ-Fang/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "Piecewise Linear Quantization Fang 2020 post training"
- Key source: Fang et al., "Post-training Piecewise Linear Quantization for Deep Neural Networks", ECCV 2020

**Key content:**
- **This is the canonical PLQ paper**
- Key idea: instead of a single affine mapping (scale + zero_point), use multiple linear segments
- Each segment has its own (scale, zero_point) pair
- Breakpoints between segments are learned to minimize quantization error
- Typically 2 segments are enough for most CNNs (low bitwidth)
- PTQ method: only needs a small calibration set to determine breakpoints
- Theoretical justification: optimal scalar quantizer for heavy-tailed distributions is approximately piecewise linear
- **Reference code required** (spec §7.2): implement a 2-segment PLQ quantizer/dequantizer

**Reference code snippet:**

```python
import numpy as np

def pwlq_quantize(x, breakpoints, scales, zero_points):
    """
    x: input array
    breakpoints: list of threshold values defining segments
    scales: list of scale factors, one per segment
    zero_points: list of zero_points, one per segment
    Returns: quantized integers (same shape as x)
    """
    q = np.zeros_like(x, dtype=np.int32)
    # Determine segment for each element
    # Segment 0: x < breakpoint[0]
    # Segment 1: breakpoint[0] <= x < breakpoint[1]
    # etc.
    for i in range(len(breakpoints) + 1):
        if i == 0:
            mask = x < breakpoints[0]
        elif i == len(breakpoints):
            mask = x >= breakpoints[-1]
        else:
            mask = (x >= breakpoints[i-1]) & (x < breakpoints[i])
        q[mask] = np.round(x[mask] / scales[i] + zero_points[i]).astype(np.int32)
    return q
```

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft** (include reference code in section 9)
- [ ] **Step 4: Diagram** (Excalidraw: linear mapping vs 2-segment piecewise linear mapping)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/2020-PWLQ-Fang.md papers/plq/figs/2020-PWLQ-Fang/
git commit -m "docs(papers/plq): add 2020-PWLQ-Fang"
```

### Task 4.6: Write `papers/plq/2023-MX-microscaling.md`

**Files:**
- Create: `papers/plq/2023-MX-microscaling.md`
- Create (asset): `papers/plq/figs/2023-MX-microscaling/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "OCP microscaling formats MXFP4 MXFP6 2023"
- Key source: Open Compute Project (OCP) Microscaling Formats specification
- Also: "Microscaling: Trading精度 for scale in deep learning"

**Key content:**
- MX formats: block-level shared scaling factors
- MXFP4, MXFP6, MXINT8: different combinations of exponent/mantissa bits
- Shared exponent per block (e.g., 32 elements) reduces overhead
- This is a practical PLQ-like approach: the block sharing creates piecewise behavior
- Hardware implications: simpler than per-element scaling, more flexible than per-tensor
- Industry adoption: supported by major AI hardware vendors

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: tensor → blocks → shared exponents → elements)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/2023-MX-microscaling.md papers/plq/figs/2023-MX-microscaling/
git commit -m "docs(papers/plq): add 2023-MX-microscaling"
```

### Task 4.7: Write `papers/plq/2023-LLM-FP4.md`

**Files:**
- Create: `papers/plq/2023-LLM-FP4.md`
- Create (asset): `papers/plq/figs/2023-LLM-FP4/core.excalidraw` and `core.svg`

**Template:** RM1

**Research:**
- Search: "LLM-FP4 4-bit floating point inference 2023"
- Key source: "LLM-FP4: 4-Bit Floating-Point Quantized Transformers" (check exact authors on arXiv)

**Key content:**
- Using FP4 (4-bit floating point) for LLM weights and/or activations
- FP4 typically has 1 sign bit, 2 exponent bits, 1 mantissa bit (or similar configurations)
- The floating-point format IS a piecewise non-uniform quantization: closer to zero, finer granularity
- Why FP4 works for LLMs: transformer weights have heavy-tailed distributions with most mass near zero
- Compare with explicit PLQ: FP4's "breakpoints" are fixed by the IEEE-style format, while PWLQ learns them
- Hardware challenges: few devices support FP4 natively; often emulated

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft**
- [ ] **Step 4: Diagram** (Excalidraw: FP4 bit layout + quantization levels on number line showing non-uniform spacing)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/2023-LLM-FP4.md papers/plq/figs/2023-LLM-FP4/
git commit -m "docs(papers/plq): add 2023-LLM-FP4"
```

### Task 4.8: Write `papers/plq/2024-FP-formats.md`

**Files:**
- Create: `papers/plq/2024-FP-formats.md`
- Create (asset): `papers/plq/figs/2024-FP-formats/core.excalidraw` and `core.svg`

**Template:** RM1 (adapted: this is a survey/aggregation document rather than a single paper)

**Research:**
- Search: "FP8 inference NVIDIA transformer engine 2023 2024"
- Search: "FP4 FP6 formats deep learning survey"
- Sources: NVIDIA, AMD, Intel whitepapers; OCP specifications

**Key content:**
- Survey of FP8, FP6, FP4 formats used in deep learning
- E4M3 vs E5M2 in FP8 (different exponent/mantissa splits for weights vs activations)
- NVIDIA Transformer Engine, AMD MI300, Intel Gaudi support
- Comparison table: format name, bits, exponent bits, mantissa bits, max value, min normal value
- Relationship to PLQ: all FP formats are implicit piecewise non-uniform quantizers
- When is FP better than integer + explicit PLQ? (FP handles dynamic range better, but explicit PLQ can be optimized for a specific distribution)

- [ ] **Step 1: Research**
- [ ] **Step 2: Outline**
- [ ] **Step 3: Draft** (include comparison table of formats)
- [ ] **Step 4: Diagram** (Excalidraw: comparison table visualization or format bit-layout comparison)
- [ ] **Step 5: Verify** (RM5)
- [ ] **Step 6: Commit**

```bash
git add papers/plq/2024-FP-formats.md papers/plq/figs/2024-FP-formats/
git commit -m "docs(papers/plq): add 2024-FP-formats"
```

---

## 🛑 Phase 4 Checkpoint (User Review)

**Before proceeding to Phase 5:**
- Confirm all 8 PLQ papers are complete
- Ask user: any missing PLQ milestone? Any corrections?

---

## Phase 5: Comparison Document (1 file)

### Task 5.1: Write `comparison.md`

**Files:**
- Create: `comparison.md`

**Template:** Custom (see spec §8 outline)

**Prerequisite:** All prior phases (1–4) must be complete, as this document references them.

**Research:**
- Re-read all completed paper documents to extract comparison-relevant facts
- Search: "vector quantization vs scalar quantization rate distortion comparison"
- Search: "LLM quantization benchmark 2-bit 3-bit 4-bit comparison"

**Section-by-section content guide:**

- **§1 数学结构对比**: Formal comparison of VQ (lookup table / Voronoi cells) vs PLQ (piecewise affine / hyperplane boxes). Include a formula comparison table.
- **§2 量化误差特性**: Bias-variance decomposition for both. Discuss why VQ has lower variance in high dimensions but higher bias at low rate.
- **§3 比特宽度甜点区**: The key empirical finding — VQ shines at ≤ 3-bit; PLQ is cost-effective at 4–8 bit. Cite specific papers (AQLM at 2-bit, PWLQ at 4-bit).
- **§4 校准与训练成本**: PLQ needs minimal calibration; VQ often needs heavy optimization (Hessian, iterative).
- **§5 推理硬件代价**: PLQ fuses with GEMM easily; VQ needs LUT lookup + reconstruction.
- **§6 颗粒度对比**: per-tensor vs per-channel vs per-block for both approaches.
- **§7 与其他技术的组合性**: How QuaRot/Hadamard affects both; SmoothQuant scaling affects both; LoRA compatibility.
- **§8 场景决策矩阵**: The actionable table. Rows = scenarios, columns = recommendation + reason + representative method.
- **§9 开放问题**: Trellis-coded as bridge; VQ+PLQ hybrid; co-design.
- **§10 速查总结表**: One-page condensed table.
- **§11 方法论局限**: Explicitly state no independent benchmarks; all numbers from cited papers.

- [ ] **Step 1: Read all prior documents** and extract comparison facts into a scratchpad
- [ ] **Step 2: Outline** all 11 sections
- [ ] **Step 3: Draft §1–§6**
- [ ] **Step 4: Draft §7–§11**
- [ ] **Step 5: Create the §8 decision matrix** and §10 quick-reference table
- [ ] **Step 6: Verify** (RM5 + extra check: every comparison claim is traceable to a cited paper)
- [ ] **Step 7: Commit**

```bash
git add comparison.md
git commit -m "docs: add VQ vs PLQ comparison document"
```

---

## 🛑 Phase 5 Checkpoint (User Review)

**Before proceeding to Phase 6:**
- Present comparison.md to user
- Ask: Are the comparison dimensions correct? Is the decision matrix useful?

---

## Phase 6: Main Document and README (2 files)

### Task 6.1: Write `main.md`

**Files:**
- Create: `main.md`

**Template:** Custom (see spec §5 outline)

**Prerequisite:** All prior phases complete. This document is the narrative glue.

**Content guide (per spec §5):**

- **§0 引言**: Why read VQ and PLQ together. Unified perspective. Reading map. Notation. Out-of-scope.
- **§1 第零卷 (1957–2009)**: Lloyd-Max + LBG. Rate-distortion intuition. Cross-link to `theory/rate-distortion.md` and `papers/plq/1957-LloydMax.md`, `papers/vq/1980-LBG.md`.
- **§2 第一卷 (2010–2014)**: PQ era. VQ dominates ANN search. PLQ quiet. Cross-link to PQ/OPQ/AQ docs.
- **§3 第二卷 (2015–2019)**: Deep Compression introduces VQ to DNN. Log/INQ as PLQ precursors. Cross-link.
- **§4 第三卷 (2019–2022)**: PWLQ is the PLQ highlight. AdaRound/BRECQ context. VQ dormant. Cross-link.
- **§5 第四卷 (2022–2024)**: LLM quantization explosion. Outlier-aware methods (GPTQ/SmoothQuant/AWQ). VQ revival (QuIP/AQLM/GPTVQ). PLQ modern variants (MX/FP). The convergence insight. Cross-link heavily.
- **§6 第五卷 (2024–2026)**: QTIP, PV-tuning, hybrid schemes. Cross-link.
- **§7 总结**: Direct the reader to `comparison.md`.
- **附录**: Symbol table, acronym table, key reference list.

**Writing constraints:**
- Each paper gets 200–400 characters of summary in the timeline (not full reproduction — that's in the sub-doc)
- Every mention of a paper or theory concept must include a markdown link to its document
- 交汇点 sections (§1.4, §2.4, §3.4, §5.5) are the highest-value prose — spend extra time here
- Total target: ~8K–12K Chinese characters

- [ ] **Step 1: Read all completed sub-docs** and extract one-sentence summaries
- [ ] **Step 2: Outline** the 7 main sections + appendices
- [ ] **Step 3: Draft §0–§3**
- [ ] **Step 4: Draft §4–§7 + appendices**
- [ ] **Step 5: Verify**
  - Check: every internal link resolves to an existing file
  - Check: no section is just a link dump — each has narrative prose
  - Check: 交汇点 sections have actual analytical content, not just summaries
  - RM5 checklist
- [ ] **Step 6: Commit**

```bash
git add main.md
git commit -m "docs: add main dual-timeline document"
```

### Task 6.2: Finalize `README.md`

**Files:**
- Modify: `README.md` (existing skeleton from Task 0.1)

**Content to add:**

- **Project description** (2–3 sentences)
- **Complete reading paths** for different reader profiles:
  - "I want the full story" → main.md
  - "I want to understand the math" → theory/
  - "I want to know which method to use" → comparison.md §8
  - "I'm researching VQ for LLMs" → papers/vq/2023-QuIP.md → 2024-AQLM.md
  - "I'm researching PLQ for deployment" → papers/plq/2020-PWLQ-Fang.md → context/hardware-cost.md
- **File index**: list all 29 documents with one-line descriptions (auto-generated from the documents themselves)
- **Changelog**: update with all phase completions
- **How to contribute** (brief note: follow existing templates, open a PR)

- [ ] **Step 1: Draft the full README content**
- [ ] **Step 2: Verify** all links work, changelog is complete
- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: finalize README with reading paths and changelog"
```

---

## 🛑 Phase 6 Final Checkpoint (User Review)

**Before declaring the project complete:**
- Present main.md + final README.md to user
- Ask: Is the narrative flow correct? Are there gaps in the timeline?
- If user approves → project is Done
- If user requests changes → create follow-up tasks and iterate

---

## Self-Review

### 1. Spec Coverage Check

| Spec Section | Covered By Task(s) |
|---|---|
| §1 Project goal | Plan header |
| §2 Design decisions | Implicit in all task descriptions |
| §3 Out of scope | Task 6.1 (main.md §0.5), Task 5.1 (comparison.md §11) |
| §4 File structure | Task 0.1, all document tasks |
| §5 main.md outline | Task 6.1 |
| §6 Paper coverage | Tasks 3.1–3.11 (VQ), 4.1–4.8 (PLQ), 2.1–2.5 (context) |
| §7 Templates | RM1–RM3 (Reference section) |
| §8 comparison.md outline | Task 5.1 |
| §9 Workflow | RM7 + individual task steps |
| §10 Checkpoints | 🛑 markers after each phase |
| §11 Git | Task 0.1 + every task's commit step |
| §12 Work estimate | Plan has per-task granularity |
| §13 Risks | Addressed in RM5 verification + task descriptions |
| §14 Acceptance criteria | Verifiable via RM5 checklist + phase checkpoints |

**Gap**: None identified.

### 2. Placeholder Scan

Searching for red-flag patterns:
- ❌ "TBD" — not found
- ❌ "TODO" — not found in task content (only in checkpoint labels which are metadata)
- ❌ "implement later" — not found
- ❌ "Add appropriate error handling" — not applicable (docs project)
- ❌ "Write tests for the above" — adapted to verification checklists
- ❌ "Similar to Task N" — every task is self-contained with its own source queries
- ❌ Undefined references — all referenced templates (RM1–RM7) are defined in the Reference section

**Result**: No placeholders found.

### 3. Consistency Check

- File naming convention: `<year>-<short-name>.md` — used consistently across all tasks
- Commit message format: `docs(<scope>): ...` — used consistently
- Directory structure: `papers/vq/figs/`, `papers/plq/figs/` — used consistently
- Template references: RM1 for all vq/plq, RM2 for theory, RM3 for context — consistent
- Cross-link convention: relative markdown links — specified in main.md and comparison.md tasks

**Result**: No inconsistencies found.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-05-02-vq-plq-research-implementation.md`.

**Two execution options:**

**1. Subagent-Driven (recommended for this project)** — I dispatch a fresh subagent per task. Between tasks, I review the output, verify RM5 checklist compliance, and handle the commit. This gives quality control at every step while maintaining momentum. Given the 72–104 turn estimate, this will span multiple sessions.

**2. Inline Execution** — I execute tasks directly in this session using `superpowers:executing-plans`. Faster for small batches but harder to maintain quality across 29 documents in one sitting.

**Which approach do you prefer?**

If you choose **Subagent-Driven**, I will start with Task 0.1 (directory setup) immediately and proceed through phases sequentially, pausing at each 🛑 checkpoint for your review.
