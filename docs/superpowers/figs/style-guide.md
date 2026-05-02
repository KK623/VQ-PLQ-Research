# Diagram Style Guide

All diagrams in this knowledge base follow a unified visual style.

## Format

- **Excalidraw JSON**: `.excalidraw` files for future editing
- **SVG export**: `.svg` files for markdown embedding
- **Resolution**: Export SVG at 2x for clarity

## Location

Diagrams live in `figs/<paper-basename>/` co-located with their paper document.

Example: `papers/vq/2010-PQ-Jegou.md` → diagrams at `papers/vq/figs/2010-PQ-Jegou/*.svg`

## Color Palette

| Element | Fill | Stroke |
|---|---|---|
| Input tensor / data | `#e3f2fd` (light blue) | `#333333` |
| Quantizer / codebook | `#e8f5e9` (light green) | `#333333` |
| Output / reconstruction | `#fff3e0` (light orange) | `#333333` |
| Text labels | — | `#333333` |
| Arrows | — | `#333333` |

## Typography

- Font: Virgil (Excalidraw default hand-drawn style)
- Title text: 28–32 px
- Body text: 20–24 px
- Small labels: 16–18 px

## Layout

- Target canvas: approximately 800 × 500 px equivalent
- Keep it simple: boxes, arrows, text labels
- No need for publication-quality graphics
- Goal: make the algorithm's data flow visible at a glance

## Caption Rule

Every markdown reference to a diagram must include:

> 示意图,非论文原图

Example:
```markdown
![PQ subspace split](figs/2010-PQ-Jegou/core.svg)
*示意图,非论文原图: Product Quantization 将向量切分为子空间分别量化*
```
