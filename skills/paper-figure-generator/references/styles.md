# Visual Styles — Reference Image Guide

AutoFigure-Edit 支持通过 `--reference_image_path` 进行风格迁移。提供一张参考图片，生成的图表会模仿其视觉风格。

**风格迁移为纯 opt-in**：没有内置默认参考图。不传 `--reference_image_path` 时不做风格迁移，直接用下述字体规范 + AutoFigure-Edit 默认风格生成。

---

## 字体规范（强制，适用于所有生成图）

**所有文本默认用 Arial（无衬线体），缺字体时退到 Helvetica**，正体与斜体均可——正体为默认，斜体用于强调或变量式记号。

生成脚本 `autofigure2.py` 用 `normalize_svg_fonts()` 在 `<svg>` 内注入一条 `!important` 的 `<style>`，把 `font-family` 统一到 `Arial,Helvetica,sans-serif`（`template.svg` 与 `final.svg` 两处兜底）。该规则**不约束** `font-style`，所以元素上显式的 `font-style="italic"` 会保留（允许斜体）。做风格迁移时，参考图也请选用无衬线体样例。

**已有 Times New Roman 图示的论文**：同一篇论文只用一种图示字体。要么全部重新生成，要么把新图 `final.svg` 里 `af-font-normalize` 那一行的字体改回原字体，再导出 PDF。

---

## 图面要求（适用于所有风格）

- **一图一个核心想法**：主图只画承载这个想法的关键步骤，完整流程放后面的图或附录。新旧方法的差别用左右对比画。
- **文字、边框、箭头用纯黑**，灰色只给次要元素。方框用细黑边，箭头细而短，长度大致填满方框间距。
- **不要网页味**：不用全大写标签、成片加粗、灰色文字、渐变和阴影。标签只首字母大写。
- **文字贴合方框**，不在四周留大片空白；分区用浅色底块，不用分隔线。
- 编译后的 PDF 按 100% 查看，图内文字与 caption 字号接近。

---

## 如何使用风格迁移

```bash
bash scripts/generate.sh \
  --method_file figures/my-figure/method.txt \
  --output_dir figures/my-figure \
  --use_reference_image \
  --reference_image_path path/to/reference-style.png
```

---

## 推荐风格方向

### 1. Soft Color Blocks

**适用于**: NeurIPS/ICML/ICLR 2024-2025 风格的顶会论文。

**视觉特征**:
- 纯色浅底模块，细黑边
- 无渐变、无阴影
- Arial 字体（正体/斜体）

**参考图片来源**: 从目标会议的 best paper 中截取 Figure 1 作为参考图片。

**推荐色板**:
| 用途 | 颜色 |
|------|--------|
| 主模块 | `#CFE2F7` (浅蓝) |
| 数据处理 | `#D3ECD4` (浅绿) |
| 特殊模块 | `#E2D9F1` (浅紫) |
| 高亮模块 | `#FFE3BD` (浅橙) |
| 辅助模块 | `#CBE9E6` (浅青) |

---

### 2. Clean Minimal

**适用于**: Nature/Science/Cell 等高影响期刊。

**视觉特征**:
- 纯色填充，无渐变、无阴影
- 高对比度配色
- 细线条（1-2px）
- 留白适中
- 严格的网格对齐

**参考图片来源**: Nature Methods 或 Science 论文中的示意图。

**推荐色板**:
| 用途 | 颜色 |
|------|------|
| 主模块 | `#3B7DD8` (蓝) |
| 次要模块 | `#E8604C` (珊瑚红) |
| 强调 | `#D4A843` (金) |
| 中性 | `#8C8C8C` (灰) |
| 背景 | `#FFFFFF` (白) |

---

### 3. Technical Blueprint

**适用于**: 工程导向论文，强调技术精确性。仅在用户点名时使用；深色背景、浅色文字和可见网格是上面图面要求的例外。

**视觉特征**:
- 深色或蓝灰色背景
- 网格线可见
- 方正元素
- Arial 字体
- 工程图纸美学

**参考图片来源**: IEEE 系统架构论文或工程蓝图风格的示意图。

**推荐色板**:
| 用途 | 颜色 |
|------|------|
| 背景 | `#1A1A2E` (深蓝灰) |
| 主元素 | `#00D4FF` (青) |
| 数据流 | `#00FF88` (绿) |
| 强调 | `#FFD700` (金黄) |
| 文字 | `#FFFFFF` (白) |

---

## 选择参考图片的建议

1. **从目标会议 Best Paper 中选择**: 最直接的方式 — 截取同会议同年度获奖论文的 Figure 1
2. **保持风格一致性**: 同一篇论文的所有概念图应使用相同参考图片
3. **分辨率要求**: 参考图片建议 ≥ 800px 宽，清晰可辨
4. **避免过于复杂的参考图**: 选择结构清晰、元素分明的图片效果更好
5. **不提供参考图也可以**: AutoFigure-Edit 有默认风格，适合大多数场景
