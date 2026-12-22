---
id: PAPER.CONCLUSION_SINGLE_PARAGRAPH
slug: paper-conclusion-single-paragraph
severity: warn
locked: false
layer: core
artifacts: [text]
phases: [writing-conclusion, self-review, revision, camera-ready]
domains: [core]
venues: [all]
check_kind: llm_style
enforcement: doc
params: {}
conflicts_with: [PROSE.RESTATEMENT_DILUTION]
constraint_type: guidance
autofix: none
---

## Requirement

Conclusion 部分写成一个连贯的单段落。不使用子标题、项目列表或多段落结构。内容依次覆盖：问题回顾 → 方法概述 → 关键结果 → 含义或解读 → 局限性 → 未来工作。

Conclusion 可以简短复述关键结果，但必须至少给出一条摘要里没有的内容：结果意味着什么、为什么成立，或一个具体的后续方向。这一条要由文中证据支撑，不能加强论断。只把摘要换个说法不算合格。

## Rationale

顶会论文的 Conclusion 通常篇幅有限（0.5-1 页），单段落结构更紧凑、连贯。分散的列表或多段落会打断论证流程，显得不够成熟。单段落强制作者提炼最核心的信息。

## Check

- **提取 `.tex` 正文的正确方法**：见 `policy/references/tex-prose-extraction.md`。手搓扫描器的四个典型错误（`split('%')` 在 `$95\%$` 处截断、剔数学时 `$` 奇数配对吞掉整段、逐行扫描漏掉被硬换行劈开的短语、两遍大小写策略不一致）都会产生**假的「已清零」结论**

- **LLM 检查**: Conclusion section 是否为单段落（允许段落内换行但不允许空行分段）
- **与摘要对照**: 列出 Conclusion 中摘要没有的含义、解读或后续方向；一条都没有即违规
- **要点**: 检查是否有 `\subsection`、`\paragraph`、`\begin{itemize}`、`\begin{enumerate}` 出现在 Conclusion 中

## Examples

### Pass

```latex
\section{Conclusion}

In this paper, we addressed the challenge of ... by proposing ...,
a novel approach that leverages ... Our extensive experiments on ...
demonstrate that ... achieves state-of-the-art performance, with ...
improvement over ... While our method shows limitations in ...,
we believe this work opens promising directions for future research,
particularly in ...
```

### Fail

```latex
\section{Conclusion}

In this paper, we proposed a novel method for ...

\paragraph{Key Contributions}
Our main contributions are:
\begin{itemize}
  \item We proposed ...
  \item We demonstrated ...
\end{itemize}

\paragraph{Future Work}
In the future, we plan to ...
```
