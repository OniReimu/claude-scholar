---
id: LATEX.NOTATION_CONSISTENCY
slug: latex-notation-consistency
severity: error
locked: true
layer: core
artifacts: [equation, text]
phases: [writing-system-model, writing-methods, writing-experiments, self-review, revision, camera-ready]
domains: [core]
venues: [all]
check_kind: llm_semantic
enforcement: doc
params: {}
conflicts_with: []
constraint_type: guidance
autofix: none
---

## Requirement

同一个符号全文只有一个意思，首次使用前先在正文里定义。论文有 notation table（`Table~\ref{tab:notation}`）时，正文符号与表中一致，不引入表里没有的新符号。

期刊论文需要 notation table，放在附录，正文引用一次。会议论文不要求。

## Rationale

符号不一致让读者困惑。有 notation table 时，它是查符号的地方，与正文不一致比没有更糟。会议正文版面紧，符号在首次使用处讲清就够。

## Check

- **提取 `.tex` 正文的正确方法**：见 `policy/references/tex-prose-extraction.md`。手搓扫描器的四个典型错误（`split('%')` 在 `$95\%$` 处截断、剔数学时 `$` 奇数配对吞掉整段、逐行扫描漏掉被硬换行劈开的短语、两遍大小写策略不一致）都会产生**假的「已清零」结论**

- **LLM 检查**: 每个符号是否先定义后使用、全文意思不变；有 notation table 时，正文符号是否都在表中且一致
- **期刊**: 附录是否有 notation table，正文是否引用

## Examples

### Pass

```latex
% Notation table 定义
\begin{table}
  \caption{Notation}\label{tab:notation}
  $\mathcal{D}$ & Dataset \\
  $\theta$      & Model parameters \\
\end{table}

% 正文中一致使用
We train on dataset $\mathcal{D}$ with parameters $\theta$.
```

### Fail

```latex
% Notation table 定义 $\mathcal{D}$
% 正文中交替使用不同写法
We train on dataset $D$ ...          % 应为 $\mathcal{D}$
We optimize $\mathcal{D}$ ...        % 正确
The data $\mathbf{D}$ is split ...   % 又换了写法
```
