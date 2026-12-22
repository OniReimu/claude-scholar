---
name: writing-anti-ai-loop
description: Use when the user wants a whole existing LaTeX manuscript revised, such as a student's draft - "revise this paper, target venue X", "改这篇，投哪里", "go through it chapter by chapter". Runs one fixed flow on a copy - fresh reader, structure, one serial pass per chapter, over-defence and dev-info scan, reference check, final read - with a gate script that keeps a stage closed until its checks pass. Several scored rounds or a target style score only when the user names them. For one paragraph or section use writing-anti-ai directly.
version: 2.0.0
author: OniReimu
license: MIT
tags: [Writing, AI, Anti-AI, LaTeX, Subagents]
---

# Whole-Paper Revision

已有初稿的整篇修改。作者只需说「改这篇，投哪里」，下面的流程和要求都是默认值，不再逐条问。`$CS` 是 claude-scholar 根目录（本目录的上两级），`gate` 指 `python3 $CS/skills/writing-anti-ai-loop/scripts/gate.py`。

作者点名多轮、打分或目标分时，改读 [references/multi-round.md](references/multi-round.md)，不走本页流程。

## 关卡

```bash
gate init <论文目录> <论文目录旁>/<论文名>-revised --main main.tex --venue conference|journal [--pages N]
gate check <out> <阶段 1-6>
gate chapter <out> <章名> [--unchanged 理由]
gate status <out>
gate deliver <out>
```

- **`gate check <out> N` 没通过，不开始第 N+1 阶段。**每次检查都从第 1 阶段重查当前稿子，后面的修改弄坏了前面的要求也会被拦下。
- **只有 `gate deliver` 生成的 `<out>/final/` 才是交付稿。**没有它就如实说停在第几阶段、还剩什么，不说完成。
- `FIX` 必须改好。`DECIDE` 是候选，先判断：该改就改；不该改就在 `decisions.json` 写一条理由。`AUTHOR` 只有作者能放行，写 `"by": "author"` 并附作者原话；作者没说过就不能代写，留到最后一起问。
- 理由要说清这一处为什么合适，不写「已确认」。阈值只用来找出要看的地方，不为消掉提示硬拆、硬并或加话。所有理由会列进 `REPORT.md`，作者看得到。
- 脚本误报就写理由并在交付时说明，不改脚本，不改 `state.json`。

```json
[{"id": "long-paragraph:1a2b3c4d", "by": "agent", "reason": "一条完整论证，拆开就断了"},
 {"id": "algorithm:140bedbf", "by": "author", "reason": "实证研究，用流程图", "quote": "这篇不用伪代码"}]
```

## 全程不变的规则

- 只改 `<out>/work/`。原稿不动，不 push，作者批准才同步回去。
- **不编。**不新增事实、数字、理由、文献和现实例子。缺的动机、数据、理由写进 `questions.md` 问作者。
- **不加强结论，也不加防守。**审稿人很少因措辞略强而扣分，却会被成堆的限定和自我辩护劝退。Codex 或其他模型的审查意见，只改事实错误和真正说过头的论断；要求「更严谨」而多加的限定一律不收。
- Discussion 之前按产品发布的写法：先说做成了什么，范围说准，不自贬、不预先辩护。辩护性的限制放进 Discussion，没有就放倒数第二章或附录。设计、定义和定理成立所需的条件留在原处，平实写一次。<!-- policy:PROSE.OVER_DEFENSIVE -->
- 读起来顺优先于面面俱到。

## 1. 先当读者

放开页数限制，`--pages` 只在第 6 阶段核对。派一个全新子代理，按 `$CS/skills/claim-architecture-review/references/human-reader.md` 从头读一遍原稿，写 `reader-ledger.md`：每章的期待、兑现位置、看不懂的地方。这一步通过前不改稿。

## 2. 先改结构

跑 `claim-architecture-review`，产物放 `<out>/architecture-review/`。它本身只提建议；在本流程里主代理直接在副本上执行，删掉或搬走的内容记进 `relocation-map.md`。第 1 章最重要，通常也最不清楚，先改它。

- **引言**用顶格粗体小标题带段落（`\noindent\textbf{Research gaps.}`、`Challenges`、`Our approach`、`Contributions`），不开小节。每条贡献以 We 开头，对应前面说的一个不足。贡献列表后紧跟一段主要实验结果，数字从正文已有结果里取。期刊再加一段 Paper Organization。
- **伪代码**至少一个 `algorithm` 块，写核心流程，只含论文已写明的步骤，复用正文符号。<!-- policy:PROSE.PSEUDOCODE_ABSTRACTION --> 实证类论文不适合时由作者放行。
- **符号表**：期刊必须有，放附录，`\label{tab:notation}`，单栏 booktabs，正文在预备知识处引用一次。会议不强求。
- **术语**：正式定义前不出现，需要提到就先用大白话说。同一概念全文一个名字，符号先定义再用。每个自造术语、角色和符号在 `definitions.json` 占一行：

  ```json
  [{"name": "Canary Filter", "defined_by": "We call this check the \\emph{Canary Filter}", "not": ["canary checker"]}]
  ```

  `defined_by` 逐字抄定义句的一段（LaTeX 原样，JSON 里反斜杠双写），`not` 列出要统一掉的别名。
- **段落**按 `$CS/policy/style-guide.md` §6.1b。过长的先看能否拆，讲几件并列的事就改成段内列表；过短的并进上下文。

## 3. 逐章改，一次一章

按文中顺序，每章派一个全新子代理，**上一章记完才派下一章**，每章只过一遍。`gate chapter` 会拒绝乱序，也会拒绝后面的章节提前被改。

子代理的任务写四件事：只改哪个文件的哪一章；完整读 `$CS/skills/writing-anti-ai/SKILL.md` 并按它的执行顺序改；读 `definitions.json` 和 `reader-ledger.md` 里本章的行；本页「全程不变的规则」。不给它分数或检测器信息。

主代理逐章看 diff：意思有没有变，条件和数字有没有丢，新句子是不是在给自己辩护。没问题再 `gate chapter`。前面的章可以因后文回头补改。

## 4. 通篇清过度防守和内部信息

全新子代理读完整篇（含图注、表格、附录），找两类：过度防守，以及读者不需要的内部开发信息（文件名、版本、运行过程、返工经过）。<!-- policy:PROSE.NO_INTERNAL_PROVENANCE --> 能删就删；值得讨论的移到 Discussion。改完再写 `scan.json`，每条都会和当前稿子核对。之后正文再有改动，重扫改过的段落并更新它：

```json
{"read": ["00", "01", "02"],
 "items": [{"quote": "原句", "kind": "defence|dev|limitation", "action": "delete|rewrite|move|keep",
            "now": "改写或移动后的句子", "reason": "为什么这样处理",
            "support": {"type": "paper|cite|question", "value": "稿内原文 / bib 键 / 要问作者的话"}}]}
```

**限制要照写，改的是解释方式**（`PAPER.LIMITATION_NECESSITY`）：说清在什么真实部署里这个范围就够用、谁在什么时候怎么做。优先用论文已写的部署场景（`paper`），其次用公认的通用做法并引 bib 里已有的文献（`cite`），两样都没有就问作者（`question`）。

## 5. 参考文献

```bash
python3 $CS/skills/citation-verification/scripts/bib_records.py <out>/work/main.tex <out>/references.json
```

有 DOI 或 arXiv 编号的自动取原始记录，其余逐条打开论文页面手填。标题、全部作者及顺序、年份、venue、DOI、链接逐项比对；对不上以来源为准改 `.bib`。查不到就留 `unverified`，不凭记忆填，由作者决定换掉还是保留。撤稿和「文献是否支撑这句话」按 `citation-verification` 第 4 步查。

## 6. 通读、版面、交付

1. 全新子代理按第 1 阶段的读法读新稿，写 `reader-ledger-final.md`，和原台账比：原来看不懂的解决了没有，有没有新问题。之后再改正文，就重读改过的章并更新台账。
2. 编译：在 `work/` 的临时拷贝里跑，把日志放到 `<out>/build/<主文件名>.log`。
3. 这时才管页数。给了 `--pages` 就数 PDF 正文页写进 `final.json`（`{"body_pages": 12}`）。超页先缩图表、再移附录，不压句子。
4. `questions.md` 写给作者的问题，没有就写 none。
5. `gate deliver <out>`。

给作者的话只说：改稿在哪，结构上动了什么，需要回答哪些问题，参考文献有几条没核实。
