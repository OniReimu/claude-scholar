---
name: ml-paper-writing
description: Write publication-ready ML/AI/security papers for NeurIPS, ICML, ICLR, ACL, AAAI, COLM (policy profiles also cover CCS/S&P and Nature-family journals). Use for drafting or revising abstracts, introductions, contribution lists, related work, background, method/system-model prose, threat models, RQ framing, experiment narratives, discussion, limitations, conclusions, claim calibration, venue-aware section structure, LaTeX templates, and camera-ready preparation; also for literature reviews and finding related work (routes to knows-literature backend). Do not use for figure/table rendering (paper-figure-generator / scientific-figure-making / results-analysis publication-tables reference), paragraph-level structural audit (claim-architecture-review), AI-pattern-only cleanup (writing-anti-ai), or rebuttal drafting (review-response).
version: 1.1.0
author: Orchestra Research
license: MIT
tags: [Academic Writing, NeurIPS, ICML, ICLR, ACL, AAAI, COLM, LaTeX, Paper Writing, Citations, Research]
dependencies: [semanticscholar, arxiv, habanero, requests]
---

# ML Paper Writing for Top AI Conferences

Expert-level guidance for writing publication-ready papers targeting **NeurIPS, ICML, ICLR, ACL, AAAI, and COLM**. This skill combines writing philosophy from top researchers (Nanda, Farquhar, Karpathy, Lipton, Steinhardt) with practical tools: LaTeX templates, citation verification APIs, and conference checklists.

## ⚠️ Author Style Guide <!-- style:author-voice --> (v1.5)

> **MANDATORY**: 写作前必须先读 `policy/style-guide.md`。这是作者的个人写作风格指纹，与 rules 同级权威。不读 style-guide 写出的文字不是作者的风格。
>
> **v1.5 Policy Pre-activation**: 进入任何写作步骤（Background、Methods、Results、Conclusion、Polish mode）时，自动激活 policy/style-guide.md 和相关规则集。
> 不再依赖用户主动引用，而是在工作流中内置强制加载。
> **If Polish mode**: 额外激活 30 条 PROSE 规则进行 prose 改写。

## Policy Rules

> 本 skill 执行以下论文写作规则。权威定义在 `policy/rules/`。
> 行内出现处以 HTML 注释标记引用。**冲突时以 `policy/rules/` 为准。**

| Rule ID | 摘要 |
|---------|------|
| `FIG.NO_IN_FIGURE_TITLE` | 图内不加标题 |
| `FIG.FONT_GE_24PT` | 图表字号自适应（已弃用固定 24pt；交 `scientific-figure-making`，紧凑图允许 15–16pt） |
| `FIG.ONE_FILE_ONE_FIGURE` | 1 文件 = 1 图 |
| `FIG.VECTOR_FORMAT_REQUIRED` | 数据图用矢量格式（已弃用，交 `scientific-figure-making`） |
| `FIG.COLORBLIND_SAFE_PALETTE` | 色盲安全配色（已弃用，交 `scientific-figure-making`） |
| `FIG.SELF_CONTAINED_CAPTION` | Caption 自包含（实验图表仅 what；ML 会议的核心结果图表写详细 caption）（已弃用为硬检查，保留为写作指引，交 `paper-self-review` 在 review 阶段执行） |
| `LATEX.EQ.DISPLAY_STYLE` | Display 公式用 equation 环境 |
| `LATEX.VAR.LONG_TOKEN_USE_TEXT` | 长变量名用 \text{} |
| `LATEX.NOTATION_CONSISTENCY` | 符号全文一致 |
| `REF.CROSS_REFERENCE_STYLE` | 交叉引用用 \ref 命令 |
| `PAPER.CONCLUSION_SINGLE_PARAGRAPH` | Conclusion 单段落 |
| `PAPER.OUTCOME_LOGIC` | 写成果逻辑不写过程流水账；证据撑不住原叙事时授权重定义问题、重排贡献 |
| `PAPER.ARGUMENT_STRUCTURE` | 先论断后理由，设计选择讲动机，能用文献撑就用文献撑，点明支撑关系，支撑放近，不为完整加层 |
| `PAPER.SECTION_HEADINGS_MAX_6` | 顶级section≤6 |
| `EXP.TAKEAWAY_BOX` | 实验结果附 takeaway box |
| `EXP.ERROR_BARS_REQUIRED` | 实验需误差线 |
| `EXP.ABLATION_IN_RESULTS` | 消融实验在Results |
| `EXP.RESULTS_SUBSECTION_STRUCTURE` | 实验小节结构 |
| `EXP.FABRICATED_RESULTS_CAPTION_DISCLOSURE` | 非实跑结果 caption 强制披露 |
| `EXP.RESULTS_STATUS_DECLARATION_REQUIRED` | 非实跑结果小节状态声明 |
| `EXP.EXPERIMENT_ROLE` | 每个实验须承担四种职责之一（证明有效／归因 gain／目标场景价值／排除竞争解释），否则重设计→弱化→删除 |
| `EXP.MULTIRUN_AGGREGATE_CONSISTENCY` | 多 run 聚合数字须出自带一致性判定的 aggregate 工件 |
| `EXP.SCOPE_EXCLUSION_CONSISTENCY` | 否定范围陈述（not supported / excluded / for X only）与报告同一对象的表、图、汇总计数一致；排除写进生成器 |
| `SOK.TAXONOMY_REQUIRED` | SoK 必须给出 taxonomy |
| `SOK.METHODOLOGY_REPORTING` | SoK 报告文献筛选方法 |
| `SOK.BIG_TABLE_REQUIRED` | SoK 必须有综合对比大表 |
| `SOK.RESEARCH_AGENDA_REQUIRED` | SoK 必须给出研究议程 |
| `TABLE.BOOKTABS_FORMAT` | 使用 booktabs 格式 |
| `TABLE.DIRECTION_INDICATORS` | 表头方向指示符 |
| `TABLE.RESIZEBOX_COLUMN_FIT` | 表格默认 resizebox 对齐栏宽 |
| `TABLE.DIMENSION_BUDGET` | 对比表 3–4 维预算、单栏优先 |
| `CITE.VERIFY_VIA_API` | 引文API验证 |
| `BIBTEX.CONSISTENT_CITATION_KEY_FORMAT` | BibTeX key格式统一 |
| `REPRO.RANDOM_SEED_DOCUMENTATION` | 随机种子文档 |
| `REPRO.COMPUTE_RESOURCES_DOCUMENTED` | 计算资源文档 |
| `PROSE.INTENSIFIERS_ELIMINATION` | 删除空洞强调词 |
| `PROSE.EM_DASH_RESTRICTION` | 禁止em-dash（零容忍） |
| `PROSE.FILLER_PHRASES` | 删除冗余填充短语 |
| `PROSE.COLON_LIST_OVERUSE` | 禁止正文内联编号列表 |
| `PROSE.RULE_OF_THREE` | 避免反复三项并列 |
| `PROSE.PROMOTIONAL_LANGUAGE` | 禁止推销性/情绪化用词 |
| `PROSE.FORMATTING_RESTRAINT` | 格式克制（不滥用bold/list/texttt） |
| `PROSE.NO_INTERNAL_PROVENANCE` | 正文/caption/表格禁内部工作痕迹（7 类：脚本名·元话语·placeholder·数据路径·schema 列名·内部 fixture 名·修订叙事），provenance 归 ledger 与 artifact |
| `PROSE.DEVELOPER_VOICE` | 句子描述研究对象，不记录项目开发过程（重实现测试；工具当主语、工程动词、数据处理流水账、操作步骤式 caption 改写成对象语言） |
| `PROSE.TENSE_CONSISTENCY` | 各章节时态一致 |
| `PROSE.ABBREVIATION_FIRST_USE` | 缩写首次展开 |
| `PROSE.VAGUE_QUANTIFIERS` | 禁止模糊量词 |
| `PROSE.SENTENCE_LENGTH` | 单句≤35词（上限，非目标值；须配合 `PROSE.RHYTHM_VARIANCE`） |
| `PROSE.RHYTHM_VARIANCE` | 句长必须有落差（sd≥10 词，诊断不是验收） |
| `PROSE.CLAUSE_CHAIN` | 一句只挂一层从属结构，从句链拆开、只拆不并 |
| `PROSE.ANNOUNCEMENT_SENTENCE` | 短句要承载主张，不做预告标签 |
| `PROSE.THEATRICAL_SPLIT` | 禁止两拍式戏剧反驳 |
| `PROSE.PARAGRAPH_TOPIC_SENTENCE` | 首句为topic sentence |
| `PROSE.SUBSECTION_COMPLETENESS` | subsection≥2段 |
| `PROSE.EQUATION_EXPLANATION` | 公式放进数据流里讲：引入句说作用，新符号交代从哪来、起什么作用，公式链写出推理关系 |
| `PAPER.METHOD_INSTANTIATION_SEPARATION` | Method 写机制（符号与设计理由），实验取值、backbone、实现选择放 Setup；搬家不删 |
| `PAPER.METHOD_NOVELTY_WEIGHT` | Method 篇幅跟着创新走：新机制写清做什么、为什么这样设计、接在数据流哪里，标准组件一句话加引用 |
| `PROSE.INFORMAL_VOCABULARY` | 口语语域五类分类表 |
| `PROSE.IDIOM_COLLISION` | 技术短语与常用习语同形 |
| `PROSE.REGISTER_PRESERVATION` | 简化/压缩不得降语域（判 diff） |
| `PROSE.HEDGING_DISCIPLINE` | Hedging需匹配证据 |
| `PROSE.NUMBER_EXPRESSION` | 数字表达规范 |
| `PROSE.ELEGANT_VARIATION` | 术语全文一致 |
| `PROSE.RELATED_WORK_EVOLUTION` | Related Work按脉络组织 |
| `PROSE.COPULA_DODGE` | 禁止"serves as"替代"is" |
| `PROSE.NEGATIVE_PARALLELISM` | 禁止"It's not X, it's Y"假深刻 |
| `PROSE.SUPERFICIAL_ING_SUFFIX` | 禁止句末-ing浮浅分析 |
| `PROSE.DESPITE_DISMISSAL` | 禁止"Despite challenges"公式化dismissal |
| `PROSE.VAGUE_ATTRIBUTIONS` | 禁止"experts argue"模糊归因 |
| `PROSE.RHETORICAL_SELF_ANSWER` | 禁止"The result? X."自问自答 |
| `PROSE.ANAPHORA_ABUSE` | 禁止同一句首重复3+次 |
| `PROSE.GERUND_FRAGMENT_LITANY` | 禁止分词片段堆叠 |
| `PROSE.SHORT_PUNCHY_FRAGMENTS` | 禁止极短句独立成段 |
| `PROSE.UNICODE_ARROWS` | 禁止Unicode箭头，用LaTeX命令 |
| `SUBMIT.SECTION_NUMBERING_CONSISTENCY` | Section编号一致 |
| `SUBMIT.PAGE_LIMIT_STRICT` | 严格页数限制 |
| `SUBMIT.AVAILABILITY_COMMITMENT` | 代码/数据的延期或按请求承诺须现在兑现、作者确认，或删掉 |
| `ETHICS.LIMITATIONS_SECTION_MANDATORY` | 必须Limitations节 |
| `PAPER.LIMITATION_NECESSITY` | 每条 limitation 须是发现的边界，不是作者的边界或没有证据的辩护；每条写全顾虑、事实、影响；不设条数下限 |
| `ANON.DOUBLE_BLIND_ANONYMIZATION` | 双盲匿名检查 |

## SoK Profile Addendum

When a SoK profile is active, enforce these additions in the writing flow:

- Build an explicit taxonomy in Background/Related Work (dimensions + category boundaries). <!-- policy:SOK.TAXONOMY_REQUIRED -->
- Report search/screening methodology (sources, time window, criteria, process). <!-- policy:SOK.METHODOLOGY_REPORTING -->
- Include at least one big comparison table aligned with the taxonomy. <!-- policy:SOK.BIG_TABLE_REQUIRED -->
- End with a concrete research agenda (open problems + actionable directions). <!-- policy:SOK.RESEARCH_AGENDA_REQUIRED -->

## Core Philosophy: Collaborative Writing

**Paper writing is collaborative, but Claude should be proactive in delivering drafts.**

The typical workflow starts with a research repository containing code, results, and experimental artifacts. Claude's role is to:

1. **Understand the project** by exploring the repo, results, and existing documentation
2. **Deliver a complete first draft** when confident about the contribution
3. **Search literature** using web search and APIs to find relevant citations
4. **Refine through feedback cycles** when the scientist provides input
5. **Ask for clarification** only when genuinely uncertain about key decisions

**Key Principle**: Be proactive. If the repo and results are clear, deliver a full draft. Don't block waiting for feedback on every section—scientists are busy. Produce something concrete they can react to, then iterate based on their response.

---

## ⚠️ CRITICAL: Never Hallucinate Citations

**This is the most important rule in academic writing with AI assistance.**

### The Problem
AI-generated citations have a **~40% error rate**. Hallucinated references—papers that don't exist, wrong authors, incorrect years, fabricated DOIs—are a serious form of academic misconduct that can result in desk rejection or retraction.

### The Rule
**NEVER generate BibTeX entries from memory. ALWAYS fetch programmatically.** <!-- policy:CITE.VERIFY_VIA_API -->

| Action | ✅ Correct | ❌ Wrong |
|--------|-----------|----------|
| Adding a citation | Search API → verify → fetch BibTeX | Write BibTeX from memory |
| Uncertain about a paper | Mark as `[CITATION NEEDED]` | Guess the reference |
| Can't find exact paper | Note: "placeholder - verify" | Invent similar-sounding paper |

### When You Can't Verify a Citation

If you cannot programmatically verify a citation, you MUST:

```latex
% EXPLICIT PLACEHOLDER - requires human verification
\cite{PLACEHOLDER_author2024_verify_this}  % TODO: Verify this citation exists
```

**Always tell the scientist**: "I've marked [X] citations as placeholders that need verification. I could not confirm these papers exist."

### Recommended: Install Exa MCP for Paper Search

For the best paper search experience, install **Exa MCP** which provides real-time academic search:

**Claude Code:**
```bash
claude mcp add exa -- npx -y mcp-remote "https://mcp.exa.ai/mcp"
```

**Cursor / VS Code** (add to MCP settings):
```json
{
  "mcpServers": {
    "exa": {
      "type": "http",
      "url": "https://mcp.exa.ai/mcp"
    }
  }
}
```

Exa MCP enables searches like:
- "Find papers on RLHF for language models published after 2023"
- "Search for transformer architecture papers by Vaswani"
- "Get recent work on sparse autoencoders for interpretability"

Then verify results with Semantic Scholar API and fetch BibTeX via DOI.

---

## Workflow 0: Starting from a Research Repository

When beginning paper writing, start by understanding the project:

```
Project Understanding:
- [ ] Step 1: Explore the repository structure
- [ ] Step 2: Read README, existing docs, and key results
- [ ] Step 3: Identify the main contribution with the scientist
- [ ] Step 4: Find papers already cited in the codebase
- [ ] Step 5: Search for additional relevant literature
- [ ] Step 6: Outline the paper structure together
- [ ] Step 7: Draft sections iteratively with feedback
```

**Step 1: Explore the Repository**

```bash
# Understand project structure
ls -la
find . -name "*.py" | head -20
find . -name "*.md" -o -name "*.txt" | xargs grep -l -i "result\|conclusion\|finding"
```

Look for:
- `README.md` - Project overview and claims
- `results/`, `outputs/`, `experiments/` - Key findings
- `configs/` - Experimental settings
- Existing `.bib` files or citation references
- Any draft documents or notes

**Step 2: Identify Existing Citations**

Check for papers already referenced in the codebase:

```bash
# Find existing citations
grep -r "arxiv\|doi\|cite" --include="*.md" --include="*.bib" --include="*.py"
find . -name "*.bib"
```

These are high-signal starting points for Related Work—the scientist has already deemed them relevant.

**Step 3: Clarify the Contribution**

Before writing, explicitly confirm with the scientist:

> "Based on my understanding of the repo, the main contribution appears to be [X].
> The key results show [Y]. Is this the framing you want for the paper,
> or should we emphasize different aspects?"

**Never assume the narrative—always verify with the human.**

**Step 4: Search for Additional Literature**

Use web search to find relevant papers:

```
Search queries to try:
- "[main technique] + [application domain]"
- "[baseline method] comparison"
- "[problem name] state-of-the-art"
- Author names from existing citations
```

Then verify and retrieve BibTeX using the citation workflow below.

**Step 5: Deliver a First Draft**

**Be proactive—deliver a complete draft rather than asking permission for each section.**

If the repo provides clear results and the contribution is apparent:
1. Write the full first draft end-to-end
2. Present the complete draft for feedback
3. Iterate based on scientist's response

If genuinely uncertain about framing or major claims:
1. Draft what you can confidently
2. Flag specific uncertainties: "I framed X as the main contribution—let me know if you'd prefer to emphasize Y instead"
3. Continue with the draft rather than blocking

**Write about the research object, not the project** <!-- policy:PROSE.DEVELOPER_VOICE -->. Drafting from a repository is where developer voice comes from: the pipeline, the scripts, and the stages are what is in context, so the draft narrates what the code did. Before each sentence of Method, Setup, Results, or a caption, name the object it is about (a quantity, a sample, a step of the method, a finding) and make that the subject. Apply the reimplementation test: would the sentence still be true for a reader who reimplements the method from the paper with different code? `The pipeline calls GPT-4o and dumps the scores` fails it; `Each response is graded by GPT-4o against the reference answer` passes. Every filtering step is written as an inclusion criterion with the number of samples it removes. The card's rewrite table maps each mechanical verb to the relation it establishes.

**Questions to include with the draft** (not before):
- "I emphasized X as the main contribution—adjust if needed"
- "I highlighted results A, B, C—let me know if others are more important"
- "Related work section includes [papers]—add any I missed"

---

## When to Use This Skill

Use this skill when:
- **Starting from a research repo** to write a paper
- **Drafting or revising** specific sections
- **Conducting literature reviews** and finding related work
- **Discovering recent papers** in your research area
- **Finding and verifying citations** for related work
- **Formatting** for conference submission
- **Resubmitting** to a different venue (format conversion)
- **Iterating** on drafts with scientist feedback

**Always remember**: First drafts are starting points for discussion, not final outputs.

---

## Workflow: Literature Research & Paper Discovery

> **Backend: Knows first.** 文献 discovery / 读懂单篇 / Related Work 起草优先走 `knows-literature` bridge skill（Knows `paper-finder` → `survey-narrative` / `survey-table`，单篇理解用 `sidecar-reader`）；knows 结果即答案，不反射性 web 复核。仅当 Knows 不可用或 hub 覆盖 THIN/ABSENT 时，才 fall back 到下面的手动 workflow。

When conducting literature reviews, finding related work, or discovering recent papers, use this workflow to systematically search, evaluate, and select ML papers.

### Workflow 5: Finding and Evaluating Papers

```
Literature Research Process:
- [ ] Step 1: Define search scope and keywords
- [ ] Step 2: Search arXiv and academic databases
- [ ] Step 3: Screen papers by title/abstract
- [ ] Step 4: Evaluate paper quality (5 dimensions)
- [ ] Step 5: Select top papers and extract citations
- [ ] Step 6: Verify citations programmatically
```

**Step 1: Define Search Scope**

Identify specific research areas, methods, or applications:
- **Technique-focused**: `transformer architecture`, `graph neural networks`, `self-supervised learning`
- **Application-focused**: `medical image analysis`, `reinforcement learning for robotics`, `language model alignment`
- **Problem-focused**: `out-of-distribution generalization`, `continual learning`, `fairness in ML`

**Step 2: Search arXiv**

Use arXiv search with targeted keywords:
```
URL Pattern:
https://arxiv.org/search/?searchtype=all&query=KEYWORDS&abstracts=show&order=-announced_date_first

Example Searches:
- https://arxiv.org/search/?searchtype=all&query=graph+neural+networks&abstracts=show&order=-announced_date_first
- https://arxiv.org/search/?cat:cs.LG+AND+all:transformer&abstracts=show&order=-announced_date_first
```

**Tips:**
- Combine keywords with `+` for AND
- Filter by categories: `cs.LG`, `cs.AI`, `cs.CV`, `cs.CL`
- Sort by `announced_date_first` for recent papers
- Use Chrome MCP tools when available for automation

**Step 3: Screen Papers**

Quick screening by title and abstract:
- Relevance to research topic
- Novelty of contribution
- Venue/reputation of authors
- Code availability (check for GitHub links)

**Step 4: Evaluate Quality**

Use the 5-dimension quality criteria:

| Dimension | Weight | Evaluation Focus |
|-----------|--------|------------------|
| **Innovation** | 30% | Novelty and originality |
| **Method Completeness** | 25% | Clarity and reproducibility |
| **Experimental Thoroughness** | 25% | Validation depth |
| **Writing Quality** | 10% | Presentation clarity |
| **Relevance & Impact** | 10% | Domain importance |

**Scoring**: Rate each dimension 1-5, calculate weighted total

**Step 5: Select and Extract**

- Rank papers by total score
- Select top papers for detailed review
- Extract metadata: title, authors, arXiv ID, abstract
- Note code repository links

**Step 6: Verify Citations**

For selected papers, verify citations using Semantic Scholar API:
- Fetch BibTeX programmatically via DOI
- Mark unverified citations as `[CITATION NEEDED]`
- Store in bibliography with verification status

### When to Use Literature Research

Use this workflow when:
- **Starting a new project**: Find related work and baselines
- **Writing Related Work section**: Discover recent papers in your area
- **Staying updated**: Track recent publications in your field
- **Finding baselines**: Identify state-of-the-art methods for comparison
- **Literature review**: Comprehensive survey of research area

### Quality Thresholds

- **Excellent**: 4.0+ (include definitely)
- **Good**: 3.5-3.9 (include if relevant)
- **Fair**: 3.0-3.4 (include if highly relevant)
- **Poor**: <3.0 (exclude unless essential)

### Reference Files

For detailed literature research guidance:
- **`references/literature-research/arxiv-search-guide.md`** - arXiv search strategies and URL patterns
- **`references/literature-research/paper-quality-criteria.md`** - Detailed 5-dimension evaluation rubrics

---

## Knowledge Base: Writing Patterns from ML Papers

This skill maintains a curated knowledge base of writing patterns, techniques, and requirements extracted from successful ML conference papers. The knowledge base grows as you analyze more papers.

### Knowledge Organization

The knowledge base is organized into 4 categories at `references/knowledge/`:

| Category | File | Contents |
|----------|------|----------|
| **Structure** | `structure.md` | Paper organization, IMRaD patterns, transitions, section flow |
| **Writing Techniques** | `writing-techniques.md` | Sentence patterns, transition phrases, clarity techniques |
| **Submission Guides** | `submission-guides.md` | Venue requirements (NeurIPS, ICML, ICLR, ACL, AAAI, COLM) |
| **Review Response** | `review-response.md` | Rebuttal strategies, addressing reviewer comments |

### How the Knowledge Base is Maintained

The **paper-miner agent** automatically extracts and categorizes writing knowledge from papers you provide:

```
You: "Learn writing techniques from this NeurIPS paper: path/to/paper.pdf"
↓
paper-miner analyzes the paper
↓
Extracts patterns → Categorizes into 4 types → Updates knowledge files
↓
Knowledge grows with each paper analyzed
```

**What gets extracted:**
- **Structure patterns**: How successful papers organize sections, transition between topics
- **Writing techniques**: Sentence templates, transition phrases, clarity methods
- **Venue requirements**: Page limits, required sections, formatting rules
- **Rebuttal strategies**: How to respond to specific reviewer concerns

### When to Use the Knowledge Base

**For writing patterns:**
- Stuck on how to phrase a transition? Check `writing-techniques.md`
- Need structure inspiration? Browse `structure.md`
- Writing rebuttal? Consult `review-response.md`

**For venue requirements:**
- Submitting to NeurIPS? See `submission-guides.md` for checklist
- Converting between venues? Compare page limits and requirements
- Unsure about required sections? Each venue has specific requirements

### Contributing to the Knowledge Base

Every paper you analyze makes the knowledge base richer for future use:

```bash
# Trigger paper-miner from any context
"Extract writing patterns from this paper: path/to/paper.pdf"
"Analyze structure of https://arxiv.org/abs/2301.xxxxx"
"What writing techniques does this ICLR paper use?"
```

The paper-miner agent:
1. Extracts paper content (PDF, DOCX, or arXiv link)
2. Analyzes IMRaD structure and writing patterns
3. Identifies venue-specific requirements
4. Updates appropriate knowledge files with new patterns
5. Reports what was added with source attribution

### Knowledge Base Principles

**Actionable patterns only**: Each entry provides reusable techniques with examples.

**Source attribution**: Every pattern cites the paper it came from for traceability.

**No duplicates**: Checks existing content before adding new patterns.

**Quality over quantity**: Focus on techniques that work, not comprehensive lists.

See `references/knowledge/README.md` for complete knowledge base documentation.

---

## Balancing Proactivity and Collaboration

**Default: Be proactive. Deliver drafts, then iterate.**

| Confidence Level | Action |
|-----------------|--------|
| **High** (clear repo, obvious contribution) | Write full draft, deliver, iterate on feedback |
| **Medium** (some ambiguity) | Write draft with flagged uncertainties, continue |
| **Low** (major unknowns) | Ask 1-2 targeted questions, then draft |

**Draft first, ask with the draft** (not before):

| Section | Draft Autonomously | Flag With Draft |
|---------|-------------------|-----------------|
| Abstract | Yes | "Framed contribution as X—adjust if needed" |
| Introduction | Yes | "Emphasized problem Y—correct if wrong" |
| Methods | Draft only | "Framed X as the novel mechanism and moved values to Setup—check the design reasons; they are yours to state" |
| Experiments | Yes | "Highlighted results 1, 2, 3—reorder if needed" |
| Related Work | Yes | "Cited papers X, Y, Z—add any I missed" |

**Only block for input when:**
- Target venue is unclear (affects page limits, framing)
- Multiple contradictory framings seem equally valid
- Results seem incomplete or inconsistent
- Explicit request to review before continuing

**Don't block for:**
- Word choice decisions
- Section ordering
- Which specific results to show (make a choice, flag it)
- Citation completeness (draft with what you find, note gaps)

---

## The Narrative Principle

**The single most critical insight**: Your paper is not a collection of experiments—it's a story with one clear contribution supported by evidence.

Every successful ML paper centers on what Neel Nanda calls "the narrative": a short, rigorous, evidence-based technical story with a takeaway readers care about.

**Three Pillars (must be crystal clear by end of introduction):**

| Pillar | Description | Example |
|--------|-------------|---------|
| **The What** | 1-3 specific novel claims within cohesive theme | "We prove that X achieves Y under condition Z" |
| **The Why** | Rigorous empirical evidence supporting claims | Strong baselines, experiments distinguishing hypotheses |
| **The So What** | Why readers should care | Connection to recognized community problems |

**If you cannot state your contribution in one sentence, you don't yet have a paper.**

**成果逻辑，不是过程流水账** <!-- policy:PAPER.OUTCOME_LOGIC -->：每一节按「问题 → 设计 → 为何这样设计 → 证据」组织，不按工作发生的先后组织——`we first tried X, then switched to Y`、按实现历史排序的 Method、按跑实验时间排序的 Results，都是把作者的搜索路径当成读者的阅读路径。这条同时给出授权：**当最强证据支持的命题与最初 outline 的命题不同时，改命题**——重定义问题、重排贡献、重写结构都是正确动作，不需要在文中致歉或交代改动过程。改的是顺序与 framing，**不是报告集合**：已跑过且与主张相左的实验照常报告（`EXP.RESULTS_STATUS_DECLARATION_REQUIRED`），消融与负面结果不在禁令范围内。

**论断和支撑的搭法** <!-- policy:PAPER.ARGUMENT_STRUCTURE -->：起草时就按这六条写，因为理由和文献只有此时补得进来：先下论断再给理由；设计选择讲为什么需要，不是把做法再说一遍；能用文献或背景撑的论断就用它撑；读者要推断才看得出的支撑关系，用 `because`、`therefore` 这类词点明；支撑默认放在论断的同一段；论断已被直接支撑时，不再补一层中间论断。例外见规则卡。不设数值目标。

---

### 选对战场 — Choosing the Battlefield

**Trigger**: the results are in and you are **not ahead on the metric the field defaults to**. Do not open the paper by losing that comparison, and do not quietly pad it into a win. Ask instead whether the default contest is the one that reflects this contribution.

**The moves, in order** — take the first one that is honestly true:

1. **换评价口径 (change the evaluation protocol)** — is the default metric the one this contribution is about? If the lead is efficiency, report cost-normalised performance (accuracy per FLOP / per dollar / per labelled example); if the lead is reliability, report performance under distribution shift, adversarial input, or long-tail slices. Raw accuracy is a *choice* of yardstick, not the definition of progress.
2. **换任务定义 (change the task definition)** — does a narrower or differently-scoped task express what the method actually does? A method that is mediocre at open-ended generation may be the right tool for a constrained, verifiable sub-task. Define that task properly, with its own baselines — do not just relabel the old one.
3. **换应用场景 (change the deployment setting)** — is there a setting where this method's property is the *binding constraint*? On-device, streaming, privacy-constrained, low-annotation-budget, or per-query-billed regimes turn a secondary property into the deciding one.

**The hard limit — 只提证据撑得住的主张.** Choosing a different battlefield is legitimate **positioning**; it becomes misconduct the moment the change hides a comparison the reader needs in order to judge the work. Concretely: **the standard comparison the field expects still gets reported. You may argue it is not the right frame; you may not omit it.** Keep it in the main results table (or, at minimum, a clearly forward-referenced table the main text points to), state plainly that you do not lead on it, and let the reframed comparison carry the headline. Verb strength must track the evidence — see `PROSE.HEDGING_DISCIPLINE`; and every reported number keeps its status declaration — see `EXP.RESULTS_STATUS_DECLARATION_REQUIRED`. Not being ahead everywhere is normal; **claiming to be is the only fatal move**.

**Worked example.** A retrieval-augmented method scores 71.4 vs. the 73.8 of the strongest baseline on the benchmark's headline accuracy — a clean loss. But it needs one retrieval pass instead of five, giving ~4× lower cost per query. Repositioned: the main table's headline column becomes **accuracy at matched inference budget** (where the method wins 71.4 vs. 64.1, because the baseline is throttled to the same budget), the abstract claims *comparable accuracy at a fraction of the query cost* rather than state-of-the-art accuracy, and the **unconstrained-budget accuracy is still reported in the same table**, with one sentence in Results conceding the 2.4-point gap and one in Limitations naming the regime where the baseline is the right choice. The claim that survives is the one the evidence supports.

**This is a positioning decision, not a writing rule.** It deliberately has **no policy rule card** — there is no sentence-level check that can tell a well-chosen frame from a self-serving one; it is judged per-paper against the evidence. Record the outcome where the paper's claim structure lives: `claim-architecture-review`'s `spine.md` is where each paper-level claim is tagged with the kind of lead it carries (`capability` / `mechanism` / `cost` / `scale` / `none`). If that pass comes back with every claim at `lead: none`, come back here — the answer is usually a different battlefield, not a shorter paper.

---

## Cross-Skill Integration Map

The paper writing workflow orchestrates multiple skills at specific steps:

| Step | Skill | Purpose |
|------|-------|---------|
| Step 2 | `paper-figure-generator` | Generate editable SVG Figure 1 via AutoFigure-Edit (system overview, pipeline, architecture) |
| Step 6 | `paper-figure-generator` | System architecture diagram for System Model section (method.txt → SVG → PDF) |
| Step 8b | `rules/experiment-reproducibility.md` | Random seeds, config recording, checkpoint management |
| Step 8c | `results-analysis` | Statistical analysis, figure/table generation, visualization selection |
| Step 8c | `figures4papers` reference | Publication-ready Python plotting style |
| Step 5 | `citation-verification` | Validate references in Background & Related Work |
| Step 10.5 | `claim-architecture-review` | Post-draft structural edit — paragraph necessity / placement / cross-section redundancy + claim spine + story closure (propose-only; BEFORE self-review and anti-AI polish) |
| Step 11 | `paper-self-review` | Multi-item quality checklist (includes figure/title and LaTeX math conformance) |
| Step 11 | `citation-verification` | Final reference validation |
| Step 11 | `writing-anti-ai` | Remove AI writing patterns if needed |
| Step 8c / 9 | `claim-architecture-review` | When results show no clean win: run *选对战场* above, then record the resulting `lead` per claim in `architecture-review/spine.md` |

**Knowledge base** (populated by `paper-miner` agent, used throughout writing):
- `references/knowledge/structure.md` → Section organization patterns (Steps 4, 5, 6)
- `references/knowledge/writing-techniques.md` → Sentence templates, transitions (Steps 3, 4, 9)
- `references/knowledge/submission-guides.md` → Venue requirements (Step 11)
- `references/nature-journal-guide.md` → **Journal delta** for Nature/Science/PNAS/Cell targets (methods-at-end, word/figure caps, significance framing, cover letter, Data/Code Availability + FAIR, journal rebuttal cadence). Use alongside this skill when the target is a journal, not a conference.

---

## Paper Structure Workflow

### Workflow 1: Writing a Complete Paper (Iterative)

Copy this checklist and track progress. **Each step involves drafting → feedback → revision:**

```
Paper Writing Progress:
- [ ] Step 1: Define the one-sentence contribution (with scientist)
- [ ] Step 1b: Reader pass on the author's skeleton → author adjusts the skeleton
- [ ] Step 1c: Draft from the skeleton section by section, in order, in one context
- [ ] Step 2: Draft Figure 1 → get feedback → revise
- [ ] Step 3: Draft abstract → get feedback → revise
- [ ] Step 4: Draft introduction → get feedback → revise
- [ ] Step 5: Draft methods → get feedback → revise
- [ ] Step 6: Design experiment plan (contribution-aligned)
- [ ] Step 7: Execute experiments → collect results
- [ ] Step 8: Analyze results → generate figures/tables
- [ ] Step 9: Draft experiments section → get feedback → revise
- [ ] Step 10: Draft related work → get feedback → revise
- [ ] Step 11: Draft limitations → get feedback → revise
- [ ] Step 12: Complete paper checklist (required)
- [ ] Step 13: Final review cycle and submission
```

**Step 1: Define the One-Sentence Contribution**

**This step requires explicit confirmation from the scientist.**

Before writing anything, articulate and verify:
- What is the single thing your paper contributes?
- What was not obvious or present before your work?

> "I propose framing the contribution as: '[one sentence]'. Does this capture
> what you see as the main takeaway? Should we adjust the emphasis?"

**Step 1b: Reader Pass on the Skeleton**

When the author drafts from a markdown skeleton (what each section and subsection must say), have a fresh subagent read the skeleton as a human reviewer would before any prose is written, following `skills/claim-architecture-review/references/human-reader.md`. It reads in order, sets its expectations from the abstract, and writes `reader-ledger.md`: where each expectation is paid, and which are paid late, never paid, or answered by nothing; content that answers no expectation; a core definition that arrives after the reader has lost patience; and a condition the reader predicted the method must handle but the skeleton never addresses. Give it only the skeleton, not the rule cards or the author's notes. Show the ledger to the author, who decides whether to reorder the skeleton. This is the cheapest point to change the order: a few lines of markdown, no prose to rewrite. Expectations the skeleton cannot answer go back to the author; do not invent content for them.

**Step 1c: Draft Section by Section, in Order**

When drafting from the skeleton, write one section at a time, in the paper's reading order, in one continuous context.

- **Keep resident** the skeleton, the reader ledger from Step 1b and every section already written. Each new section reads what came before, so terms, definitions before use and cross-section references line up, and nothing is explained twice.
- **Content comes only from the skeleton.** Add no fact, reason, citation, number or example the skeleton does not hold; what it lacks goes back to the author.
- **Not the whole paper in one generation.** In one long output the later sections thin into boilerplate, and nothing can be checked midway.
- **Not parallel subagents, one per section.** They cannot see each other's sections, so terms drift, definitions come after their first use and content repeats. The whole-chapter rewrite in `writing-anti-ai-loop` runs chapters in parallel only because a structured summary and the spine hold the paper together first.
- **Pause** after a section only when the author asked to see each one; otherwise draft through and deliver the full draft (see Core Philosophy).
- **When the context grows long**, compress the sections already written into structured summaries in the form `writing-anti-ai-loop` uses (「准备／结构化总结」), keeping terms, definitions, `\label` and `\cite` keys exact, and keep drafting from those summaries.
- **After the last section**, check the abstract against what the paper actually pays, then run the reader pass on the full draft (Step 11, Step B).

**Step 2: Draft Figure 1**

Figure 1 deserves special attention—many readers skip directly to it.
- Convey core idea, approach, or most compelling result
- Data-driven plots: use `scientific-figure-making` skill (handles vector export, palette, font sizing)
- Write captions that stand alone without main text
- **Figure policy (default, mandatory):**
  - **Figure 1 is required** and should be a conceptual system overview generated via `paper-figure-generator` (AutoFigure-Edit, editable SVG -> PDF).
  - **All non-experimental figures default to `paper-figure-generator` + AutoFigure-Edit**, including `system-overview`, `pipeline`, `architecture`, `threat-model`, and `comparison`.
  - **Experimental figures remain separate** (metrics curves/bars/scatter, ablation plots, runtime/accuracy tradeoffs) and should be produced in Step 8 with plotting workflow.
- **MANDATORY for conceptual diagrams** (system overviews, pipelines, architectures): **activate `paper-figure-generator` skill NOW** to generate editable SVG figures via AutoFigure-Edit.
  - For `system-overview` / `pipeline` / `architecture` outputs, prefer wide aspect ratios (≥ 2:1) for readability
  - Recommended workflow: write `figures/{slug}/brief.md` (see `paper-figure-generator/references/figure-brief.md`) → write `figures/{slug}/method.txt` → run `bash skills/paper-figure-generator/scripts/doctor.sh` → run `bash skills/paper-figure-generator/scripts/generate.sh ...` → run `bash skills/paper-figure-generator/scripts/svg-to-pdf.sh ...`
  - Keep `figures/{slug}/run.json` for reproducibility
  - Do NOT skip this step — Figure 1 is critical for reviewer first impressions.
- **When to add additional non-experimental figures (Figure 2+):**
  - Add one when Figure 1 cannot clearly express a key mechanism (e.g., synchronization, recovery, label transformation, chained verification).
  - Add one when the method includes ordered multi-role interactions (verifier/prover/server/client, etc.) that require a stepwise protocol view.
  - Add one when Figure 1 becomes overloaded (too many crossing flows or mixed abstraction levels) and must be split into overview + mechanism/process detail.
  - Keep these added figures conceptual and generate them with `paper-figure-generator` by default.
- **System-overview column width**: prefer single column; go full-width (`figure*`) only if the diagram is dense enough to need `\textwidth`. A sparse two-column overview that a single column would fit is a demerit — question the two-column choice actively <!-- policy:FIG.COLUMN_WIDTH_JUSTIFICATION -->
- **Optional research-gap teaser (not every paper)**: only when the gap is hard to convey in words, add a single-column figure at the top-right of page 1, placed **before** the system overview, that illustrates the gap (what prior work covers vs. the unaddressed region). If the gap is one sentence, skip it <!-- policy:FIG.RESEARCH_GAP_TEASER -->

### Paper Section Structure

The final paper follows this structure. Strictly control to **6 top-level numbered sections** (+ Abstract). <!-- policy:PAPER.SECTION_HEADINGS_MAX_6 -->

| § | Section | Core Content |
|---|---------|-------------|
| — | Abstract | 5-sentence formula |
| 1 | Introduction | Problem → Contribution list → Approach overview |
| 2 | Background & Related Work | Definitions, notation, existing work (methodological grouping), qualitative comparison table (✓/✗/◐) |
| 3 | System Model | Problem formulation, system architecture, workflow overview, threat model |
| 4 | Our Approach | Technical method, algorithm/pseudocode, design decisions |
| 5 | Experiments | Settings → Results → Discussion & Analysis (including limitations) |
| 6 | Conclusion | Summary, key findings, what they mean beyond the abstract, future work |
| — | Acknowledgments | Funding, collaborators (remove during anonymous review, restore for camera-ready) |

**Related Work placement depends on the venue.** The table above is the default. For NeurIPS, ICML, ICLR, AAAI, COLM and similar ML conferences, place Related Work just before the Conclusion, so the introduction runs straight into the method: 1 Introduction, 2 Preliminaries / System Model (only if needed), then approach, experiments, Related Work, Conclusion. Keep it to 2–4 paragraphs, each opened by an inline topic heading. Move it back after the Introduction only when a reader cannot follow the method without it. The comparison table moves with it.

**Section management rules:**
- **Maximum 6 numbered sections** — do not proliferate top-level headings <!-- policy:PAPER.SECTION_HEADINGS_MAX_6 -->
- Each `\subsection` must justify its existence with ≥ 2 substantive paragraphs of content
- If a subsection is thin (< 2 paragraphs), demote to inline heading: `\noindent\textbf{Heading.}` followed by text on the same line
- Same rule applies to `\subsubsection` — thin content uses `\noindent\textbf{}` instead
- Never create a sub(sub)section containing only one paragraph or a single short list

**RQ-driven experiments (when to use):**
- For **AI-security / empirical / measurement** papers (and any eval with ≥3 *heterogeneous* dimensions), drive §5 with numbered RQs — each subsection answers exactly one RQ, owns a cluster of figures/tables, and closes with a takeaway box carrying the load-bearing number. Full convention + boundary lives in `policy/profiles/security-ccs.md` (RQ-Driven Numerical Evaluation).
- For **pure ML/theory** papers (NeurIPS/ICML/ICLR) whose eval is homogeneous (one central claim, same metric across settings), the native idiom is **Main Results → Ablations → Analysis**; do not force explicit `RQ1…RQn` headers. Keep the *principle* (every experiment traces to a claim) without the heavy labeling — a claims-to-experiments mapping achieves the same closure.

**Bibliography rules:**
- **Default to BibTeX** (not BibLaTeX) — use `\bibliographystyle{...}` + `\bibliography{refs}` with `bibtex main` compilation. Most top venue templates (NeurIPS, ICML, ICLR, ACL) use BibTeX by default.
- Store all entries in a single `.bib` file (e.g., `refs.bib` or `references.bib`)
- NEVER generate BibTeX entries from memory — always fetch programmatically via DOI/Semantic Scholar (see citation-verification skill) <!-- policy:CITE.VERIFY_VIA_API --> <!-- policy:BIBTEX.CONSISTENT_CITATION_KEY_FORMAT -->
- Every citation on a concrete claim must have verifiable support: quote → exact text + locator, paraphrase → matching source span + page/§. No source access → general-contribution cite only + `[CLAIM NOT VERIFIED]`; never invent quotes/pages; if the cited paper is wrong, suggest the real one (see citation-verification skill) <!-- policy:CITE.CLAIM_SUPPORT_REQUIRED -->
- Compilation order: `pdflatex → bibtex → pdflatex → pdflatex`

**Punctuation rules (anti-AI):**
- **Em-dash (`---`)**: Zero allowed — not even one. Do NOT use em-dashes for parenthetical insertions. Instead use: (1) a new sentence, (2) a relative clause (`, which...`), or (3) parenthetical commas. Any em-dash is a strong AI signal. En-dash (`--`) for ranges/compounds is fine. <!-- policy:PROSE.EM_DASH_RESTRICTION -->
- **Colon (`:`)**: Do NOT use colons to introduce 3+ item inline enumerations (e.g., "X: A, B, and C"). Instead break into separate sentences or use "such as"/"including". Exception: numbered step lists ("(1)...(2)...") and formal definitions are standard.
- See `writing-anti-ai` skill, Patterns #13 and #13b for detailed examples and fix strategies.

---

**Step 3: Write Abstract (5-Sentence Formula)**

Adapted from Sebastian Farquhar (DeepMind), whose fifth sentence asks for the most remarkable number:

```
1. What you achieved: "We introduce...", "We prove...", "We demonstrate..."
2. Why this is hard and important
3. How you do it (with specialist keywords for discoverability)
4. What evidence you have
5. Your main finding in one plain sentence (a number is optional)
```

**Delete** generic openings like "Large language models have achieved remarkable success..."

**Step 4: Write Introduction (→ §1, 1-1.5 pages max)**

Must include:
- 2-4 bullet contribution list (max 1-2 lines each in two-column format)
- Each contribution answers a gap or challenge the introduction states: it supplies what the gap says is missing or overcomes what the challenge says is hard; a shared topic is not enough
- Clear problem statement
- Brief approach overview
- Methods should start by page 2-3 maximum

> **Section-Level Guardrail Sweep (Steps 5-10):** After drafting each section, run `bash policy/lint.sh --fix .` from the paper directory to auto-fix safe guardrail violations (filler phrases, copula dodges, etc.) before moving to the next section. This catches mechanical issues early and avoids accumulation at Step 11.

> **⚠️ MANDATORY: Guardrail Checklist.** During all writing steps (5-10), actively avoid the prohibited patterns listed in `policy/guardrail-checklist.md`. This is a compact (~200 token) reference of 18 guardrail rules. Prevention during writing is cheaper than post-hoc fixing. <!-- policy:guardrail-checklist -->

**Step 5: Write Background & Related Work (→ §2; at ML conferences, Related Work goes just before the Conclusion)**

This section combines foundational knowledge and positioning against existing work. At an ML conference, split it: preliminaries stay before the method and Related Work follows "Related Work placement depends on the venue" above.

**Structure:**

```
\section{Background and Related Work}

\subsection{Preliminaries}          % Definitions, notation, formal setup
  [Only if enough content for ≥ 2 paragraphs; otherwise use \noindent\textbf{Preliminaries.}]

\subsection{[Topic Group A]}        % e.g., "Federated Learning"
  [Methodological grouping of related work]

\subsection{[Topic Group B]}        % e.g., "Privacy-Preserving ML"
  [Methodological grouping of related work]
```

**Writing principles:**
- Organize methodologically, NOT paper-by-paper
- **Good:** "One line of work uses Floogledoodle's assumption [refs] whereas we use Doobersnoddle's assumption because..."
- **Bad:** "Snap et al. introduced X while Crackle et al. introduced Y."
- Cite generously — reviewers likely authored relevant papers
- End with a clear **positioning statement**: how your work differs from and advances beyond existing approaches

**REQUIRED: Include a qualitative comparison table.** This table uses **symbols** (✓ / ✗ / ◐) or qualitative labels (High / Medium / Low) to compare features/properties — **NOT numerical values**. Numerical results belong in §5 Experiments. Use templates from `references/latex-style-guide.md`:
- **Feature Comparison Matrix** (✓/✗/◐ style) — for binary or ternary feature comparison
- **Qualitative Comparison Table** (multi-column text descriptions) — for nuanced differences
- For ✓/✗/◐ style matrices, define `\cmark/\xmark/\pmark` with `pifont` + `xcolor` in preamble (avoid template/package-default symbol commands that can conflict) <!-- policy:LATEX.CMARK_XMARK_PMARK_MACROS -->

> **Table scope separation**: §2 comparison table = qualitative properties (supports X? has property Y?). §5 experiment tables = quantitative metrics (accuracy, F1, latency). Both cover the same baselines and dimensions, but at different granularity levels.

**Step 6: Write System Model (→ §3)**

This section formally defines **what you are solving** and **under what assumptions**.

**MANDATORY: Notation Table.** This section MUST open with a notation table (`Table~\ref{tab:notation}`) that defines all symbols used throughout the paper. This table is the single source of truth — all subsequent sections (Methods, Experiments, Discussion) must use notation consistent with this table. <!-- policy:LATEX.NOTATION_CONSISTENCY -->

Best practices for the notation table:
- Use `threeparttable` + `\resizebox{\linewidth}{!}` for clean formatting
- Two columns: `Symbol | Meaning`
- Group by logical section using `\midrule` separators and optional `\cellcolor` for visual grouping (e.g., main text symbols vs. complexity analysis symbols)
- Add `\begin{tablenotes}` to explain grouping logic
- Place at `[t]` position for top-of-page placement

```latex
\begin{table}[t]
\caption{Notations}
\label{tab:notation}
\centering
\vspace{5pt}
\begin{threeparttable}
\resizebox{\linewidth}{!}{%
\begin{tabular}{cl}
\toprule
\textbf{Symbol} & \multicolumn{1}{c}{\textbf{Meaning}} \\
\midrule
\cellcolor{pink!25} $x$ & Input data point. \\
\cellcolor{pink!25} $\theta$ & Model parameters. \\
% ... main text symbols ...
\midrule
\cellcolor{yellow!10} $\mathcal{O}(\cdot)$ & Asymptotic complexity. \\
% ... analysis-only symbols ...
\bottomrule
\end{tabular}%
}
\begin{tablenotes}
\scriptsize
\item Upper part: notations in the main text; lower part: complexity analysis.
\end{tablenotes}
\end{threeparttable}
\end{table}
```

**Components** (include all that apply to the paper context):

- **Problem Definition**: Formal mathematical formulation (input space, output space, objective function, constraints)
- **System Architecture**: High-level architecture — participants, components, communication topology
- **Workflow Overview**: End-to-end pipeline — stages, data flow between components
- **Threat Model** (security/privacy papers): Attacker capabilities, attack surface, trust assumptions, security goals
- **Assumptions**: Explicit list (e.g., "honest-but-curious server", "IID data distribution")

**Guidelines:**
- All notation in subsequent sections MUST match `Table~\ref{tab:notation}` — never introduce a symbol without defining it in the notation table first
- The notation table is a lookup, not an explanation: at a symbol's first use in the text, still say where it comes from and what it does there <!-- policy:PROSE.EQUATION_EXPLANATION -->
- Use `\begin{equation}...\end{equation}` for display equations; do not use raw `$$...$$` or `\[...\]` <!-- policy:LATEX.EQ.DISPLAY_STYLE -->
- Inline equations can use `$...$`
- In math mode, if a variable-like token has more than 3 letters, write it with `\text{}` (e.g., `\text{score}`, `\text{total_loss}`), not italic math identifiers <!-- policy:LATEX.VAR.LONG_TOKEN_USE_TEXT -->
- Keep the scope tight — this section defines the problem, NOT the solution (§4)
- For non-security papers, this section may be titled "Problem Setup" or "Problem Formulation"
- If the system model is simple enough (e.g., standard supervised learning), it may be demoted to a subsection of §2 or §4

> **MANDATORY: Generate at least one non-experimental conceptual figure for this section.** Use `paper-figure-generator` skill to create the diagram via AutoFigure-Edit (brief.md → method.txt → generate SVG → convert to PDF). Select from `system-overview`, `pipeline`, `threat-model`, or `architecture` layout as appropriate.
>
> This figure is usually Figure 2 (after Figure 1). If one figure is insufficient, add Figure 3+ for mechanism/protocol details (e.g., synchronization/recovery flow, chained verification steps), and still keep them in the conceptual diagram track (AutoFigure-Edit). Do NOT proceed to Step 7 without producing the required conceptual figure(s).
>
> **MANDATORY OUTPUT for Step 6:**
> - [ ] Notation table (`Table~\ref{tab:notation}`) with all symbols used in the paper
> - [ ] LaTeX text for §3 (problem definition + architecture + threat model as applicable)
> - [ ] Architecture/workflow conceptual figure file(s) (via `paper-figure-generator`, SVG→PDF)
> - [ ] `\label{fig:system-model}` reference in the LaTeX text

**Step 7: Write Methods / Our Approach (→ §4)**

Method presents the **mechanism**, and the reproduction detail goes where it does not bury it. <!-- policy:PAPER.METHOD_INSTANTIATION_SEPARATION --> <!-- policy:PAPER.METHOD_NOVELTY_WEIGHT -->
- **Problem setup that points at the difficulty.** Inputs, outputs and objective, plus the property of the problem that makes the standard approach fail, so the novel mechanism arrives as the answer to it.
- **The novel mechanism gets the space.** For each new design state what it does, **why this design** (why the standard alternative fails here), and where it sits in the data flow (where its input comes from, where its output goes). This is the part a reviewer reads for.
- **Standard components in one sentence and a citation**, expanded only where the paper departs from the standard, and then with the reason.
- **Symbols, not values.** Hyperparameters appear as symbols with what they trade off. Their values, the backbones, optimiser settings, prompts and hardware go in the `Implementation Details` paragraph of the Experiments section's first subsection (`\subsection{Experimental Settings}`, Step 9); exhaustive lists go in the appendix. Test: changing it changes what the method is, or only how this experiment ran? Definitional constants and values derived by the analysis stay.
- **No results in Method.** Final design decisions only; ablations and numbers go in §5 Experiments.

Every moved detail must still have a home, so reproducibility is kept. "Is Method complete enough to reproduce?" is the wrong question to revise against: asked over several rounds, it piles detail into Method until the contribution disappears. Ask instead whether every detail has a home.

**Equations in the data flow** <!-- policy:PROSE.EQUATION_EXPLANATION -->: introduce each key equation by what it computes and why the method needs it here; for each new symbol, say where it comes from and what it does in this equation (a where-clause that would still be true pasted under another paper's equation says nothing); between consecutive displayed equations, state the operation that gets from one to the next. Do not write one sentence per equation.

**Algorithm / Pseudocode** (if your method involves a non-trivial procedure):

Follow the Algorithm Presentation Pattern from `references/knowledge/structure.md`:
1. High-level overview first (1-2 paragraphs explaining intuition)
2. Mathematical formulation (objective function, constraints)
3. Algorithm pseudocode block (`algorithm` + `algorithmic` LaTeX packages)
4. Implementation details (practical choices not captured in pseudocode)

Pseudocode guidelines:
- Use `\begin{algorithm}[t]` with `\caption{}` and `\label{alg:name}`
- Number lines with `\algorithmic[1]` for easy reference in text
- Keep pseudocode at the right abstraction level — highlight what is **novel**, abstract away standard operations (e.g., "Train with SGD" not 10 lines of gradient update) <!-- policy:PROSE.PSEUDOCODE_ABSTRACTION -->
- Use consistent notation: once math notation is established, the pseudocode must reuse those symbols (`θ ← θ − η∇L(θ)`, not verbose prose steps), not restate operations in natural language <!-- policy:PROSE.PSEUDOCODE_ABSTRACTION -->
- If the algorithm is short (< 5 lines), inline description may suffice; reserve `Algorithm` floats for procedures with ≥ 5 steps or non-obvious control flow
- For crypto-oriented security papers, present the core protocol as a structured construction (e.g., `Construction 1`) with explicit `Primitives`, `Parameters`, and named procedures (`Setup/Commit/Verify` or equivalent) <!-- policy:PROSE.CRYPTO_CONSTRUCTION_TEMPLATE -->

**Cross-reference style (mandatory in manuscript text):** <!-- policy:REF.CROSS_REFERENCE_STYLE -->
- Figure: `Fig.~\ref{...}`
- Table: `Table~\ref{...}`
- Section: `\S\ref{...}`
- Appendix: `\textbf{Appendix~\ref{...}}`
- Equation: `\eqref{...}`
- Algorithm: `Algorithm~\ref{...}`
- Listing: `Listing~\ref{...}`

**Step 8: Experiment Workflow (Plan → Execute → Analyze)**

**This is the critical step most automated workflows skip.** Before writing §5, you MUST complete all three sub-steps below and produce their mandatory outputs. Do NOT skip ahead to Step 9.

---

**8a. Design Experiment Plan (Contribution-Aligned):**

Identify contribution paradigm and match evidence standard:

| Paradigm | Evidence Standard | Typical Evaluation |
|----------|------------------|-------------------|
| **New Method/Algorithm** | Quantitative superiority on established benchmarks | Accuracy/F1/BLEU vs baselines, ablation studies, convergence analysis, complexity analysis |
| **New System** | End-to-end performance + component analysis | Throughput/latency/cost, scalability experiments, real deployment metrics |
| **New Dataset/Benchmark** | Utility demonstration + quality analysis | Baseline results, inter-annotator agreement, dataset statistics, bias analysis |
| **New Measurement/Analysis** | Reproducibility + insight validity | Statistical tests, effect sizes, multiple datasets, robustness checks |
| **New Theory/Framework** | Formal proofs + empirical validation | Synthetic experiments confirming predictions, real-world case studies |
| **User Study / HCI** | External validity + qualitative rigor | IRB approval, participant demographics, interview coding, thematic analysis, mixed methods |
| **Security/Privacy** | Threat model coverage + attack/defense evaluation | Attack success rates, defense overhead, adversarial robustness, formal guarantees |

Generate experiment plan and **present to user for explicit confirmation before proceeding**:

```
Experiment Plan:
1. Main Evaluation
   - Claim it supports: [from Step 1 contribution]
   - Datasets: [specific names, sizes, splits]
   - Baselines: [at least 3-5 strong, recent baselines from venue norms]
   - Metrics: [primary + secondary, with direction ↑/↓]
   - Statistical methodology: [seeds, runs, error bars type]

2. Ablation Study
   - Components to ablate: [each key design choice]
   - Expected insight: [what each ablation reveals]

3. Analysis Experiments
   - Sensitivity / qualitative / efficiency analysis

4. [Paradigm-specific experiments]
   - User study protocol / Attack evaluation / Scalability test / etc.
```

Validate alignment — for each experiment, verify: `Claim (Step 1) → Experiment Design → Expected Evidence → Planned Figure/Table`. If any claim lacks support, add experiments. If any experiment doesn't support a claim, move to appendix.

为计划中的每个实验指派**四种职责之一**（① 证明核心方法有效 ② 说明优势从何而来 ③ 在目标场景展示价值 ④ 排除最可能的替代解释），全文至少要有一个实验承担职责 ④——先用一句话写出 reviewer 最可能提出的竞争解释（更长训练预算 / 更大模型 / 调过的超参 / 更宽松评测协议 / 数据泄漏），再给出消掉它的对照。指派不上的实验按序处置：重设计 → 弱化为附录 → 删除；已跑过但结果不利的实验不走这条阶梯，照 `EXP.RESULTS_STATUS_DECLARATION_REQUIRED` 如实报告。 <!-- policy:EXP.EXPERIMENT_ROLE -->

> **GATE: Do NOT proceed to 8b until the user confirms the experiment plan.**
>
> **Execution mode gate**: if user already specifies execution mode at the beginning of the task, use it directly and do not ask again. Otherwise, ask once before 8b:
> - `ACTUAL_RUN`: run experiments and use only actual executed results
> - `FABRICATED_PLACEHOLDER`: write complete runnable code first, then allow placeholder draft artifacts with mandatory fabricated disclosure <!-- policy:EXP.FABRICATED_RESULTS_CAPTION_DISCLOSURE --> <!-- policy:EXP.RESULTS_STATUS_DECLARATION_REQUIRED -->

---

**8b. Execute Experiments:**

**Write experiment code NOW.** Whether to run immediately depends on execution mode.

Concrete actions (execute in order):
1. **Write experiment scripts**: Python files using the project's codebase and config system (Hydra/OmegaConf), with `set_seed()` at entry point
2. **Write launch script**: one command/pipeline to run all planned experiments end-to-end
3. **If `ACTUAL_RUN`**: run scripts, capture stdout/stderr, collect raw results, log metadata
4. **If `FABRICATED_PLACEHOLDER`**: stop at implementation stage in this round; do not claim results are executed

**Python tooling**: All experiment scripts default to `uv` for execution and dependency management:
- Run scripts: `uv run python train.py` or `uv run script.py`
- Add dependencies: `uv add torch transformers` (updates `pyproject.toml`)
- Sync environment: `uv sync`
- Record environment: `uv pip freeze > requirements.txt`

```python
import random, numpy as np, torch

def get_device() -> torch.device:
    """Auto-detect best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Usage: every experiment script must call both at entry point
device = get_device()
set_seed(42)
model = model.to(device)
```

Reproducibility requirements (per `rules/experiment-reproducibility.md`):
- Save Hydra config to outputs directory (auto-save enabled by default)
- Record environment: `uv pip freeze > requirements.txt`, log GPU info
- Checkpoint naming: `best_model.pt`, `checkpoint_epoch_N.pt`, `checkpoint_latest.pt`
- Record dataset hash or version tag

> **Compute constraint handling**:
> If experiments require HPC or long GPU time beyond the current environment, you MUST still write complete runnable scripts + launch script in this round.
> - `ACTUAL_RUN`: wait for raw results from direct/user execution before analysis
> - `FABRICATED_PLACEHOLDER`: you may draft placeholder artifacts, but every non-actual result must be explicitly disclosed in subsection status + caption <!-- policy:EXP.RESULTS_STATUS_DECLARATION_REQUIRED --> <!-- policy:EXP.FABRICATED_RESULTS_CAPTION_DISCLOSURE -->
>
> **GATE**:
> - `ACTUAL_RUN`: Do NOT proceed to 8c until raw result files (CSV/JSON/logs) exist.
> - `FABRICATED_PLACEHOLDER`: Do NOT present placeholders as actual execution outputs.

---

**8c. Analyze Results and Generate Figures/Tables:**

Use `results-analysis` skill with mode-specific behavior:
- **ACTUAL_RUN**: analyze real outputs and generate actual figures/tables.
- **FABRICATED_PLACEHOLDER**: generate draft placeholders only; mark every placeholder result as fabricated in caption and subsection status declaration. <!-- policy:EXP.FABRICATED_RESULTS_CAPTION_DISCLOSURE --> <!-- policy:EXP.RESULTS_STATUS_DECLARATION_REQUIRED -->

Concrete actions:
1. **(ACTUAL_RUN)** Load raw results from 8b output files
2. **(ACTUAL_RUN)** Run statistical tests (significance, confidence intervals — see `results-analysis` skill)
3. **Generate figures** (save as PDF) and/or **generate LaTeX table code** based on data characteristics:

| Data Characteristic | Best Visualization | Tool |
|--------------------|-------------------|------|
| Trend / convergence over time | Line plot | matplotlib |
| Distribution / outliers | Box plot or violin plot | matplotlib/seaborn |
| Multi-objective tradeoff | Pareto front or scatter matrix | matplotlib |
| Ablation / component contribution | Bar chart or waterfall chart | matplotlib |
| Attention / feature importance | Heatmap | matplotlib/seaborn |
| High-dimensional embeddings | t-SNE / UMAP scatter | matplotlib |

**Figures vs tables:**
- **Figures**: Sparse data, trends/distributions, < 20 data points per comparison
- **Tables** (`booktabs` + `\resizebox`): Dense numerical results, many metrics (5+) and/or many baselines (5+), `table*` for large comparison matrices <!-- policy:TABLE.BOOKTABS_FORMAT -->

**Figure file rule: 1 file = 1 figure.** Do NOT use `plt.subplots()` to combine multiple plots into one image. Each individual plot must be saved as a separate file. Composite layouts (side-by-side comparison, multi-condition grids) are handled in LaTeX via `\subfigure` — not in Python. <!-- policy:FIG.ONE_FILE_ONE_FIGURE -->

```python
# CORRECT: one file per plot
fig, ax = plt.subplots(1, 1, figsize=(4, 3))
ax.plot(...)
fig.savefig('imgs/runtime_batch32_ratio0p2.pdf', bbox_inches='tight')

# WRONG: do NOT combine subplots in Python
fig, axes = plt.subplots(1, 4, figsize=(16, 3))  # ← NEVER do this
```

**Shared legend**: If multiple sub-figures share the same legend, save the legend as a separate image file and include it above the subfigures in LaTeX (see subfigure template in Step 9).

**Figure quality**: Use `scientific-figure-making` skill（`apply_publication_style()` + `finalize_figure()`）— handles font sizing, palette, line width, and PDF vector export. See `skills/scientific-figure-making/references/api.md` for the full API.

> **MANDATORY OUTPUT for Step 8:**
> - [ ] Experiment plan document (confirmed by user in 8a)
> - [ ] Complete runnable experiment scripts + launch script (produced in 8b)
> - [ ] `ACTUAL_RUN`: raw result files + actual figure/table artifacts
> - [ ] `FABRICATED_PLACEHOLDER`: placeholder figure/table artifacts with explicit fabricated disclosure
>
> **If any required output is missing, STOP and address it.**

**Step 9: Write Experiments Section**

The Experiments section number depends on the paper (e.g., §5 or §6). The structure below is fixed regardless of section number.

**Section opening** (1-2 short paragraphs):
Summarize what experiments were conducted and why, before diving into details. This gives readers a roadmap of the experimental evaluation.

---

**\subsection{Experimental Settings}**

Use `\smallskip\noindent\textbf{}` fourth-level headings to organize (NOT `\subsubsection`):

```latex
\subsection{Experimental Settings}

\smallskip\noindent\textbf{Datasets.} We evaluate on three benchmarks: ...

\smallskip\noindent\textbf{Baselines.} We compare against five methods: ...

\smallskip\noindent\textbf{Metrics.} We report accuracy, F1 score, and ...

\smallskip\noindent\textbf{Implementation Details.} All experiments use PyTorch ...
We set the learning rate to ... Hyperparameter search ranges are in Appendix~\ref{app:hyperparams}.
All experiments run on [GPU type] for [total hours]. Seeds: ... <!-- policy:REPRO.COMPUTE_RESOURCES_DOCUMENTED --> <!-- policy:REPRO.RANDOM_SEED_DOCUMENTATION -->
```

---

**\subsection{Experimental Results}** <!-- policy:EXP.RESULTS_SUBSECTION_STRUCTURE -->

Use `\subsubsection` for each experiment group. **Every** `\subsubsection` MUST:
1. `\ref` to its corresponding figure or table (e.g., "as shown in Table~\ref{tab:main}" or "Fig.~\ref{fig:convergence} shows...")
2. End with a **Takeaway box** summarizing the key finding: <!-- policy:EXP.TAKEAWAY_BOX -->
3. If the subsection contains non-executed placeholder results, add subsection-level status declaration comment and red uppercase fabricated disclosure in each related caption. <!-- policy:EXP.RESULTS_STATUS_DECLARATION_REQUIRED --> <!-- policy:EXP.FABRICATED_RESULTS_CAPTION_DISCLOSURE -->

```latex
\begin{center}
\fbox{%
  \begin{minipage}{0.9\linewidth}
  \textbf{Takeaway ([concise title]).} [1-2 sentence summary of the key finding
  from this experiment, written as a self-contained statement.]
  \end{minipage}
}
\end{center}
```

Example structure:

```latex
\subsection{Experimental Results}

\subsubsection{Main Performance Comparison}
Table~\ref{tab:main} presents ... [analysis of results] ...
\begin{center}
\fbox{\begin{minipage}{0.9\linewidth}
\textbf{Takeaway (state-of-the-art on all benchmarks).} Our method
outperforms all baselines on three datasets, with ...
\end{minipage}}
\end{center}

\subsubsection{Ablation Study}
To validate each component's contribution, we ... Table~\ref{tab:ablation} ...
\begin{center}
\fbox{\begin{minipage}{0.9\linewidth}
\textbf{Takeaway (both modules are necessary).} Removing either module
degrades performance by ...
\end{minipage}}
\end{center}

\subsubsection{Convergence Analysis}
Fig.~\ref{fig:convergence} shows ... [analysis] ...
\begin{center}
\fbox{\begin{minipage}{0.9\linewidth}
\textbf{Takeaway (fast convergence).} Our method converges in ...
\end{minipage}}
\end{center}
```

**Subfigure template** — when a `\subsubsection` needs multiple related plots (e.g., varying a parameter), use `\subfigure` with separate image files (1 file = 1 plot, never Python subplots):

```latex
\begin{figure*}[!t]
    \centering
    % Shared legend (if applicable) — saved as a separate image file
    \begin{minipage}[c]{1\textwidth}
      \centering
      \includegraphics[width=7in]{imgs/legend.pdf}
    \end{minipage}
    \vspace{-15pt}
    \\
    \subfigure[\shortstack{\small condition A}]{
    \begin{minipage}[t]{0.235\textwidth}
    \centering
    \includegraphics[width=1.8in]{imgs/result_condA.pdf}
    \end{minipage}
    \label{fig:result_condA}
    }
    \subfigure[\shortstack{\small condition B}]{
    \begin{minipage}[t]{0.235\textwidth}
    \centering
    \includegraphics[width=1.8in]{imgs/result_condB.pdf}
    \end{minipage}
    \label{fig:result_condB}
    }
    % Add more \subfigure blocks as needed
    \caption{Description of what the figure shows across conditions.
    The legend applies to all subgraphs.}
    \label{fig:result_comparison}
\end{figure*}
```

**Subfigure guidelines:**
- **No lone subfigure on a row**: experiment figures use 2 side-by-side (1×2) or a 4+ grid (2×2, 2×3, …). A single subfigure stranded on its own row is a demerit — pair it with the same experiment's other metric, fold it into the grid, or inline it into prose <!-- policy:FIG.EXPERIMENT_SUBFIGURE_LAYOUT -->
- **Single-column first**: default to `figure`; go `figure*` (full width) only when the panels are dense enough to need `\textwidth`. A sparse full-width figure that a single column would fit is a demerit <!-- policy:FIG.COLUMN_WIDTH_JUSTIFICATION -->
- Each subfigure has its own `\label` for individual `\ref` in text
- Shared legend as a separate image file at the top, with `\vspace{-15pt}` to reduce gap
- `\shortstack` in subfigure captions for multi-line condition labels

**Rules:**
- Quantitative tables use error bars (mean ± std, n runs) and complement the qualitative comparison table in Background & Related Work (same baselines, concrete numbers) <!-- policy:EXP.ERROR_BARS_REQUIRED -->
- **Ablation studies belong HERE** (as a `\subsubsection` of Results), NOT in Discussion <!-- policy:EXP.ABLATION_IN_RESULTS -->
- Each `\subsubsection` must have enough content (≥ 2 paragraphs + takeaway box) <!-- policy:EXP.TAKEAWAY_BOX -->

---

**\subsection{Discussion and Analysis}**

Opens with 1-2 paragraphs introducing what aspects need deeper analysis and why, then uses `\subsubsection` for each topic.

**Mathematical rigor requirement:** Discussion and Analysis must provide **reliable, theoretically grounded analysis** wherever possible. Do not make vague claims — back them up with mathematical expressions, formal arguments, or references to established theory. All notation MUST match the notation table (`Table~\ref{tab:notation}`).

```latex
\subsection{Discussion and Analysis}

[1-2 paragraphs: overview of key discussion points and motivation]

\subsubsection{Security Analysis}
% Formal security arguments: reduction proofs, game-based definitions,
% or structured threat coverage analysis with references to §3 threat model.
...

\subsubsection{Complexity Analysis}
% MUST provide Big-O complexity bounds for time and space.
% Use notation from Table~\ref{tab:notation}.
% Example:
% "The per-query cost is $\mathcal{O}(|\mathcal{P}| \cdot C_{\max}^2 \cdot T)$
%  where $|\mathcal{P}|$ is the number of eligible edges,
%  $C_{\max} = \max_\ell C_\ell$ is the largest channel width,
%  and $T$ is the probe set size."
% Compare with baseline complexity when applicable.
...

\subsubsection{Limitations}
State where each result stops holding: the assumption, scale, language,
or setting it was measured under. Each item names the result it bounds.
Each item also says why a reader would raise it and what it changes
about reading the result. No resource excuses, no defences that rest on
assertion instead of the paper's evidence.
...

\subsubsection{Real-World Applicability}
...
```

**Complexity Analysis guidelines:**
- Provide Big-O bounds for both **time** and **space** complexity
- Break down by algorithm phase if multi-stage (e.g., "Stage 1: $\mathcal{O}(n \log n)$, Stage 2: $\mathcal{O}(n^2 d)$")
- Compare against baseline methods' complexity in a mini table or inline comparison
- Use exact variable names from `Table~\ref{tab:notation}` — never introduce ad-hoc symbols
- If full analysis is lengthy, provide summary bounds in main text and defer proofs to Appendix with `\ref`

**Limitations are the boundaries of the findings, not of the effort** <!-- policy:PAPER.LIMITATION_NECESSITY -->: an item that names no result it bounds ("due to limited compute we could not…", "one might argue…; however…") is either rewritten as the boundary it hides or cut. A bullet that states a fact about the paper's own design, data or checks is not such an item: it is completed, never cut. Each item that stays, including a pre-empted reviewer concern answered with the paper's own evidence, states three things: why a reader would raise it (the result or design choice it concerns), the fact or check that bears on it, and what it changes about reading that result. A bullet that only lists what the authors did is unfinished. There is no minimum count, and no genuine boundary is dropped.

**What belongs here:** Security analysis, complexity analysis, limitations, real-world applicability, failure mode analysis, scalability discussion.

**What does NOT belong here:**
- Ablation studies → go in Experimental Results <!-- policy:EXP.ABLATION_IN_RESULTS -->
- Ethics considerations, open science, GenAI tools usage → go AFTER Conclusion (see Step 10)

---

**Page limit notes** (critical — some venues treat limitations specially): <!-- policy:SUBMIT.PAGE_LIMIT_STRICT -->
- **NeurIPS**: Limitations section does NOT count toward page limit (can be extracted as standalone after Conclusion) <!-- policy:ETHICS.LIMITATIONS_SECTION_MANDATORY -->
- **ICML**: Broader Impact Statement required after conclusion, outside page limit
- **ICLR**: Mandatory Limitations section (can stay as subsection or standalone) <!-- policy:ETHICS.LIMITATIONS_SECTION_MANDATORY -->
- **ACL**: Mandatory Limitations section, does NOT count toward page limit <!-- policy:ETHICS.LIMITATIONS_SECTION_MANDATORY -->

> If a venue **requires** a standalone Limitations section, extract it from Discussion and place after Conclusion. This does not add to the section count since it's typically unnumbered or outside the page limit.

**Step 10: Write Conclusion and Post-Conclusion Declarations**

**Conclusion (§6 or last numbered section):**

Structure:
- **Single paragraph only**: Include summary + key findings + future work in one cohesive paragraph <!-- policy:PAPER.CONCLUSION_SINGLE_PARAGRAPH -->

Guidelines:
- Do NOT introduce new information or results
- **Go beyond the abstract**: restate the key results briefly, then add at least one thing the abstract does not contain, such as an implication, an interpretation of why the result holds, or a concrete open direction. The added point must follow from evidence in the paper. A conclusion that only paraphrases the abstract fails
- Keep concise: typically 0.5-0.75 column in two-column format
- End on a forward-looking note

**Post-Conclusion Declarations** (unnumbered, after Conclusion, before References):

Place the following as needed (check venue requirements). Every availability promise is checked with the author first <!-- policy:SUBMIT.AVAILABILITY_COMMITMENT -->:

```latex
\section*{Ethics Considerations}
[If applicable: IRB approval, data privacy, potential misuse, dual-use concerns]

\section*{Open Science Statement}
[Code/data availability in the present tense with an anonymized link. A deferred or on-request
 promise ("upon acceptance", "available on request") goes in only if the author has confirmed it]

\section*{Use of Generative AI Tools}
[Disclosure of LLM usage in writing/coding, per venue policy. E.g., ICLR requires this.]

\section*{Acknowledgments}
[Funding, collaborators — remove during anonymous review, restore for camera-ready]
```

These are NOT counted in the 6 numbered sections and typically do NOT count toward page limits.

**Step 11: Paper Checklist & Final Review**

NeurIPS, ICML, and ICLR all require paper checklists. See `references/checklists.md` for complete venue-specific checklists.

**Venue-specific critical items:**
- **NeurIPS**: 16-item mandatory checklist, Broader Impact section
- **ICML**: Broader Impact Statement (after conclusion, outside page limit)
- **ICLR**: LLM disclosure required if LLMs used in research process
- **ACL**: Responsible NLP Research checklist, mandatory Limitations section

**Final pass before submission (two-phase review):**

1. **Step A — Guardrail Sweep** (auto-fix, no human gate needed):
   - Run `bash policy/lint.sh --fix .` to auto-fix safe guardrail violations (filler phrases, copula dodges, informal vocabulary, unicode arrows, vague attributions)
   - Run `bash policy/lint.sh --constraint-type guardrail .` to verify all guardrails clean
   - If assisted-level guardrail violations remain (intensifiers, em-dashes, etc.), review suggested fixes manually

2. **Step B — Guidance Review** (requires judgment):
   - Use `paper-self-review` skill for the full quality checklist (structure, logic, figures, math, experiments)
   - Run `bash policy/lint.sh --constraint-type guidance .` to check structural rules
   - Use `citation-verification` skill for reference validation
   - Use `writing-anti-ai` skill if needed for natural voice
   - Verify claim-evidence-figure alignment from Step 8a
   - Reader pass on the full draft: a fresh subagent reads it following `skills/claim-architecture-review/references/human-reader.md` and writes a new `reader-ledger.md`. Compare it with the Step 1b ledger: the draft should pay each expectation where the skeleton planned, in the same order. Report where it drifts. When the claims changed because the evidence pointed elsewhere (`PAPER.OUTCOME_LOGIC`), update the skeleton and rerun Step 1b on it instead of reporting the change as drift
   - Appendix check: every appendix item the main text points to exists; numbers, names and symbols changed in the main text are changed in the appendix too; every appendix section has text introducing its floats; no page holds one small float and a large blank. Appendices over 5 pages open with a table of contents
   - Layout check, last, once the content is final: read the compiled PDF page by page. Shorten a paragraph slightly when its last line holds only 1–3 words, without dropping a condition, number or claim. Pull back a paragraph whose last line spills alone onto the next page or column. Even out large gaps around floats by moving the float or adjusting `\vspace`, only where the venue's formatting policy allows it. Recompile and look again, because each fix shifts later pages
   - Check page limits, anonymization, supplementary materials <!-- policy:SUBMIT.PAGE_LIMIT_STRICT --> <!-- policy:ANON.DOUBLE_BLIND_ANONYMIZATION --> <!-- policy:SUBMIT.SECTION_NUMBERING_CONSISTENCY -->

3. **Step C — Release Check** (each time the paper is submitted or posted):
   - The abstract in the submission form and on arXiv matches the final PDF, with LaTeX commands (`\citet{}`, `\emph{}`, method-name macros) removed and math and links displaying correctly
   - arXiv publishes the full LaTeX source. Prepare the upload from a **copy** of the project: remove LaTeX comments, author-comment macros, unused figures, old `.tex`/`.bib` versions and rebuttal files, then compile the copy and compare its PDF with the original. The working source keeps its comments. Resolve every `[FABRICATED]` status comment before this step; never clear one by stripping it
   - After acceptance, add the venue to the arXiv comments field

> **Steps A and B must pass before submission.** When used with the orchestrator, `markStage('self_review', 'done')` enforces this via `validateGates()`.

---

## Writing Philosophy for Top ML Conferences

**This section distills the most important writing principles from leading ML researchers.** These aren't optional style suggestions—they're what separates accepted papers from rejected ones.

> "A paper is a short, rigorous, evidence-based technical story with a takeaway readers care about." — Neel Nanda

### The Sources Behind This Guidance

This skill synthesizes writing philosophy from researchers who have published extensively at top venues:

| Source | Key Contribution | Link |
|--------|-----------------|------|
| **Neel Nanda** (Google DeepMind) | The Narrative Principle, What/Why/So What framework | [How to Write ML Papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers) |
| **Sebastian Farquhar** (DeepMind) | 5-sentence abstract formula | [How to Write ML Papers](https://sebastianfarquhar.com/on-research/2024/11/04/how_to_write_ml_papers/) |
| **Gopen & Swan** | 7 principles of reader expectations | [Science of Scientific Writing](https://cseweb.ucsd.edu/~swanson/papers/science-of-writing.pdf) |
| **Zachary Lipton** | Word choice, eliminating hedging | [Heuristics for Scientific Writing](https://www.approximatelycorrect.com/2018/01/29/heuristics-technical-scientific-writing-machine-learning-perspective/) |
| **Jacob Steinhardt** (UC Berkeley) | Precision, consistent terminology | [Writing Tips](https://bounded-regret.ghost.io/) |
| **Ethan Perez** (Anthropic) | Micro-level clarity tips | [Easy Paper Writing Tips](https://ethanperez.net/easy-paper-writing-tips/) |
| **Andrej Karpathy** | Single contribution focus | Various lectures |
| **Zhuang Liu** (Princeton) | Conclusion beyond the abstract, paragraph length, appendix, release and figure checks | [Writing Guide](https://github.com/zlab-princeton-internal/writing-guide), [Figure Guide](https://github.com/zlab-princeton-internal/figure-guide) (CC BY 4.0, adapted) |

**For deeper dives into any of these, see:**
- [references/writing-guide.md](references/writing-guide.md) - Full explanations with examples
- [references/sources.md](references/sources.md) - Complete bibliography

### Time Allocation (From Neel Nanda)

Spend approximately **equal time** on each of:
1. The abstract
2. The introduction
3. The figures
4. Everything else combined

**Why?** Most reviewers form judgments before reaching your methods. Readers encounter your paper as: **title → abstract → introduction → figures → maybe the rest.**

### Writing Style Guidelines

#### Sentence-Level Clarity (Gopen & Swan's 7 Principles)

These principles are based on how readers actually process prose. Violating them forces readers to spend cognitive effort on structure rather than content.

| Principle | Rule | Example |
|-----------|------|---------|
| **Subject-verb proximity** | Keep subject and verb close | ❌ "The model, which was trained on..., achieves" → ✅ "The model achieves... after training on..." |
| **Stress position** | Place emphasis at sentence ends | ❌ "Accuracy improves by 15% when using attention" → ✅ "When using attention, accuracy improves by **15%**" |
| **Topic position** | Put context first, new info after | ✅ "Given these constraints, we propose..." |
| **Old before new** | Familiar info → unfamiliar info | Link backward, then introduce new |
| **One unit, one function** | Each paragraph makes one point | Split multi-point paragraphs |
| **Action in verb** | Use verbs, not nominalizations | ❌ "We performed an analysis" → ✅ "We analyzed" |
| **Context before new** | Set stage before presenting | Explain before showing equation |

**Full 7 principles with detailed examples:** See [references/writing-guide.md](references/writing-guide.md#the-7-principles-of-reader-expectations)

#### Micro-Level Tips (Ethan Perez)

These small changes accumulate into significantly clearer prose:

- **Minimize pronouns**: ❌ "This shows..." → ✅ "This result shows..."
- **Verbs early**: Position verbs near sentence start
- **Unfold apostrophes**: ❌ "X's Y" → ✅ "The Y of X" (when awkward)
- **Delete filler words**: "actually," "a bit," "very," "really," "basically," "quite," "essentially"

**Full micro-tips with examples:** See [references/writing-guide.md](references/writing-guide.md#micro-level-writing-tips)

#### Sentence Rhythm (anti-uniformity)

`PROSE.SENTENCE_LENGTH` 的 35 词是**上限**，不是配额。把每句都写到 20–25 词会得到一份逐句合格、整体像机器的稿子，因为句长均质本身就是 AI 痕迹。写作时按论点复杂度决定句长：简单断言写短，多条件的技术陈述写长。整节标准差 ≥10 词是**诊断**，不是要凑的数：不要为了拉方差并句，并出来的长句会重新长出从句链。 <!-- policy:PROSE.RHYTHM_VARIANCE -->

一句只挂一层从属结构：关系从句、句中插入语、第二个并列谓语叠了两个以上，就拆成各说一件事的句子，新句给具体主语（❌ "… both properties, which tells whether more paths will pay and, without labels, sets a budget …" ✅ "… both properties. The estimates predict whether more paths will pay, and without labels they set a budget …"）。 <!-- policy:PROSE.CLAUSE_CHAIN -->

写短句时守两条：句子要给出可检验的主张而不是预告后文（❌ "The difficulty is structural." ✅ "One shared vector field serves every trajectory."）<!-- policy:PROSE.ANNOUNCEMENT_SENTENCE -->；反驳要与铺垫合并成一句并由证据承担，不要拆成"设预期—短促击碎"两拍（❌ "One might expect X. It does not." ✅ "One might expect X, but 35× wider never lifts ρ⊥ past 0.2."）<!-- policy:PROSE.THEATRICAL_SPLIT -->

#### Word Choice (Zachary Lipton)

- **Be specific**: ❌ "performance" → ✅ "accuracy" or "latency" (say what you mean)
- **Eliminate hedging**: Drop "may" and "can" unless genuinely uncertain
- **Avoid incremental vocabulary**: ❌ "combine," "modify," "expand" → ✅ "develop," "propose," "introduce"
- **Delete intensifiers**: ❌ "provides *very* tight approximation" → ✅ "provides tight approximation" <!-- policy:PROSE.INTENSIFIERS_ELIMINATION -->

#### Precision Over Brevity (Jacob Steinhardt)

- **Consistent terminology**: Different terms for same concept creates confusion. Pick one and stick with it.
- **State assumptions formally**: Before theorems, list all assumptions explicitly
- **Intuition + rigor**: Provide intuitive explanations alongside formal proofs

### What Reviewers Actually Read

Understanding reviewer behavior helps prioritize your effort:

| Paper Section | % Reviewers Who Read | Implication |
|---------------|---------------------|-------------|
| Abstract | 100% | Must be perfect |
| Introduction | 90%+ (skimmed) | Front-load contribution |
| Figures | Examined before methods | Figure 1 is critical |
| Methods | Only if interested | Don't bury the lede |
| Appendix | Rarely | Put only supplementary details |

**Bottom line**: If your abstract and intro don't hook reviewers, they may never read your brilliant methods section.

---

## Conference Requirements Quick Reference

| Conference | Page Limit | Extra for Camera-Ready | Key Requirement |
|------------|------------|------------------------|-----------------|
| **NeurIPS 2025** | 9 pages | +0 | Mandatory checklist, lay summary for accepted |
| **ICML 2026** | 8 pages | +1 | Broader Impact Statement required |
| **ICLR 2026** | 9 pages | +1 | LLM disclosure required, reciprocal reviewing |
| **ACL 2025** | 8 pages (long) | varies | Limitations section mandatory |
| **AAAI 2026** | 7 pages | +1 | Strict style file adherence |
| **COLM 2025** | 9 pages | +1 | Focus on language models |

**Universal Requirements:**
- Double-blind review (anonymize submissions) <!-- policy:ANON.DOUBLE_BLIND_ANONYMIZATION -->
- References don't count toward page limit <!-- policy:SUBMIT.PAGE_LIMIT_STRICT -->
- Appendices unlimited but reviewers not required to read
- LaTeX required for all venues

**LaTeX Templates:** See [templates/](templates/) directory for all conference templates.

---

## Using LaTeX Templates Properly

### Workflow 4: Starting a New Paper from Template

**Always copy the entire template directory first, then write within it.**

```
Template Setup Checklist:
- [ ] Step 1: Copy entire template directory to new project
- [ ] Step 2: Verify template compiles as-is (before any changes)
- [ ] Step 3: Read the template's example content to understand structure
- [ ] Step 4: Replace example content section by section
- [ ] Step 5: Keep template comments/examples as reference until done
- [ ] Step 6: Clean up template artifacts only at the end
```

**Step 1: Copy the Full Template**

```bash
# Create your paper directory with the complete template
cp -r templates/neurips2025/ ~/papers/my-new-paper/
cd ~/papers/my-new-paper/

# Verify structure is complete
ls -la
# Should see: main.tex, neurips.sty, Makefile, etc.
```

**⚠️ IMPORTANT**: Copy the ENTIRE directory, not just `main.tex`. Templates include:
- Style files (`.sty`) - required for compilation
- Bibliography styles (`.bst`) - required for references
- Example content - useful as reference
- Makefiles - for easy compilation

**Step 2: Verify Template Compiles First**

Before making ANY changes, compile the template as-is:

```bash
# Using latexmk (recommended)
latexmk -pdf main.tex

# Or manual compilation
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

If the unmodified template doesn't compile, fix that first. Common issues:
- Missing TeX packages → install via `tlmgr install <package>`
- Wrong TeX distribution → use TeX Live (recommended)

**Step 3: Keep Template Content as Reference**

Don't immediately delete all example content. Instead:

```latex
% KEEP template examples commented out as you write
% This shows you the expected format

% Template example (keep for reference):
% \begin{figure}[t]
%   \centering
%   \includegraphics[width=0.8\linewidth]{example-image}
%   \caption{Template shows caption style}
% \end{figure}

% Your actual figure:
\begin{figure}[t]
  \centering
  \includegraphics[width=0.8\linewidth]{your-figure.pdf}
  \caption{Your caption following the same style.}
\end{figure}
```

**Step 4: Replace Content Section by Section**

Work through the paper systematically:

```
Replacement Order:
1. Title and authors (anonymize for submission)
2. Abstract
3. Introduction
4. Methods
5. Experiments
6. Related Work
7. Conclusion
8. References (your .bib file)
9. Appendix
```

For each section:
1. Read the template's example content
2. Note any special formatting or macros used
3. Replace with your content following the same patterns
4. Compile frequently to catch errors early

**Step 5: Use Template Macros**

Templates often define useful macros. Check the preamble for:

```latex
% Common template macros to use:
\newcommand{\method}{YourMethodName}  % Consistent method naming
\newcommand{\eg}{e.g.,\xspace}        % Proper abbreviations
\newcommand{\ie}{i.e.,\xspace}
\newcommand{\etal}{\textit{et al.}\xspace}
```

**Step 6: Clean Up Only at the End**

Only remove template artifacts when paper is nearly complete:

```latex
% BEFORE SUBMISSION - remove these:
% - Commented-out template examples
% - Unused packages
% - Template's example figures/tables
% - Lorem ipsum or placeholder text

% KEEP these:
% - All style files (.sty)
% - Bibliography style (.bst)
% - Required packages from template
% - Any custom macros you're using
```

### Template Pitfalls to Avoid

| Pitfall | Problem | Solution |
|---------|---------|----------|
| Copying only `main.tex` | Missing `.sty`, won't compile | Copy entire directory |
| Modifying `.sty` files | Breaks conference formatting | Never edit style files |
| Adding random packages | Conflicts, breaks template | Only add if necessary |
| Deleting template content too early | Lose formatting reference | Keep as comments until done |
| Not compiling frequently | Errors accumulate | Compile after each section |

### Quick Template Reference

| Conference | Main File | Key Style File | Notes |
|------------|-----------|----------------|-------|
| NeurIPS 2025 | `main.tex` | `neurips.sty` | Has Makefile |
| ICML 2026 | `example_paper.tex` | `icml2026.sty` | Includes algorithm packages |
| ICLR 2026 | `iclr2026_conference.tex` | `iclr2026_conference.sty` | Has math_commands.tex |
| ACL | `acl_latex.tex` | `acl.sty` | Strict formatting |
| AAAI 2026 | `aaai2026-unified-template.tex` | `aaai2026.sty` | Very strict compliance |
| COLM 2025 | `colm2025_conference.tex` | `colm2025_conference.sty` | Similar to ICLR |

---

## Conference Resubmission & Format Conversion

When a paper is rejected or withdrawn from one venue and resubmitted to another, format conversion is required. This is a common workflow in ML research.

### Workflow 3: Converting Between Conference Formats

```
Format Conversion Checklist:
- [ ] Step 1: Identify source and target template differences
- [ ] Step 2: Create new project with target template
- [ ] Step 3: Copy content sections (not preamble)
- [ ] Step 4: Adjust page limits and content
- [ ] Step 5: Update conference-specific requirements
- [ ] Step 6: Verify compilation and formatting
```

**Step 1: Key Template Differences**

| From → To | Page Change | Key Adjustments |
|-----------|-------------|-----------------|
| NeurIPS → ICML | 9 → 8 pages | Cut 1 page, add Broader Impact if missing |
| ICML → ICLR | 8 → 9 pages | Can expand experiments, add LLM disclosure |
| NeurIPS → ACL | 9 → 8 pages | Restructure for NLP conventions, add Limitations |
| ICLR → AAAI | 9 → 7 pages | Significant cuts needed, strict style adherence |
| Any → COLM | varies → 9 | Reframe for language model focus |

**Step 2: Content Migration (NOT Template Merge)**

**Never copy LaTeX preambles between templates.** Instead:

```bash
# 1. Start fresh with target template
cp -r templates/icml2026/ new_submission/

# 2. Copy ONLY content sections from old paper
# - Abstract text
# - Section content (between \section{} commands)
# - Figures and tables
# - Bibliography entries

# 3. Paste into target template structure
```

**Step 3: Adjusting for Page Limits**

When cutting pages (e.g., NeurIPS 9 → AAAI 7):
- Move detailed proofs to appendix
- Condense related work (cite surveys instead of individual papers)
- Combine similar experiments into unified tables
- Use `\subfigure` with smaller individual plots (1 file = 1 plot, composed in LaTeX)
- Tighten writing: eliminate redundancy, use active voice

When expanding (e.g., ICML 8 → ICLR 9):
- Add ablation studies reviewers requested
- Expand limitations discussion
- Include additional baselines
- Add qualitative examples

**Step 4: Conference-Specific Adjustments**

| Target Venue | Required Additions |
|--------------|-------------------|
| **ICML** | Broader Impact Statement (after conclusion) |
| **ICLR** | LLM usage disclosure, reciprocal reviewing agreement |
| **ACL/EMNLP** | Limitations section (mandatory), Ethics Statement |
| **AAAI** | Strict adherence to style file (no modifications) |
| **NeurIPS** | Paper checklist (appendix), lay summary if accepted |

**Step 5: Update References**

```latex
% Remove self-citations that reveal identity (for blind review)
% Update any "under review" citations to published versions
% Add new relevant work published since last submission
```

**Step 6: Addressing Previous Reviews**

When resubmitting after rejection:
- **Do** address reviewer concerns in the new version
- **Do** add experiments/clarifications reviewers requested
- **Don't** include a "changes from previous submission" section (blind review)
- **Don't** reference the previous submission or reviews

**Common Conversion Pitfalls:**
- ❌ Copying `\usepackage` commands (causes conflicts)
- ❌ Keeping old conference header/footer commands
- ❌ Forgetting to update `\bibliography{}` path
- ❌ Missing conference-specific required sections
- ❌ Exceeding page limit after format change

---

## Citation Workflow (Hallucination Prevention)

**⚠️ CRITICAL**: AI-generated citations have a high error rate. **Never write BibTeX from memory** — always fetch it programmatically via DOI / Semantic Scholar API, then verify. Google Scholar / WebSearch are for *locating* a paper, not for authoring BibTeX by hand. <!-- policy:CITE.VERIFY_VIA_API -->

### The Golden Rule

```
IF you cannot verify a citation programmatically (DOI / Semantic Scholar API):
    → Mark it [CITATION NEEDED] / [PLACEHOLDER - VERIFY]
    → Tell the scientist explicitly
    → NEVER invent a plausible-sounding reference
```

Per-citation checklist (every citation, no exceptions):
1. Locate the paper (WebSearch / Google Scholar) and confirm title, authors, year, venue.
2. Fetch BibTeX **programmatically** via DOI or the Semantic Scholar API — never hand-write it. <!-- policy:CITE.VERIFY_VIA_API -->
3. Verify the claim you are citing actually appears in the paper (quote → exact text + locator). <!-- policy:CITE.CLAIM_SUPPORT_REQUIRED -->
4. If any step fails → mark placeholder and inform the scientist; never guess.

**Full step-by-step workflow, query templates, and worked examples: see `references/citation-workflow.md` and the `citation-verification` skill.**

---

## Common Issues and Solutions

**Issue: Abstract too generic**

Delete first sentence if it could be prepended to any ML paper. Start with your specific contribution.

**Issue: Introduction exceeds 1.5 pages**

Split background into Related Work. Front-load contribution bullets. Methods should start by page 2-3.

**Issue: Experiments lack explicit claims**

Add sentence before each experiment: "This experiment tests whether [specific claim]..."

**Issue: Reviewers find paper hard to follow**

- Add explicit signposting: "In this section, we show X"
- Use consistent terminology throughout
- Include figure captions that stand alone

**Issue: Missing statistical significance**

Always include:
- Error bars (specify: std dev or std error) <!-- policy:EXP.ERROR_BARS_REQUIRED -->
- Number of runs
- Statistical tests if comparing methods

---

## Reviewer Evaluation Criteria

Reviewers assess papers on four dimensions:

| Criterion | What Reviewers Look For |
|-----------|------------------------|
| **Quality** | Technical soundness, well-supported claims |
| **Clarity** | Clear writing, reproducible by experts |
| **Significance** | Community impact, advances understanding |
| **Originality** | New insights (doesn't require new method) |

**Scoring (NeurIPS 6-point scale):**
- 6: Strong Accept - Groundbreaking, flawless
- 5: Accept - Technically solid, high impact
- 4: Borderline Accept - Solid, limited evaluation
- 3: Borderline Reject - Solid but weaknesses outweigh
- 2: Reject - Technical flaws
- 1: Strong Reject - Known results or ethics issues

See [references/reviewer-guidelines.md](references/reviewer-guidelines.md) for detailed reviewer instructions.

---

## Tables and Figures

### Tables

Use `booktabs` LaTeX package for professional tables. Always wrap tables in `\resizebox` to fit column/page width: <!-- policy:TABLE.BOOKTABS_FORMAT -->

```latex
\usepackage{booktabs}
\usepackage{graphicx} % for \resizebox

% Single-column table
\begin{table}[t]
\centering
\caption{Main results on benchmark X.}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcc}
\toprule
Method & Accuracy ↑ & Latency ↓ \\
\midrule
Baseline & 85.2 & 45ms \\
\textbf{Ours} & \textbf{92.1} & 38ms \\
\bottomrule
\end{tabular}%
}
\end{table}

% Double-column table (many metrics or baselines)
\begin{table*}[t]
\centering
\caption{Comprehensive comparison across all benchmarks.}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l*{8}{c}}
\toprule
...
\bottomrule
\end{tabular}%
}
\end{table*}
```

**Rules:**
- Bold best value per metric
- Include direction symbols (↑ higher is better, ↓ lower is better) <!-- policy:TABLE.DIRECTION_INDICATORS -->
- Right-align numerical columns
- Consistent decimal precision
- Always use `\resizebox{\columnwidth}{!}` (or `\textwidth` for `table*`)

**When to use tables vs figures:**
- **Tables**: Many metrics AND/OR many baselines, data is dense enough to justify structured grid layout, double-column (`table*`) when needed
- **Figures (Python plots)**: Fewer data points, showing trends/distributions/relationships, data needs spatial/visual encoding to convey meaning

### Figures

- **No title inside figure**—the caption serves this function <!-- policy:FIG.NO_IN_FIGURE_TITLE -->
- **1 file = 1 figure**—composite layouts via LaTeX `\subfigure` <!-- policy:FIG.ONE_FILE_ONE_FIGURE -->
- Style, palette, font sizing, export format: handled by `scientific-figure-making` skill

**Figure type distinction:**
- **Data-driven plots** (bar charts, line plots, heatmaps, scatter plots): use `scientific-figure-making` skill (`apply_publication_style` + helper functions)
- **Conceptual diagrams** (system overviews, pipelines, architectures, threat models, comparisons): use `paper-figure-generator` skill with AutoFigure-Edit (outputs editable SVG)

---

## References & Resources

### Reference Documents (Deep Dives)

| Document | Contents |
|----------|----------|
| [writing-guide.md](references/writing-guide.md) | Gopen & Swan 7 principles, Ethan Perez micro-tips, word choice |
| [citation-workflow.md](references/citation-workflow.md) | Citation APIs, Python code, BibTeX management |
| [checklists.md](references/checklists.md) | NeurIPS 16-item, ICML, ICLR, ACL requirements |
| [reviewer-guidelines.md](references/reviewer-guidelines.md) | Evaluation criteria, scoring, rebuttals |
| [sources.md](references/sources.md) | Complete bibliography of all sources |
| [latex-style-guide.md](references/latex-style-guide.md) | LaTeX 格式规范：四级标题、packeditemize、hyperref、对比表格模板 |
| **Literature Research:** |
| [arxiv-search-guide.md](references/literature-research/arxiv-search-guide.md) | arXiv search strategies, URL patterns, Chrome MCP automation |
| [paper-quality-criteria.md](references/literature-research/paper-quality-criteria.md) | 5-dimension paper evaluation rubrics (innovation, method, experiments, writing, impact) |

### LaTeX Templates

Templates in `templates/` directory: **ICML 2026**, **ICLR 2026**, **NeurIPS 2025**, **ACL/EMNLP**, **AAAI 2026**, **COLM 2025**.

**Compiling to PDF:**
- **VS Code/Cursor**: Install LaTeX Workshop extension + TeX Live → Save to auto-compile
- **Command line**: `latexmk -pdf main.tex` or `pdflatex` + `bibtex` workflow
- **Online**: Upload to [Overleaf](https://overleaf.com)

See [templates/README.md](templates/README.md) for detailed setup instructions.

### Orchestrator Integration

This skill owns stage: **`writeup`**.

When invoked within an active research run (see `orchestrator/run-card.md`):

1. **Stage start**: Mark `writeup` → `in_progress`; verify `analysis` stage is `done`.
2. **Drafting**: Write paper sections, generate figures, manage citations per existing workflow.
3. **Stage end**: Record `artifacts.writeup.main_tex` and `artifacts.writeup.figures_dir` in run state; prefer `fingerprintStageArtifacts({ cwd, run, stageId: 'writeup' })` so local `\input` / bibliography / `\includegraphics` dependencies are tracked automatically; request human approval before marking `done`.

**Expected artifacts** (run fields):
- `artifacts.writeup.main_tex` — path to main `.tex` file
- `artifacts.writeup.figures_dir` — path to figures directory

If no active run exists, initialize one with `initRun()` using the paper title and target venue.

### Key External Sources

**Writing Philosophy:**
- [Neel Nanda: How to Write ML Papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers) - Narrative, "What/Why/So What"
- [Farquhar: How to Write ML Papers](https://sebastianfarquhar.com/on-research/2024/11/04/how_to_write_ml_papers/) - 5-sentence abstract
- [Gopen & Swan: Science of Scientific Writing](https://cseweb.ucsd.edu/~swanson/papers/science-of-writing.pdf) - 7 reader expectation principles
- [Lipton: Heuristics for Scientific Writing](https://www.approximatelycorrect.com/2018/01/29/heuristics-technical-scientific-writing-machine-learning-perspective/) - Word choice
- [Perez: Easy Paper Writing Tips](https://ethanperez.net/easy-paper-writing-tips/) - Micro-level clarity

**APIs:** [Semantic Scholar](https://api.semanticscholar.org/api-docs/) | [CrossRef](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) | [arXiv](https://info.arxiv.org/help/api/basics.html)

**Venues:** [NeurIPS](https://neurips.cc/Conferences/2025/PaperInformation/StyleFiles) | [ICML](https://icml.cc/Conferences/2025/AuthorInstructions) | [ICLR](https://iclr.cc/Conferences/2026/AuthorGuide) | [ACL](https://github.com/acl-org/acl-style-files)
