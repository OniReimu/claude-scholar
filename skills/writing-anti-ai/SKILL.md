---
name: writing-anti-ai
description: This skill should be used when the user asks to "remove AI writing patterns", "humanize this text", "make this sound more natural", "remove AI-generated traces", "fix robotic writing", "polish this paragraph/section", or needs sentence-level cleanup of AI patterns in prose. Supports both English and Chinese. Based on Wikipedia's "Signs of AI writing" guide plus the local policy PROSE rules — detects and fixes inflated symbolism, promotional language, intensifiers, em-dash abuse, superficial -ing analyses, vague attributions, AI vocabulary, negative parallelisms, copula dodges, rhetorical self-answers, hyphenated compound modifiers coined once and never reused, causal connectives defaulting to ", so" instead of therefore/hence/thus/consequently, and excessive conjunctive phrases. Six explaining-register principles (policy PROSE.EXPLAINING_REGISTER) run first; they cannot exempt body colons or semicolons from the author’s hard bans. Academic cleanup preserves technical density and the author voice (policy/style-guide.md) — no casual "humanizer" tone. Also handles questions about statistical AI detectors (Pangram, GPTZero, Turnitin AI, "会不会被检测出来") — the skill separates reader-facing tells from detector-facing generation dynamics and never promises detector evasion. This is a LINE edit; one paragraph or section needs no whole-paper review first. If paragraph necessity, placement or cross-section redundancy is in question, use targeted claim-architecture-review before polishing the affected text; for drafting new content use ml-paper-writing.
version: 1.8.3
author: gaoruizhang
license: MIT
tags: [Writing, AI, Anti-AI, Humanizer]
---

# Writing Anti-AI

Remove AI-generated writing patterns from text to make it sound natural and human-written. Supports both English and Chinese.

## ⚠️ Author Style Guide <!-- style:author-voice -->

> **MANDATORY**: 编辑前必须先读 `policy/style-guide.md`。去除 AI 痕迹的目标不只是"不像 AI"，更是要回归作者真实的写作风格。style-guide 定义了那个风格。

## ⚠️ 最高优先级：解释式语域六原则 <!-- policy:PROSE.EXPLAINING_REGISTER -->

> **先执行六原则，但正文冒号和分号硬禁令不能被六原则、锁或保真豁免；逐字锁冲突时保留命题并报告冲突。**优先级与合规改写要求执行 `policy/rules/prose-midsentence-colon.md` 和 `policy/rules/prose-semicolon-restriction.md` 的「Requirement／适用范围与优先级」。以下目标与六原则是供改写者就地阅读的摘要；权威定义及其余规则的冲突处理以 `policy/rules/prose-explaining-register.md`「Requirement」为准，不一致时按规则卡；实测见该卡「Rationale」。

目标是在保留技术命题和必要披露的前提下，让目标读者准确、顺畅地理解已有内容。六原则用于发现和修复具体表达障碍，不按主语、语态、从句、情态词或连接词的数量判定质量。每个拟修改项应说明原文位置、具体理解障碍、稿内依据和解决标准；按章节职责与必要上下文判断，依据缺失或解释不唯一时报告。整章重写按 `skills/writing-anti-ai-loop/references/multi-round.md`「结构化总结」核内容，不逐项说明。验收看表达清楚、关系连贯、信息适量、用语准确自然；保真和作者偏好合规单独核查。

正文要写成作者在向读者解释，不要写成一串结论摘要：

1. **主语按句子在做的事来选**：先核动作归属；作者决定可用 `we`，理由仅在稿内有依据且本处需要时补出；贡献用 `This paper` 或 `we`；流程可用被动句，正常的算法主动句也可保留；定义和性质用 `X is Y`；名词作主语只用于它字面上真的在做的事（`the network consists of`）。按动作归属是否准确、是否隐藏作者选择来判断，不按动词机械换主语或语态；被动句和系动词句不要机械改成 we。
2. **拆开藏着关系的名词串**：按规则卡第 2 条还原前置修饰串、嵌套所属和名词化中的命题，再按是否减少读者推断决定展开或保留。领域术语只豁免本体，术语外的临时修饰串仍查；解释不唯一就报告。
3. **情态和证据一致**：可能性、成立条件、后文要给的内容，都如实写出来。证据不需要的地方不加 hedge。关系有依据但尚未表达清楚时，选择连接、合句或调整句序；已明确的两句可保留。不许补论文没有的解释。
4. **步骤用途按需说明**：说明有依据且影响本处理解的具体用途或取舍；`To test X, we …` 只是一种写法。标题或上下文已说明用途时，不重复补目的句。
5. **条件和范围要写成读者能核对的条件，不要压成短语标签**：先问删除是否改变范围、证据覆盖、计数单位或本处理解所需的信息；命题仍真不足以证明可删。真条件按性质选写法：一个具体取值、对象或已命名的设置，只管一个结果，用介词短语就够（`at 4 requests/s`、`with eight fields`）；一种状态或一件事，要有主语和动词才说得清，写成从句（`when the catalog changes between requests`），未定义的标签应展开，前文已定义则可保留；几句话共用一组设置，在段首交代一次，后面直接报结果，设置变了再标。连着几句都用 `When` 开头也是毛病。这一条不是让你换介词。
6. **对照只在对手真实存在时才保留**（`PROSE.NEGATION_CONTRAST` 档 B）：
   - ① 读者原本会默认采用的具体做法；
   - ② 在原处点名并引用的真实主张；
   - ③ 本文检验过的可能，这一种**必须保留，并在同一处给出结果**。
   - 定义、威胁模型及保证边界的必要区分按其依据保留，不冒充实验。无依据的对照可删，但正面解释仍须有依据，不能借删对照确认因果。

**执行顺序固定：**
1. 先按 `policy/rules/prose-explaining-register.md`「六原则的共同操作」逐段执行六原则，不以某一条合格放行整段；
2. 再按下面的 anti-AI 规则改一遍。哪条规则会撤回第 1 步的改动（把 we 改回无主句、把名词串重新堆起来、删掉有证据的情态、删掉目的从句、删掉第 ③ 种对照、删掉连接词后支撑关系看不出来），就跳过那条，并在回复里写明；正文冒号和分号仍执行 `policy/rules/prose-midsentence-colon.md`、`policy/rules/prose-semicolon-restriction.md`「Requirement／适用范围与优先级」；
3. **最终关系复核**：第二个 pass 后按共同操作第 5 步比较改动段落，并复核决定保留的疑点，读完整段落：原有原因、对照、限定是否仍明确？新增主语或目的句是否真的减少读者推断？同时做**反向压缩检查**：是否把原有谓语改成名词化、把明确所属者改成代词、把原因或容差来源改成前置修饰语？若让读者多推断一步，就保义修复；句子更短、禁用形式更少不是保留理由。
4. lint 兜底，然后停手。

⚠️ **反例：事实还在，比较关系却被拆没。** 示意场景：原句用 `whereas` 对照两种验证方法各自接受和拒绝的数量。改稿拆成两句，只保留两组数字，删掉 `whereas`，让读者自己补比较关系。拆句可以，比较须保留，可沿用 `whereas` 或明确接回对照。

章节粒度及减少重复前的逐项落点核查，执行 `skills/writing-anti-ai-loop/references/multi-round.md`「准备」第 2 项「章节功能与粒度」及其后紧接的「减少重复细节前」要求（E12）。

E8 的整篇重复实验没有继续提高，不能推广到所有稿件。整篇论文要多轮，执行 `skills/writing-anti-ai-loop/references/multi-round.md`「准备」「每一轮」的逐章编排与检查（E9、E12）。**本 skill 不提供、也不使用任何词频表。**按统计词频去改写，就是对检测器做 reward hacking。

## Policy Rules

> 本 skill 执行以下论文写作规则。权威定义在 `policy/rules/`。
> 行内出现处以 HTML 注释标记引用。**本 skill 中的规则表、Core Rules、模式清单及其他规则摘要均不替代完整规则卡；范围、判据、计数口径或例外不一致时，以 `policy/rules/` 对应卡为准；新旧规定冲突时，以作者已定的新决定为准。**
> 紧凑版 guardrail checklist 见 `policy/guardrail-checklist.md`（35 条禁止模式）。
> **本表是执行清单，不是索引** <!-- policy-table:checklist -->——表里每一条 `enforcement: doc` 的规则
> 都必须在正文有对应的执行块（`validate.sh` 9b 节机器检查），否则它没有任何东西会执行它。

| Rule ID | 摘要 |
|---------|------|
| `PROSE.EXPLAINING_REGISTER` | 解释式语域六原则先执行；不能豁免正文冒号、分号硬禁令 |
| `LATEX.EQ.DISPLAY_STYLE` | Display 公式用 equation、equation*、align 或 align*；禁用 $$ 与 \[...\] |
| `LATEX.VAR.LONG_TOKEN_USE_TEXT` | 长变量名用 \text{} 或 \mathrm{}（默认 ≥4 字母） |
| `PROSE.AI_LEXICON` | AI 高频词表（tier-1 零容忍 + tier-2 密度阈值） |
| `PROSE.FRACTAL_SUMMARY` | 禁止逐层预告/回顾（"In this section we…"） |
| `PROSE.INVENTED_CONCEPT_LABEL` | 禁止自造术语冒充既有概念 |
| `PROSE.RESTATEMENT_DILUTION` | 删除无作用的复述，保留必要展开、衔接与局部证据 |
| `PROSE.SEMANTIC_IDLING` | 每句必须新增可证伪内容：零命题的元叙述句 / 理由复述结论的因果回环 |
| `PROSE.INTENSIFIERS_ELIMINATION` | 删除空洞强调词 |
| `PROSE.HEDGING_DISCIPLINE` | 动词强度匹配证据强度（双向：不 over-hedge 也不 over-claim） |
| `PROSE.EM_DASH_RESTRICTION` | 禁止em-dash（零容忍）；替换标点不算修法，结构必须变 |
| `PROSE.SEMICOLON_RESTRICTION` | 正文（含脚注）分号一律禁止；断句或按规则卡改成逗号加连接词 |
| `PROSE.FILLER_PHRASES` | 删除冗余填充短语 |
| `PROSE.COLON_LIST_OVERUSE` | 禁止正文内联编号列表 |
| `PROSE.RULE_OF_THREE` | 并列列举的密度与重复（不止三项并列）；同一集合不得枚举两次 |
| `PROSE.PROMOTIONAL_LANGUAGE` | 禁止推销性/情绪化用词 |
| `PROSE.FORMATTING_RESTRAINT` | 格式克制（不滥用bold/list） |
| `PROSE.INFORMAL_VOCABULARY` | 口语语域五类分类表（习语状语/短语动词/判断形容词/具象比喻/工作痕迹动词） |
| `PROSE.IDIOM_COLLISION` | 技术短语与常用习语同形（歧义问题，非语域问题） |
| `PROSE.REGISTER_PRESERVATION` | 简化/压缩不得降语域（判 diff 不判 document） |
| `PROSE.ELEGANT_VARIATION` | 术语全文一致 |
| `PROSE.COPULA_DODGE` | 禁止"serves as"替代"is" |
| `PROSE.NEGATIVE_PARALLELISM` | 禁止"It's not X, it's Y"假深刻 |
| `PROSE.NEGATION_CONTRAST` | 对比构造分两档：系动词型零容忍；`rather than`/`instead of` 的必要定义／威胁模型／保证边界按依据保留，其余按 ①具体默认做法 ②点名引用的主张 ③本文检验过（必须保留并就地给结果）判断 |
| `PROSE.TRAILING_AFTERTHOUGHT` | 禁止句末逗号甩短片段（"..., as editable."） |
| `PROSE.COMMA_OVERUSE` | 单句逗号≤3（≥4 触发） |
| `PROSE.MIDSENTENCE_COLON` | 正文（含脚注）句中冒号一律禁止；非散文豁免，caption / table 排除 |
| `PROSE.SUPERFICIAL_ING_SUFFIX` | 禁止句末-ing浮浅分析 |
| `PROSE.DESPITE_DISMISSAL` | 禁止"Despite challenges"公式化dismissal |
| `PROSE.VAGUE_ATTRIBUTIONS` | 禁止"experts argue"模糊归因 |
| `PROSE.RHETORICAL_SELF_ANSWER` | 禁止"The result? X."自问自答 |
| `PROSE.CLEFT_CONSTRUCTION` | 禁止分裂句前置强调 |
| `PROSE.HYPOTHETICAL_FOIL` | 禁止虚构对照物/第二人称设问 |
| `PROSE.ABSTRACT_AGENCY` | 抽象名词不做行动者、不配比喻动词 |
| `PROSE.ANAPHORA_ABUSE` | 禁止同一句首重复3+次 |
| `PROSE.GERUND_FRAGMENT_LITANY` | 禁止分词片段堆叠 |
| `PROSE.SHORT_PUNCHY_FRAGMENTS` | 禁止极短句独立成段 |
| `PROSE.RHYTHM_VARIANCE` | 句长分布只作诊断；按理解负担拆合，允许事实带上原因、条件、用途或限定，不得为方差并句 |
| `PROSE.CLAUSE_CHAIN` | 从属单位数量只定位；按指代、嵌套、主干距离和理解负担判断，拆合均须保留关系 |
| `PROSE.ANNOUNCEMENT_SENTENCE` | 短句要承载主张，不做预告标签 |
| `PROSE.THEATRICAL_SPLIT` | 禁止"设预期—短促击碎"两拍式反驳 |
| `PROSE.OVER_DEFENSIVE` | 一条 caveat 只准一个 canonical home；禁认怂前置/免责收尾；Abstract/Intro 贡献未立不谈不足；免责式否定谓语（We do not X）翻成正面（我们做的是 Y） |
| `PAPER.OUTCOME_LOGIC` | 删句级过程流水账（we first tried…）；结构级重排归 claim-architecture-review |
| `PROSE.DEVELOPER_VOICE` | 开发者语态改写成研究对象语言：重实现测试，工具不做主语，机械动词换成它建立的科学关系，drop/filter 写成纳入标准加样本量，caption 只说图里是什么（ML 会议的核心结果图表另加一句主要发现，不要删） |
| `PROSE.EQUATION_EXPLANATION` | 公式放进数据流里讲：引入句说作用，新符号交代从哪来、起什么作用（粘贴测试），公式链每步写出推理关系，不要"每个符号一条 where" |
| `PROSE.SELF_UNDERMINING` | 不主动示弱：删情绪副词与自贬措辞，不利结果按「必须讨论→换目标解释→收缩主张」三步处置；只管措辞不减披露 |
| `PROSE.ADHOC_COMPOUND_MODIFIER` | 临时造的连字符复合修饰语（`X-aware`/`X-driven`…）且**全文只用一次**；领域既有术语不算 |
| `PROSE.CAUSAL_CONNECTIVE` | 因果连接词逐处按关系准确性、必要性和重复句架判断；语料只用于举例验证，不按密度差定改动量 |
| `PAPER.ARGUMENT_STRUCTURE` | 论断和支撑的搭法；改整节以上先提取结构化总结和读者台账再整体重写，单段只做段内调序和点明关系；缺的理由和文献列给作者 |
| `PAPER.DEFINE_BEFORE_USE` | 本 skill 只发现术语先用后定义并转 `claim-architecture-review`；不删 Introduction 里的 gloss |
| `PROSE.UNICODE_ARROWS` | 禁止Unicode箭头，用LaTeX命令 |

## Overview

This skill identifies and eliminates predictable AI writing patterns from prose, based on [Wikipedia: Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing), maintained by WikiProject AI Cleanup.

**Core insight**: LLMs use statistical algorithms to predict what should come next. The result tends toward the most statistically likely outcome that applies to the widest variety of cases—creating detectable patterns.

## When to Use This Skill

**Trigger phrases:**
- "Humanize this text" / "人性化处理这段文字"
- "Remove AI writing patterns" / "去除 AI 写作痕迹"
- "Make this sound more natural" / "让这段文字更自然"
- "This sounds robotic/AI-generated" / "这听起来像机器写的"
- "Fix the AI patterns" / "修复 AI 模式"

**Use cases:**
- Editing AI-generated content to sound human
- Reviewing text for AI patterns before publication
- Polishing academic or professional writing
- Removing "slop" from prose

## Core Rules (快速检查清单)

### 1. Cut Filler Phrases <!-- policy:PROSE.INTENSIFIERS_ELIMINATION -->
Remove throat-clearing openers and emphasis crutches.

**English examples**:
- "In order to achieve this goal" → "To achieve this"
- "Due to the fact that" → "Because"
- "It is important to note that" → (delete)

**中文示例**:
- "为了实现这一目标" → "为了实现这一点"
- "值得注意的是" → (删除)
- "基于……的事实" → "因为"

### 2. Break Formulaic Structures
Avoid binary contrasts, dramatic fragmentation, rhetorical setups.

**Patterns to avoid**:
- **段落长度异常 → 转诊，不要自己判**：只有一两句的段落（可以并进上下文的）、或明显超长的段落，是 `merge` / `split` 的问题——判它需要看相邻段落各自承载什么信息，那是 `claim-architecture-review` **P1 逐段审计**的 verdict 集合（`{keep, tighten, merge, move, split, delete, escalate}`），不是线编能定的。最小调用见下方转诊说明。
  ⚠️ **段长本身不是 AI 痕迹**：实测 40 篇语料，2019–2021 与 2025–2026 的段落长度中位数同为 **57 词**，均值 74 vs 71，CV 0.86 vs 0.80——**没有差别**。所以**不要把段长当 AI 痕迹**。版面上的段长要求见 `policy/style-guide.md` §6.1b：不足 3 行或超出目标的段落按上一条转诊，拆合由 `claim-architecture-review` 决定。（句长分布是另一回事，那条有依据，见 §3 `PROSE.RHYTHM_VARIANCE`。）
- Negative parallelisms: "It's not just X, it's Y"；`not only X but also Y` 2026-11-21 起逐处报（用户推翻 8 月「每篇 ≤2 次」的限频：「not only … but also」这个确实不想要） <!-- policy:PROSE.NEGATIVE_PARALLELISM -->
- Unnecessary contrast <!-- policy:PROSE.NEGATION_CONTRAST -->：**按句式分两档**。
  **档 A（零容忍）**：`X is/are A, not B` · `not A, but B` · `X is neither A nor B`——**系动词 + 表语对比**，是 `PROSE.NEGATIVE_PARALLELISM` 的 `It is not X, it is Y` 近亲，强制改正面。
  **档 B（按六原则第 6 条和规则卡 Requirement）**：`rather than` · `instead of` 先核定义、威胁模型及保证边界中的必要区分，按定义或范围依据保留，不冒充实验；其余对照须满足以下三条之一——
  - ① 排除项是读者原本会默认采用的具体做法（`we mark X as unavailable rather than guessing its timing`）；
  - ② 排除项是在原处点名并引用的真实主张；
  - ③ 排除项是本文检验过的可能，这种**必须保留，并在同一处给出结果**（同一句、紧接的一句，或者指向某个表或图）。

  三条都不满足且无必要划界时，删除无依据的对照；留下的正面解释仍须有依据，`only` / `alone` 不能凭空增加排他性，删对照也不证明因果。互换对照句式（`rather than` ↔ `instead of` ↔ `whereas` ↔ `unlike`）本身不解决问题。**删排除项前先确认它不属于 ③ 或必要区分**，不得丢掉比较性论断或边界命题；档 A 仍须改成合规结构，不因此放行。
  ⚠️ **单纯的否定谓语不在禁令内**：`that difference is not an effect estimate` / `visible events are not yet evidence for action` 同句内没有正面对项，是正常陈述。实测一份全稿 16 处命中里 5 处属此类，铲掉它们会让作者关掉整条规则。
  ⚠️ **lint 只定位不分档**：五条 pattern 现在覆盖两档全部形式（此前只有 `, not` 一条，实测一份全稿报 15 处而实际 38 处，`rather than` 17 处全部不可见）。报出来的每一条都要自己判档。
  ⚠️ **人工扫描清单（lint 之外逐句过，2026-10-25 补）**：对照/否定式不只靠 `, not` 和 `rather than` 表达，逐句查下列变体——`X, not Y`（**不限系动词**，动词宾语后挂 `, not Y` 同样算）· `not just/only X but (also) Y` · `is about X, not Y` · 紧接正面项的 `X is not Y` · `does not … but` · `no longer … but` · `rather than` / `instead of` · 句首 `Whereas …,` 和 `while` 对举（句中 `, whereas` 连接两条各自成立的事实不报，是分号规则推荐的改法，用户 2026-11-21 确认） · `unlike` / `in contrast` / `as opposed to` · 副词制造的隐性对照（`even … alone`、`only`、`still`、`already`）· 先否定一个说法、下一句再给正面说法的两句结构。正则只能定位前几种，后两类必须人工读。
  **反例（K-Bench rebuttal v4 漏扫，作者点名）**：`We compare all methods at one shared operating point, not home benchmarks.` → `We compare all methods at one shared operating point.` 当时按 ② 放行，理由是审稿人点名要 home benchmark，这是误判。**审稿人的请求不算 ② 类「点名引用的既有主张」**：rebuttal 和立场文本只写我们做了什么、结果是什么，不拿对立面作陪衬。
  **两边都是事实时**不删任何一边，改成两条并列的正面陈述，让数字承担比较：`STaR clears the answer while the tool provider still sees the value` → `STaR lowers answer leakage from 0.994 to 0.014, and the tool provider sees the value on 99.4% of queries`。
  **可保留的否定（报告里单列并写理由）**：不存在本身就是事实或论证的一环（`no tool channel carries the secret`、`ELM drops its consistency term`）；术语和既定名称（`no-intervention`、`answer-only`）；逐字引文；转述对方问题的小标题。
- 并列列举的密度与重复 <!-- policy:PROSE.RULE_OF_THREE -->：**不要**把三项列表改成四项来破坏三段式指纹——那在学术散文里只会造出更长的列举墙（本行此前写的就是 "prefer two or four items"，它是这个问题的生产者）。四条判据：同段三项并列 ≤1 次；**同一集合不得枚举两次**（首次列举时命名，之后引用名字）；短项内联 ≤4 项、长项（>3 词的名词短语）内联 ≤2 项；一段中带列表的句子 ≤2 句。⚠️ 反向护栏：技术散文里列举合法且常见，**首选修法是命名+引用，不是删项**。**跨节转诊**：本条只判本段/本节内的重复列举；若怀疑同一组对象在别节也列过，转 `claim-architecture-review`——`information-ledger.md` 以集合为 info-key，第二次列举在 `lookup-before-create` 时撞上（最小调用见下方转诊说明）
- Em-dash (zero allowed — not even one): "X---Y---Z" parentheticals. **替换标点不算修法**——`X --- a 12.5$\times$ reduction` 改成 `X, a 12.5$\times$ reduction` 只换了标点，同位语仍然是尾巴，而本条存在的理由正是这种挂载方式。按尾巴性质选：完整命题→拆成新句；对前面名词的限定→关系从句 `, which ...`；真旁白→括号或删。判据是"原来挂着的内容是否已经进入某个语法主结构" <!-- policy:PROSE.EM_DASH_RESTRICTION -->
- **分号检查与改写** <!-- policy:PROSE.SEMICOLON_RESTRICTION -->：必须读取并执行 `policy/rules/prose-semicolon-restriction.md`「Requirement」「Check」的完整禁令、范围、优先级与两级修法（含四项同时成立的准入条件、规格罗列排除及连接词选择要求）；修法依据和风格约束的证据边界见该卡「Rationale」，不得当作已验证的 AI 痕迹。
- Colon-list overuse: "X: A, B, and C" inline enumeration (restructure into separate sentences or use "such as"/"including") <!-- policy:PROSE.COLON_LIST_OVERUSE -->
- **句中冒号检查与改写** <!-- policy:PROSE.MIDSENTENCE_COLON -->：必须读取并执行 `policy/rules/prose-midsentence-colon.md`「Requirement」「Check」。两张标点卡的「Requirement」完整定义适用范围、优先级、非散文豁免与 caption / table 排除，「Check」定义报告计数；硬规则的由来见各卡「Rationale」。

- Trailing afterthought: "..., as editable." comma + short tag tacked onto a sentence end (fold into the main clause) <!-- policy:PROSE.TRAILING_AFTERTHOUGHT -->
- Cleft construction: "That is what sets X" / "which is what makes X" / "What X is is Y" — front the real subject instead: "X sets Y" <!-- policy:PROSE.CLEFT_CONSTRUCTION -->
- Hypothetical foil: "A method that only described the data would stop there. Ours predicts." — the invented opponent adds nothing the evidence does not; also "Once you view it as X" second-person staging <!-- policy:PROSE.HYPOTHETICAL_FOIL -->
- Abstract agency: "the analogy's job", "the estimator carries decades of validation", "built to catch" — abstractions do not act; use literal verbs, and never reuse the same figurative verb twice in one document <!-- policy:PROSE.ABSTRACT_AGENCY -->
- 句首重复 ≥3 次 <!-- policy:PROSE.ANAPHORA_ABUSE -->：`We show… We show… We show…` — 靠重复句首造节奏在学术散文里不自然。修法是让第二、三句从各自的**内容**起句，不是换个同义动词
- 分词片段堆叠 <!-- policy:PROSE.GERUND_FRAGMENT_LITANY -->：`Improving throughput. Reducing memory. Enabling longer contexts.` — 每句必须有主语和谓语。改法是合成一句带并列宾语的完整句，或各自补主语
- 极短句独立成段 <!-- policy:PROSE.SHORT_PUNCHY_FRAGMENTS -->：≤5 词的句子单独成段制造戏剧效果。⚠️ **短句本身没问题**——问题只在两种（见 §3 的两道门槛：预告而非主张、两拍式反驳）；一个承载具体结论的短句该留
- Fractal summary: "In this section, we present…" / "As we have seen…" / "Having discussed X, we now…" — 同一信息在标题、预告句、回顾句里讲三遍。节的首句直接进内容，末句停在最后一个具体结论上；前向引用交给 `\Cref{}`，不要用叙述句预告。
  **重锚不是预告**：一节要用到几节之前定义的构件（RQ 集合、命名术语、框架阶段）时重新说一遍，是正常人类写法。两条判据**都要成立**才放行——**自足**（不持有「标签→内容」绑定也读得懂：`The study asks three questions. First, what does ...?` 自足；`RQ1 establishes which ...` 不自足，只点标签在任何距离下都不合格）＋**距离足以让读者本来要回翻**（判回翻成本，**不设数字阈值**，按节量不按页）。紧贴标题上方两行的完整复述仍然违规——读者刚看过。**但判据 2 的参照读者是冷进本节的审稿人**：顶层 `\section` 开头若是该节唯一的、说各部分**做什么**（不是叫什么）的路线图，按构造满足距离条件，保留；斜体两三个承重短语是给跳读者的锚点。详见 rule card。
  ⚠️ 距离只解除本条的构型判定，**不解除 `PROSE.SEMANTIC_IDLING` 形态 A**：什么都没断言的回顾隔多远都是空转，两条分别过。
  **跨节不归本条**：同一命题在几个节各有一个 home，转 `claim-architecture-review` 的 **P2 relocation**——那里才是重锚会被误杀的地方（ledger 只看见「一个命题两个 home」，设计目标就是压成一个）。最小调用：`spine.md` 在就只跑该节的 P1 再进 P2 判这一个 cluster，不在就先跑 P0；要求 P2 把保留的 home 标 `(re-anchor)` 并写出 canonical home 的位置 <!-- policy:PROSE.FRACTAL_SUMMARY -->

### 3. Vary Rhythm
Let sentence length follow the explanation; use length distribution only to diagnose specific problems.

**⚠️ 均质化本身就是 AI 痕迹。** 逐句读全部合格、但句长压在同一区间的散文，读者一眼认出是机器写的。执行 `PROSE.SENTENCE_LENGTH` 时不要把所有句子拉到同一长度——超过 35 词只触发复查，不是硬拆线（v1.38.1，nso 实验 077207a 分析）。句长标准差 ≥10 词、15–30 词区间占比 ≤55% 是**诊断**：数值偏低时去找原因（通常是一次机械拆句改写），**不是去调数值**。作者原稿的句长就是作者要的节奏，默认不动。 <!-- policy:PROSE.RHYTHM_VARIANCE -->

**一次 pass 里节奏只定位两样东西**：① 无锚孤句；② 难以解析的从句链（下一条）。为写清已有关系可以拆合句，不能为调句长分布而改。

**Check**:
- Three consecutive sentences same length? Look for the cause (a clause chain, or a mechanical split pass) before touching anything. Split a hard-to-parse clause chain while preserving its relations, or combine a fact with its reason, condition, purpose, or qualification when this makes the relation clearer. **Never add a sentence to lower the sd, and never merge sentences to raise it.**
- Every sentence ≤10 words you added this pass: does it carry a checkable claim, or an explicit anchor (connective / this / these / the same)? Neither → it is an orphan hiding a relation; write the relation into the neighbouring sentence and delete it (deletion test, see card).
- Paragraph ends with a punchy one-liner? Check whether it carries a claim or a needed relation; revise only a concrete problem, not the length pattern.
- 整节找不到 <12 词的句子？或找不到 >32 词的句子？→ 分布已被压平，这是**诊断信号**：检查是不是有过一次机械拆句 pass（有就撤回它），或长句里藏着从句链（有就拆）。**不要为了造出 >32 词的句子去并句**——实测并出来的 36–44 词长句会重新长出从句链，作者判定"句子太长、改之前节奏更好"（R²D²，2026-09-24）
- 一句逗号 ≥4 个时，检查从句链并拆清关系。不用分号解决逗号过多，修法按 `PROSE.SEMICOLON_RESTRICTION`。 <!-- policy:PROSE.COMMA_OVERUSE -->

**从句链：数量只定位，按理解负担判断** <!-- policy:PROSE.CLAUSE_CHAIN -->
关系从句（`, which ...`）、句中插入语（`and, without X, ...`）、第二个并列谓语（`... and sets ...`）、句末分词尾巴——一句里出现 ≥2 个只标候选，按指代、嵌套、主干距离和理解负担判断；并列谓语不等于嵌套，确实难读才拆，新句给**具体主语或锚**（`The estimates ...` / `thus` / `the same`），不要用裸 `It` / `This` 指代一整个小句。`which` 的先行词是整个前句时最难读，优先拆。这类句子常常只有 2–3 个逗号、≤35 词，逗号规则和长度规则都抓不到，只能读出来。
- ❌ `Four sampled paths per question suffice to estimate both properties, which tells in advance whether more paths will pay and, without ground-truth answers, sets a budget that keeps 98\% ...`
- ✅ `Four sampled paths per question suffice to estimate both properties. The estimates predict whether more paths will pay, and without ground-truth answers they set a budget that keeps 98\% ...`
- **拆合按关系判断**：允许「事实 + 原因／条件／用途／限定」合句，不限于残句修复；读者能一次解析主干及限定就可保留。拆完 sd 下降可以接受，**不得**为补回方差把别的句子并长。
- 不拆：无逗号的限定性从句（`a budget that keeps ...`）、给符号下定义的 `where $p$ is ...`、数学条件 `whenever ...`。

**短句的两道门槛**（短句本身没问题，这两种短句有问题）：
- **预告而非主张**："The difficulty is structural." / "This can be made precise." → 删除测试：删掉后信息是否零损失？是则改写成承载内容的句子 <!-- policy:PROSE.ANNOUNCEMENT_SENTENCE -->
- **两拍式戏剧反驳**："One might expect X. It does not." → 合并测试：用 `but` 连成一句，若信息零损失则原拆分只是 mic drop，合并并让证据承担反驳 <!-- policy:PROSE.THEATRICAL_SPLIT -->

### 4. Trust Readers
State facts directly. Skip softening, justification, hand-holding.

**Bad**: "It could potentially be argued that the policy might have some effect."
**Good**: "The policy may affect outcomes."

### 5. Cut Quotables
If it sounds like a pull-quote, rewrite it.

**Bad**: "This represents a major step in the right direction."
**Good**: "The company plans to open two more locations."

### 5b. 格式克制 <!-- policy:PROSE.FORMATTING_RESTRAINT -->

排版装饰是最容易被误当成"强调"的 AI 习惯。五条：

1. `\textbf{}` 只给**首次定义的核心术语**，不给普通词做强调。按每页检查是否超过 3 次（Contribution/Definition 除外）
2. `\textit{}` 只给术语引入和外来语，不做情绪强调
3. 正文段落用连贯散文，**不在段落中间插 `itemize`**。Contribution section 和算法描述中的 `enumerate` 除外
4. `\texttt{}` 只给代码字面量、命令名、以及确属贡献一部分的文件名。方法名、系统名、字段类别定义一次后用正体，不持续 `\texttt{}`
5. 用模板的原生格式，不加装饰性排版

### 6. Preserve LaTeX Math Rules (Academic Manuscripts)
When editing paper text, preserve math-style constraints instead of "humanizing" them away.

**Required:**
- Display equations use `\begin{equation}...\end{equation}`; `equation*`, `align` and `align*` are also allowed <!-- policy:LATEX.EQ.DISPLAY_STYLE -->
- Do not rewrite display equations into `$$...$$` or `\[...\]`
- Inline equations can use `$...$`
- In math mode, variable-like tokens with at least `min_token_length` letters (default 4) must use `\text{}` or `\mathrm{}` <!-- policy:LATEX.VAR.LONG_TOKEN_USE_TEXT -->

### 7. No Over-Defensive Placement <!-- policy:PROSE.OVER_DEFENSIVE -->
每条 scope 限定只能有**一个** canonical home（设计描述 或 Limitations 块）。禁止：让步放在段落主题句、贡献/结果段以「做不到什么」收尾、为正文未提出的质疑预先辩解、正面句已蕴含还用否定重说。
这是**结构**问题，逐句读全部合格也可能整篇在道歉——须按节隔离扫描，且裁决前确认该句不是某条 reviewer comment 的唯一落点。

**文档域第 5 条：贡献未立先谈不足。** 扫 Abstract 与 Introduction，任何出现在**贡献陈述之前**的 caveat / 局限 / 排除声明都是违规——读者应当先拿到"这篇做成了什么"，再拿到边界。判定只看位置，不看措辞。
处置**只允许"移"不允许"删"**，且移之前先确认 Limitations 已完整承担该条（`ETHICS.LIMITATIONS_SECTION_MANDATORY` 优先，不得因移动削薄披露）；那句也可能是上一轮 reviewer 要求前置的唯一答复。
**分工**：本条只在 Abstract/Intro 内部判先后，**不做跨节搬迁规划**——发现这类结构问题时，先定点调用 `claim-architecture-review` 的 P2 relocation-map，再继续相关文字的线编。

**句子层：免责式否定谓语。** 以上判据全是位置与次数——一句免责句只出现一次、落点合法时全放行，但十六句叠起来通篇是在报备（实测一份全稿 1.7/千词）。所以还要按**句子形状**查：作者或本文产物做主语 + 拒绝某项主张做谓语（`We do not select an optimal policy` · `The rule does not judge private work`）。
**先分诊，只有 A 类在射程内**：A 免责式（作者/产物主语 + 拒绝主张）在射程内；**B 事实性否定**（定义、发现、数值结果——`Equalizing the window does not restore the pattern`）不在。实测 33 处否定构造只有 16 处属 A，不划界会把定义和发现一起铲掉。
**修法一步：把「我们不做 X」翻成「我们做的是 Y」**，信息一字不减，多数情况下正面式信息量更大（`policy selection remains with the venue` 说出了谁来选）。**三类必须保留**：发现本身是否定命题（翻正面 = over-claim）；带理由的方法学取舍（`Because ..., we do not use survival models`——翻正面要凭空编出用了什么）；否定句是唯一列出被排除项的地方。
⚠️ **不得机械全翻**——全改成 `X is Y only` 是把报备指纹换成模板指纹（撞 `PROSE.RHYTHM_VARIANCE`）；实测 12 处用了六种结构。lint 的定位 pattern 只认 `We / Our X / The rule|procedure|...`，**论文专属产物名（`TRACT does not ...`）和代词主语要人工查**；`The bound does not hold` 这类数学事实会被定位，属 B 类放行。

### 7b. 不主动示弱，不递刀子 <!-- policy:PROSE.SELF_UNDERMINING -->
删掉情绪副词与自贬措辞（`unfortunately` · `regrettably` · `admittedly` · `merely` · `falls short` · `lags behind` · `does not outperform` · `far from practical` · `遗憾的是` · `仅仅`）——判据是"删掉这个词，命题是否不变"，不变则删；同时回填不利句丢失的锚点（数据集/指标/幅度/表号），不得把一个局部结果（"on D recall is 3.1 points lower"）写成普遍能力判决（"our method is weaker at recall"）。每个不利结果按序走三步处置：**是否必须讨论 → 能否换目标解释 → 能否收缩主张到证据实际支持的范围**，三步全失败才写成平实的 limitation。**落点**：先按 §7 判本段/本节；若这条 caveat 在别节也出现过（同一限定的多个 home），那是跨节问题，转 `claim-architecture-review` 的 P2 relocation-map 定 canonical home（最小调用见下方转诊说明）。
**这条只管措辞与位置，不管披露**：真实的负面结果、失败模式、不利比较照常报告；`ETHICS.LIMITATIONS_SECTION_MANDATORY` 与 `EXP.RESULTS_STATUS_DECLARATION_REQUIRED` 要求的内容优先，任何以本条为由删数字、隐去不利比较或削薄 Limitations 的改动都是误用，回滚。

### 8. 词汇指纹与内容稀释

**词表分两层执行** <!-- policy:PROSE.AI_LEXICON -->
- **Tier 1 零容忍**（delve · leverage · underscore · harness · foster · streamline · showcase · seamless · intricate · meticulous · nuanced · multifaceted · pivotal · tapestry · realm · myriad · plethora · intricacies · "paving the way for" · "valuable insights" · "at its core" …）：一次都不出现。替换原则是用你会读出声的那个词，更优先用本文语域里的具体名词。
- **Tier 2 看密度**（comprehensive · essential · vital · innovative · powerful · facilitate · enhance · ensure · explore · highlight · insights · perspective · interplay · paradigm …）：单个合法，聚集违规。同句两个即 cluster，单文件累计 >5 触发。别逐个替换——找最密的那一段改。
- 词表已按学术语域裁剪：`robust` / `optimize` / `trajectory` / `loss landscape` / `framework` / `approach` 是术语，**不在表内**，不要误伤。
- **套话开场（零容忍，本条此前在本 skill 里不可见）**：`In recent years,` · `has attracted increasing attention` · `With the rapid development of`。lint 已在抓，但执行者读本 skill 时看不到它，等于扫描时不会去查开篇句。**正面要求**：Abstract / Introduction 的第一句必须携带**具体的张力或 gap**（一个可验证的结构性事实），不能是泛化趋势陈述——趋势应由那个事实自己带出来。与 `PROSE.FRACTAL_SUMMARY` 分工：那条管**节内**的预告/回顾（"In this section we…"），本条管**论文/章节的开篇**是不是套话。
- **句首连接词密度**：`Moreover,` / `Furthermore,` / `Additionally,` / `In addition,` 全文合计 ≤4。超出说明逻辑靠连接词粘贴而非论证顺序承载；修法是重排句序，不是换个同义连接词。本条只管这四个加法词。

**论断和支撑的搭法** <!-- policy:PAPER.ARGUMENT_STRUCTURE -->
改整节或整篇的论证结构时，先提取结构化总结、按人类读者读法建读者台账，再整体重写，做法见 `skills/writing-anti-ai-loop/references/multi-round.md`「准备」。只润色单段时，本 skill 只做规则卡里属于句子和段内的部分：支撑排在论断之前且不属于卡内例外时，段内调序；读者要靠推断才能看出支撑关系，而这个关系在稿内已明确或可直接推出时，保留或补上连接词，不确定是否成立就报告。缺的设计理由和文献支撑不在这里补，跨段搬动、加层问题也不在这里判，转 `claim-architecture-review` 的 P1：`spine.md` 已在就只跑当前这一节，不在就先跑 P0，结果看 `relocation-map.md` 的 Support moves 和 Author input needed。清理连接词后复核一次：读者是否还看得出谁在支撑谁。

**术语先用后定义：本 skill 只发现、转诊** <!-- policy:PAPER.DEFINE_BEFORE_USE -->
逐段问：这段用到的本文术语（造词、方法或组件名、RQ 或 claim 标签、威胁模型角色、被收窄含义的常用词、正文里的符号），读者读到这里时知不知道它是什么。本段或前文有定义算知道；首次使用在 Introduction、且此处有一句 gloss 也算。看不到定义的，记下术语、位置和本段怎么用它，转 `claim-architecture-review` P1 的「Define before use」，只送这几个术语。本 skill 不在这里修：Introduction 之后补一句 gloss 不算修好，提前定义或改写早期使用都是跨节的事。
- 只看得到当前一段或一节时，判不了前文有没有定义；拿不准也转诊，不当成没问题，也不自己补定义。
- 不删 Introduction 首次使用处那一句 gloss：它和后文的正式定义不算复述（`PROSE.RESTATEMENT_DILUTION`）。
- 不把术语换成大白话来回避定义（`PROSE.REGISTER_PRESERVATION`）。

**因果连接词要选，不能默认用 `so`** <!-- policy:PROSE.CAUSAL_CONNECTIVE -->
逐处判断关系是否准确、连接是否必要、相邻句是否机械重复同一句架。关系已经清楚且表达准确，就保留；需要改时按下面的语义判据选结构。语料只用于举例验证，不能用历史频率差决定改多少，也不能成为增删配额。

lint 的密度与分布数据只作定位提示，不据此判违规或要求换词；改动量由具体关系问题决定。

**只有三个子类触发改写，其余一律保留：**

1. **设计选择伪装成推论**——`The adversary is adaptive, so we sample fresh randomness each round.` 这是动机不是推论 → `To defend against an adaptive adversary, we sample…`
2. **因果未被证据支持**——只有相关或只是猜测 → 交 `PROSE.HEDGING_DISCIPLINE`
3. **证明 / 推导步骤**——数学蕴含里 `hence` / `thus` 是本领域惯例

后果显而易见的 `so`、解释性的 `so`、`so it remains to show` 这类证明惯用语——**不动**。

归入三类之后，再走三问定修法：

1. **这是哪一种因果？** `therefore` 逻辑蕴含（从前提必然得出）· `hence` 就近承接刚建立的结论 · `thus` 以此方式/据此（构造性推论）· `consequently` 经验后果（实测/运行中观察到）。**说不出是哪一种 = 这个因果本身没想清楚**，先想清楚再选词，不要因为说不清就退回 `so`
2. **证据支持这个因果吗？** 只支持相关、或那其实是个设计选择 → 不是语域问题，是 over-claim，交 `PROSE.HEDGING_DISCIPLINE`：降级动词或拆开陈述，**不是换连接词**
3. **需要连接词吗？**（首选修法在这里）两个独立子句用逗号+`so` 粘着，多数时候应把因果写进**句法**：从属化 `Because A, B` · 关系从句 `, which tightens the bound` · 断句 `A. It follows that B.` 从属化同时少一个逗号（协同 `PROSE.COMMA_OVERUSE`）

⚠️ **反向护栏**：**不要机械替换**，把全篇 `so` 统一换成 `therefore` 只是把一种指纹换成另一种，并造出新的均质化（撞 `PROSE.RHYTHM_VARIANCE`）。正式连接词必须按语义分布。

⚠️ **连接词单一化是跨 pass 累积的，上面那条护栏守不住它。** 三条标点清理规则（em-dash / 分号 / 句中冒号）的修法都把标点隐含的关系赶到词汇层，而 `therefore` 是菜单里最安全的默认——每遍清理引入一两个，逐处判都合理，只在总量上崩（实测：三遍清理后 26 个正式连接词 22 个是 `therefore`）。**清完任何一批标点后，看 lint 的 connective distribution 计数表**（只报分布不判违规），逐处追问：**这是哪一种因果，答案是否真的全是同一种？** 全是同一种就合规（全为逻辑蕴含的稿子本该 `therefore` 占多数，不要硬塞 `hence`）；不是就说明有几处退回了默认词。修法优先级：**删**（因果已由上一句承担，或与 `However`/`Because` 双重标记——实测 10 处 8 处走这条）→ 从属化 → 按语义换。

⚠️ **反方向还有一条累积路径：「写得简单直白一点」会制造 `, so`。** 上一条是标点清理把关系赶进 `therefore`，这一条是压缩 / de-jargon / 口语化的 pass 把 `therefore` 压成 `so`。它有个早得多的拦截点——**那是 diff 上的语域下降，归 `PROSE.REGISTER_PRESERVATION` 的 `CONNECTIVE-DOWNGRADE`**，在做替换的当场就可判；收尾仍须逐处核对关系是否准确、必要，不能用全文密度代替判断。简化 pass 收尾先跑那条的替换测试。

不在范围内：`so that`（目的从句，合法）· `so far`（习语性状语，归 `PROSE.INFORMAL_VOCABULARY` 第 1 类）· `so large` 式程度副词。

**口语语域按五个具名类别查，不是按词表查** <!-- policy:PROSE.INFORMAL_VOCABULARY -->
词表只够得着第 1 类。实测一篇 author-original 稿件的 30 处语域问题里，**29 处是多词构造**，词表命中 0/26。
1. `LEXIS` **习语性状语**（regex 可判）：`at all` · `in the first place` · `ahead of time` · `up front` · `at the end of the day` · `so far` · `more or less` · `pretty much`。删除测试：删掉命题是否不变？⚠️ `from scratch` 是术语（`retrain from scratch`），**不在此列**
2. `PHRASAL-VERB` **短语动词顶替拉丁语源动词**：`comes with`→`entails`、`sits in`→`lies in`、`gives up`→`forfeits`、`bears this out`→`confirms this`。⚠️ allowlist：`carries out` / `rules out` / `follows from` / `falls back` 等是本领域标准用法
3. `JUDGMENT-ADJ` **判断性形容词**（最易过度执行）：`hard` / `cheap` / `easy` / `huge`。判据只有一条——**该词是否已是本领域既有术语？** `cheap unlearning` 是术语，强改会撞 `ELEGANT_VARIATION`
4. `PREDICATE-METAPHOR` **具象名词比喻**：`the wall is a property` → 换回本文正式术语（`the obstruction`）。与 `ABSTRACT_AGENCY`（抽象名词做施事）分工
5. `WORK-TRACE` **内部工作痕迹动词**：`what quarantine buys` / `survives the conditioning`。判据：把主语换成不会有体验的对象，句子还成立吗？

**一个概念全文只用一个词** <!-- policy:PROSE.ELEGANT_VARIATION -->
为"避免重复"而换同义词是中学作文的要求，学术散文相反：术语重复是**精确**，换词是**制造新指称**。最常见的四组混用：`model / framework / architecture / system` · `method / approach / technique / scheme` · `dataset / data / corpus / benchmark` · `training / learning / optimization`。首次引入时定义，此后全文一致。

**这条是另外两条修法的约束**，执行它们时会撞上：`PROSE.RULE_OF_THREE` 要求"首次列举时给集合命名，之后引用名字"——名字必须全文同一个；`PROSE.INFORMAL_VOCABULARY` 要求"替换用稿件已有的措辞"——同样是这个词。所以改任何一条时，先查该概念在别处叫什么，不要新造。

**技术短语撞习语要换掉** <!-- policy:PROSE.IDIOM_COLLISION -->
`A fair bit selects one member` —— `fair bit` 指无偏比特，技术正确，但读者第一遍读成"相当多"。不是语域问题也不是准确性问题，是歧义。同类：`a good deal` · `on the order of` · `significant`（统计 vs 重要）。改法是把隐含限定词显式写出来：`an unbiased random bit`。

**造一次、用一次的连字符复合词要拆开** <!-- policy:PROSE.ADHOC_COMPOUND_MODIFIER -->
连字符复合修饰语这个构造**本身是标准的**，本条不管它。管的是**临时造一个、全文只用一次**：读者要在句中现场解码 `community-shift-aware signals`，解码完这个词再不出现——**成本付了，收益为零**。

⚠️ **后缀是开集，不要按列表找。** 下面 lint 用的那张后缀表是**廉价兜底**，不是判据边界——`score-blinded` · `research-bearing` · `throughput-hardened` 这类它一个都抓不到，而它们正是本条要抓的。**你读稿时的判据是「这个复合词读者要不要停下来解码」，不是「它的后缀在不在表里」。** `research-bearing` 尤其典型：`-bearing` 的既有搭配是 `load-bearing`（承重）、`interest-bearing`（计息），接到抽象名词 `research` 上，读者必须现场猜是"承担科研任务的"还是"产出科研成果的"。

判据两条必须同时成立：**① 全文只出现一次 ② 不是本领域既有术语**。`blockchain-based` 在区块链论文里、`gradient-based` 在优化论文里都是标准说法，反复出现即合规。

⚠️ **反向护栏**：一份区块链方向的 pre-GPT 稿件复合词出现率是基线的 7 倍，但几乎全是同几个领域术语反复使用。**按总量判会把整个领域误伤，只能按「一次性」判。**

**判定三值，不是二值**：**flag**（造词，须停下解码 → 给两个不同类型的改法）· **hint**（合法且清晰，只是笨重或可优化 → 一句提示，作者可以不理）· **clear**（领域既有术语 → **必须写出出处**）。二值在中间地带必然失准，实测同时报重 `gradient-norm-dependent` 和漏掉 `pre-training/fine-tuning`。

**已放行的也要报**——只报违规时，作者分不清 `read/write` 是"查过合格"还是"没看到"。**沉默不等于干净。**

**斜杠并列同属本条**：`load-balancing/routing module` 是"一个模块做两件事"还是"两个模块之一"？标准对偶（`read/write` · `GPU/TPU` · `client/server`）clear；两侧都是修饰语且关系不明才 flag。⚠️ **不要按密度报**——斜杠密度实测不是年代信号（arXiv 2.0x，而本地稿件反向）。

**放行必须举证**：判定它是既有术语时，**同时说出领域先验出处**（`sharpness-aware minimisation` → Foret et al., SAM）。说不出出处就不能放行。反事实测试：把这个词抽离本文语境、直接放进该领域顶会论文里，**同行审稿人会不会停顿**？

**修法先判意图，不要按优先级试**：
- **场景 A｜图省事**（这个词不承载任何主张）：动词化或拆成从句 —— `norm-dependent coordinate escaping behavior` → `coordinates that depend on the norm escape ...`
- **场景 B｜想立概念但只用了一次**：换常规搭配 `signals robust to community shifts`；**或**显式命名 `We define a community-shift-aware signal as ...` 并全文一致使用（转 `PROSE.INVENTED_CONCEPT_LABEL`）

红线：**不要把一次性造词换成另一个一次性造词**（`exposure-aware` → `visibility-conditioned`），那只是换壳。

`lint.sh` 的 builtin（**只是兜底，不是入口**）已做四件事：**只报前置定语位置**、**放行缩略语定义与全段大写的命名约定**、**给左项复合的命中打 `[multi-part left element]` 风险标记**、**`-based` 默认不报**（`X-based` 是 "based on X" 的构式不是造词，两个年代都在用；含它信号从 16x 稀释到 4x）。造词集中在 `-aware` / `-oriented` / `-centric` / `-guided` / `-conditioned` 这几个后缀上。

机械层由 `policy/lint.sh` 的 builtin 给候选（只报 hapax），**是不是领域术语由你判**——这一步依据你的训练知识，**不可复现、有知识截止、冷门子领域识别率低**。因此**不确定时不报**：误报一个真实领域术语会让作者判定工具不懂本领域、整条规则被关掉，代价远高于漏一个造词。

**不要给现象起名** <!-- policy:PROSE.INVENTED_CONCEPT_LABEL -->
"the supervision paradox" / "workload creep" 这类标签只在两种情况下允许：有文献出处并引用，或是本文明确的命名贡献（显式声明 + 定义 + 全文一致）。两者都不满足就用普通语言描述现象。审稿人会去检索你造的"既有概念"。

**删除无作用的复述，保留必要展开、衔接与局部证据** <!-- policy:PROSE.RESTATEMENT_DILUTION -->
AI 平均把每件事说 1.5 遍：抽象陈述一次 → 给证据 → 换措辞再总结一次。先判断每处复述承担的是定义、推理展开、衔接、总结还是无作用的重复，再按职责删除、合并或回指。试改后重读完整段落，核查范围、证据覆盖、计数单位、推理衔接及本处理解所需的分母、实例和限定；这些信息仍在且无说明作用时才删除。跨节的重复主张不归这里，交 `claim-architecture-review` 的 **P2 relocation-map**——同一命题有多个 home 时由它定 canonical home（最小调用见下方转诊说明）。

**每句必须新增可证伪的内容（"轱辘话"）** <!-- policy:PROSE.SEMANTIC_IDLING -->
与上一条正好相反：那条是**同一个命题说了两遍**，这条是**一个命题都没有**。所以删除测试在这里不成立——空转句删掉后信息同样零损失，但原因不是"别处说过"，而是"这里从来没说过"，修法因此不是删后一句而是补事实。

两种形态：
- **A 零命题（元叙述空转）**：句子在说"我们在做分析 / 这很重要 / 这带来了理解"，却没有任何变量、数值、机制或结论。判据是**可移植性**——这句能不能原样搬进一篇完全不同的论文而不改一个词，能就是空转。
  例：*To provide a comprehensive understanding of the underlying dynamics, we carefully examine the various factors that influence the overall behavior of the system, thereby gaining valuable insights.*（30 词，零具体对象）
- **B 因果回环**：`because` / `since` / `which enables` 之后的解释项是被解释项的换词重述，理由和结论是同一件事。
  例：*The model achieves low latency because the execution time is reduced, which effectively enables faster processing.*（low latency = reduced execution time = faster processing）

**检查方法只有一个**：逐句写出这句断言了什么，**必须包含至少一个具体对象**（变量名/数值/模块名/数据集/机制）；写不出来即形态 A。含因果连接词的，分别写出解释项与被解释项，同一命题两种措辞即形态 B。

**修法只有两条：具体化或删除。** 不要改写成更好听的空话。

**输出改写的前提是这一段还有命题存活**，且存活的命题必须 100% 保留（可压措辞，不可丢断言），方向是**强动词 + 紧凑谓语**，删 `thereby` / `which serves to` / `allowing us to` 这类虚词接从句。**一句都没存活就不要给改写**——那是 escalate，正确输出是删除或转诊。实测依据：对一份十段测试集，出题方给的十条 gold rewrite 盲判后 **6 条仍然违规**，且失败的全部集中在无命题存活的段落（`Our framework consistently outperforms baseline methods on standard benchmarks` 仍无 baseline/benchmark/幅度；`Minimizing intermediate computation time reduces overall end-to-end inference latency` 两个量仍是同一个量）。**压缩对有内容的段落是提纯，对没内容的段落是把空话变短**，而短的空话读起来更像结论。

**不设压缩率目标**：75–85% 是删完填充后观察到的结果，不是该瞄准的指标；当指标会制造为凑比例而删内容的压力。可以报告，不可以当判据。

**逐句提取，逐段判定**：单句脱离上下文判会系统性高估——实测段落粒度对真实已发表论文零误报（30 段），孤立单句粒度误报 3/10，被误报的正是「下一句就兑现的 topic sentence」和领域惯例的动机句。

⚠️ **不要用指标代替判断**：不做嵌入余弦、不做 filler-token 占比、不做命题密度阈值。本仓库实测过这类代理量——结构性重复信号自评 16x，换 fresh 模型盲评后塌到 1.22x，组内离散度比组间差异还大。给判断套阈值，测的是仪器自己。

**豁免**：定义句与形式化陈述；**下一句就落地兑现**的抽象铺垫（那是 topic sentence，判据是兑现距离——隔三句还在抽象层才违规）；Ethics / Threats to Validity / Broader Impact 的规定动作与 `\paragraph{}` 标题句；直接引语与被批评的对象文本。
**Future Work / Conclusion 套话不豁免**——`paving the way for progressive improvements in subsequent research endeavors` 和任何一篇论文的未来工作段可以互换，正是形态 A。未来工作必须点名一个具体限制或一个具体的下一步配置。

⚠️ **判形态 B 之前先问：解释项有没有引入一个独立可测的量？** 有就不是回环，哪怕这个因果在领域内是常识。实测过判案例：`because the representations remain invariant across distribution shifts` 被判成回环，但 invariance → OOD reliability 是真机制。**没被测量的机制主张是含糊，不是空转。**

**报告已放行项**：每段报出被检查句数与放行数。只报违规，作者分不清"查过合格"和"没看到"。

**转诊分流**：一段之内**多数句子**都判为形态 A 时，不要逐句报——整段转 `claim-architecture-review` 跑 **P1 逐段审计**（`spine.md` 不存在时先跑 P0）。逐句"具体化"一个本身没有内容的段落，产出的是更好听的空话；该判的是这段该不该存在（最小调用见下方转诊说明）。

### 8b. 删掉过程流水账（句级） <!-- policy:PAPER.OUTCOME_LOGIC -->

论文写**最终成立的逻辑**，不写**做事的顺序**。时间顺序属于 lab notebook。线编能处理的是其中三种**纯句级**泄漏：

```
we first tried X, which did not work, so we then ...
initially we used A but later switched to B
in an earlier version of this work / in our preliminary implementation
```

**判据（删除测试）**：删掉这段行踪，**最终设计是否仍然完整**？完整则删，直接陈述最终设计；不完整说明那不是行踪，是设计理由，保留并改写成理由。

**不要为这条写 regex。** `first` / `then` / `initially` 在学术散文里合法用法远多于违规用法（"We first define the threat model" 完全正常），规则卡因此刻意不发 `lint_patterns`。逐处判断，不做模式匹配。

**边界（这条最容易被误用成删证据）**：
- 只删**实现弯路**。一个**跑过并被报告的实验**即使当初是"试了一下"，它的结果一旦限定了主张，就是证据不是行踪——保留（`EXP.RESULTS_STATUS_DECLARATION_REQUIRED`）。解释"优势来自哪里"的消融、划定失效边界的负面结果同理，禁令不适用。
- 与 §7b 的分工：`we first tried X, which did not work` 可能同时触发两条——**§7b 管这个不利结果怎么措辞**（别写成自贬），**本条管这段时间顺序该不该出现**。两条各报一次，不合并。

**结构级不归本 skill**：Method 按实现史排序、Results 按跑的时间排序、只为交代"我们也试过"而存在的整段——这些要重排章节，归 `claim-architecture-review` 的 **P3 narrative closure**——它判 spine 是否闭环、以及这个 spine 是不是最强证据指向的那个命题（最小调用见下方转诊说明）。规则卡里那半条**重定义问题、重排贡献的授权**同样是写作/结构层的事，线编不执行。

### 8c. 开发者语态 → 研究对象语言 <!-- policy:PROSE.DEVELOPER_VOICE -->

论文描述研究对象，不记录项目开发过程。这一节不只是删词：每处命中都要**改写**，把句子交还给它真正在讨论的对象。

**先跑定位器，再逐句读。** `policy/lint.sh --rule PROSE.DEVELOPER_VOICE` 只抓得到工程俚语（dump the scores、spin up、kick off）和工具当主语（the pipeline calls、our harness feeds、the scoring script discards）。用普通动词写成的数据处理流水账和操作步骤式 caption 它看不见，必须逐句读。范围是 Method、Setup、Results、Discussion、全部 caption、表格注释和附录。

**判据：重实现测试。** 一个读者只拿着论文、用完全不同的代码重新实现，这句话对新的实现是否仍然成立？只对"我们这份代码、这次运行"成立的，就是 developer voice。对研究对象做的实验操作（fine-tune 三个 epoch、每个样本采样五次）是协议，保留；代码做的机械操作（调用、写盘、解析、缓存、按阶段传递）不进正文。

**改写四步：**
1. 找对象：这句真正在讨论的量、样本、方法步骤或发现。
2. 让对象做主语，工具和流程退出主语位置。
3. 把机械动词换成它建立的关系：compute → 定义或公式；filter/drop → 纳入标准加受影响的样本量；aggregate → 统计量；"call a model to grade" → 测量工具与测量对象；plot → 图里显示的量。
4. 对象层什么都不剩就删；复现需要的细节写成协议事实放进实验设置或附录。

```
✗ The pipeline then calls GPT-4o to grade each response and dumps the scores to disk.
✓ Each response is graded by GPT-4o against the reference answer.

✗ We parse the outputs, deduplicate by hash, and drop rows where the extractor returned NaN.
✓ Duplicate responses are merged, leaving 6,000. Responses without a parsable final answer are excluded (312, 5.2%), leaving 5,688 for analysis.

✗ \caption{We compute the refusal rate for each run, average over seeds, and plot it.}
✓ \caption{Mean refusal rate over five seeds; shaded bands are 95% CIs.}
```

第二组是最常见、也最危险的形态：被 drop 掉的样本是一条纳入标准，它影响多少样本、会不会在条件间有偏，改写后都必须写明，不能藏在一个动词里。

**放行（不要"修"）：** 系统论文里系统本身就是研究对象（"the scheduler dispatches requests to idle workers"）；算法的过程性描述（"the algorithm first computes …"）；实验协议、超参、种子、计算资源；引用使用的外部工具（"We use the LM Evaluation Harness"）；artifact 可得性声明。

**与 §8b 和 provenance 卡的分工：** `PROSE.NO_INTERNAL_PROVENANCE` 判路径、文件名、snake_case 标识符能不能出现，§8b 判运行与调试的时间顺序该不该出现；本节负责删掉之后这句话怎么用对象语言重写。同一句可以三条都报。代码标识符换成概念名或符号后，在首次使用处定义（`PAPER.DEFINE_BEFORE_USE`）。

### 8d. 公式与符号：放进数据流里讲 <!-- policy:PROSE.EQUATION_EXPLANATION -->

Method 和 System Model 里最常见的 AI 写法：每个公式配一条 where 子句，逐个符号对一个名词短语；推导写成一串等式，每行配一句话。单看每个公式都"定义完整"，连起来却读不出数据怎么流动。

**先拿画像，再逐条读。** `uv run skills/claim-architecture-review/scripts/method_profile.py <paper> --show` 列出 Method 节的全部 where 子句原文、"一句话配一行公式"的步数（`ladder_steps`）和只有 then/thus 的过渡数（`bare_transitions`）。这些是定位用的代理量，判断逐条做。

**三条改写规则：**

1. **引入句说作用，不说"下面是定义"。** "The loss is defined as follows:" → "To decide how much each retained sample should resist forgetting, the objective weights the penalty by the influence score $s_i$ from Eq.~(3):"
2. **新符号交代数据流位置。** 每个首次出现的符号写两件事：它从哪来（输入、上游哪步的输出、哪个式子），在这里起什么作用（加权、约束、控制什么）。**粘贴测试**：这条解释原样贴到别的论文同形公式下面还成立吗？成立就是干巴巴的对应关系，要重写。已解释过的符号不再解释。
   ```
   ✗ where L_task is the task loss, L_forget is the forgetting loss, and λ is a hyperparameter.
   ✓ where the task loss is evaluated only on the retained set D_r, so that utility is anchored
     to data the model keeps, and λ sets how far the optimiser may trade that utility for forgetting.
   ```
3. **公式链每一步写出推理关系。** 相邻展示公式之间要说明做了什么操作：代入哪个式子、用了哪个引理或不等式、因为哪个量非负。"Then we have" / "Thus" / "We obtain" 单独出现不算。每句话只是把下一个公式念一遍的，合并成一段推导，把关键步骤的理由写出来。

**不要做过头：** 辅助性公式（一个求和展开、一个记号缩写）不需要三步解释；不要为了"解释完整"给已经解释过的符号再配一条 where；notation table 是查找表，不能代替正文首次使用处的数据流交代，但也不要把整张表在正文里重抄一遍。

**Method 里的取值和篇幅不归本节，转诊**：线编时如果看到 Method 段里写着具体取值（$\lambda=0.1$、backbone、优化器设置）、混进了结果数字，或者新机制只有一句话而标准组件铺了几段，这些都要看 Setup（Experiments 章节里报告结果之前的设置部分，通常是第一个子章节）和整个 Method 的分配才能定，转 `claim-architecture-review` 的 **P1 M-pass**（`spine.md` 在就只对 Method 节跑 P1，不在就先跑 P0）。线编不要自己把数值删掉，那会丢复现信息。 <!-- policy:PAPER.METHOD_INSTANTIATION_SEPARATION --> <!-- policy:PAPER.METHOD_NOVELTY_WEIGHT -->

### 9. Claim–Evidence Calibration（动词对证据） <!-- policy:PROSE.HEDGING_DISCIPLINE -->

逐个实证主张查两件事：**(a) 有没有锚点**（数字/图表/引用在同句或紧邻句），**(b) 动词是否匹配证据强度**。

- 无锚点的比较主张 → 补锚点或收窄："Our method is more robust." → "Our method's accuracy drops by 2 points under distribution shift, versus 11 for the baseline (Fig. 3)."
- 动词强于证据 → 降级：prove/demonstrate/establish/guarantee 只留给数学证明或穷尽验证；实验支撑用 show / provide evidence / improve by N
- 模糊幅度 → 区间 + comparator："a large improvement" → "a 2--6\% improvement over the strongest baseline"（对比对象取最强者，不是 trivial baseline）
- **反向同样违规**：把校准过的 suggest/may indicate 改成确定性动词是制造 over-claim（见 Do NOT Over-Correct §1）

## Common AI Patterns (常见 AI 模式)

### Content Patterns (内容模式)

| Pattern | Description | 中文描述 |
|---------|-------------|----------|
| **Undue emphasis** | "stands as a testament", "crucial role" | "作为……的证明"，"关键作用" |
| **Promotional language** | "vibrant", "rich heritage", "breathtaking" | "充满活力的"，"丰富遗产"，"令人叹为观止" |
| **Vague attributions** | "Experts believe", "Observers note" | "专家认为"，"观察者指出" |
| **Superficial -ing analyses** | "highlighting the importance", "ensuring that" | "强调……的重要性"，"确保……" |
| **Formulaic "challenges" sections** | "Despite X, faces challenges" | "尽管……面临挑战" |

### Language Patterns (语言模式)

| Pattern | Description | 中文描述 |
|---------|-------------|----------|
| **AI vocabulary** | Additionally, crucial, delve, enhance, landscape | 此外，至关重要，深入探讨，增强，格局 |
| **Copula avoidance** | "serves as", "stands for", "represents" | "作为"，"代表"，"充当" |
| **Em dash (zero allowed)** | "X---Y---Z" parenthetical insertions | 破折号一个都不允许（做插入语） | <!-- policy:PROSE.EM_DASH_RESTRICTION -->
| **Colon-list overuse** | "X: A, B, and C" inline enumeration | 冒号引出内联列表 |
| **Rule of three / 列举堆积** | Forcing ideas into groups of three; the same set enumerated twice; multi-word noun phrases stacked inline | 强行三段式；同一集合列两遍；长名词短语内联堆叠 |
| **Elegant variation** | Excessive synonym substitution | 过度换词 |

For comprehensive pattern lists, see:
- **`references/patterns-english.md`** - Complete English pattern reference
- **`references/patterns-chinese.md`** - Complete Chinese pattern reference

## Voice, by Register（语域决定"人味"是什么）

去掉 AI 模式只是一半；另一半取决于语域——**两种语域的"人味"定义相反，用错方向就是制造新的返工**。

### 学术语域（论文、rebuttal、技术报告）——默认

**中性、精确、证据绑定本身就是人类学者的声音。** 不要注入观点、幽默、情绪或第一人称"个性"：

- ❌ 不加 "I think" / "honestly" / 俏皮话 / 情绪反应（这会触发 `PROSE.INFORMAL_VOCABULARY`，且违背 `policy/style-guide.md`）
- ✅ 人味来自：具体的数字和命名的对象、承载主张的短句与展开论证的长句交错（`PROSE.RHYTHM_VARIANCE`）、作者立场通过**主张的选择和证据的排布**表达
- ✅ "we" 是学术标准用法，保留；校准过的 hedge 是学者声音的一部分，保留

### 随意语域（博客、社交帖、newsletter、个人邮件）

此时才适用"注入灵魂"：

- **Have opinions.** "I genuinely don't know how to feel about this" 比中立列利弊更有人味
- **Acknowledge complexity.** "This is impressive but also kind of unsettling" 胜过 "This is impressive."
- **Use "I".** "I keep coming back to..." 是真人在思考的信号
- 中文同理："我真的不知道该怎么看待这件事"比中立地列出利弊更有人味

## ⚠️ Do NOT Over-Correct（学术语域反向护栏）

通用 humanizer 会把合法的学术构造当 AI 痕迹铲掉——**过度矫正制造的问题和 AI 痕迹一样严重**。

护栏有两个方向，**第 1 条是替换方向，其余是删除方向**。这个顺序是实测逼出来的：一次压缩 pass 产生的九处语域违规，没有一处删掉了下面 2–7 条里的任何东西，它们全都是**用低语域措辞替换了合语域措辞**——只讲"不要删"的护栏对这类问题完全不设防。

### 1. 不要在简化/压缩时降低语域 <!-- policy:PROSE.REGISTER_PRESERVATION -->

**语域是编辑动作的属性，不是词的属性**，所以这条判的是 **diff**：一个替换即使**准确**，只要语域低于它替换掉的措辞，就是违规。

| 改前 | 改后（违规） | 问题 |
|---|---|---|
| route micropayments to peers | pay peers | 精确度损失——指称对象没了 |
| a sanction set too high deters | too heavy a one drives off | 名词被代词顶替 + 短语动词顶替拉丁语源动词 |
| permanently excluding a verifier | excluding a verifier for good | 口语惯用语 |
| Institutional instruments impose a cost | Institutions hold levers | 谓语位置的比喻 |
| The bound is monotone. Therefore any continuation tightens. | The bound is monotone, so any continuation tightens. | 连接词降级——`therefore` 标记的逻辑蕴含被抹平（`CONNECTIVE-DOWNGRADE`，关系复核见 `PROSE.CAUSAL_CONNECTIVE`） |

注意前两行**根本不口语**，只是更含糊——词表永远抓不到它们。

**修复规则（先做这个，再考虑自己造措辞）**：**用这篇稿子在别处已经使用的措辞**。实测九处里有七处的正确改法已经存在于更早草稿或另一节中。报告格式必须四列：`original → replacement → suggested wording → source of the suggestion`，写出 source 才可核对。

**易懂 ≠ 低语域。** 降低阅读门槛的正确手段是理顺句子结构、讲清术语，不是换上口语措辞。实测中一处 `at all` 正是 agent 在「让句子更好懂」这一步主动加进去的——**anti-AI pass 本身就会触发这个失效模式**，不只是压缩 pass。

**压缩为什么必然触发这个**：压缩优化词数，而最便宜可砍的恰恰是精确的多音节词。所以 drift 不是失误，是这个优化目标的预期输出，每次压缩 pass 都会复发，除非语域被单独计分。`PROSE.RHYTHM_VARIANCE` 的分布只作诊断，**不为方差改写**；为讲清已有关系而拆合句时，也不得降低语域。

### 以下内容保留，不要"修复"（删除方向）

2. **校准过的 hedging**：suggests / is consistent with / we hypothesize / may indicate 用在真不确定的主张上是**必需的**。把 "the results suggest X" 改成 "the results prove X" 是制造 over-claim（见 `PROSE.HEDGING_DISCIPLINE` 校准红线） <!-- policy:PROSE.HEDGING_DISCIPLINE -->
3. **行动者无关时的被动语态**："Samples were normalized to total protein." 不改主动
4. **第一人称复数 "we"**：学术标准，不为"去 AI 味"改写规避
5. **正式定义、命名的方法/指标、术语、公式、符号**：逐字保留
6. **数字、结果、引用**：不发明或改动，不删论文唯一的事实或结果；cite key 一个不丢。重复数字可减少提及，但须记录同一论断保留的准确位置，逐项核对，不能只看数字仍出现
7. **偶发的三项并列、真实需要的列举**：可以保留。分号执行 `policy/rules/prose-semicolon-restriction.md`「Requirement」「Check」。`PROSE.RULE_OF_THREE` 管的是**密度与重复**，不是禁绝列举——一个方法确实作用于四种维度就该说出那四种；它的修法是给集合命名后引用，**不是删项**

**Funding proposal 是另一个语域**：proposal 靠 vision + feasibility 卖，论文语域要削的 ambition 语言（"long-term goal"、"transformative"）在 proposal 里是预期形态。改 grant/fellowship 文本走 `grant-application-writing` skill，不要用本 skill 的论文标准去压平 vision。

## 两个不同的目标：读者 vs 统计检测器

本 skill 上面所有内容针对的是**读者**——让熟悉 AI 模式的人（现在包括审稿人）读不出机器痕迹。这和**骗过统计检测器**（Pangram、GPTZero、Originality.ai、Turnitin 的 AI 模块）不是同一件事，两者的失败模式互不相关。

| | 读者层（reader tells） | 检测器层（statistical detectors） |
|---|---|---|
| 判据 | 词汇、句式、结构、语气 | 生成动态（planned-text dynamics）+ 主导作者身份 |
| 本 skill 的规则 | 全部有效 | **基本无效** |
| 实测 | — | 同一段文字用 11 种风格重写（punchy / rambling / 全小写 / 带错别字 / ESL 腔 / 模仿特定人笔迹）**全部 100% AI，无梯度** |

**必须说清楚的三件事：**

1. **改完所有 tell ≠ 检测器会放过。** 逐条清完本 skill 的规则只保证人读不出来。如果用户关心的是投稿系统的 AI 检测，直说这两件事不是一回事，别让他以为改完就安全了。
2. **学术语域下唯一可用的检测器手段是 interleave protocol**（见下节）。让文本"看起来乱"的那套办法（全小写、掉撇号、自我打断、`!!`）在论文里是荒谬的，不要用——那是社交/newsletter 语域的技术。
3. **所有阈值都是快照，不是承诺。** 证据来源、日期和样本量见 `references/evidence.md`；检测器会 retrain，任何"多少比例能过"的数字都要重测。

## Interleave Protocol（人类底稿 + AI 补写）

唯一在学术语域下可用、且有实测支撑的检测器层手段。前提是**存在一份用户自己写的底稿**。

**机制**：分类器判的是主导作者身份，不是句子质量。真人写的底稿能吸收相当比例的 AI 句子而仍被判为人类，前提是 AI 句子始终被真人句子夹住。

**执行规则（五条，缺一条就退化）：**

1. **逐字保留用户的句子。** 不改语法、不改错别字、不改跑题的长句——这些是载荷信号。**改写一句人类句子等于把它变成 AI token。**
2. **只加不换。** 你的句子插在他的句子**之间**，绝不连续两句都是你写的。
3. **AI 词占比 ≤ ~40%。**
4. **开头句必须是用户的，逐字保留。** 首批 token 决定分类器的初始判断。
5. **交付时标注哪些句子是他的、哪些是你的**，否则他下一轮编辑会把人类信号改掉。

**实测数据**（Pangram v3.3.2，2026-07-22，n 极小，社交/newsletter 语域）：13% AI 交错 → Human；35% → Human；45% 严格交替 → Human；70% 且含一段连续 AI 块 → 100% AI。

**用在论文上的做法**：让用户口述或速记一段自己的话（idea 底稿、口述转录、实验当天的笔记都行，质量无所谓，作者身份才是关键），你在他的句子之间补技术表述、公式引导、引文衔接。**这条路径的产物仍需过一遍本 skill 的读者层规则**——interleave 保的是检测器，不保证句子写得好。

> ⚠️ 上述比例来自社交语域的小样本，**学术长文没有被测过**。当作 hypothesis 用，不要当作保证；用户真的关心结果时让他自己在目标检测器上复测，并把结果记回 `references/evidence.md`。

## Workflow (工作流程)

> **Order inside this skill — six principles first.** 执行 `skills/writing-anti-ai/SKILL.md`「⚠️ 最高优先级：解释式语域六原则／执行顺序」的全部四步。

> **Check structure within the requested scope.** 单段或单节改写不必先跑整篇 `claim-architecture-review` 或 `paper-self-review`。仅发现段落必要性、位置、跨节重复、论证主线问题，支撑放得太远、设计理由缺失，或术语先用后定义时，先定点调用 `claim-architecture-review`，解决该问题再润色相关文字；只有任务包含投稿质量检查时，才另按 `paper-self-review` 的 checklist 执行。整篇改稿走 `writing-anti-ai-loop`，结构在它的第 2 阶段先处理，不把完整结构审查设为每次线编的前提。

> **整篇逐章改稿先做一次读者读法。** 任务覆盖整篇论文时（包括一章一章分开派发），即使只改一轮、不动论证结构，也先按 `skills/writing-anti-ai-loop/SKILL.md`「1. 先当读者」派一个全新子代理从头读一遍，稿子没变过就复用已有台账。章内能解决的问题交给对应章的改写者，要跨章解决的按上一条转诊，稿内答不了的列给作者。单段或单节不要求。

> **📄 转诊说明（定点调用本 skill 时读这条）**
> 逐节定点跑本 skill 是**合法用法**，不是流水线的错误入口。但本 skill 判不了跨节的事，遇到上述转诊点时，
> **不必重跑整篇 arch-review**——它的 P1 本来就是逐节的：
> - `architecture-review/spine.md` 已存在 → **只对当前这一节跑 P1**，读 ledger 判跨节重复
> - spine 不存在 → 只补理解已定位问题必需的主线（按 P0），再 P1 单节，不扩大成整篇结构审查
> - 术语先用后定义 → 只送列出的术语，跑 P1 的「Define before use」，不需要 P0，也不扫其他节
> - 只有需要全局搬迁规划时才跑 P2/P3
> 转诊要说清**最小需要跑什么**，只丢一个 skill 名字等于没转。

> **🚦 压缩闸门（compression / de-jargon / simplify pass 必须遵守）** <!-- policy:PROSE.REGISTER_PRESERVATION -->
> **register check 未通过之前，不得报告词数或压缩百分比。**
> 实测教训：agent 在作者读到正文之前三次报告「968 → 728 words, −25%」作为成功指标，而那一版正文里有九处语域塌陷。**数字先于质量出现，就会替代质量成为验收标准。**
> 顺序固定为：压缩 → 逐个改动 span 跑替换测试（见 Do NOT Over-Correct §1）→ 用稿件已有措辞修复 → **然后**才报数字。
> **替换测试里点名查一项：`therefore` / `hence` / `thus` / `consequently` 有没有被压成 `, so`**（`CONNECTIVE-DOWNGRADE`）。它是简化指令最稳定的产物，而改后那句完全合法——只有对着改前文本才看得出来。收尾逐处核对关系和语域是否仍准确，不等全文密度越过某个基线才复查。

> **📏 输入尺度会静默削掉覆盖率。** 一段（~200 词）和一整个 `.tex`（1.2 万–6 万词）不是同一件事，但一遍读完再报告，两种情况读起来一样自信。**给整篇时不要一次通读就出结论**——按 section 逐个过，或者明说这一轮只覆盖了哪些规则、哪些部分。给一段或一节时不需要这条。

> **🔁 收尾必做：跑一次机械兜底**
> ```bash
> bash policy/lint.sh <本节所在目录>
> ```
> 本 skill 的 101 条规则由**阅读**执行，其中 33 条同时有正则实现。读一节两千词，第 12 段的一个破折号、一句 36 词的长句，**人会看漏，正则不会**。两层是互补的：判断力来自阅读，不疲劳的覆盖来自 lint。
> 报出来的每一条逐个确认——**不要**因为「我刚才读过了」就跳过。若某条是本 skill 判定后**刻意保留**的（例如 `PROSE.CAUSAL_CONNECTIVE` 三个子类之外的 `, so`），在回复里写明保留理由，不要默默忽略。
> ⚠️ `--constraint-type guardrail` **看不到 guidance 类规则**，收尾要跑不带过滤的完整版。

### For English Text:

1. **Identify patterns** - Scan for AI patterns listed above
2. **Rewrite sections** - Replace AI-isms with natural alternatives
3. **Preserve meaning** - Keep core message intact
4. **Maintain voice** - Match intended tone (formal, casual, technical)
5. **Add soul (casual register only)** - For blogs, social posts and similar casual writing, add personality and opinions as appropriate. For academic writing, follow “Voice, by Register” and preserve a neutral, precise, evidence-bound voice.

### For Chinese Text (中文文本):

1. **识别 AI 模式** - 扫描上述列出的模式
2. **重写问题片段** - 用自然替代方案替换
3. **保留含义** - 保持核心信息完整
4. **维持语调** - 匹配预期的语气（正式、随意、技术）
5. **注入灵魂（仅随意语域）** - 博客、社交帖等可酌情添加个性和观点；学术语域不适用，按「Voice, by Register」保持中性、精确、证据绑定。

## Expression Acceptance（表达验收）

表达验收是独立诊断。历史文风偏好另用 p2g 带范围护栏的词率与措辞分，不代表 AI 使用率或写作质量；多轮的停手、选稿及集中度检查见 `skills/writing-anti-ai-loop/references/multi-round.md`。两种分数不能互相替代。

按 `PROSE.EXPLAINING_REGISTER` 的四维度及五步共同操作验收。若需数值，报告表达验收通过率，固定评估单元并注明已完成数、覆盖率、重大问题及待核项。标点等作者偏好单独报告；改写保真单独验收。没有完整证据记录就不报分，不以“像真人”或词率替代质量，不沿用旧 80 分门槛。例句的适用前提与保留／待核对照见六原则卡 Examples。

## Examples (示例)

See **`examples/`** for before/after transformations:
- **`examples/english.md`** - English text examples
- **`examples/chinese.md`** - Chinese text examples

## Quick Reference (快速参考)

### English - Common Fixes:
| Before | After |
|--------|-------|
| "serves as a testament to" | "shows" |
| "Moreover, it provides" | "It adds" |
| "It's not just X, it's Y" | "X does Y" |
| "Industry experts believe" | "According to [specific source]" |

### 中文 - 常见修复：
| 改写前 | 改写后 |
|--------|--------|
| "作为……的证明" | "表明" |
| "此外，……提供了" | "……增加了" |
| "这不仅仅是……而是……" | "……是……" |
| "专家认为" | "根据[具体来源]" |

## Additional Resources

### Reference Files
- **`references/patterns-english.md`** - Complete English pattern reference
- **`references/patterns-chinese.md`** - 完整中文模式参考
- **`references/evidence.md`** - 证据日志：每条主张的来源/日期/仪器/样本量/失效条件。改规则或被问"凭什么"时读这个

### Evals
- **`evals/evals.json`** - 6 个学术语域回归用例（词表误伤、fractal summary、自造术语、复述稀释、检测器预期管理、中文摘要）。改完 skill 用 `skill-creator` 跑一遍再交付

### Example Files
- **`examples/english.md`** - English before/after examples
- **`examples/chinese.md`** - 中文改写示例

## Best Practices

✅ **DO**:
- Combine pattern detection with the intended register; soul injection applies only to casual writing (blogs, social posts, etc.), not academic prose
- Support both English and Chinese
- Use progressive disclosure (core rules here, details in references/)
- Vary sentence structure and rhythm
- Add specific details instead of vague claims
- Use simple constructions (is/are/have) where appropriate

❌ **DON'T**:
- Ignore the intended register: academic voice is neutral, precise and evidence-bound; added personality and opinions belong only in casual writing
- Leave stereotypic structures intact
- Over-correct and lose the original meaning
- Ignore language-specific patterns
- Make all sentences the same length

## License

MIT

## Attribution

Based on [Wikipedia: Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia/Signs_of_AI_writing), maintained by WikiProject AI Cleanup. Merges content from `humanizer`, `humanizer-zh`, and `stop-slop` skills.
