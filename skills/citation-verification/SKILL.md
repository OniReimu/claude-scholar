---
name: citation-verification
description: This skill provides reference guidance for citation verification in academic writing. Use when the user asks to "verify citations/references", "check whether these papers are real", "audit the .bib file", "check the claims match the cited sources", "find fake/hallucinated citations", or mentions retraction checks, BibTeX key hygiene, or per-claim support verification (CITE.CLAIM_SUPPORT_REQUIRED with verbatim spans + locators). Covers the multi-layer pipeline (format → API existence → metadata match → claim-level content support). Do not use for literature discovery or related-work drafting (knows-literature / ml-paper-writing) — this skill verifies citations that already exist in the draft.
tags: [Research, Academic, Citation, Reference]
version: 0.2.0
---

# Citation Verification Reference Guide

A reference guide for citation verification in academic paper writing, providing verification principles and best practices.

## Policy Rules

> 本 skill 执行以下论文写作规则。权威定义在 `policy/rules/`。
> 行内出现处标记为 `<!-- policy:{id} -->`。**冲突时以 `policy/rules/` 为准。**

| Rule ID | 摘要 |
|---------|------|
| `CITE.VERIFY_VIA_API` | 引文API验证 |
| `CITE.CLAIM_SUPPORT_REQUIRED` | claim 级支撑核查（quote/paraphrase 需来源 span + locator） |
| `BIBTEX.CONSISTENT_CITATION_KEY_FORMAT` | BibTeX key格式统一 |

**Core Principle**: Proactively verify every citation during the writing process using WebSearch and Google Scholar.

> **读论文步骤走 Knows**：核查 claim 支撑（`CITE.CLAIM_SUPPORT_REQUIRED`）需要"读来源论文"时，优先走 `knows-literature` bridge 的 `sidecar-reader`（单篇 Q&A + span 定位）；BibTeX key 派生可用 Knows CLI 的 `cite-key`。Knows 不可用再 fall back 到 WebSearch/Scholar。

## Core Problems

Citation issues in academic papers seriously impact research integrity:

1. **Fake citations** - Citing non-existent papers (common issue with AI-generated citations)
2. **Incorrect information** - Mismatched authors, titles, years, etc.
3. **Inconsistent formatting** - Mixed citation formats
4. **Missing citations** - Referenced but uncited work

These issues can lead to:
- Paper rejection or retraction
- Damage to academic reputation
- Reviewers questioning research rigor

**Special risk with AI-assisted writing**: AI-generated citations have approximately 40% error rate; every citation must be verified via WebSearch. <!-- policy:CITE.VERIFY_VIA_API -->

## Verification Principles

This skill provides verification principles based on WebSearch and Google Scholar:

### 1. Proactive Verification (Verify During Writing)

**Core idea**: Verify immediately when adding a citation, rather than checking after writing is complete.

- Search for the paper via WebSearch each time a citation is needed
- Confirm the paper exists on Google Scholar
- Add to bibliography only after verification passes

### 2. Google Scholar Verification

**Why Google Scholar**:
- Most comprehensive academic literature coverage
- Provides citation count (credibility indicator)
- Directly provides BibTeX format
- Free and no API required

**Verification steps**:
1. WebSearch query: `"site:scholar.google.com [paper title] [first author]"`
2. Confirm the paper appears in results
3. Check citation count (abnormally low counts may indicate issues)
4. Click "Cite" to get BibTeX <!-- policy:BIBTEX.CONSISTENT_CITATION_KEY_FORMAT -->

### 3. Information Matching Verification

**Information that must match**:
- Title (only capitalization and LaTeX markup may differ)
- Authors: every name, in the same order. No `and others` in the `.bib`
- Year and venue of the version you cite. A preprint cited as a published paper, or the reverse, is an error to fix
- DOI, URL and link: open each one and confirm it leads to this work

Compare against the page of the work itself (publisher, proceedings, arXiv), never against memory or a search snippet. A field you cannot confirm is marked unverified and reported to the author; it is never guessed.

**Whole bibliography**: `python3 scripts/bib_records.py MAIN.tex references.json` reads the source records for entries with a DOI, an arXiv id or a title Crossref knows, and lists the rest to do by hand. In a whole-paper revision, `writing-anti-ai-loop/scripts/gate.py check OUT 5` compares them with the `.bib` field by field.

### 4. Claim Support Verification <!-- policy:CITE.CLAIM_SUPPORT_REQUIRED -->

**Key principle**: existence + metadata（§1–§3）保证不了"这篇文献真的支撑你这句话"。每个挂在**具体断言**上的引用，必须在一个可访问的来源 span 里有支撑。按 claim 类型分流：

- **Direct quote** → 逐字原文 + page/locator。
- **Paraphrase**（转述某文献的具体结论/数字/方法）→ 语义匹配的来源 span + page/section locator。
- **General-contribution**（只引文献整体存在/主题，不挂具体断言）→ 走 §1–§3 的存在性/metadata 验证即可。

**核查动作（每条记录 `key + claim text + 类型 + locator + status`）**：
1. 用 WebSearch / OA 源访问原文，定位支撑 span（quote 比对逐字、paraphrase 确认语义匹配）。
2. **撤稿 / 勘误检查**：确认被引文献未被 retract（Semantic Scholar / Crossref / OpenAlex 元数据）。
3. 记录 section/page locator。

**Failure-safe（不可违反，对齐 policy 规则）**：
- 绝不编造逐字引语、页码或"implied by"式伪支撑。
- 无法访问来源 → 只允许降级为 general-contribution 引用并标 `[CLAIM NOT VERIFIED]`（引语用 `[QUOTE NOT VERIFIED]`），不得把具体断言强行挂上去。
- 若被引文献其实不支撑该 claim → **指出作者真正想引的那篇**（suggest the real paper），而不是把错引硬推过去。
- 成稿前清零所有 `[CLAIM NOT VERIFIED]` / `[QUOTE NOT VERIFIED]` marker（`policy/lint.sh` 会命中未解决 marker）。

## Verification Workflow

### Integration into Writing Process

```
Need a citation during writing
    ↓
WebSearch to find the paper
    ↓
Google Scholar to verify existence
    ↓
Confirm paper details
    ↓
Look for a published version (use it instead of arXiv)
    ↓
Get BibTeX (drop pages, volume, issue)
    ↓
(If citing a specific claim) Verify the claim
    ↓
Add to bibliography
```

**Key point**: Verification is part of the writing process, not a separate post-processing step.

## Usage Guide

### Using with ml-paper-writing

The verification principles of this skill are integrated into the Citation Workflow of the `ml-paper-writing` skill.

**Auto-trigger**: Citation verification is automatically executed when writing papers with the ml-paper-writing skill.

**Manual reference**: Refer to this skill when you need detailed verification principles.

### Verification Step Example

**Scenario**: Need to cite the Transformer paper

```
Step 1: WebSearch lookup
Query: "Attention is All You Need Vaswani 2017"
Result: Found multiple sources for the paper

Step 2: Google Scholar verification
Query: "site:scholar.google.com Attention is All You Need Vaswani"
Result: ✅ Paper exists, 50,000+ citations, NeurIPS 2017

Step 3: Confirm details
- Title: "Attention is All You Need"
- Authors: Vaswani, Ashish; Shazeer, Noam; Parmar, Niki; ...
- Year: 2017
- Venue: NeurIPS (NIPS)

Step 4: Get BibTeX
- Click "Cite" on Google Scholar
- Select BibTeX format
- Copy BibTeX entry

Step 5: Add to bibliography
- Paste into .bib file
- Use \cite{vaswani2017attention} in the paper
```

### Handling Verification Failures

**If the paper cannot be found on Google Scholar**:

1. **Check spelling** - Is the title or author name correct?
2. **Try different queries** - Use different keyword combinations
3. **Find alternative sources** - Try arXiv, DOI
4. **Mark as pending** - Use `[CITATION NEEDED]` marker
5. **Notify the user** - Clearly state the citation cannot be verified

**If information doesn't match**:

1. **Confirm the source** - Did you find the correct paper?
2. **Check versions** - Preprint vs. published version. When a conference or journal version exists, cite it instead of the arXiv version, and confirm that any cited quote or number is in it
3. **Update information** - Use the most accurate version
4. **Record discrepancies** - Note the reason for differences

## Best Practices

### Preventing Fake Citations

1. **Never generate citations from memory** - AI-generated citations have 40% error rate <!-- policy:CITE.VERIFY_VIA_API -->
2. **Use WebSearch to find** - Verify every citation through WebSearch
3. **Confirm on Google Scholar** - Verify paper existence on Google Scholar
4. **Verify promptly** - Verify when adding citations, don't wait until finished

### Handling Verification Failures

1. **Don't guess** - If you can't find the paper, don't fabricate information
2. **Mark clearly** - Use `[CITATION NEEDED]` to mark explicitly
3. **Notify the user** - Clearly state which citations cannot be verified
4. **Provide reasons** - Explain why verification failed (not found, info mismatch, etc.)

### Improving Verification Accuracy

1. **Complete queries** - Include title, author, year
2. **Check citation count** - Citation count on Google Scholar is a credibility indicator
3. **Confirm venue** - Verify conference/journal name is correct
4. **Verify claims** - When citing specific claims, confirm they exist in the paper

### Common Pitfalls

❌ **Wrong approach**:
- Generating BibTeX from memory
- Skipping Google Scholar verification
- Assuming a paper exists
- Not marking unverifiable citations

✅ **Correct approach**:
- Search every citation with WebSearch
- Confirm on Google Scholar
- Copy BibTeX from Google Scholar
- Clearly mark unverifiable citations

## Summary

**Core Principle**: Proactively verify every citation during the writing process using WebSearch and Google Scholar.

**Key Steps**:
1. WebSearch to find the paper
2. Google Scholar to verify existence
3. Confirm details
4. Get BibTeX
5. Verify claims (if needed)
6. Add to bibliography

**Failure handling**: When verification fails, mark as `[CITATION NEEDED]` and clearly notify the user.

**Integration**: The principles of this skill are integrated into the ml-paper-writing skill for automatic verification.
