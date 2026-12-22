# Skill Catalog

## Research & Analysis (5 skills)

| Skill | Trigger Condition |
|-------|-------------------|
| **research-ideation** | Starting a new research topic, brainstorming ideas, literature review, gap analysis, research question formulation |
| **results-analysis** | Analyzing experiment results, statistical testing, creating visualizations, ablation studies |
| **citation-verification** | Verifying citations, checking references, validating bibliography entries |
| **daily-paper-generator** | Generating daily paper summaries, research tracking |
| **paper-figure-generator** | **AUTO-ACTIVATE during paper writing** when drafting Figure 1, system model, method overview, or any section describing a system/pipeline/architecture. Also on explicit diagram requests. Generates editable SVG via AutoFigure-Edit. |

## Paper Writing & Publication (8 skills)

| Skill | Trigger Condition |
|-------|-------------------|
| **ml-paper-writing** | Writing or editing academic papers for NeurIPS/ICML/ICLR/ACL/AAAI/COLM/Nature/Science/Cell/PNAS |
| **claim-architecture-review** | Post-draft structural edit: should-this-paragraph-exist, move/merge/cut, cross-section redundancy, claim spine + story closure (before line-level polish) |
| **writing-anti-ai** | Removing AI writing patterns, improving natural voice, bilingual (EN/CN) |
| **writing-anti-ai-loop** | Revising a whole existing draft ("改这篇，投哪里"): structure, one serial pass per chapter, scan, reference check, with a gate per stage |
| **paper-self-review** | Quality assurance before submission, multi-item checklist (figures + math conformance) |
| **review-response** | Writing rebuttals, responding to reviewer comments |
| **post-acceptance** | Creating presentations, posters, promotion content after paper acceptance |
| **doc-coauthoring** | Collaborative document writing workflow |
| **latex-conference-template-organizer** | Organizing LaTeX conference templates, cleaning Overleaf structures |

## Development (6 skills)

| Skill | Trigger Condition |
|-------|-------------------|
| **daily-coding** | Any code writing/modification task (auto-trigger) |
| **git-workflow** | Git operations, commits, branching, merging |
| **code-review-excellence** | Reviewing code quality, security, maintainability |
| **bug-detective** | Debugging Python/Bash/JS errors, stack trace analysis |
| **architecture-design** | Creating new ML project components with Factory/Registry patterns |
| **verification-loop** | Testing, validation, verification cycles |

## Security Audit (1 skill)

| Skill | Trigger Condition |
|-------|-------------------|
| **circom-auditor** | **Circom / zero-knowledge circuit security review.** Any `.circom` file in scope, or the user says: audit/review/check ZK circuit, find vulnerabilities in circuits, soundness / completeness / privacy bug, under-constrained signal, `<--` without a paired `===`, missing `Num2Bits_strict` or range check, comparator input bounds, booleanity of selectors/muxes, field wraparound / aliasing near `p`, nullifier or replay binding, R1CS / witness manipulation, `zkbugs`. Also on explicit `$circom-auditor` invocation. Defaults to the 17-agent delegated audit workflow; ask for "local mode" to force a single-agent pass. Vendored read-only from `vendor/zk-skills` — patch upstream, not the symlink. |

## Plugin Development (8 skills)

> Claude Code specific — use as reference documentation on Codex.

| Skill | Trigger Condition |
|-------|-------------------|
| **skill-development** | Creating new skills for Claude Code plugins |
| **skill-quality-reviewer** | Reviewing skill quality (4-dimension assessment) |
| **skill-improver** | Improving existing skills based on quality reviews |
| **command-development** | Creating slash commands (Claude Code specific) |
| **command-name** | Plugin structure and naming conventions |
| **agent-identifier** | Agent development and configuration |
| **hook-development** | Hook event handling (Claude Code specific) |
| **mcp-integration** | MCP server integration (Claude Code specific) |

## Tools & Utilities (3 skills)

| Skill | Trigger Condition |
|-------|-------------------|
| **planning-with-files** | Creating implementation plans, tracking progress with Markdown files |
| **uv-package-manager** | Python package management with uv |
| **kaggle-learner** | Learning from Kaggle competition solutions |

## System (2 skills)

| Skill | Trigger Condition |
|-------|-------------------|
| **using-claude-scholar** | Academic papers, research projects, scientific writing — enforces skill evaluation and policy compliance |
| **policy-rule-creator** | Creating new policy rules (requirements → Rule Card → Registry → Integration → validation) |
