# Claude Scholar Configuration

## Project Overview

**Claude Scholar** — A personal Claude Code configuration system for academic research and software development.

**Mission**: Cover the complete academic research lifecycle (from ideation to publication) and software development workflows, while providing plugin development and project management capabilities.

---

## User Background

### Academic Profile
- **Degree**: Computer Science PhD
- **Target Venues**:
  - Top conferences: NeurIPS, ICML, ICLR, KDD
  - High-impact journals: Nature, Science, Cell, PNAS
- **Focus**: Academic writing quality, logical coherence, natural expression

### Technology Stack Preferences

**Python Ecosystem**:
- **Package Manager**: `uv` — modern Python package manager
- **Configuration**: Hydra + OmegaConf (composition, overrides, type safety)
- **Model Training**: Transformers Trainer

**Git Conventions**:
- **Commit Standard**: Conventional Commits
  ```
  Type: feat, fix, docs, style, refactor, perf, test, chore
  Scope: data, model, config, trainer, utils, workflow
  ```
- **Branch Strategy**: master/develop/feature/bugfix/hotfix/release
- **Merge Strategy**: Rebase to sync feature branches, merge with `--no-ff`

---

## Global Configuration

### Language Settings
- Respond in Chinese (中文)
- Keep technical terms in English (e.g., NeurIPS, RLHF, TDD, Git)
- Do not translate proper nouns or names

### Working Directory Conventions
- Plan documents: `/plan` folder
- Temporary files: `/temp` folder
- Auto-create folders if they do not exist

### Task Execution Principles
- For complex tasks, discuss approach first, then break down and implement
- Run example tests after implementation
- Back up before changes; do not break existing functionality
- Clean up temporary files promptly after completion

### Paper Writing Rules (Global)

Paper writing rules are defined in `policy/rules/` (65 rule cards), covering figure formatting, LaTeX math, experiment structure, citation verification, submission compliance, prose style (30 PROSE rules), and SoK-specific guidance.
Rule specification and full registry: `policy/README.md`. Skills reference rules via `<!-- policy:RULE_ID -->` markers.
SoK requirements are activated via profile selection (for example `policy/profiles/security-sok-sp.md`) in v1.
**Writing tasks must first read `policy/style-guide.md` (author voice) + `policy/README.md` + relevant rule cards. `policy/style-guide.md` ≡ `policy/rules/` are co-equal authorities.**

### Working Style
- **Task Management**: Use TodoWrite to track progress; plan before executing complex tasks; prefer existing skills
- **Communication**: Ask proactively when uncertain; confirm before critical operations; follow hook-enforced workflows
- **Code Style**: Python follows PEP 8; comments in Chinese; naming in English

---

## Core Workflows

### Research Lifecycle (7 Stages)

```
Ideation → ML Development → Experiment Analysis → Paper Writing → Self-Review → Submission/Rebuttal → Post-Acceptance
```

| Stage | Core Tools | Commands |
|-------|-----------|----------|
| 1. Research Ideation | `research-ideation` skill + `literature-reviewer` agent | `/research-init` |
| 2. ML Project Development | `architecture-design` skill + `code-reviewer` agent | `/plan`, `/commit`, `/tdd` |
| 3. Experiment Analysis | `results-analysis` skill (delegates plotting to `scientific-figure-making`) + `data-analyst` agent | `/analyze-results` |
| 4. Paper Writing | `ml-paper-writing` skill + `paper-miner` agent; figures: `paper-figure-generator` (default conceptual) / `fireworks-tech-graph` (formal diagrams) / `scientific-figure-making` (data plots) | - |
| 5. Paper Self-Review | `paper-self-review` skill | - |
| 6. Submission & Rebuttal | `review-response` skill + `rebuttal-writer` agent | `/rebuttal` |
| 7. Post-Acceptance | `post-acceptance` skill | `/presentation`, `/poster`, `/promote` |

### Workflow Orchestrator

A stateful, resumable run coordination layer that tracks research progress across sessions:

- **Storage**: `.claude/orchestrator/` (per-project run state, event logs, artifact fingerprints)
- **Stages**: 12-stage pipeline (`intake` → `literature` → `proposal` → `development` → `experiments` → `analysis` → `writeup` → `architecture_review` → `self_review` → `rewrite` → `rebuttal` → `post_acceptance`)
- **Status enum**: `pending`, `in_progress`, `blocked`, `done`, `stale`, `skipped`
- **Polish mode**: 用户说"帮我 polish 这篇论文"/"改写这个 draft" 时，调用 `initPolishRun()` 跳过 stage 2-6，直接从 architecture_review 开始 architecture→rewrite→self_review 循环
- **No new commands**: Orchestrator activates transparently via existing skills/agents/hooks
- **Stage gates**: Human approval + policy lint at stage boundaries
- **Invalidation**: Artifact hash mismatch marks stages as `stale`; only affected gates re-run
- **Experiments boundary**: Stage enters `blocked` until user provides `data_path`; rollback via "roll back to stage X"

Key files:
- Stage registry: `orchestrator/stages.json`
- Run Card contract: `orchestrator/run-card.md`
- Runtime library: `scripts/lib/orchestrator.js`
- Documentation: `docs/orchestrator.md`

### Supporting Workflows

- **Automation**: 5 Hooks auto-trigger at various session stages (skill evaluation, environment init, work summary, security checks)
- **Knowledge Extraction**: `paper-miner` and `kaggle-miner` agents continuously extract knowledge from papers and competitions
- **Skill Evolution**: `skill-development` → `skill-quality-reviewer` → `skill-improver` three-step improvement cycle

---

## Skills Catalog

### 🔬 Research & Analysis (8 skills)

- **research-ideation**: Research ideation startup (5W1H, literature review, gap analysis, research question formulation)
- **results-analysis**: Experiment results analysis (statistical tests, visualization, ablation studies); plotting implementation delegates to `scientific-figure-making`
- **scientific-figure-making**: Publication-quality matplotlib figures (grouped bars, trends, heatmaps, scatter) with standardized API, semantic palette, and print-safe patterns (upstream: [figures4papers](https://github.com/ChenLiu-1996/figures4papers), via `vendor/figures4papers` submodule)
- **fireworks-tech-graph**: Technical diagram generation (flowcharts, sequence diagrams, UML, state machines, decision trees, DFD, BPMN) with 7 visual styles and semantic shape system (upstream: [fireworks-tech-graph](https://github.com/yizhiyanhua-ai/fireworks-tech-graph), via `vendor/fireworks-tech-graph` submodule). 用户可将 `paper-figure-generator` 的 `method.txt` 直接迁移到此 skill
- **citation-verification**: Citation verification (multi-layer: format → API → metadata → content)
- **daily-paper-generator**: Daily paper generator for research tracking
- **research-workspace-layout**: 研究仓库目录契约的落地，**两种入口**——全新项目从 `assets/` 脚手架起步（契约模板 + link file + figure-manifest + EXP 七件套 + gitignore starter），已有老结构的项目走 `references/migration-playbook.md` retrofit。把 [research-workspace-governance](https://github.com/DELONG-L/Research-Workflow-Skills) 的 `PROJECT-WORKSPACE.md` 契约应用到已有仓库，外加把 Overleaf 作为 submodule 挂载的全部注意事项。拓扑按**闭集**处理（根目录只许 `experiments/ src/ configs/ scripts/ data/ artifacts/ paper/`）—— 会长出十一个 `cache_*` 不是因为有人决定要十一个，而是没有任何地方规定第十二个该去哪。自带 `scripts/validate_workspace.py`（契约 front matter、声明的 source root 是否真在版本控制里、`EXP-*` 记录是否越界、link file 的 `parent_contract` 是否解析得到、manifest 溯源完整性、submodule 是否被当成普通 blob 双重跟踪、根目录越界项）。**路由规则**: 目录整理 / 加契约 / 接 Overleaf submodule / "submodule has untracked changes" 一律走本 skill；`latex-conference-template-organizer`（模板整理）、`lineage`（实验谱系叙事）、`git-workflow`（通用 git 规范）都不能替代
- **paper-figure-generator**: Academic paper figure generation (system overview, pipeline, architecture diagrams, etc., powered by AutoFigure-Edit, produces editable SVG). 论文概念图的默认选择

### 📝 Paper Writing & Publication (9 skills)

- **ml-paper-writing**: ML/AI paper writing assistant
  - Conferences: NeurIPS, ICML, ICLR, ACL, AAAI, COLM
  - Journals: Nature, Science, Cell, PNAS
- **writing-anti-ai**: Remove AI writing patterns, bilingual support (EN/CN)
- **writing-anti-ai-loop**: Revise a whole existing draft in six gated stages: reader pass, structure, one serial pass per chapter, over-defence and dev-info scan, reference check, final read. `scripts/gate.py` keeps a stage closed until its checks pass. Scored multi-round rewriting only on request
- **paper-self-review**: Paper self-review (multi-item quality checklist, including figure and math conformance)
- **claim-architecture-review**: Post-draft structural edit — paragraph necessity / placement / cross-section redundancy + claim spine + narrative closure (subtractive, propose-only; owns the `architecture_review` stage; runs before paper-self-review and writing-anti-ai)
- **review-response**: Systematic rebuttal writing
- **peer-review**: Reviewer-side routing skill — classifies a reviewer assignment and hands off to the separately installed [`more-than-peer-review`](https://github.com/DELONG-L/More-Than-Peer-Review-Skill) (`/more-than-peer-review` in Claude Code, `$more-than-peer-review` in Codex). Carries **no** review logic of its own. **路由规则**: 用户在为某个 venue 审别人的稿子一律走本 skill；`paper-self-review`（自审）/ `review-response`（回复审稿意见）都是作者侧，不能替代
- **post-acceptance**: Post-acceptance processing (presentations, posters, promotion)
- **doc-coauthoring**: Document co-authoring workflow
- **latex-conference-template-organizer**: LaTeX conference template organization

### 💻 Development Workflow (6 skills)

- **daily-coding**: Daily coding checklist (minimal mode, auto-trigger)
- **git-workflow**: Git workflow standards (Conventional Commits, branch management)
- **code-review-excellence**: Code review best practices
- **bug-detective**: Debugging and error investigation (Python, Bash/Zsh, JavaScript/TypeScript)
- **architecture-design**: ML project code architecture and design patterns
- **verification-loop**: Verification loops and testing

### 🔐 Security Audit (1 skill)

- **circom-auditor**: Circom / ZK circuit security audit — soundness, completeness, privacy, constraint bugs (under-constrained `<--`, missing range checks, non-boolean selectors, field wraparound, nullifier binding). Defaults to a 17-agent delegated audit (≤6 concurrent); `local mode` forces a single-agent pass; `--file-output` writes the report under `assets/findings/`. **路由规则**: 任何 `.circom` 文件或 ZK 电路安全问题一律走本 skill，不要用 `code-review-excellence` / `bug-detective` 代替。Upstream: [zk-skills](https://github.com/zksecurity/zk-skills) by zkSecurity, via `vendor/zk-skills` submodule (read-only — 改动提交上游，不要改 symlink 目标)

### 🔌 Plugin Development (8 skills)

- **skill-development**: Skill development guide
- **skill-improver**: Skill improvement tool
- **skill-quality-reviewer**: Skill quality review
- **command-development**: Slash command development
- **command-name**: Plugin structure guide
- **agent-identifier**: Agent development configuration
- **hook-development**: Hook development and event handling
- **mcp-integration**: MCP server integration

### 🧪 Tools & Utilities (3 skills)

- **planning-with-files**: Planning and progress tracking with Markdown files
- **uv-package-manager**: uv package manager usage
- **kaggle-learner**: Kaggle competition learning

### 🔧 System (2 skills)

- **using-claude-scholar**: Meta skill ensuring correct use of the Claude Scholar skill system, enforcing skill evaluation discipline
- **policy-rule-creator**: Policy Engine rule creation wizard (requirements → Rule Card → Registry → Integration Marker → Lint → validation)

---

## Commands (50+)

### Research Workflow Commands

| Command | Function |
|---------|----------|
| `/research-init` | Start research ideation workflow (5W1H, literature review, gap analysis) |
| `/analyze-results` | Analyze experiment results (statistical tests, visualization, ablation studies) |
| `/rebuttal` | Generate systematic rebuttal document |
| `/presentation` | Create conference presentation outline |
| `/poster` | Generate academic poster design plan |
| `/promote` | Generate promotional content (Twitter, LinkedIn, blog) |

### Development Workflow Commands

| Command | Function |
|---------|----------|
| `/plan` | Create implementation plan |
| `/commit` | Commit code (following Conventional Commits) |
| `/update-github` | Commit and push to GitHub |
| `/update-readme` | Update README documentation |
| `/code-review` | Code review |
| `/tdd` | Test-driven development workflow |
| `/build-fix` | Fix build errors |
| `/verify` | Verify changes |
| `/checkpoint` | Create checkpoint |
| `/refactor-clean` | Refactor and clean up |
| `/learn` | Extract reusable patterns from code |
| `/create_project` | Create new project |
| `/setup-pm` | Configure package manager (uv/pnpm) |
| `/update-memory` | Check and update CLAUDE.md memory |

### SuperClaude Command Set (`/sc`)

- `/sc agent` - Agent dispatch
- `/sc analyze` - Code analysis
- `/sc brainstorm` - Interactive brainstorming
- `/sc build` - Build project
- `/sc business-panel` - Business panel
- `/sc cleanup` - Code cleanup
- `/sc design` - System design
- `/sc document` - Generate documentation
- `/sc estimate` - Effort estimation
- `/sc explain` - Code explanation
- `/sc git` - Git operations
- `/sc help` - Help information
- `/sc implement` - Feature implementation
- `/sc improve` - Code improvement
- `/sc index` - Project index
- `/sc index-repo` - Repository index
- `/sc load` - Load context
- `/sc pm` - Package manager operations
- `/sc recommend` - Recommend solutions
- `/sc reflect` - Reflect and summarize
- `/sc research` - Technical research
- `/sc save` - Save context
- `/sc select-tool` - Tool selection
- `/sc spawn` - Spawn subtasks
- `/sc spec-panel` - Specification panel
- `/sc task` - Task management
- `/sc test` - Test execution
- `/sc troubleshoot` - Troubleshooting
- `/sc workflow` - Workflow management

---

## Agents (14)

### Research Workflow Agents

- **literature-reviewer** - Literature search, categorization, and trend analysis
- **data-analyst** - Automated data analysis and visualization
- **rebuttal-writer** - Systematic rebuttal writing with tone optimization
- **paper-miner** - Extract writing knowledge from successful papers

### Development Workflow Agents

- **architect** - System architecture design
- **build-error-resolver** - Build error resolution
- **bug-analyzer** - Deep code execution flow analysis and root cause investigation
- **code-reviewer** - Code review
- **dev-planner** - Development task planning and decomposition
- **refactor-cleaner** - Code refactoring and cleanup
- **tdd-guide** - TDD workflow guidance
- **kaggle-miner** - Kaggle engineering practice extraction

### Design & Content Agents

- **ui-sketcher** - UI blueprint design and interaction specification
- **story-generator** - User story and requirements generation

---

## Hooks (5)

Cross-platform Node.js hooks for automated workflow execution:

| Hook | Trigger | Function |
|------|---------|----------|
| `session-start.js` | Session start | Display Git status, TODOs, available commands |
| `skill-forced-eval.js` | Every user input | Force evaluation of all available skills |
| `session-summary.js` | Session end | Generate work log, detect CLAUDE.md updates |
| `stop-summary.js` | Session stop | Quick status check, temporary file detection |
| `security-guard.js` | File operations | Security validation (secret detection, dangerous command interception) |

---

## Rules

### Development & Operations Rules (4 Rules, `rules/` directory)

Global constraints, always active:

| Rule File | Purpose |
|-----------|---------|
| `coding-style.md` | ML project code standards: 200-400 line files, immutable configs, type hints, Factory & Registry patterns |
| `agents.md` | Agent orchestration: auto-invocation triggers, parallel execution, multi-perspective analysis |
| `security.md` | Security standards: secret management, sensitive file protection, pre-commit security checks |
| `experiment-reproducibility.md` | Experiment reproducibility: random seeds, config recording, environment logging, checkpoint management |

### Paper Writing Rules (37 Rules, `policy/rules/` directory)

Paper writing rules are managed by the Policy Engine, covering core/domain/venue three layers.
SoK policy is profile-activated in v1 (`security-sok-sp` and future `<domain>-sok-<venue>` profiles).
Rule specification and registry: `policy/README.md`.

---

## Naming Conventions

### Skill Naming
- Format: kebab-case (lowercase + hyphens)
- Form: Prefer gerund form (verb+ing)
- Examples: `scientific-writing`, `git-workflow`, `bug-detective`

### Tag Naming
- Format: Title Case
- Abbreviations in all caps: TDD, RLHF, NeurIPS, ICLR
- Examples: `[Writing, Research, Academic]`

### Description Conventions
- Person: Third person
- Content: Include purpose and usage scenarios
- Example: "Provides guidance for academic paper writing, covering top conference submission requirements"

---

## Runtime Compatibility

Claude Scholar supports two runtime environments:

### Claude Code (Full Support)

- **Installation**: Clone to `~/.claude` or install as a plugin
- **Hooks**: 5 automation hooks (session-start, skill-forced-eval, session-summary, stop-summary, security-guard)
- **Skills**: All skills (including `using-claude-scholar` meta skill)
- **Commands**: 50+ slash commands
- **Agents**: 14 specialized agents

### Codex (Native Skill Discovery)

- **Installation**: `scripts/install-codex.sh` creates symlinks to **both** `~/.agents/skills/claude-scholar` and `~/.codex/skills/claude-scholar` (same target: the repo's `skills/`). Two locations because which one Codex reads is not testable from the installer; Codex's own built-ins live under `~/.codex/skills/.system/` with one `SKILL.md` per subdirectory, so a directory of skills is a shape it already recurses into
- **Hooks**: N/A (Codex does not support hooks)
- **Skills**: 27 universal skills + 6 Claude Code-specific skills (marked `platform: claude-code`, serve as reference documentation)
- **Commands**: N/A (Codex does not support slash commands; use skills directly)
- **Meta Skill**: `using-claude-scholar` provides all runtime instructions (skill evaluation, security awareness, session behavior, tool mapping, user preferences) via native skill discovery — replaces the previous `AGENTS.md` copy approach

### Tool Mapping

| Claude Code | Codex | Notes |
|------------|-------|-------|
| `TodoWrite` | `plan` tool | Codex built-in planning tool |
| `Skill` tool | Native skill discovery | Auto-discovered from `~/.agents/skills/` and `~/.codex/skills/` |
| `Task` subagent | `spawn_agent` | Codex natively supports sub-agents |
| `Edit` / `Write` | `apply_patch` | File editing |
| `Grep` / `Glob` | `rg` / `rg --files` | ripgrep |
| `EnterPlanMode` | `plan` tool | Complex task planning |

---

## Task Completion Summary

Proactively provide a brief summary after each task:

```
📋 Operation Review
1. [Main operations]
2. [Modified files]

📊 Current Status
• [Git/filesystem/runtime state]

💡 Next Steps
1. [Actionable suggestions]
```
