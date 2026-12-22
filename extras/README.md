# claude-scholar-extras

Optional companion to [claude-scholar](../README.md), for skills that paper writing does not need.

```bash
claude plugin install claude-scholar-extras@claude-scholar
```

Codex: `scripts/install-codex.sh --extras`.

- **Obsidian**: 13 skills, 9 `/obsidian-*` commands and 2 agents for a project knowledge base
- **Everyday coding**: `daily-coding`, `bug-detective`, `code-review-excellence`, `architecture-design`, `verification-loop`, `uv-package-manager`
- **Building plugins**: `skill-development`, `skill-improver`, `skill-quality-reviewer`, `command-development`, `command-name`, `agent-identifier`, `hook-development`, `mcp-integration`
- **Research**: `research-ideation`, `daily-paper-generator`, `doc-coauthoring`, `kaggle-learner` with the `kaggle-miner` agent
- **Security audit**: `circom-auditor`

`doc-coauthoring` cites rule cards in `policy/rules/`, which ship with the main plugin.
