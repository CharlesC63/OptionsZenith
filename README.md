# OptionsZenith

6-Agent Claude Code Quant Hedge Fund Team — Evolving Options Ultra bktst-v2.0

## Architecture

| Agent | Model | Domain |
|---|---|---|
| research-lead | Opus | Orchestration, quality gates, synthesis |
| factor-researcher | Opus | Alpha discovery, hypothesis generation |
| backtest-engineer | Sonnet | Strategy implementation, walk-forward validation |
| risk-manager | Opus | Risk analysis, stress testing (READ-ONLY) |
| execution-engineer | Sonnet | Portfolio construction, Alpaca order routing |
| data-compliance | Sonnet | Data pipelines, audit trails, FINRA compliance |

## Quick Start

```bash
cp .env.example .env           # Fill in your API keys
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
claude --teammate-mode tmux    # Launch with Agent Teams
```

Then run: `/quant-sprint Regime detection as conditional filter on Squeeze+Stack baseline`

## Broker Separation

- **Options Ultra** → IBKR (separate system, do not modify)
- **OptionsZenith** → Alpaca (this system, Level 3 options paper trading)

## Key Files

- `CLAUDE.md` — Research Constitution (loaded by every agent)
- `.claude/agents/` — 6 agent definitions
- `.claude/commands/` — Sprint slash commands
- `research/kill_list.md` — Rejected approaches (non-negotiable)
- `baseline/` — Frozen bktst-v2.0 reference (read-only)
