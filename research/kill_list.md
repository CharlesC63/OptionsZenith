# OptionsZenith Kill List — Non-Negotiable Rejections

Agents MUST check this file before proposing any hypothesis.
Proposing a killed approach wastes sprint budget and will be flagged by the Research Lead.

| Rejected Feature | Reason | Evidence |
|---|---|---|
| Squeeze fire as standalone entry gate | Missed early compression entries; entered after the move had started | bktst-v1.8 ablation: -23% trade count, -18% Sharpe vs v2 |
| Regime gates as standalone blocking gates | Too many false negatives; killed valid setups in choppy-but-trending markets | VIX gate ablation: 31% of profitable trades blocked |
| Bear strategies (bear call/put spreads) | Negative expectancy in ablation; directional bias of system is bullish | 630-trade ablation: bear spreads -0.3 Sharpe vs +0.8 for bull |
| B3 decay exits | Added noise to bull put exits; reduced Sharpe on 50% profit target strategy | bktst-v1.9 vs v2: -0.12 Sharpe degradation |
| ATR trailing stops | Turned +$50K profit into -$28K loss across 630 trades | bktst-v1.7 full ablation documentation |
| Stop losses < 7% | Destroyed edge; whipsawed out of positions before full extension | Multiple parameter sweeps: optimal stop (if any) is 7%+ |

## How to Properly Use Regime Signals (NOT Rejected)

Regime signals are valid as **CONDITIONAL SIZING MODIFIERS**:
- Rising VIX regime: reduce Kelly fraction by 50%
- Low-ADX choppy regime: reduce position size by 30%
- These are NOT blocking gates — they modulate size, not entry permission
