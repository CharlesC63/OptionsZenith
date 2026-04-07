---
description: Parameter sensitivity analysis on the validated Squeeze + Stack signal
---

# /squeeze-evolve — Squeeze + Stack Parameter Evolution

**Usage:** `/squeeze-evolve [parameter_to_evolve]`
**Examples:**
- `/squeeze-evolve EMA periods test 5/9/17 vs 8/13/21 vs 13/21/34`
- `/squeeze-evolve B3 threshold sensitivity 8 vs 10 vs 12 vs 15`
- `/squeeze-evolve squeeze timing ATR z-score threshold 0.8 to 1.5`
- `/squeeze-evolve weekly squeeze overlay multi-timeframe confirmation`

This command runs a focused parameter sensitivity analysis on the validated Squeeze +
Stack signal. Any parameter change to the core signal requires full gate passage.

**Warning:** The Squeeze + Stack is the validated edge. Be conservative. A Sharpe
improvement of 0.05-0.10 is meaningful. A Sharpe improvement of 0.50+ is suspicious
and likely overfit to the backtest period.

---

## Squeeze Evolution Protocol

### Step 1: Parameter Specification (factor-researcher)

