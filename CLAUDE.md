# CLAUDE.md — OptionsZenith Research Constitution

**Project:** OptionsZenith
**Version:** 1.0
**Last Updated:** 2026
**Underlying System:** Options Ultra (bktst-v2.0, ec2-v18.0)
**Owner:** Charles C. | CharlesC63/optionspro-dev (etrade-execution branch)

---

## 1. Project Identity

**OptionsZenith** is a six-agent Claude Code quantitative research team evolving
the Options Ultra trading system (bktst-v2.0). The agents conduct hypothesis-driven
factor research, implement improvements using the existing backtest framework, validate
results through multi-gate testing, and prepare validated strategies for paper trading
on **Alpaca** before any live capital deployment.

> **Broker separation note:** Options Ultra (the existing live system) runs on IBKR
> (account DUP584007, IB Gateway on EC2 at 3.208.251.191). OptionsZenith is a
> **separate project** that uses Alpaca as its broker. These two systems do not share
> a broker connection — this separation is intentional and must be preserved.

**Mission:** Discover, test, and deploy improvements to the Squeeze + Stack options
trading system through disciplined multi-agent quantitative research.

**Non-mission:** Do not reinvent the system. Do not discard validated edges. Do not
revisit killed approaches. Build on what works.

**Baseline:** The `/baseline/` directory contains the frozen bktst-v2.0 codebase. All
agent outputs are measured against baseline performance. Baseline modification is
prohibited.

---

## 2. Agent Roster and Domain Boundaries

Six agents operate in this project. Each agent ONLY reads/writes within its assigned
domain. Cross-domain writes require explicit Research Lead approval logged in
`/research/results/cross_domain_approvals.log`.

| Agent | Model | Primary Domain | Read Access | Write Access |
|---|---|---|---|---|
| research-lead | Claude Opus 4 | `/research/results/` | ALL (read-only everywhere) | `/research/results/` only |
| factor-researcher | Claude Opus 4 | `/research/factors/`, `/research/hypotheses/` | `/research/`, `/data/`, `/baseline/` | `/research/factors/`, `/research/hypotheses/` |
| backtest-engineer | Claude Sonnet 4 | `/backtests/`, `/strategies/` | `/research/factors/`, `/baseline/`, `/data/processed/` | `/backtests/`, `/strategies/` |
| risk-manager | Claude Opus 4 | `/risk/reports/` | ALL (read-only) | `/risk/reports/` only |
| execution-engineer | Claude Sonnet 4 | `/portfolio/`, `/orders/` | `/strategies/`, `/risk/reports/`, `/portfolio/` | `/portfolio/`, `/orders/` |
| data-compliance | Claude Sonnet 4 | `/data/`, `/audit/`, `/compliance/` | ALL data directories | `/data/processed/`, `/audit/`, `/compliance/` |

**Enforcement:** The `settings.json` permission rules enforce these boundaries at the
tool level. If you receive a permission error, do not attempt to work around it. Log
the cross-domain request to `/research/results/cross_domain_requests.log` and notify
the Research Lead.

---

## 3. The Frozen Baseline

### 3.1 Baseline Location

```
/baseline/
├── strategies/
│   ├── bull_call_spread.py        ← 10-day fixed hold
│   └── bull_put_spread.py         ← 50% profit target exit
├── indicators/
│   ├── squeeze.py                 ← TTM Squeeze (sq_on, sq_off, mom_lr)
│   ├── ema_stack.py               ← EMA(8) > EMA(13) > EMA(21)
│   └── b3_momentum.py             ← B3 momentum >= 10
└── backtest_results/
    ├── bktst_v2_bull_call_summary.json
    └── bktst_v2_bull_put_summary.json
```

### 3.2 Baseline Preservation Rules

1. NO agent may modify any file in `/baseline/`. The directory is read-only.
2. All new strategies must benchmark against baseline. Report `baseline_delta_sharpe`
   in every backtest summary JSON.
3. Any hypothesis that degrades baseline Sharpe by MORE THAN 10% is automatically
   rejected. Log to `/research/kill_list.md` with evidence.
4. Baseline backtest results are the performance floor. A new strategy must match or
   exceed baseline on: Sharpe, max drawdown, and win rate.

---

## 4. The Validated Edge — Protect At All Costs

The following parameters and logic define the validated edge. Do not modify these
without passing ALL 10 quality gates first. Document any changes to these parameters
as a separate hypothesis with full ablation.

### 4.1 Entry Signal: Squeeze + Stack

```python
# EMA Stack condition (all three must be true)
ema_stack = (ema_8 > ema_13) and (ema_13 > ema_21)

# B3 Momentum condition
b3_gate = b3_momentum >= 10

# Entry: BOTH conditions required
entry_signal = ema_stack and b3_gate
```

### 4.2 Entry Timing: During Compression, Not After Breakout

This is the most counterintuitive and most important aspect of the validated edge.
Entries occur DURING squeeze compression, not after squeeze fire.

```python
# Squeeze compression entry timing
sq_compression = (
    sq_on == True and          # Squeeze is ON (Bollinger inside Keltner)
    mom_lr > 0 and             # Rising momentum (positive and increasing)
    atr_z <= 1.0               # ATR z-score below 1 (not extended)
)

# Full entry condition
full_entry = entry_signal and sq_compression
```

The rationale: by the time squeeze fires (sq_on transitions to False), the move has
already started. Early entry during compression captures the full extension. This
was validated across 630+ backtest trades.

### 4.3 Strategy Parameters

**Bull Call Spreads:**
- Structure: Long ITM call + Short OTM call (same expiration)
- Hold period: Fixed 10 days (do not use dynamic exits for call spreads)
- DTE at entry: 30–45 DTE preferred
- Delta target: Long leg 0.55–0.70 delta

**Bull Put Spreads:**
- Structure: Short OTM put + Long further OTM put (same expiration)
- Exit: 50% profit target (close when spread value = 50% of max credit received)
- DTE at entry: 21–35 DTE preferred
- Strike placement: Short put at 0.20–0.30 delta

**Holding Window:** Edge exists in the 1–10 day window. After day 10, historical
evidence shows diminishing returns. Do not extend holds beyond 10 days without a
new validated hypothesis.

**Stop Losses:** No traditional stop losses below 7%. Historical testing (630 trades)
showed ATR trailing stops converted +$50K profit to -$28K loss. If implementing any
stop logic, threshold must be >= 7% and must pass full 10-gate validation.

---

## 5. The Kill List — Non-Negotiable Rejections

These approaches have been tested, failed, and documented. Agents MUST check
`/research/kill_list.md` before proposing any new hypothesis. Proposing a killed
approach wastes sprint budget and will be flagged by the Research Lead.

The kill list is enforced at hypothesis creation time. See full documentation in
`/research/kill_list.md`.

| Rejected Feature | Rejection Reason | Evidence |
|---|---|---|
| Squeeze fire as standalone entry gate | Missed early compression entries; entered after the move had started | bktst-v1.8 ablation, -23% trade count, -18% Sharpe vs v2 |
| Regime gates as standalone blocking gates | Too many false negatives; killed valid setups in choppy-but-trending markets | VIX gate ablation: 31% of profitable trades blocked |
| Bear strategies (bear call/put spreads) | Negative expectancy in ablation; directional bias of system is bullish | 630-trade ablation: bear spreads -0.3 Sharpe vs +0.8 for bull |
| B3 decay exits | Added noise to bull put exits; reduced Sharpe on 50% profit target strategy | bktst-v1.9 vs v2: -0.12 Sharpe degradation |
| ATR trailing stops | Turned +$50K profit into -$28K loss across 630 trades | bktst-v1.7 full ablation documentation |
| Stop losses < 7% | Destroyed edge; whipsawed out of positions before full extension | Multiple parameter sweeps: optimal stop (if any) is 7%+ |

**How to properly use regime signals (not rejected):** Regime signals are valid as
CONDITIONAL SIZING MODIFIERS. A rising VIX regime reduces Kelly fraction by 50%.
A low-ADX choppy regime reduces position size by 30%. These are not blocking gates;
they modulate size, not entry permission.

---

## 6. Research Quality Gates

Every hypothesis must pass ALL 10 gates before promotion. The Research Lead tracks
gate status for each hypothesis in `/research/results/pipeline_state.json`.

| Gate | Metric | Threshold | Who Checks |
|---|---|---|---|
| 1 | Out-of-sample Sharpe | > 0.80 | backtest-engineer |
| 2 | Deflated Sharpe Ratio (DSR) | >= 0.95 | backtest-engineer |
| 3 | CPCV OOS/IS ratio | > 0 (positive) | backtest-engineer |
| 4 | Walk-forward consistency | 3+ rolling windows consistent | backtest-engineer |
| 5 | Perturbation stability | >= 3/5 parameter perturbations maintain Sharpe > 0.5 | backtest-engineer |
| 6 | Maximum drawdown | < 20% in OOS period | risk-manager |
| 7 | Transaction costs modeled | Slippage 0.05%/side + $0.65/contract commission | backtest-engineer |
| 8 | Survivorship bias check | Point-in-time universe used | data-compliance |
| 9 | Embargo gap | 21-day gap between train and test | data-compliance |
| 10 | Human sign-off | Charles approves before any live capital | Research Lead |

**Gate failure procedure:** If a hypothesis fails any gate, it is logged to
`/research/hypotheses/HYPOTHESIS_NAME_FAILED.md` with the specific failure reason
and metrics. Failed hypotheses are NOT added to the kill list unless the approach
itself (not just the parameterization) is fundamentally flawed.

---

## 7. Pre-Live Promotion Criteria

Before any strategy moves from paper trading to live capital, it must satisfy ALL
of the following criteria accumulated over the paper trading period:

- **Trade count:** 50+ paper trades
- **Regime coverage:** Trades across 2+ distinct VIX regimes (e.g., VIX < 15 AND VIX > 20)
- **Walk-Forward Efficiency (WFE):** > 50%
- **Probability of Backtest Overfitting (PBO):** < 10%
- **Monte Carlo Sharpe CI:** 95% confidence interval excludes zero
- **Parameter perturbation:** Max Sharpe drop < 30% under ±20% parameter perturbation
- **Gate 10:** Charles's explicit written approval (email or Slack message archived in `/compliance/decision_memos/`)

Paper trading period minimum: 4 weeks. No exceptions.

---

## 8. Data Sources and Anti-Bias Rules

### 8.1 Data Sources

| Data Type | Primary Source | Fallback | Agent Responsible |
|---|---|---|---|
| OHLCV (daily) | Polygon.io Stocks Advanced | yfinance | data-compliance |
| Options chains | Polygon.io Options Advanced | None | data-compliance |
| Options Greeks | Polygon.io Options Advanced + GammaHero MCP | None | data-compliance |
| ADS signals | `/data/ads_signals/latest.json` (synced from EC2 34.236.192.233) | None | data-compliance |
| Sentiment | Benzinga/FinBERT (via ADS AlphaGPT) | Unusual Whales flow | data-compliance |
| Congressional trades | Quiver Quant (via ADS) | None | data-compliance |
| Macro (VIX, yield curve) | FRED API | Yahoo Finance | data-compliance |
| Regime indicators | Computed from Polygon data (VIX mom, ADX, HYG/TLT/SPY/IWM squeeze) | None | factor-researcher |

### 8.2 Anti-Bias Enforcement Rules

**Look-ahead bias (most common failure mode):**
```
WRONG: signal_t = close_t > ema_8_t
RIGHT: signal_t = close_t-1 > ema_8_t-1  (use prior bar's close)
```

**Point-in-time rule:** Never use any data that would not have been available at
signal generation time. This includes:
- Index constituents (use `/data/universe_history/` per-date snapshots)
- Earnings dates (use announcement dates, not actual dates)
- Analyst revisions (use revision date, not estimate date)
- Corporate actions (splits, dividends must be adjusted on ex-date, not announcement)

**21-day embargo:** The training period ends exactly 21 days before the test period
begins. No data leakage across the embargo boundary.

**Survivorship bias:** All backtests use the point-in-time universe from
`/data/universe_history/`. The current S&P 500 composition must never be used
to select the historical universe.

**Forward-filling prohibition:** Do not forward-fill options Greeks across weekends
or market closures. Missing data means no signal, not carried-forward data.

### 8.3 ADS Signal Sync

The Alpha Discovery System (AlphaGPT 3-agent engine) runs on EC2 at 34.236.192.233.
Signals are synced to `/data/ads_signals/latest.json` before each sprint:

```bash
# Sync ADS signals (run before each research sprint)
rsync -avz ec2-user@34.236.192.233:/ads/output/latest.json \
    /path/to/OptionsZenith/data/ads_signals/latest.json

# Verify signal freshness (must be within 24 hours)
python3 -c "
import json, datetime
with open('data/ads_signals/latest.json') as f:
    data = json.load(f)
sig_time = datetime.datetime.fromisoformat(data['generated_at'])
age = datetime.datetime.utcnow() - sig_time
print(f'Signal age: {age}')
assert age.total_seconds() < 86400, 'ADS signals are stale - re-sync before sprint'
"
```

### 8.4 ADS Phase Integration with OptionsZenith

The Alpha Discovery System (ADS) follows a phased roadmap. OptionsZenith absorbs and
supercharges each phase. Here is how the remaining ADS phases map into the 6-agent
architecture:

#### Phase 2: Validation Infrastructure (ADS Weeks 4-6)

| ADS Component | OptionsZenith Owner | Implementation |
|---|---|---|
| Walk-forward backtesting (Pardo WFO + CPCV + DSR) | `backtest-engineer` | Already enforced as Quality Gates 1-6 in CLAUDE.md. The backtest-engineer runs 252-day rolling walk-forward windows with 21-day embargo gaps. DSR >= 0.95 is a non-negotiable gate. |
| Survivorship bias protection (DuckDB point-in-time) | `data-compliance` | DuckDB local MCP maintains `/data/universe_history/{date}.csv` with delisted tickers. The data-compliance agent verifies point-in-time index constituents before every sprint. |
| Paper trading P&L (shadow trader) | `execution-engineer` | **Alpaca replaces the original Alpaca shadow-only plan and eliminates QuantConnect entirely.** Free Level 3 options paper trading via API. Supports multi-leg `mleg` orders for bull call spreads, bull put spreads, iron condors. Shadow-trades every ADS signal to build a real P&L track record. |

**Shadow Trading Setup (Alpaca):**

```python
# scripts/alpaca_shadow_trader.py
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
import json, os

client = TradingClient(
    api_key=os.getenv('ALPACA_API_KEY'),
    secret_key=os.getenv('ALPACA_SECRET_KEY'),
    paper=True
)

def shadow_trade_signal(signal: dict):
    """Execute ADS signal as Alpaca paper trade for P&L tracking."""
    if signal['strategy'] in ('bull_call_spread', 'bull_put_spread'):
        # Multi-leg spread order
        order_data = {
            "order_class": "mleg",
            "qty": str(signal['contracts']),
            "type": "limit",
            "limit_price": str(signal['limit_price']),
            "time_in_force": "day",
            "legs": [
                {
                    "symbol": signal['long_leg_symbol'],
                    "ratio_qty": "1",
                    "side": "buy",
                    "position_intent": "buy_to_open"
                },
                {
                    "symbol": signal['short_leg_symbol'],
                    "ratio_qty": "1",
                    "side": "sell",
                    "position_intent": "sell_to_open"
                }
            ]
        }
        result = client.submit_order(order_data)
        return result

# Load latest ADS recommendation
with open('data/ads_signals/latest.json') as f:
    signals = json.load(f)['recommendations']

for sig in signals:
    if sig['conviction'] >= 0.7:  # Only high-conviction signals
        shadow_trade_signal(sig)
```

#### Phase 3: Intelligence Layer (ADS Weeks 7-10) — ALREADY COMPLETE

| ADS Component | Status | OptionsZenith Integration |
|---|---|---|
| LLM Hypothesis Generation (3-agent AlphaGPT) | Completed April 7, 2026 (PR #13) | `factor-researcher` reads ADS-generated hypotheses from `/data/ads_signals/`. The AlphaGPT engine seeds 20% of the GP population. The `factor-researcher` can request new hypothesis runs by writing to `/research/hypotheses/ads_request.json`. |
| Premium Alt Data (Benzinga/FinBERT + Quiver) | Completed April 7, 2026 (PR #13) | Available in `/data/ads_signals/latest.json` as `sentiment_score`, `congressional_flow`, and `insider_activity` fields. The `factor-researcher` uses these as input features for regime signals. |

#### Phase 4: Production Hardening (ADS Weeks 10-12)

| ADS Component | OptionsZenith Owner | Implementation |
|---|---|---|
| Full integration testing | `research-lead` | Sprint retrospective includes cross-system validation: ADS signal -> OptionsZenith factor -> backtest -> risk check -> shadow trade -> P&L reconciliation. |
| Minimum acceptance criteria | `risk-manager` | Sharpe >= 1.0, Max DD < 20%, WFE > 0.5 — these are stricter than the CLAUDE.md quality gates and apply to the FINAL promoted strategy, not individual factors. |
| Cloud Scanner dashboard updates | `data-compliance` | ADS dashboard at `http://34.236.192.233:3001` is updated with OptionsZenith pipeline state, showing which factors are in research/backtest/paper/live stages. |
| Compute optimization | `data-compliance` | DuckDB query optimization, Polygon API rate limit management, and agent cost control via model tiering (Opus for reasoning, Sonnet for implementation). |

#### The Live Signal Flow (End State)

```
ADS EC2 (34.236.192.233)
  |  scans every 30 min (65+ operators, alt data, AlphaGPT)
  |  writes high-conviction recommendations
  v
Options Ultra EC2 (3.208.251.191)   [IBKR system — separate, do not modify]
  |  syncs recommendations every 5 min (systemd timer)
  |  Telegram alert -> You reply /approve or /reject
  |  Options Ultra executes approved trades via IBKR (DUP584007)
  v
Alpaca Paper Trader (OptionsZenith — parallel execution)
  |  execution-engineer routes ALL OptionsZenith orders to Alpaca paper
  |  shadow-trades ADS signals for P&L track record
  |  builds paper trade history toward 50-trade promotion gate
  |  execution-engineer reviews shadow P&L weekly
  v
OptionsZenith (local Claude Code)
  |  6-agent team runs research sprints on demand
  |  factor-researcher evolves regime detection, squeeze parameters
  |  backtest-engineer validates against baseline
  |  risk-manager gates before promotion
  |  research-lead synthesizes and promotes
  v
Live Capital (Alpaca live — api.alpaca.markets)
  |  ONLY after: 50+ paper trades, 2+ VIX regimes,
  |  WFE > 50%, PBO < 10%, HUMAN SIGN-OFF
  |  Switch: TradingClient(paper=False) — requires explicit Charles approval
```

---

## 9. Pre-Trade Risk Limits

The `risk-manager` agent enforces these limits before any order recommendation reaches
the `execution-engineer`. All limits apply to the Alpaca paper trading account
with NAV measured at start of trading day.

| Limit | Threshold | Action on Breach |
|---|---|---|
| Single position max | 5% NAV | Reject order |
| Sector concentration | 25% NAV | Reduce size to fit |
| Max drawdown trigger | 8% from peak | HALT all new positions |
| VaR (95%, 1-day) | <= 2% NAV | Warning if approaching |
| CVaR (95%, 1-day) | <= 3.5% NAV | Reduce open positions |
| New position correlation | <= 0.6 with existing book | Reject if too correlated |

**Options-specific risks the risk-manager must check:**

- **Gamma risk:** Net gamma of portfolio at current spot; flag if gamma flip within 2% of current price
- **Pin risk:** Identify positions within $1 of strike at expiration; flag 2 days before expiry
- **Assignment risk:** All short options legs must have sufficient buying power for assignment
- **Liquidity risk:** Bid-ask spread > $0.20 for any spread leg triggers a liquidity flag
- **Event risk:** Earnings within holding window are a NO-ENTRY condition unless earnings
  volatility is explicitly part of the strategy thesis

---

## 10. Research Priorities

The agents work through these priorities in order. Do not jump to priority 3 before
priority 1 has been researched and either validated or rejected.

### Priority 1: Regime Detection as Conditional Filter

**Goal:** Add regime-awareness to position sizing without blocking entries.

**Hypothesis space:**
- VIX momentum (VIX rate of change over 5 days) as Kelly fraction modifier
- ADX on SPY/IWM as trending-vs-choppy classifier
- Cross-asset squeeze: if HYG, TLT, and SPY are all in squeeze simultaneously, increase size
- Yield curve slope (10Y-2Y) as macro regime indicator
- VIX term structure (VIX9D vs VIX vs VIX3M) for near-term vs long-term fear

**Key constraint:** Regime signals must be tested as SIZE MODIFIERS, not entry gates.
A regime signal that blocks > 15% of baseline entries is automatically treated as a
gate and rejected per the kill list.

### Priority 2: Squeeze + Stack Parameter Evolution

**Goal:** Test sensitivity of the validated signal to parameter variations.

**Hypothesis space:**
- EMA periods: test (5/9/17), (8/13/21), (10/21/50), (13/21/34) combinations
- B3 threshold: test 8, 10, 12, 15 — does higher threshold improve precision at cost of frequency?
- Squeeze compression timing: test mom_lr > 0 vs mom_lr > mom_lr_prev (acceleration gate)
- ATR z-score threshold: test 0.8, 1.0, 1.2, 1.5 — how tight a range is ideal?
- Multi-timeframe: confirm squeeze on weekly chart before entering on daily

### Priority 3: Credit Spread Optimization

**Goal:** Improve spread structure selection given the validated entry signal.

**Hypothesis space:**
- ATR-based strike selection: use ATR * 2 for call spread width instead of fixed width
- RAF overbought/oversold overlay: exit bull put spreads early if RAF shows overbought
- Aim signal triple confirmation: require Aim signal alignment for bull call entries
- Delta targeting: test 0.55/0.30 vs 0.65/0.25 vs 0.70/0.20 long/short delta combinations
- DTE optimization: test 21 vs 30 vs 45 vs 60 DTE for each spread type

### Priority 4: Weekly Squeeze Overlay

**Goal:** Add multi-timeframe confirmation using weekly squeeze status.

**Hypothesis space:**
- Weekly squeeze ON + daily entry = full size; weekly squeeze OFF = 50% size
- Weekly B3 direction as position bias filter
- Weekly EMA stack alignment as prerequisite for daily entries

### Priority 5: Dynamic Position Sizing

**Goal:** Replace fixed position sizing with regime-conditional Kelly fraction.

**Hypothesis space:**
- Full Kelly (estimated from Sharpe) * regime modifier
- Half-Kelly baseline with VIX-conditional scaling
- Volatility scaling: size inversely proportional to recent realized volatility

### Priority 6: Missing Strategy Discovery

**Goal:** Find adjacent strategies that are uncorrelated with the existing book.

**Hypothesis space:**
- HOLB (High of Low Bar) / LOHB (Low of High Bar) continuation patterns
- Momentum continuation after squeeze fire (different from squeeze compression entry)
- Iron condor in low-VIX, low-ADX regimes (different profit mechanism than directional spreads)
- Calendar spreads during low IV with upcoming catalyst

---

## 11. Standardized Output Formats

### 11.1 Factor Research Output (JSON)

```json
{
  "hypothesis_id": "HYP-001",
  "hypothesis_name": "VIX_momentum_kelly_modifier",
  "created_at": "2026-01-15T09:00:00Z",
  "agent": "factor-researcher",
  "kill_list_check": "passed",
  "expression": "vix_5d_roc = (VIX_t - VIX_t-5) / VIX_t-5",
  "description": "VIX 5-day rate of change as Kelly fraction modifier",
  "regime_conditional": true,
  "train_period": "2020-01-01 to 2023-12-31",
  "test_period": "2024-03-01 to 2025-12-31",
  "embargo_days": 21,
  "train_metrics": {
    "sharpe": 1.12,
    "max_drawdown": -0.14,
    "win_rate": 0.58,
    "avg_trade_pnl": 142.50
  },
  "test_metrics": {
    "sharpe": 0.94,
    "max_drawdown": -0.17,
    "win_rate": 0.55,
    "avg_trade_pnl": 118.20
  },
  "baseline_delta_sharpe": 0.06,
  "gate_status": {
    "gate_1_oos_sharpe": "pass",
    "gate_2_dsr": "pending",
    "gate_3_cpcv": "pending",
    "gate_4_wfo": "pending",
    "gate_5_perturbation": "pending",
    "gate_6_drawdown": "pass",
    "gate_7_costs": "pass",
    "gate_8_survivorship": "pass",
    "gate_9_embargo": "pass",
    "gate_10_human": "pending"
  },
  "status": "in_testing",
  "notes": "Promising signal. VIX momentum reduces size in rising VIX environments without blocking entries."
}
```

### 11.2 Backtest Report Output (JSON)

```json
{
  "backtest_id": "BT-001",
  "hypothesis_id": "HYP-001",
  "run_at": "2026-01-15T10:30:00Z",
  "agent": "backtest-engineer",
  "strategy": "bull_call_spread_with_vix_momentum_sizer",
  "universe": "S&P 500 (point-in-time constituents)",
  "train_period": "2020-01-01 to 2023-12-31",
  "test_period": "2024-03-01 to 2025-12-31",
  "transaction_costs": {
    "commission_per_contract": 0.65,
    "slippage_pct_per_side": 0.0005
  },
  "oos_metrics": {
    "sharpe_ratio": 0.94,
    "annualized_return": 0.187,
    "max_drawdown": -0.17,
    "win_rate": 0.55,
    "total_trades": 87,
    "profit_factor": 1.42,
    "calmar_ratio": 1.10
  },
  "baseline_comparison": {
    "baseline_oos_sharpe": 0.88,
    "hypothesis_oos_sharpe": 0.94,
    "delta_sharpe": 0.06,
    "delta_pct": 0.068,
    "baseline_degraded": false
  },
  "walk_forward": {
    "window_1": {"period": "2022-01-01/2023-06-30", "sharpe": 0.91},
    "window_2": {"period": "2023-01-01/2024-06-30", "sharpe": 0.88},
    "window_3": {"period": "2024-01-01/2025-06-30", "sharpe": 0.97},
    "consistent": true
  },
  "tearsheet_path": "backtests/20260115_103000_vix_momentum/tearsheet.html",
  "status": "gates_1_6_7_8_9_passed"
}
```

### 11.3 Risk Report Output (JSON)

```json
{
  "report_id": "RISK-001",
  "generated_at": "2026-01-15T11:00:00Z",
  "agent": "risk-manager",
  "portfolio_nav": 100000,
  "positions": 3,
  "risk_metrics": {
    "var_95_1day_pct": 0.018,
    "cvar_95_1day_pct": 0.028,
    "max_drawdown_from_peak_pct": 0.034,
    "net_delta": 0.42,
    "net_gamma": 0.008,
    "net_theta": -145.20,
    "net_vega": -320.50
  },
  "limit_checks": {
    "single_position_max": "pass",
    "sector_concentration": "pass",
    "drawdown_halt": "pass",
    "var_limit": "pass",
    "cvar_limit": "pass",
    "correlation_check": "pass"
  },
  "options_specific": {
    "pin_risk_positions": [],
    "assignment_risk": "none",
    "gamma_flip_distance_pct": 0.034,
    "liquidity_flags": []
  },
  "stress_scenarios": {
    "2020_covid_crash": {"estimated_loss_pct": -0.14},
    "2022_rate_shock": {"estimated_loss_pct": -0.11},
    "2024_election_vol": {"estimated_loss_pct": -0.06},
    "tariff_shock_10pct": {"estimated_loss_pct": -0.08}
  },
  "recommendation": "approve",
  "notes": "All limits pass. Gamma flip distance is adequate."
}
```

### 11.4 Audit Log Format (CSV)

The `/audit/audit_log.csv` is append-only. Never delete or modify existing rows.

```
timestamp,agent,action,hypothesis_id,details,gate_status,approved_by
2026-01-15T09:00:00Z,factor-researcher,hypothesis_created,HYP-001,VIX momentum kelly modifier,pending,auto
2026-01-15T10:30:00Z,backtest-engineer,backtest_complete,HYP-001,OOS Sharpe 0.94 > 0.80,gates_1_pass,auto
2026-01-15T11:00:00Z,risk-manager,risk_report,HYP-001,All limits pass,approved,auto
2026-01-15T16:00:00Z,research-lead,synthesis,HYP-001,Gates 1,6,7,8,9 passed. Awaiting gates 2-5,pending,auto
2026-01-16T09:00:00Z,research-lead,gate_10_request,HYP-001,Human sign-off requested,pending_human,Charles
```

---

## 12. Model Tiering

Agent model assignments balance reasoning quality against cost:

| Agent | Model | Rationale |
|---|---|---|
| research-lead | Claude Opus 4 | Deep reasoning for synthesis, overfitting detection, gate enforcement |
| factor-researcher | Claude Opus 4 | Complex hypothesis generation, kill list pattern matching, regime logic |
| risk-manager | Claude Opus 4 | Stress scenario modeling, limit breach reasoning |
| backtest-engineer | Claude Sonnet 4 | Code implementation, fast iteration, structured output |
| execution-engineer | Claude Sonnet 4 | API integration, order construction, portfolio state management |
| data-compliance | Claude Sonnet 4 | Routine validation, audit trail, data pipeline management |

**Cost management:** Use `/compact` at the end of each sprint to reduce context.
Enable `max_turns` limits (recommended: 20 per agent per sprint) to prevent runaway
token consumption. Monitor spend in the Anthropic console after each sprint.

---

## 13. Infrastructure Reference

| Component | Location | Access |
|---|---|---|
| Options Ultra repo | `optionspro-dev` (etrade-execution branch) | CharlesC63/optionspro-dev |
| EC2 production | 3.208.251.191 | ssh ec2-user@3.208.251.191 |
| ADS EC2 | 34.236.192.233 | ssh ec2-user@34.236.192.233 |
| Alpaca paper endpoint | paper-api.alpaca.markets | `TradingClient(paper=True)` |
| Alpaca live endpoint | api.alpaca.markets | `TradingClient(paper=False)` — REQUIRES HUMAN APPROVAL |
| Alpaca paper account | API key-based | `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` in settings.local.json |
| Options Ultra (IBKR) | 3.208.251.191 — separate system | DO NOT connect OptionsZenith to this |
| Polygon.io | api.polygon.io | API key in settings.local.json |
| FRED API | api.stlouisfed.org | API key in settings.local.json |
| ADS AlphaGPT | 34.236.192.233/ads | SSH + REST API |

---

## 14. Emergency Procedures

**Drawdown halt:** If account drawdown reaches 8% from peak, the `risk-manager` issues
a HALT signal. All new position requests are rejected until Charles manually clears the
halt via `/compliance/decision_memos/halt_clearance.md`.

**Agent runaway:** If any agent begins consuming excessive tokens or making unexpected
writes, terminate with `Ctrl+C` in the relevant tmux pane. Review the audit log for
the last 10 entries from that agent before restarting.

**Cost spike:** If Anthropic API spend exceeds $50 in a single sprint, pause and
review. Most sprints should cost $3–15. A $50+ sprint indicates context explosion —
use `/compact` aggressively and reduce `max_turns`.

**Alpaca API disconnect:** If the Alpaca connection fails during paper trading, positions
are NOT auto-closed. Check position state in `/portfolio/current_positions.json`
against actual Alpaca paper account via the dashboard or API. Reconcile before resuming.
