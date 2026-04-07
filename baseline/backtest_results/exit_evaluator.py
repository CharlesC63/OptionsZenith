"""ExitEvaluator — Exit logic for backtesting (and live via same interface).

Implements strategy-adaptive exits with:
  * Profit targets (fixed and trailing)
  * Stop losses (VIX-adjusted)
  * DTE guards (Bucket A: 3 DTE, Bucket B: 14 DTE)
  * Trailing profit locks at configurable thresholds

**C1 FIX**: All P&L computations use actual current prices from
``position.current_value``.  The caller (BacktesterEngine or orchestrator)
is responsible for updating ``current_value`` from live/simulated prices
BEFORE calling ``evaluate()``.  We additionally guard against stale
zero-value positions.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional

from src.core.config_loader import MergedConfig

# Phase 2: Advanced exit engines (Fibonacci, Keltner, Quant Pivots)
try:
    from src.exits.integrated_exit_engine import IntegratedExitEngine, ExitDecision
    _EXIT_ENGINES_AVAILABLE = True
except ImportError:
    _EXIT_ENGINES_AVAILABLE = False
import pandas as pd

logger = logging.getLogger("optionsultra.exit_evaluator")


# ---------------------------------------------------------------------------
# Strategy bucket DTE defaults
# ---------------------------------------------------------------------------

BUCKET_A_STRATEGIES = frozenset({
    "bear_call_spreads", "bear_put_spreads", "bull_call_spreads",
    "bull_put_spreads", "iron_condors", "long_calls", "long_puts",
    "risk_reversals", "short_premium", "vix_call_spreads",
})

BUCKET_B_STRATEGIES = frozenset({
    "atm_straddles", "bear_put_diagonals", "diagonals", "gamma_scalping",
    "leaps_momentum", "protective_puts", "value_call_spreads",
    "wide_iron_condors",
})


BUCKET_D_STRATEGIES = frozenset({
    "bull_put_spreads", "bear_call_spreads", "iron_condors",
})

BUCKET_C_STRATEGIES = frozenset({
    "intraday_calls", "intraday_puts",
    "intraday_bull_call_spreads", "intraday_bear_put_spreads",
})

_DEFAULT_DTE_GUARD = {
    "bucket_a": 1,   # v14.4: was 2, too aggressive — closes before spread reaches value
    "bucket_b": 7,   # v9 calibrated
    "bucket_c": 1,   # v13: Bucket C exits 1 DTE (short-dated intraday)
}


# ---------------------------------------------------------------------------
# Per-strategy exit parameters
# ---------------------------------------------------------------------------

def _default_exit_params() -> Dict[str, Dict[str, Any]]:
    """Default exit parameters per strategy type.

    Keys:
        profit_target_pct: Close when P&L reaches this % of max profit.
        stop_loss_pct: Close when loss exceeds this % of entry premium.
        trailing_lock_pct: Lock in profits when this % of max profit reached.
        trailing_lock_retracement: After lock, exit if profit drops by this %.
        vix_stop_multiplier: Widen stops when VIX is elevated (multiplier).
    """
    return {
        # Bucket A — shorter-dated, more aggressive exits
        # Vertical credit/debit spreads
        # bktst-v1.3: Widened profit targets (Charles rides winners via LTF squeezes)
        # Stops remain tight; profits are let to run
        "bear_call_spreads": {"profit_target_pct": 0.75, "stop_loss_pct": 1.00, "trailing_lock_pct": 0.50, "trailing_lock_retracement": 0.20},
        "bear_put_spreads":  {"profit_target_pct": 0.60, "stop_loss_pct": 0.60, "trailing_lock_pct": 0.40, "trailing_lock_retracement": 0.20},
        "bull_call_spreads": {"profit_target_pct": 0.70, "stop_loss_pct": 0.60, "trailing_lock_pct": 0.45, "trailing_lock_retracement": 0.20},
        "bull_put_spreads":  {"profit_target_pct": 0.75, "stop_loss_pct": 1.00, "trailing_lock_pct": 0.50, "trailing_lock_retracement": 0.20},
        "iron_condors":      {"profit_target_pct": 0.50, "stop_loss_pct": 1.50, "trailing_lock_pct": 0.50, "trailing_lock_retracement": 0.25},
        "long_calls":        {"profit_target_pct": 0.80, "stop_loss_pct": 0.40, "trailing_lock_pct": 0.50, "trailing_lock_retracement": 0.20},
        "long_puts":         {"profit_target_pct": 0.80, "stop_loss_pct": 0.40, "trailing_lock_pct": 0.50, "trailing_lock_retracement": 0.20},
        "risk_reversals":    {"profit_target_pct": 0.75, "stop_loss_pct": 0.75, "trailing_lock_pct": 0.60, "trailing_lock_retracement": 0.25},
        "short_premium":     {"profit_target_pct": 0.50, "stop_loss_pct": 2.00, "trailing_lock_pct": 0.60, "trailing_lock_retracement": 0.30},
        "vix_call_spreads":  {"profit_target_pct": 0.75, "stop_loss_pct": 1.00, "trailing_lock_pct": 0.65, "trailing_lock_retracement": 0.25},

        # Bucket B — longer-dated, wider stops
        "atm_straddles":      {"profit_target_pct": 0.30, "stop_loss_pct": 0.50, "trailing_lock_pct": 0.40, "trailing_lock_retracement": 0.30},
        "bear_put_diagonals": {"profit_target_pct": 0.60, "stop_loss_pct": 1.00, "trailing_lock_pct": 0.50, "trailing_lock_retracement": 0.25},
        "diagonals":          {"profit_target_pct": 0.40, "stop_loss_pct": 0.50, "trailing_lock_pct": 0.35, "trailing_lock_retracement": 0.20},
        "gamma_scalping":     {"profit_target_pct": 0.40, "stop_loss_pct": 0.60, "trailing_lock_pct": 0.35, "trailing_lock_retracement": 0.30},
        "leaps_momentum":     {"profit_target_pct": 1.20, "stop_loss_pct": 0.40, "trailing_lock_pct": 0.70, "trailing_lock_retracement": 0.30},
        "protective_puts":    {"profit_target_pct": 0.50, "stop_loss_pct": 1.00, "trailing_lock_pct": 0.40, "trailing_lock_retracement": 0.30},
        "value_call_spreads": {"profit_target_pct": 0.50, "stop_loss_pct": 1.00, "trailing_lock_pct": 0.60, "trailing_lock_retracement": 0.25},
        "wide_iron_condors":  {"profit_target_pct": 0.40, "stop_loss_pct": 1.50, "trailing_lock_pct": 0.50, "trailing_lock_retracement": 0.25},

            "vix_credit_spreads": {"profit_target_pct": 0.50, "stop_loss_pct": 2.00, "trailing_lock_pct": 0.40, "trailing_lock_retracement": 0.15},
            "atr_reversion_spreads": {"profit_target_pct": 0.50, "stop_loss_pct": 1.00, "trailing_lock_pct": 0.35, "trailing_lock_retracement": 0.15},
    }


class ExitEvaluator:
    """Evaluate exit conditions for active positions.

    Parameters:
        config: Merged configuration with risk and strategy sections.
    """

    def __init__(self, config: MergedConfig) -> None:
        self.config = config
        self._risk_config = config.get("risk", {})
        self._strategy_config = config.get("strategy", {})

        # Merge user config over defaults
        self._exit_params = _default_exit_params()
        user_exits = self._strategy_config.get("exit_params", {})
        for strat, params in user_exits.items():
            if strat in self._exit_params:
                self._exit_params[strat].update(params)
            else:
                self._exit_params[strat] = params

        # DTE guard overrides
        self._dte_guard = {
            "bucket_a": self._risk_config.get("dte_guard_bucket_a", _DEFAULT_DTE_GUARD["bucket_a"]),
            "bucket_b": self._risk_config.get("dte_guard_bucket_b", _DEFAULT_DTE_GUARD["bucket_b"]),
        }

        # VIX thresholds for stop widening
        self._vix_elevated = self._risk_config.get("vix_elevated_threshold", 25.0)
        self._vix_extreme = self._risk_config.get("vix_extreme_threshold", 35.0)

        # Track per-position high-water marks for trailing stops
        self._hwm: Dict[str, float] = {}

        # Phase 2: Advanced exit engines
        self._integrated_exit = IntegratedExitEngine() if _EXIT_ENGINES_AVAILABLE else None
        self._ohlcv_cache: Dict[str, pd.DataFrame] = {}  # {ticker: DataFrame}
        if self._integrated_exit:
            logger.info("IntegratedExitEngine loaded (Fib + Keltner + Quant Pivots)")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        positions: List[Any],
        market_data: Dict[str, Any],
        current_date: date,
    ) -> List[Dict[str, Any]]:
        """Evaluate all active positions for exit signals.

        Parameters:
            positions: List of active Position (or position-like) objects.
            market_data: Current market data (contains VIX, prices, etc.).
            current_date: Simulation or live date.

        Returns:
            List of exit signal dicts, each containing:
                position_id, exit_price, reason, metadata.
        """
        vix = market_data.get("vix", market_data.get("VIX", 20.0))
        exit_signals: List[Dict[str, Any]] = []

        for pos in positions:
            signal = self._evaluate_single(pos, vix, current_date)
            if signal is not None:
                exit_signals.append(signal)

        if exit_signals:
            logger.info(
                "ExitEvaluator: %d exit signals from %d positions on %s",
                len(exit_signals),
                len(positions),
                current_date.isoformat(),
            )

        return exit_signals

    # ------------------------------------------------------------------
    # Single-position evaluation
    # ------------------------------------------------------------------

    def _evaluate_single(
        self,
        pos: Any,
        vix: float,
        current_date: date,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate a single position against all exit rules.

        Exit priority (first match wins):
            1. DTE guard — absolute; always close before expiration
            2. Stop loss — prevent catastrophic losses
            3. Trailing profit lock — protect gains after locking in
            4. Profit target — take profits at target level

        Returns:
            Exit signal dict or None.
        """
        pos_id = pos.position_id
        strategy = pos.strategy_name
        entry_price = pos.entry_price
        current_value = pos.current_value

        # ---- bktst-v1.2 Fix 3: DTE guard + max hold run BEFORE C1 zero-value guard ----
        # Time-based exits are unconditional structural limits and must always fire.
        dte_exit = self._check_dte_guard(pos, current_date)
        if dte_exit is not None:
            return {
                "position_id": pos_id,
                "exit_price": current_value if current_value != 0.0 else entry_price * 0.01,
                "reason": dte_exit,
                "metadata": {"pnl": 0, "pnl_pct": 0, "forced_by": "dte_guard_priority"},
            }

        # Max hold guard (calendar days) — bktst-v1.2 Fix 3
        entry_date = pos.entry_date if hasattr(pos, 'entry_date') else None
        if entry_date:
            hold_days = (current_date - entry_date).days
            bucket = self._get_bucket(strategy)
            max_hold = {"bucket_a": 45, "bucket_b": 60, "bucket_c": 5}.get(bucket, 45)
            if hold_days >= max_hold:
                return {
                    "position_id": pos_id,
                    "exit_price": current_value if current_value != 0.0 else entry_price * 0.01,
                    "reason": f"max_hold_{max_hold}d",
                    "metadata": {"hold_days": hold_days, "max_hold": max_hold, "forced_by": "max_hold_guard"},
                }

        # ---- C1 FIX: Guard against zero/stale current_value ----
        # Now runs AFTER time-based guards (bktst-v1.2)
        if current_value == 0.0 and entry_price != 0.0:
            logger.warning(
                "C1 GUARD: position %s has current_value=0.0 with entry_price=%.2f. "
                "Skipping value-based exit evaluation (time guards already checked).",
                pos_id,
                entry_price,
            )
            return None

        # Get strategy-specific exit params
        params = self._exit_params.get(strategy, {
            "profit_target_pct": 0.50,
            "stop_loss_pct": 1.00,
            "trailing_lock_pct": 0.50,
            "trailing_lock_retracement": 0.25,
        })

        # Compute P&L metrics
        pnl = (current_value - entry_price) * pos.quantity
        pnl_pct = (current_value - entry_price) / abs(entry_price) if entry_price != 0 else 0.0

        # VIX-adjusted stop multiplier
        vix_multiplier = self._vix_stop_multiplier(vix)

        # --- Check 1: DTE Guard --- (MOVED to top of _evaluate_single in bktst-v1.2)
        # DTE guard now runs before C1 zero-value guard — see above

        # --- Check 1.5: Adaptive strategy-specific exit ---
        adaptive_exit = self._adaptive_exit(pos, pnl, pnl_pct, vix, current_date)
        if adaptive_exit is not None:
            return adaptive_exit

        # --- Check 2: Stop Loss ---
        stop_pct = params["stop_loss_pct"] * vix_multiplier
        if pnl_pct <= -stop_pct:
            logger.info(
                "STOP LOSS: %s pnl_pct=%.2f%% stop=%.2f%% (vix_mult=%.2f)",
                pos_id, pnl_pct * 100, stop_pct * 100, vix_multiplier,
            )
            return {
                "position_id": pos_id,
                "exit_price": current_value,
                "reason": "stop_loss",
                "metadata": {"pnl": pnl, "pnl_pct": pnl_pct, "stop_pct": stop_pct, "vix": vix},
            }

        # --- Check 3: Trailing Profit Lock ---
        trailing_signal = self._check_trailing_lock(pos_id, pnl_pct, params)
        if trailing_signal is not None:
            return {
                "position_id": pos_id,
                "exit_price": current_value,
                "reason": trailing_signal,
                "metadata": {"pnl": pnl, "pnl_pct": pnl_pct, "hwm": self._hwm.get(pos_id, 0)},
            }

        # --- Check 3.5: Underlying Technical Exit (Keltner ATR + Quant Pivots) ---
        # Uses the UNDERLYING stock price vs its own technical levels.
        # Fib levels define S/R zones (large swing highs/lows).
        # Keltner ATR measures extension from the mean.
        # Quant Pivots provide statistical weekly S/R.
        _directional_strategies = {
            "bull_call_spreads", "bear_put_spreads", "long_calls", "long_puts",
            "leaps_momentum", "value_call_spreads", "risk_reversals",
            "intraday_calls", "intraday_puts",
            "intraday_bull_call_spreads", "intraday_bear_put_spreads",
        }

        if (
            self._integrated_exit
            and pos.symbol.split('_')[0] in self._ohlcv_cache
            and strategy in _directional_strategies
        ):
            _ticker = pos.symbol.split('_')[0]
            ohlcv = self._ohlcv_cache[_ticker]
            if hasattr(ohlcv.index, 'date'):
                bars = ohlcv[ohlcv.index.date <= current_date]
            else:
                bars = ohlcv.loc[:str(current_date)]

            if len(bars) >= 21:
                direction = pos.metadata.get("direction", "BULL")
                price = bars["close"].iloc[-1]

                # --- Keltner ATR extension exit ---
                kelt = self._integrated_exit.keltner.compute_channel(bars)
                ema = kelt.get("ema", 0)
                atr = kelt.get("current_atr", 0)

                if ema and atr and atr > 0.01:
                    if direction == "BULL":
                        atr_dist = (price - ema) / atr
                    else:
                        atr_dist = (ema - price) / atr

                    # 2+ ATR extension in trade direction → lock profits
                    if atr_dist >= 2.0 and pnl_pct > 0:
                        return {
                            "position_id": pos_id,
                            "exit_price": current_value,
                            "reason": "keltner_2atr_extension",
                            "metadata": {"pnl": pnl, "pnl_pct": pnl_pct,
                                         "atr_dist": round(atr_dist, 2)},
                        }

                    # 1.5 ATR AGAINST direction → underlying reversing (was -1.0)
                    if atr_dist <= -1.5:
                        return {
                            "position_id": pos_id,
                            "exit_price": current_value,
                            "reason": "keltner_reversal_stop",
                            "metadata": {"pnl": pnl, "pnl_pct": pnl_pct,
                                         "atr_dist": round(atr_dist, 2)},
                        }

                # --- Fib S/R zone exit (large swing pivots) ---
                # Find significant swing highs/lows using fractal detection:
                # A swing high = high > all highs within N bars on both sides
                # A swing low = low < all lows within N bars on both sides
                # Use N=5 for significant pivots (5 bars each side = 11-bar pattern)
                highs = bars["high"].values
                lows = bars["low"].values
                n_pivot = 3  # v18: 3-bar pivots for faster detection

                if len(bars) >= 2 * n_pivot + 1:
                    # Most recent significant swing high
                    swing_high = None
                    for i in range(len(highs) - 1, n_pivot - 1, -1):
                        if i + n_pivot < len(highs):
                            left = highs[max(0, i - n_pivot):i]
                            right = highs[i + 1:min(len(highs), i + n_pivot + 1)]
                            if len(left) > 0 and len(right) > 0:
                                if highs[i] >= max(left) and highs[i] >= max(right):
                                    swing_high = highs[i]
                                    break

                    # Most recent significant swing low
                    swing_low = None
                    for i in range(len(lows) - 1, n_pivot - 1, -1):
                        if i + n_pivot < len(lows):
                            left = lows[max(0, i - n_pivot):i]
                            right = lows[i + 1:min(len(lows), i + n_pivot + 1)]
                            if len(left) > 0 and len(right) > 0:
                                if lows[i] <= min(left) and lows[i] <= min(right):
                                    swing_low = lows[i]
                                    break

                    # If BULL and price hit significant swing high (resistance) → take profit
                    if direction == "BULL" and swing_high and price >= swing_high * 0.998 and pnl_pct > 0:
                        return {
                            "position_id": pos_id,
                            "exit_price": current_value,
                            "reason": "fib_resistance_swing_high",
                            "metadata": {"pnl": pnl, "pnl_pct": pnl_pct,
                                         "swing_high": round(swing_high, 2),
                                         "price": round(price, 2)},
                        }

                    # If BEAR and price hit significant swing low (support) → take profit
                    if direction == "BEAR" and swing_low and price <= swing_low * 1.002 and pnl_pct > 0:
                        return {
                            "position_id": pos_id,
                            "exit_price": current_value,
                            "reason": "fib_support_swing_low",
                            "metadata": {"pnl": pnl, "pnl_pct": pnl_pct,
                                         "swing_low": round(swing_low, 2),
                                         "price": round(price, 2)},
                        }

                # --- Quant Pivots weekly S/R ---
                try:
                    qp = self._integrated_exit.quant_pivot.compute_levels(bars)
                    if direction == "BULL":
                        h2 = qp.get("H2")
                        if h2 and price >= h2 and pnl_pct > 0:
                            return {
                                "position_id": pos_id,
                                "exit_price": current_value,
                                "reason": "quant_pivot_H2",
                                "metadata": {"pnl": pnl, "pnl_pct": pnl_pct,
                                             "H2": round(h2, 2)},
                            }
                    else:
                        l2 = qp.get("L2")
                        if l2 and price <= l2 and pnl_pct > 0:
                            return {
                                "position_id": pos_id,
                                "exit_price": current_value,
                                "reason": "quant_pivot_L2",
                                "metadata": {"pnl": pnl, "pnl_pct": pnl_pct,
                                             "L2": round(l2, 2)},
                            }
                except Exception:
                    pass

        # --- Check 4: Profit Target ---
        target_pct = params["profit_target_pct"]
        if pnl_pct >= target_pct:
            return {
                "position_id": pos_id,
                "exit_price": current_value,
                "reason": "profit_target",
                "metadata": {"pnl": pnl, "pnl_pct": pnl_pct, "target_pct": target_pct},
            }

        # Update high-water mark for trailing
        self._hwm[pos_id] = max(self._hwm.get(pos_id, 0.0), pnl_pct)

        return None

    # ------------------------------------------------------------------
    # Exit sub-checks
    # ------------------------------------------------------------------

    def _adaptive_exit(
        self,
        pos: Any,
        pnl: float,
        pnl_pct: float,
        vix: float,
        current_date: date,
    ) -> Optional[Dict[str, Any]]:
        """Strategy-specific calibrated exit logic from v9.

        Returns exit signal dict or None.
        """
        strategy = pos.strategy_name
        pos_id = pos.position_id
        entry_price = pos.entry_price

        # Compute time percentage through trade
        entry_date = pos.entry_date if hasattr(pos, 'entry_date') else None
        expiry_date = None
        for leg in pos.legs:
            exp_str = leg.get("expiry") or leg.get("expiration")
            if exp_str:
                if isinstance(exp_str, str):
                    try:
                        expiry_date = date.fromisoformat(exp_str)
                    except ValueError:
                        pass
                elif isinstance(exp_str, date):
                    expiry_date = exp_str
                break

        if entry_date and expiry_date and expiry_date > entry_date:
            total_days = (expiry_date - entry_date).days
            elapsed = (current_date - entry_date).days
            time_pct = elapsed / total_days if total_days > 0 else 1.0
        else:
            time_pct = 0.5  # default mid-life

        vix_mult = self._vix_stop_multiplier(vix)
        vol_ratio = pos.metadata.get("vol_ratio", 1.0) if hasattr(pos, 'metadata') and pos.metadata else 1.0
        stop_mult = vix_mult * vol_ratio

        # Strategy-specific exit rules (v9 calibrated)
        if strategy == "bull_call_spreads":
            # v14.4: Simplified — removed adaptive_stop_early (0% WR, -$102)
            # and adaptive_stop_mid (0% WR, -$282). These were closing spreads
            # before they had time to reach value. Let DTE guard and stop_loss handle it.
            pass

        elif strategy == "risk_reversals":
            # v2: Hard stop at 1x premium received (was 1.5x * vol_ratio — caused -$4,500 in losses)
            # Also uses 40% giveback trailing (was 55%)
            peak_pnl = self._hwm.get(pos_id, 0.0) * abs(entry_price) if entry_price != 0 else 0.0
            if peak_pnl > 0 and pnl > 0:
                giveback = (peak_pnl - pnl) / peak_pnl if peak_pnl > 0 else 0.0
                if giveback > 0.40:  # Tighter trailing: 40% giveback (was 55%)
                    return self._make_exit(pos_id, pos.current_value, "adaptive_rr_trailing", pnl, pnl_pct)
            # Hard stop at 1x entry premium (no vol_ratio multiplier)
            floor = -1.0 * abs(entry_price)
            if pnl < floor:
                return self._make_exit(pos_id, pos.current_value, "adaptive_rr_stop", pnl, pnl_pct)

        elif strategy == "leaps_momentum":
            # -65% hard stop, 30% trailing
            if pnl_pct <= -0.65 * vix_mult:  # intentionally no vol_ratio
                return self._make_exit(pos_id, pos.current_value, "adaptive_leaps_stop", pnl, pnl_pct)
            hwm = self._hwm.get(pos_id, 0.0)
            if hwm >= 0.25 and pnl_pct < hwm * 0.70:  # 30% trailing from peak
                return self._make_exit(pos_id, pos.current_value, "adaptive_leaps_trailing", pnl, pnl_pct)

        elif strategy == "atm_straddles":
            # Early profit take: +30% AND time_pct < 50%
            if pnl_pct >= 0.30 and time_pct < 0.50:
                return self._make_exit(pos_id, pos.current_value, "adaptive_straddle_early_take", pnl, pnl_pct)

        else:
            # Default bucket rules
            bucket = "bucket_a" if strategy in BUCKET_A_STRATEGIES else "bucket_b"
            if bucket == "bucket_a":
                # Trailing lock at 70% of profit target, 40% floor
                hwm = self._hwm.get(pos_id, 0.0)
                params = self._exit_params.get(strategy, {})
                target = params.get("profit_target_pct", 0.50)
                if hwm >= target * 0.70 and pnl_pct < hwm * 0.60:
                    return self._make_exit(pos_id, pos.current_value, "adaptive_default_trailing", pnl, pnl_pct)

        return None

    def _make_exit(
        self,
        pos_id: str,
        current_value: float,
        reason: str,
        pnl: float,
        pnl_pct: float,
    ) -> Dict[str, Any]:
        """Helper to create exit signal dict."""
        return {
            "position_id": pos_id,
            "exit_price": current_value,
            "reason": reason,
            "metadata": {"pnl": pnl, "pnl_pct": pnl_pct},
        }

    def _check_dte_guard(self, pos: Any, current_date: date) -> Optional[str]:
        """Check if any leg is within the DTE guard threshold.

        Returns:
            A reason string like "dte_guard_3" or None.
        """
        bucket = self._get_bucket(pos.strategy_name)
        dte_threshold = self._dte_guard.get(bucket, 3)

        for leg in pos.legs:
            expiry_str = leg.get("expiry") or leg.get("expiration")
            if expiry_str is None:
                continue

            if isinstance(expiry_str, str):
                try:
                    expiry = date.fromisoformat(expiry_str)
                except ValueError:
                    continue
            elif isinstance(expiry_str, date):
                expiry = expiry_str
            else:
                continue

            dte = (expiry - current_date).days
            if dte <= dte_threshold:
                return f"dte_guard_{dte_threshold}"

        return None

    def _check_trailing_lock(
        self,
        pos_id: str,
        pnl_pct: float,
        params: Dict[str, Any],
    ) -> Optional[str]:
        """Check trailing profit lock condition.

        Once P&L exceeds ``trailing_lock_pct``, we lock in and exit if
        profit retraces by ``trailing_lock_retracement`` from the high-water mark.
        """
        lock_pct = params.get("trailing_lock_pct", 0.50)
        retracement = params.get("trailing_lock_retracement", 0.25)

        hwm = self._hwm.get(pos_id, 0.0)

        # Only activate trailing lock if we've ever reached the lock threshold
        if hwm >= lock_pct:
            # Check retracement from high-water mark
            retrace_from_hwm = hwm - pnl_pct
            if retrace_from_hwm >= retracement:
                return f"trailing_lock (hwm={hwm:.2%}, current={pnl_pct:.2%})"

        return None

    @staticmethod
    def _get_bucket(strategy_name: str) -> str:
        """Determine which bucket a strategy belongs to."""
        if strategy_name in BUCKET_C_STRATEGIES:
            return "bucket_c"
        if strategy_name in BUCKET_A_STRATEGIES:
            return "bucket_a"
        if strategy_name in BUCKET_B_STRATEGIES:
            return "bucket_b"
        return "bucket_a"

    def _vix_stop_multiplier(self, vix: float) -> float:
        """Compute VIX-based stop widening multiplier.

        v9 calibrated values:
        Normal VIX (<25):  1.0x
        Elevated (25-35):  1.2x
        Extreme (>35):     1.4x
        """
        if vix >= self._vix_extreme:
            return 1.4
        if vix >= self._vix_elevated:
            return 1.2
        return 1.0

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset_hwm(self, position_id: str) -> None:
        """Clear the high-water mark for a position (called on close)."""
        self._hwm.pop(position_id, None)

    def set_ohlcv(self, ohlcv_data: Dict[str, "pd.DataFrame"]) -> None:
        """Set underlying OHLCV data for advanced exit engines."""
        self._ohlcv_cache = ohlcv_data

    def reset_all(self) -> None:
        """Clear all tracking state (for backtest reset)."""
        self._hwm.clear()
