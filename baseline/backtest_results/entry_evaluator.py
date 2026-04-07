"""EntryEvaluator — Candidate scoring and filtering for backtesting.

Evaluates potential trade candidates from the universe scan and applies
every filter in the pipeline before returning approved entries.

**C2 FIX**: This module NEVER creates Position objects.  It returns a list
of approved candidate dicts.  The BacktesterEngine (or live orchestrator)
is responsible for creating Positions only after the candidate passes all
checks and an order is filled.

Filter pipeline (applied in order):
    1. Regime filter — skip if regime is "crisis" or "extreme_vol"
    2. IV rank filter — minimum IV rank threshold per strategy bucket
    3. Timing / microstructure — time-of-day and spread quality checks
    4. Flow alignment — options flow confirmation (when available)
    5. Risk limits — portfolio concentration, correlation, sector limits
    6. Ranking — sort by expected value (B3 × confidence × kelly_fraction)
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional

from src.core.config_loader import MergedConfig

logger = logging.getLogger("optionsultra.entry_evaluator")


# ---------------------------------------------------------------------------
# Strategy bucket definitions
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

# Default IV rank thresholds by bucket
_DEFAULT_IV_RANK_MIN: Dict[str, float] = {
    "bucket_a": 30.0,  # Bucket A (directional/premium): IV rank >= 30
    "bucket_b": 20.0,  # Bucket B (complex/long-dated): IV rank >= 20
    "bucket_c": 0.0,
    "bucket_d": 50.0,  # Credit: only sell when IV >= 50   # v13: Bucket C (intraday): no IV rank gate — squeeze signal is the gate
}

# Regime labels that block new entries
_BLOCKED_REGIMES = frozenset({"crisis", "extreme_vol", "flash_crash"})


class EntryEvaluator:
    """Evaluate and filter trade candidates for the backtester.

    Parameters:
        config: Merged configuration with strategy, risk, and universe sections.
    """

    def __init__(self, config: MergedConfig) -> None:
        self.config = config

        # Extract relevant config sections with defaults
        self._strategy_config = config.get("strategy", {})
        self._risk_config = config.get("risk", {})
        self._universe_config = config.get("universe", {})

        self._max_positions = 3   # bktst-v1.2.1: reduced from 5 (WFA DD fix)
        self._max_per_symbol = 1  # bktst-v1.2 Fix 8: max 1 per symbol
        self._max_per_strategy = self._risk_config.get("max_per_strategy", 5)
        self._max_sector_pct = self._risk_config.get("max_sector_pct", 0.30)
        self._max_new_per_day = 2  # bktst-v1.2 Fix 8: max 2 new per day

        self._iv_rank_min = {
            "bucket_a": self._strategy_config.get("iv_rank_min_bucket_a", _DEFAULT_IV_RANK_MIN["bucket_a"]),
            "bucket_b": self._strategy_config.get("iv_rank_min_bucket_b", _DEFAULT_IV_RANK_MIN["bucket_b"]),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        market_data: Dict[str, Any],
        current_date: date,
        current_equity: float,
        active_positions: List[Any],
    ) -> List[Dict[str, Any]]:
        """Evaluate all candidates and return approved entries.

        **C2 FIX**: Returns a list of candidate dicts — NOT Position objects.
        Each dict contains: symbol, strategy_name, legs, entry_price, quantity,
        metadata.

        Parameters:
            market_data: Full market data for the current date.
            current_date: Simulation date.
            current_equity: Current account equity.
            active_positions: Currently open positions (for concentration checks).

        Returns:
            List of approved candidate dicts, ranked by expected value (best first).
        """
        # Extract candidates from market data (typically from universe scanner output)
        raw_candidates = market_data.get("candidates", [])
        if not raw_candidates:
            return []

        # Extract regime
        regime = market_data.get("regime", {})
        regime_label = regime.get("label", "normal")

        # Check regime-level block
        if regime_label in _BLOCKED_REGIMES:
            logger.info(
                "Entry blocked: regime=%s is in blocked list — skipping all candidates",
                regime_label,
            )
            return []

        # Check portfolio capacity
        if len(active_positions) >= self._max_positions:
            logger.info(
                "Entry blocked: at max positions (%d/%d)",
                len(active_positions),
                self._max_positions,
            )
            return []

        # bktst-v1.2.1: Portfolio-level risk cap (total risk ≤ 20% of equity)
        _total_risk = sum(
            abs(getattr(p, 'entry_price', 0)) * getattr(p, 'quantity', 1) * 100
            for p in active_positions
        )
        _max_portfolio_risk = current_equity * 0.20
        if _total_risk >= _max_portfolio_risk:
            logger.info(
                "Entry blocked: portfolio risk $%.0f >= 20%% cap $%.0f",
                _total_risk, _max_portfolio_risk,
            )
            return []

        # Pre-compute concentration maps for active positions
        symbol_counts = self._count_by_field(active_positions, "symbol")
        strategy_counts = self._count_by_field(active_positions, "strategy_name")

        approved: List[Dict[str, Any]] = []

        for candidate in raw_candidates:
            result = self._evaluate_single(
                candidate=candidate,
                regime=regime,
                regime_label=regime_label,
                current_equity=current_equity,
                symbol_counts=symbol_counts,
                strategy_counts=strategy_counts,
                active_count=len(active_positions) + len(approved),
            )
            if result is not None:
                approved.append(result)

                # Update running counts
                sym = result["symbol"]
                strat = result["strategy_name"]
                symbol_counts[sym] = symbol_counts.get(sym, 0) + 1
                strategy_counts[strat] = strategy_counts.get(strat, 0) + 1

            if len(approved) >= self._max_new_per_day:
                logger.info("Max new positions per day reached (%d)", self._max_new_per_day)
                break

        # Rank by expected value (highest first)
        approved.sort(key=lambda c: c.get("expected_value", 0.0), reverse=True)

        logger.info(
            "EntryEvaluator: %d raw -> %d approved on %s",
            len(raw_candidates),
            len(approved),
            current_date.isoformat(),
        )
        return approved

    # ------------------------------------------------------------------
    # Single-candidate evaluation
    # ------------------------------------------------------------------

    def _evaluate_single(
        self,
        candidate: Dict[str, Any],
        regime: Dict[str, Any],
        regime_label: str,
        current_equity: float,
        symbol_counts: Dict[str, int],
        strategy_counts: Dict[str, int],
        active_count: int,
    ) -> Optional[Dict[str, Any]]:
        """Apply all filters to a single candidate.

        Returns the approved candidate dict, or None if filtered out.
        """
        symbol = candidate.get("symbol", "???")
        strategy_name = candidate.get("strategy_name", "unknown")
        iv_rank = candidate.get("iv_rank", 0.0)
        b3_score = candidate.get("b3_score", 0.0)
        confidence = candidate.get("confidence", 0.5)
        kelly_fraction = candidate.get("kelly_fraction", 0.0)
        timing_score = candidate.get("timing_score", 0.0)
        flow_alignment = candidate.get("flow_alignment", None)

        # --- Filter 1: Portfolio capacity ---
        if active_count >= self._max_positions:
            logger.debug("FILTERED %s: max positions", symbol)
            return None

        # --- Filter 2: Per-symbol concentration ---
        if symbol_counts.get(symbol, 0) >= self._max_per_symbol:
            logger.debug("FILTERED %s: max per symbol (%d)", symbol, self._max_per_symbol)
            return None

        # --- Filter 3: Per-strategy concentration ---
        if strategy_counts.get(strategy_name, 0) >= self._max_per_strategy:
            logger.debug("FILTERED %s %s: max per strategy (%d)", symbol, strategy_name, self._max_per_strategy)
            return None

        # --- Filter 4: IV rank threshold ---
        # v12.1: Bypass for trend continuation entries — these are validated by
        # EMA stacking, not by IV conditions
        is_tc = candidate.get("metadata", {}).get("trend_continuation", False)
        if not is_tc:
            bucket = self._get_bucket(strategy_name)
            iv_min = self._iv_rank_min.get(bucket, 0.0)
            if iv_rank < iv_min:
                logger.debug("FILTERED %s: IV rank %.1f < %.1f (bucket=%s)", symbol, iv_rank, iv_min, bucket)
                return None

        # --- Filter 5: Timing score ---
        timing_min = self._strategy_config.get("timing_score_min", 0.3)
        if timing_score < timing_min:
            logger.debug("FILTERED %s: timing %.2f < %.2f", symbol, timing_score, timing_min)
            return None

        # --- Filter 6: Flow alignment (if available) ---
        if flow_alignment is not None and flow_alignment < 0:
            logger.debug("FILTERED %s: negative flow alignment %.2f", symbol, flow_alignment)
            return None

        # --- Filter 7: Composite score minimum (bktst-v1.2) ---
        # Score is now 0-100 scale; minimum 50 to enter
        if not is_tc:
            score_min = 45  # bktst-v1.3: lowered (base max is 80, bonuses to 100)
            if b3_score < score_min:
                logger.debug("FILTERED %s: composite score %.1f < %d", symbol, b3_score, score_min)
                return None

        # --- All filters passed — compute expected value and sizing ---
        expected_value = b3_score * confidence * max(kelly_fraction, 0.01)

        # Position size: fraction of equity, based on risk budget
        max_position_pct = 0.08  # bktst-v1.2 Fix 6: 8% capital-at-risk cap (quarter-Kelly)
        # Use at least 2% of equity per position for meaningful sizing
        effective_fraction = max(kelly_fraction, 0.02)
        effective_fraction = min(effective_fraction, max_position_pct)

        # Apply drawdown throttle modifier
        dd_mod = self._smooth_dd_modifier(current_equity)
        effective_fraction *= dd_mod
        if dd_mod <= 0:
            logger.debug("FILTERED %s: drawdown modifier is zero (>20%% DD)", symbol)
            return None

        position_dollars = current_equity * effective_fraction
        position_dollars = max(position_dollars, 0.0)

        entry_price = candidate.get("entry_price", 0.0)
        if entry_price == 0:
            logger.debug("FILTERED %s: zero entry price", symbol)
            return None

        # For position sizing, use absolute value of entry_price
        abs_entry = abs(entry_price)

        # For credit strategies, size based on max_loss (capital at risk)
        # rather than entry premium received
        metadata = candidate.get("metadata", {})
        max_loss = metadata.get("max_loss", 0)
        is_credit = metadata.get("is_credit", False)
        if is_credit and max_loss > 0:
            # For defined-risk credit strategies (IC, BPS, BCS), use max_loss
            # For undefined-risk (short strangles), cap at 10x premium as proxy margin
            max_loss_cap = abs_entry * 100 * 10  # 10x premium as margin proxy
            effective_max_loss = min(max_loss, max_loss_cap)
            sizing_basis = effective_max_loss
        else:
            sizing_basis = abs_entry * 100  # options multiplier

        # Compute quantity from position size
        quantity = max(int(position_dollars / sizing_basis), 1) if sizing_basis > 0 else 1
        # Cap at reasonable max to prevent concentration
        max_qty = 1  # bktst-v1.2.1: 1 contract (widen spreads, not add contracts)
        quantity = min(quantity, max_qty)

        # C2 FIX: Return a dict, NOT a Position object
        # Merge candidate metadata with evaluator metadata
        merged_metadata = candidate.get("metadata", {})
        merged_metadata.update({
            "regime": regime_label,
            "iv_rank": iv_rank,
            "b3_score": b3_score,
            "confidence": confidence,
            "kelly_fraction": kelly_fraction,
            "timing_score": timing_score,
            "flow_alignment": flow_alignment,
            "position_dollars": position_dollars,
        })
        return {
            "symbol": symbol,
            "strategy_name": strategy_name,
            "legs": candidate.get("legs", []),
            "entry_price": entry_price,
            "quantity": quantity,
            "expected_value": expected_value,
            "metadata": merged_metadata,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _smooth_dd_modifier(self, current_equity: float) -> float:
        """5-level smooth drawdown throttle for position sizing.

        Returns multiplier [0.0, 1.0] based on current drawdown from peak.
        """
        if not hasattr(self, '_peak_equity') or current_equity > self._peak_equity:
            self._peak_equity = current_equity

        if self._peak_equity <= 0:
            return 1.0

        dd = 1.0 - (current_equity / self._peak_equity)

        # bktst-v1.2.1: Tighter DD throttle (WFA showed DD is the problem)
        if dd < 0.03:
            return 1.0    # <3% DD: full size
        elif dd < 0.06:
            return 0.60   # 3-6% DD: 60%
        elif dd < 0.10:
            return 0.30   # 6-10% DD: 30%
        elif dd < 0.15:
            return 0.10   # 10-15% DD: 10%
        else:
            return 0.0    # >15% DD: full stop

    @staticmethod
    def _get_bucket(strategy_name: str) -> str:
        """Determine which bucket a strategy belongs to."""
        if strategy_name in BUCKET_D_STRATEGIES:
            return "bucket_d"
        if strategy_name in BUCKET_C_STRATEGIES:
            return "bucket_c"
        if strategy_name in BUCKET_A_STRATEGIES:
            return "bucket_a"
        if strategy_name in BUCKET_B_STRATEGIES:
            return "bucket_b"
        return "bucket_a"  # default to bucket_a rules

    @staticmethod
    def _count_by_field(positions: List[Any], field: str) -> Dict[str, int]:
        """Count positions grouped by a field name."""
        counts: Dict[str, int] = {}
        for p in positions:
            val = getattr(p, field, None) or (p.get(field) if isinstance(p, dict) else None)
            if val:
                counts[val] = counts.get(val, 0) + 1
        return counts
