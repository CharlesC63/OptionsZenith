"""BacktesterEngine — Main simulation loop for OptionsUltra backtesting.

Extracted from the monolithic OptionsPro ``local_backtester.py`` (132 KB).
This module owns only the day-by-day simulation loop and delegates to:

  * ``EntryEvaluator``  — candidate scoring and filtering (C2 fix)
  * ``ExitEvaluator``   — stop/target evaluation with live prices (C1 fix)
  * ``PositionManager`` — dedup-safe position tracking (N-C1 fix)
  * ``TradeLogger``     — structured trade recording and metrics

Design principles:
  * Stateless iteration — each ``process_day`` call receives that day's
    market data and returns results.  No hidden global state.
  * Deterministic — given identical data, produces identical results.
  * Fast — hot path avoids allocations; pandas used only for I/O.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.backtesting.entry_evaluator import EntryEvaluator
from src.backtesting.exit_evaluator import ExitEvaluator
from src.backtesting.position_manager import BacktestPositionManager
from src.backtesting.trade_logger import TradeLogger
from src.backtesting.version import BKTST_VERSION
from src.core.config_loader import MergedConfig

# bktst-v1.0: Options contract multiplier (100 shares per contract)
# This is applied EXACTLY ONCE at entry (debit from equity) and exit (credit to equity)
CONTRACT_MULTIPLIER = 100

logger = logging.getLogger("optionsultra.backtester")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BacktestResults:
    """Comprehensive backtest output.

    Attributes:
        start_date: First simulation date.
        end_date: Last simulation date.
        initial_capital: Starting equity.
        final_equity: Ending equity.
        total_return: (final - initial) / initial.
        cagr: Compound annual growth rate.
        sharpe_ratio: Annualized Sharpe (assuming 252 trading days).
        sortino_ratio: Annualized Sortino (downside deviation only).
        max_drawdown: Maximum peak-to-trough drawdown.
        max_drawdown_duration_days: Longest drawdown in calendar days.
        total_trades: Number of round-trip trades.
        win_rate: Fraction of profitable trades.
        avg_win: Average profit on winning trades.
        avg_loss: Average loss on losing trades.
        profit_factor: Gross profit / gross loss.
        avg_holding_days: Mean holding period in calendar days.
        equity_curve: Daily equity series (date -> equity).
        drawdown_curve: Daily drawdown series (date -> drawdown %).
        per_strategy: Per-strategy breakdown (strategy_name -> sub-results dict).
        trades: List of all trade dicts (from TradeLogger).
    """

    start_date: date = date.min
    end_date: date = date.max
    initial_capital: float = 0.0
    final_equity: float = 0.0
    total_return: float = 0.0
    cagr: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration_days: int = 0
    total_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    avg_holding_days: float = 0.0
    equity_curve: Dict[date, float] = field(default_factory=dict)
    drawdown_curve: Dict[date, float] = field(default_factory=dict)
    per_strategy: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    trades: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        """Human-readable summary string."""
        return (
            f"BacktestResults {self.start_date} -> {self.end_date}\n"
            f"  Return:       {self.total_return:+.2%}\n"
            f"  CAGR:         {self.cagr:+.2%}\n"
            f"  Sharpe:       {self.sharpe_ratio:.2f}\n"
            f"  Sortino:      {self.sortino_ratio:.2f}\n"
            f"  Max DD:       {self.max_drawdown:.2%}\n"
            f"  DD Duration:  {self.max_drawdown_duration_days}d\n"
            f"  Trades:       {self.total_trades}\n"
            f"  Win Rate:     {self.win_rate:.1%}\n"
            f"  Avg Win:      ${self.avg_win:,.2f}\n"
            f"  Avg Loss:     ${self.avg_loss:,.2f}\n"
            f"  Profit Factor:{self.profit_factor:.2f}\n"
            f"  Avg Hold:     {self.avg_holding_days:.1f}d\n"
        )


# ---------------------------------------------------------------------------
# BacktesterEngine
# ---------------------------------------------------------------------------

class BacktesterEngine:
    """Day-by-day options backtest simulator.

    Parameters:
        config: Merged configuration (universe, strategy, risk, backtest sections).
        initial_capital: Starting account equity.
        data_source: Callable/object that provides market data for a given date.
                     Must implement ``get_day_data(d: date) -> Dict[str, Any]``.
                     In practice this wraps the Polygon data loader.
    """

    def __init__(
        self,
        config: MergedConfig,
        initial_capital: float = 100_000.0,
        data_source: Any = None,
    ) -> None:
        self.config = config
        self.initial_capital = initial_capital
        self.data_source = data_source

        # Sub-components
        self.entry_evaluator = EntryEvaluator(config)
        self.exit_evaluator = ExitEvaluator(config)
        self.position_manager = BacktestPositionManager()
        self.trade_logger = TradeLogger()

        # Running state
        self._equity = initial_capital
        self._peak_equity = initial_capital
        self._equity_series: List[float] = []
        self._date_series: List[date] = []
        self._consecutive_idle_days: int = 0
        self._ruin_latched: bool = False  # bktst-v1.2: permanent latch after ruin

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        start_date: date,
        end_date: date,
        trading_days: Optional[List[date]] = None,
    ) -> BacktestResults:
        """Execute the full backtest over the date range.

        Parameters:
            start_date: First simulation date (inclusive).
            end_date: Last simulation date (inclusive).
            trading_days: Pre-computed list of trading days.  If None,
                generates business days between start and end.

        Returns:
            BacktestResults with full metrics and trade log.
        """
        if trading_days is None:
            trading_days = self._generate_trading_days(start_date, end_date)

        logger.info("Backtester version: %s", BKTST_VERSION)
        logger.info(
            "Backtest starting: %s -> %s  (%d trading days, $%.0f capital)",
            start_date.isoformat(),
            end_date.isoformat(),
            len(trading_days),
            self.initial_capital,
        )

        for day_idx, current_date in enumerate(trading_days):
            market_data = self._fetch_day_data(current_date)
            if market_data is None:
                continue

            self.process_day(current_date, market_data)

            # Record equity
            self._equity_series.append(self._equity)
            self._date_series.append(current_date)

            if day_idx % 50 == 0 and day_idx > 0:
                logger.info(
                    "Day %d/%d  date=%s  equity=$%.0f  positions=%d",
                    day_idx,
                    len(trading_days),
                    current_date.isoformat(),
                    self._equity,
                    self.position_manager.active_count,
                )

        # Close any remaining positions at last available price
        self._close_remaining(trading_days[-1] if trading_days else end_date)

        results = self._compute_results(start_date, end_date)
        logger.info("Backtest complete:\n%s", results.summary())
        return results

    def process_day(self, current_date: date, market_data: Dict[str, Any]) -> None:
        """Process a single simulation day: evaluate exits, then entries.

        Parameters:
            current_date: The simulated date.
            market_data: Dict containing price data, options chains, regime info,
                         etc. for this date.
        """
        # 1. Update existing positions with today's prices (C1 FIX)
        price_updates = self._extract_price_updates(market_data)
        underlying_prices = market_data.get("underlying_prices", {})
        if price_updates:
            self.position_manager.update_prices(price_updates, underlying_prices=underlying_prices)

        # 2. Evaluate exits on existing positions
        # Phase 2: Pass underlying OHLCV to exit evaluator for Keltner/Fib/QP exits
        if hasattr(self, 'data_source') and hasattr(self.data_source, 'data_loader'):
            _ohlcv = getattr(self.data_source.data_loader, '_underlying_ohlcv', {})
            if _ohlcv:
                self.exit_evaluator.set_ohlcv(_ohlcv)

        exits = self.exit_evaluator.evaluate(
            positions=self.position_manager.get_active(),
            market_data=market_data,
            current_date=current_date,
        )

        for exit_signal in exits:
            pos_id = exit_signal["position_id"]
            exit_price = exit_signal["exit_price"]
            reason = exit_signal["reason"]

            closed = self.position_manager.close_position(pos_id, exit_price, current_date)
            if closed:
                # Return closing proceeds to equity:
                # equity was decreased by entry_price*qty at open,
                # now increase by exit_price*qty at close.
                # Net P&L = (exit_price - entry_price) * qty.
                self._equity += closed.exit_price * closed.quantity * CONTRACT_MULTIPLIER
                self.trade_logger.log_exit(closed, reason=reason)

        # 3. Evaluate new entries (C2 FIX: no premature Position creation)
        # bktst-v1.2: Skip entries if ruin latched
        if self._ruin_latched:
            return
        candidates = self.entry_evaluator.evaluate(
            market_data=market_data,
            current_date=current_date,
            current_equity=self._equity,
            active_positions=self.position_manager.get_active(),
        )

        for candidate in candidates:
            # Only create position for approved candidates
            added = self.position_manager.add_position(
                symbol=candidate["symbol"],
                strategy_name=candidate["strategy_name"],
                legs=candidate["legs"],
                entry_date=current_date,
                entry_price=candidate["entry_price"],
                quantity=candidate["quantity"],
                metadata=candidate.get("metadata", {}),
            )
            if added:
                self._equity -= candidate["entry_price"] * candidate["quantity"] * CONTRACT_MULTIPLIER
                self.trade_logger.log_entry(candidate, current_date)

        # Track consecutive idle days for dead-zone logic
        if not candidates:
            self._consecutive_idle_days += 1
            self._deploy_dead_zone_theta(current_date, market_data)
        else:
            self._consecutive_idle_days = 0

        # bktst-v1.2 Fix 1: Ruin breaker with permanent latch
        if self._ruin_latched:
            return  # No new entries or processing after ruin
        if self._equity < self.initial_capital * 0.50:
            logger.warning(
                "RUIN BREAKER LATCHED: equity $%.0f < 50%% of initial $%.0f — liquidating all, no further trading",
                self._equity, self.initial_capital,
            )
            self._close_remaining(current_date)
            self._ruin_latched = True
            return

        # 4. Track peak equity for drawdown
        self._peak_equity = max(self._peak_equity, self._equity)
        # bktst-v1.0: Equity sanity check
        if self._equity < 0:
            logger.warning("EQUITY NEGATIVE: $%.2f — potential accounting error", self._equity)
        if self._equity > self.initial_capital * 20:
            logger.warning("EQUITY SUSPICIOUS: $%.2f (20x initial) — potential 100x bug", self._equity)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _deploy_dead_zone_theta(self, current_date: date, market_data: Dict[str, Any]) -> None:
        """Deploy conservative bull_put_spread on SPY after 5+ idle days."""
        if self._consecutive_idle_days < 5:
            return

        # Look for SPY bull_put_spreads candidates only
        candidates = market_data.get("candidates", [])
        spy_bps = [
            c for c in candidates
            if c.get("symbol") == "SPY" and c.get("strategy_name") == "bull_put_spreads"
        ]
        if not spy_bps:
            return

        # Take the best one by expected value
        best = max(spy_bps, key=lambda c: c.get("expected_value", 0))
        best = dict(best)  # shallow copy to avoid mutating cached data
        best["quantity"] = max(best.get("quantity", 1) // 2, 1)  # half-size

        added = self.position_manager.add_position(
            symbol=best["symbol"],
            strategy_name=best["strategy_name"],
            legs=best["legs"],
            entry_date=current_date,
            entry_price=best["entry_price"],
            quantity=best["quantity"],
            metadata=best.get("metadata", {}),
        )
        if added:
            self._equity -= best["entry_price"] * best["quantity"] * CONTRACT_MULTIPLIER
            self.trade_logger.log_entry(best, current_date)
            self._consecutive_idle_days = 0
            logger.info("Dead-zone theta deployed: SPY bull_put_spread on %s", current_date)

    def _fetch_day_data(self, d: date) -> Optional[Dict[str, Any]]:
        """Fetch market data for a single date from the data source."""
        if self.data_source is None:
            logger.debug("No data source configured — returning empty data for %s", d)
            return {}
        try:
            return self.data_source.get_day_data(d)
        except Exception:
            logger.warning("Failed to fetch data for %s", d, exc_info=True)
            return None

    def _extract_price_updates(self, market_data: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
        """Extract option price updates from market data.

        Returns:
            Dict mapping option_symbol -> {bid, ask, mid, last}.
        """
        prices: Dict[str, Dict[str, float]] = {}
        options_data = market_data.get("options_prices", {})
        for sym, quote in options_data.items():
            if isinstance(quote, dict):
                bid = float(quote.get("bid", 0.0))
                ask = float(quote.get("ask", 0.0))
                mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else float(quote.get("last", 0.0))
                prices[sym] = {"bid": bid, "ask": ask, "mid": mid, "last": float(quote.get("last", mid))}
        return prices

    def _close_remaining(self, last_date: date) -> None:
        """Force-close all remaining open positions at their current value."""
        for pos in self.position_manager.get_active():
            closed = self.position_manager.close_position(
                pos.position_id,
                exit_price=pos.current_value,
                exit_date=last_date,
            )
            if closed:
                self._equity += closed.exit_price * closed.quantity * CONTRACT_MULTIPLIER
                self.trade_logger.log_exit(closed, reason="backtest_end")

    def _generate_trading_days(self, start: date, end: date) -> List[date]:
        """Generate a list of business days (Mon-Fri) between start and end.

        For production accuracy, use exchange_calendars.  This is a fast
        approximation that excludes weekends but not holidays.
        """
        days: List[date] = []
        current = start
        while current <= end:
            if current.weekday() < 5:  # Mon=0 ... Fri=4
                days.append(current)
            current += timedelta(days=1)
        return days

    # ------------------------------------------------------------------
    # Results computation
    # ------------------------------------------------------------------

    def _compute_results(self, start_date: date, end_date: date) -> BacktestResults:
        """Compute comprehensive backtest metrics from the equity curve and trades."""
        all_trades = self.trade_logger.get_all_trades()
        equity_arr = np.array(self._equity_series) if self._equity_series else np.array([self.initial_capital])
        n_days = len(equity_arr)

        # Returns
        total_return = (self._equity - self.initial_capital) / self.initial_capital if self.initial_capital > 0 else 0.0

        # CAGR
        years = max((end_date - start_date).days / 365.25, 1.0 / 365.25)
        if self.initial_capital > 0 and self._equity > 0:
            cagr = ((self._equity / self.initial_capital) ** (1.0 / years) - 1.0)
        else:
            cagr = -1.0  # total loss

        # Daily returns
        if n_days > 1:
            daily_returns = np.diff(equity_arr) / equity_arr[:-1]
            daily_returns = daily_returns[np.isfinite(daily_returns)]
        else:
            daily_returns = np.array([0.0])

        # Sharpe
        mean_daily = float(np.mean(daily_returns)) if len(daily_returns) > 0 else 0.0
        std_daily = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 1.0
        sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0

        # Sortino
        downside = daily_returns[daily_returns < 0]
        downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 1.0
        sortino = (mean_daily / downside_std * np.sqrt(252)) if downside_std > 0 else 0.0

        # Max drawdown
        peak = np.maximum.accumulate(equity_arr)
        drawdowns = (equity_arr - peak) / np.where(peak > 0, peak, 1.0)
        max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

        # Max drawdown duration
        dd_duration = self._max_dd_duration(drawdowns)

        # Trade-level stats
        pnls = [t.get("realized_pnl", 0.0) for t in all_trades if "realized_pnl" in t]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        total_trades = len(pnls)
        win_rate = len(wins) / total_trades if total_trades > 0 else 0.0
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Average holding period
        hold_days = [t.get("holding_days", 0) for t in all_trades if "holding_days" in t]
        avg_hold = float(np.mean(hold_days)) if hold_days else 0.0

        # Equity & drawdown curves
        eq_curve = dict(zip(self._date_series, self._equity_series))
        dd_curve = dict(zip(self._date_series, drawdowns.tolist())) if len(self._date_series) == len(drawdowns) else {}

        # Per-strategy breakdown
        per_strategy = self._per_strategy_breakdown(all_trades)

        return BacktestResults(
            start_date=start_date,
            end_date=end_date,
            initial_capital=self.initial_capital,
            final_equity=self._equity,
            total_return=total_return,
            cagr=cagr,
            sharpe_ratio=float(sharpe),
            sortino_ratio=float(sortino),
            max_drawdown=abs(max_dd),
            max_drawdown_duration_days=dd_duration,
            total_trades=total_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            avg_holding_days=avg_hold,
            equity_curve=eq_curve,
            drawdown_curve=dd_curve,
            per_strategy=per_strategy,
            trades=all_trades,
        )

    @staticmethod
    def _max_dd_duration(drawdowns: np.ndarray) -> int:
        """Compute the longest drawdown duration in days."""
        if len(drawdowns) == 0:
            return 0
        in_dd = drawdowns < 0
        max_dur = 0
        current_dur = 0
        for is_dd in in_dd:
            if is_dd:
                current_dur += 1
                max_dur = max(max_dur, current_dur)
            else:
                current_dur = 0
        return max_dur

    @staticmethod
    def _per_strategy_breakdown(trades: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Compute per-strategy trade statistics."""
        by_strategy: Dict[str, List[float]] = {}
        for t in trades:
            strat = t.get("strategy_name", "unknown")
            pnl = t.get("realized_pnl", 0.0)
            by_strategy.setdefault(strat, []).append(pnl)

        result: Dict[str, Dict[str, Any]] = {}
        for strat, pnls in by_strategy.items():
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]
            result[strat] = {
                "total_trades": len(pnls),
                "win_rate": len(wins) / len(pnls) if pnls else 0.0,
                "total_pnl": sum(pnls),
                "avg_pnl": float(np.mean(pnls)) if pnls else 0.0,
                "avg_win": float(np.mean(wins)) if wins else 0.0,
                "avg_loss": float(np.mean(losses)) if losses else 0.0,
                "profit_factor": sum(wins) / abs(sum(losses)) if sum(losses) != 0 else float("inf"),
            }

        return result
