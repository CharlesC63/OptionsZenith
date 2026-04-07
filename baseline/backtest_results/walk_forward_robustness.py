"""
Walk-Forward Robustness Tester — Rolling OOS validation.

Runs the decomposed BacktesterEngine on independent rolling time windows
(e.g. 6-month folds) to validate that strategy performance is stable
out-of-sample and not overfit to any particular market period.

Each fold runs a fresh backtest instance — no state carries across folds.
Aggregates per-fold metrics into a robustness report with stability scores.
"""

import json
import logging
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class WalkForwardRobustnessTester:
    """Runs backtests on rolling windows to test OOS robustness."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.test_months = cfg.get("test_months", 6)
        self.step_months = cfg.get("step_months", 6)
        self.inner_mode = cfg.get("inner_mode", "hardcoded")
        self.initial_capital = cfg.get("initial_capital", 100_000)
        self.ml_mode = cfg.get("ml_mode", "off")
        self.ml_config = cfg.get("ml_config", None)

    def run(self, start_date: str, end_date: str) -> Dict:
        """Run walk-forward across all folds.

        Args:
            start_date: Overall backtest start (YYYY-MM-DD)
            end_date: Overall backtest end (YYYY-MM-DD)

        Returns:
            Aggregated robustness report dict.
        """
        folds = self._generate_folds(start_date, end_date)
        logger.info(
            f"Walk-forward: {len(folds)} folds, "
            f"{self.test_months}mo windows, "
            f"mode={self.inner_mode}"
        )

        fold_results = []
        for i, fold in enumerate(folds):
            logger.info(
                f"  Fold {i+1}/{len(folds)}: "
                f"{fold['test_start']} → {fold['test_end']}"
            )
            try:
                result = self._run_fold(fold)
                fold_results.append(result)
                metrics = result.get("metrics", {})
                logger.info(
                    f"    Return: {metrics.get('total_return', 0):.1f}%, "
                    f"Sharpe: {metrics.get('sharpe_ratio', 0):.2f}, "
                    f"DD: {metrics.get('max_drawdown', 0):.1f}%, "
                    f"Trades: {metrics.get('total_trades', 0)}"
                )
            except Exception as e:
                logger.error(f"    Fold {i+1} failed: {e}")
                fold_results.append({
                    "fold": fold,
                    "error": str(e),
                    "metrics": {},
                })

        report = self._aggregate(fold_results)
        report["config"] = {
            "test_months": self.test_months,
            "step_months": self.step_months,
            "inner_mode": self.inner_mode,
            "initial_capital": self.initial_capital,
            "start_date": start_date,
            "end_date": end_date,
        }
        return report

    def _generate_folds(self, start_date: str, end_date: str) -> List[Dict]:
        """Generate rolling test windows."""
        folds = []
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")

        current = start
        fold_id = 0
        while True:
            test_start = current
            test_end = current + relativedelta(months=self.test_months)

            if test_end > end:
                # Partial last fold — include if at least 2 months
                remaining = relativedelta(end, test_start)
                remaining_months = remaining.years * 12 + remaining.months
                if remaining_months >= 2:
                    test_end = end
                else:
                    break

            folds.append({
                "fold_id": fold_id,
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
            })

            current += relativedelta(months=self.step_months)
            fold_id += 1

            if current >= end:
                break

        return folds

    def _run_fold(self, fold: Dict) -> Dict:
        """Run a single fold using the decomposed BacktesterEngine."""
        from run_backtest import _run_single_backtest, _build_backtest_config

        config = _build_backtest_config()
        result = _run_single_backtest(
            start=fold["test_start"],
            end=fold["test_end"],
            capital=self.initial_capital,
            config=config,
            mode=self.inner_mode,
        )

        return {
            "fold": fold,
            "metrics": result.get("metrics", {}),
            "summary": result.get("summary", {}),
            "strategy_breakdown": result.get("strategy_breakdown", {}),
            "regime_distribution": result.get("regime_distribution", {}),
            "ml_breakdown": result.get("ml_breakdown"),
        }

    def _aggregate(self, fold_results: List[Dict]) -> Dict:
        """Aggregate fold results into robustness report."""
        valid = [r for r in fold_results if r.get("metrics") and not r.get("error")]
        failed = [r for r in fold_results if r.get("error")]

        if not valid:
            return {
                "error": "No folds completed successfully",
                "failed_folds": len(failed),
            }

        # Extract per-fold metrics
        returns = [r["metrics"].get("total_return", 0) for r in valid]
        sharpes = [r["metrics"].get("sharpe_ratio", 0) for r in valid]
        sortinos = [r["metrics"].get("sortino_ratio", 0) for r in valid]
        max_dds = [r["metrics"].get("max_drawdown", 0) for r in valid]
        win_rates = [r["metrics"].get("win_rate", 0) for r in valid]
        profit_factors = [r["metrics"].get("profit_factor", 0) for r in valid]
        trade_counts = [r["metrics"].get("total_trades", 0) for r in valid]

        # Stability metrics
        profitable_folds = sum(1 for r in returns if r > 0)
        positive_sharpe_folds = sum(1 for s in sharpes if s > 0)
        sharpe_above_1 = sum(1 for s in sharpes if s > 1.0)

        # Strategy stability — which strategies appear across folds
        strategy_presence = {}
        for r in valid:
            for strat, stats in r.get("strategy_breakdown", {}).items():
                if strat not in strategy_presence:
                    strategy_presence[strat] = {
                        "folds_present": 0,
                        "total_trades": 0,
                        "total_pnl": 0,
                    }
                strategy_presence[strat]["folds_present"] += 1
                strategy_presence[strat]["total_trades"] += stats.get("trades", 0)
                strategy_presence[strat]["total_pnl"] += stats.get("total_pnl", 0)

        # ML-specific metrics
        ml_metrics = None
        ml_folds = [r for r in valid if r.get("ml_breakdown")]
        if ml_folds:
            ml_trades = [r["ml_breakdown"].get("ml_trades", 0) for r in ml_folds]
            ml_pnls = [r["ml_breakdown"].get("ml_pnl", 0) for r in ml_folds]
            ml_wrs = [r["ml_breakdown"].get("ml_win_rate", 0) for r in ml_folds]
            ml_metrics = {
                "folds_with_ml": len(ml_folds),
                "total_ml_trades": sum(ml_trades),
                "mean_ml_trades_per_fold": round(np.mean(ml_trades), 1),
                "total_ml_pnl": round(sum(ml_pnls), 0),
                "mean_ml_win_rate": round(np.mean(ml_wrs), 1),
            }

        report = {
            "folds_completed": len(valid),
            "folds_failed": len(failed),
            "aggregate": {
                "mean_return": round(np.mean(returns), 2),
                "std_return": round(np.std(returns), 2),
                "min_return": round(min(returns), 2),
                "max_return": round(max(returns), 2),
                "median_return": round(np.median(returns), 2),
                "mean_sharpe": round(np.mean(sharpes), 2),
                "std_sharpe": round(np.std(sharpes), 2),
                "min_sharpe": round(min(sharpes), 2),
                "max_sharpe": round(max(sharpes), 2),
                "mean_sortino": round(np.mean(sortinos), 2),
                "mean_max_dd": round(np.mean(max_dds), 2),
                "worst_dd": round(max(max_dds), 2),
                "mean_win_rate": round(np.mean(win_rates), 1),
                "mean_profit_factor": round(np.mean(profit_factors), 2),
                "total_trades": sum(trade_counts),
                "mean_trades_per_fold": round(np.mean(trade_counts), 0),
            },
            "stability": {
                "profitable_folds": profitable_folds,
                "profitable_pct": round(profitable_folds / len(valid) * 100, 1),
                "positive_sharpe_folds": positive_sharpe_folds,
                "positive_sharpe_pct": round(positive_sharpe_folds / len(valid) * 100, 1),
                "sharpe_above_1_folds": sharpe_above_1,
                "sharpe_above_1_pct": round(sharpe_above_1 / len(valid) * 100, 1),
                "return_consistency": round(
                    np.mean(returns) / np.std(returns), 2
                ) if np.std(returns) > 0 else 0,
            },
            "strategy_presence": strategy_presence,
            "ml_metrics": ml_metrics,
            "fold_details": [
                {
                    "fold": r["fold"],
                    "return": r["metrics"].get("total_return", 0),
                    "sharpe": r["metrics"].get("sharpe_ratio", 0),
                    "sortino": r["metrics"].get("sortino_ratio", 0),
                    "max_dd": r["metrics"].get("max_drawdown", 0),
                    "win_rate": r["metrics"].get("win_rate", 0),
                    "profit_factor": r["metrics"].get("profit_factor", 0),
                    "trades": r["metrics"].get("total_trades", 0),
                }
                for r in valid
            ],
        }

        return report

    @staticmethod
    def print_report(report: Dict) -> str:
        """Format robustness report for terminal output."""
        lines = []
        lines.append("")
        lines.append("=" * 60)
        lines.append("  WALK-FORWARD ROBUSTNESS REPORT")
        lines.append("=" * 60)

        cfg = report.get("config", {})
        lines.append(
            f"  Mode: {cfg.get('inner_mode', '?')}, "
            f"{cfg.get('test_months', '?')}mo windows, "
            f"${cfg.get('initial_capital', 0):,.0f}"
        )
        lines.append(
            f"  Period: {cfg.get('start_date', '?')} → {cfg.get('end_date', '?')}"
        )
        lines.append(
            f"  Folds: {report.get('folds_completed', 0)} completed, "
            f"{report.get('folds_failed', 0)} failed"
        )

        # Aggregate metrics
        agg = report.get("aggregate", {})
        lines.append("")
        lines.append("  AGGREGATE METRICS")
        lines.append("  " + "-" * 50)
        lines.append(f"  Mean Return:          {agg.get('mean_return', 0):>8.1f}%")
        lines.append(f"  Std Return:           {agg.get('std_return', 0):>8.1f}%")
        lines.append(
            f"  Return Range:         "
            f"[{agg.get('min_return', 0):.1f}%, {agg.get('max_return', 0):.1f}%]"
        )
        lines.append(f"  Mean Sharpe:          {agg.get('mean_sharpe', 0):>8.2f}")
        lines.append(
            f"  Sharpe Range:         "
            f"[{agg.get('min_sharpe', 0):.2f}, {agg.get('max_sharpe', 0):.2f}]"
        )
        lines.append(f"  Mean Sortino:         {agg.get('mean_sortino', 0):>8.2f}")
        lines.append(f"  Mean Max DD:          {agg.get('mean_max_dd', 0):>8.1f}%")
        lines.append(f"  Worst DD (any fold):  {agg.get('worst_dd', 0):>8.1f}%")
        lines.append(f"  Mean Win Rate:        {agg.get('mean_win_rate', 0):>8.1f}%")
        lines.append(f"  Mean Profit Factor:   {agg.get('mean_profit_factor', 0):>8.2f}")
        lines.append(f"  Total Trades:         {agg.get('total_trades', 0):>8d}")

        # Stability
        stab = report.get("stability", {})
        lines.append("")
        lines.append("  STABILITY")
        lines.append("  " + "-" * 50)
        lines.append(
            f"  Profitable Folds:     "
            f"{stab.get('profitable_folds', 0)}/{report.get('folds_completed', 0)} "
            f"({stab.get('profitable_pct', 0):.0f}%)"
        )
        lines.append(
            f"  Positive Sharpe:      "
            f"{stab.get('positive_sharpe_folds', 0)}/{report.get('folds_completed', 0)} "
            f"({stab.get('positive_sharpe_pct', 0):.0f}%)"
        )
        lines.append(
            f"  Sharpe > 1.0:         "
            f"{stab.get('sharpe_above_1_folds', 0)}/{report.get('folds_completed', 0)} "
            f"({stab.get('sharpe_above_1_pct', 0):.0f}%)"
        )
        lines.append(
            f"  Return Consistency:   {stab.get('return_consistency', 0):>8.2f} "
            f"(mean/std)"
        )

        # Per-fold details
        folds = report.get("fold_details", [])
        if folds:
            lines.append("")
            lines.append("  PER-FOLD BREAKDOWN")
            lines.append("  " + "-" * 50)
            lines.append(
                f"  {'Fold':<6} {'Period':<24} "
                f"{'Return':>8} {'Sharpe':>7} {'DD':>6} {'Trades':>7}"
            )
            for f in folds:
                fold_info = f.get("fold", {})
                period = (
                    f"{fold_info.get('test_start', '?')[:7]} → "
                    f"{fold_info.get('test_end', '?')[:7]}"
                )
                lines.append(
                    f"  {fold_info.get('fold_id', '?'):<6} {period:<24} "
                    f"{f.get('return', 0):>7.1f}% "
                    f"{f.get('sharpe', 0):>6.2f} "
                    f"{f.get('max_dd', 0):>5.1f}% "
                    f"{f.get('trades', 0):>6d}"
                )

        # Strategy presence
        presence = report.get("strategy_presence", {})
        if presence:
            lines.append("")
            lines.append("  STRATEGY STABILITY")
            lines.append("  " + "-" * 50)
            total_folds = report.get("folds_completed", 1)
            for strat, info in sorted(
                presence.items(),
                key=lambda x: x[1]["total_trades"],
                reverse=True,
            ):
                lines.append(
                    f"  {strat:<25s} "
                    f"Folds: {info['folds_present']}/{total_folds}  "
                    f"Trades: {info['total_trades']:>4d}  "
                    f"P&L: ${info['total_pnl']:>8,.0f}"
                )

        # ML metrics
        ml = report.get("ml_metrics")
        if ml:
            lines.append("")
            lines.append("  ML OVERLAY STABILITY")
            lines.append("  " + "-" * 50)
            lines.append(f"  Folds with ML:       {ml.get('folds_with_ml', 0)}")
            lines.append(f"  Total ML Trades:     {ml.get('total_ml_trades', 0)}")
            lines.append(
                f"  Mean ML Trades/Fold: {ml.get('mean_ml_trades_per_fold', 0):.1f}"
            )
            lines.append(f"  Total ML P&L:        ${ml.get('total_ml_pnl', 0):,.0f}")
            lines.append(
                f"  Mean ML Win Rate:    {ml.get('mean_ml_win_rate', 0):.1f}%"
            )

        lines.append("=" * 60)
        return "\n".join(lines)
