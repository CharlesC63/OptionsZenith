"""
OptionsPro-TradeStation Backtester — CLI Entry Point

Rewired from the legacy LocalBacktester monolith to use the decomposed
architecture:
  * BacktestDataLoader     — Polygon.io + yfinance + FRED data
  * BacktestDataSourceAdapter — Bridges data → get_day_data() protocol
  * BacktesterEngine       — Day-by-day simulation loop
  * EntryEvaluator / ExitEvaluator / PositionManager / TradeLogger

Usage:
    python run_backtest.py                                    # Default 2022-2025, $100k
    python run_backtest.py --start 2023-01-01 --end 2025-12-31
    python run_backtest.py --capital 200000
    python run_backtest.py --download-only                    # Just cache data, don't run
    python run_backtest.py --ablation                         # Run 4-variant ablation suite (legacy)
    python run_backtest.py --ablation-extended                # Run 9-variant per-component ablation
    python run_backtest.py --stress-test                      # Run regime stress periods
    python run_backtest.py --cost-sweep                       # Run TC/slippage sensitivity sweep
"""

import argparse
import json
import logging
import sys
from datetime import datetime, date as date_type
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _build_backtest_config() -> dict:
    """Build a minimal MergedConfig dict for backtesting.

    Uses the ConfigLoader if config/ directory exists, otherwise
    returns a sensible default config.
    """
    config_dir = Path("config")
    if config_dir.exists():
        try:
            from src.core.config_loader import ConfigLoader
            return ConfigLoader(config_dir, profile="backtest").load()
        except Exception as e:
            logging.getLogger(__name__).warning(
                "ConfigLoader failed (%s) — using defaults", e
            )

    # Sensible defaults for backtesting
    return {
        "_profile": "backtest",
        "universe": {
            # bktst-v1.5: Dynamic universe from broad_universe_metadata.csv
            # Top 30 by options volume + always includes Tier 1 (Mag 5 + index ETFs)
            "underlyings": "dynamic",  # Resolved at runtime by load_dynamic_underlyings()
        },
        "strategy": {
            "bucket_a": {"entry_dte_min": 7, "entry_dte_max": 14, "exit_dte_max": 3},
            "bucket_b": {"entry_dte_min": 30, "entry_dte_max": 60, "exit_dte_max": 14},
            "iv_rank_min_bucket_a": 30.0,
            "iv_rank_min_bucket_b": 20.0,
            "timing_score_min": 0.3,
            "b3_score_min": 0.4,
        },
        "risk": {
            "max_positions": 3,   # bktst-v1.2.1
            "max_per_symbol": 1,  # bktst-v1.2
            "max_per_strategy": 5,
            "max_new_positions_per_day": 2,  # bktst-v1.2
            "max_position_pct": 0.05,
            "max_sector_pct": 0.30,
            "max_drawdown": 0.15,
            "dte_guard_bucket_a": 3,
            "dte_guard_bucket_b": 14,
            "vix_elevated_threshold": 25.0,
            "vix_extreme_threshold": 35.0,
        },
        "backtest": {
            "cache_dir": "data/cache/backtest",
        },
    }


def _run_single_backtest(
    start: str,
    end: str,
    capital: float,
    config: dict,
    mode: str = "hardcoded",
) -> dict:
    """Run a single backtest and return results as a dict.

    This is the core wiring function that replaces the old
    ``LocalBacktester(start, end, capital, mode).run()`` call.
    """
    from src.data.backtest_data_loader import BacktestDataLoader
    from src.backtesting.backtest_data_source import BacktestDataSourceAdapter
    from src.backtesting.backtester_engine import BacktesterEngine, BacktestResults

    logger = logging.getLogger(__name__)

    # 1. Determine underlyings (bktst-v1.5: SPDR sector universe)
    _universe_cfg = config.get("universe", {}).get("underlyings", None)
    if _universe_cfg == "dynamic":
        # Load from universe file: Mag 7 + indexes + top 10 of each SPDR sector
        _uf = "data/backtest_universe.txt"
        try:
            underlyings = [l.strip() for l in open(_uf) if l.strip()]
            logger.info("bktst-v1.5: Loaded %d tickers from %s", len(underlyings), _uf)
        except Exception as _e:
            logger.warning("Failed to load %s: %s — using defaults", _uf, _e)
            underlyings = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"]
    else:
        underlyings = _universe_cfg if isinstance(_universe_cfg, list) else [
            "SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"]

    # 2. Load all historical data for resolved tickers
    cache_dir = config.get("backtest", {}).get("cache_dir", "data/cache/backtest")
    loader = BacktestDataLoader(cache_dir=cache_dir)
    loader.load_all(start, end, underlyings=underlyings)

    # 3. Create data source adapter
    adapter = BacktestDataSourceAdapter(
        data_loader=loader,
        config=config,
        underlyings=underlyings,
    )

    # 4. Create and run the engine
    engine = BacktesterEngine(
        config=config,
        initial_capital=capital,
        data_source=adapter,
    )

    start_date = date_type.fromisoformat(start)
    end_date = date_type.fromisoformat(end)

    # Use real trading days from SPY OHLCV index
    trading_days_str = loader.get_trading_days(start, end)
    trading_days = [date_type.fromisoformat(d) for d in trading_days_str] if trading_days_str else None

    results: BacktestResults = engine.run(
        start_date=start_date,
        end_date=end_date,
        trading_days=trading_days,
    )

    # 5. Convert BacktestResults to the dict format expected by ablation/reporting
    return _results_to_dict(results)


def _results_to_dict(results) -> dict:
    """Convert BacktestResults dataclass to the legacy dict format."""
    # Per-strategy breakdown
    strategy_breakdown = {}
    for strat, stats in results.per_strategy.items():
        strategy_breakdown[strat] = {
            "trades": stats.get("total_trades", 0),
            "win_rate": stats.get("win_rate", 0) * 100,
            "total_pnl": stats.get("total_pnl", 0),
            "avg_pnl": stats.get("avg_pnl", 0),
        }

    return {
        "metrics": {
            "total_return": results.total_return * 100,
            "cagr": results.cagr * 100,
            "sharpe_ratio": results.sharpe_ratio,
            "sortino_ratio": results.sortino_ratio,
            "max_drawdown": results.max_drawdown * 100,
            "max_drawdown_duration_days": results.max_drawdown_duration_days,
        },
        "summary": {
            "initial_capital": results.initial_capital,
            "final_equity": results.final_equity,
            "total_trades": results.total_trades,
            "trade_win_rate": results.win_rate * 100,
            "avg_win": results.avg_win,
            "avg_loss": results.avg_loss,
            "profit_factor": results.profit_factor,
            "avg_holding_days": results.avg_holding_days,
        },
        "strategy_breakdown": strategy_breakdown,
        "report": results.summary(),
        "equity_curve": {d.isoformat(): v for d, v in results.equity_curve.items()},
        "trades": results.trades,
    }


def main():
    parser = argparse.ArgumentParser(description="OptionsPro-TradeStation Backtester")
    parser.add_argument("--start", default="2022-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-12-31", help="Backtest end date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=5_000, help="Initial capital ($)")
    parser.add_argument("--mode", default="hardcoded", choices=["hardcoded", "dynamic"],
                        help="Universe mode: hardcoded, dynamic")
    parser.add_argument("--download-only", action="store_true", help="Only download/cache data")
    parser.add_argument("--ablation", action="store_true", help="Run ablation suite (4 variants, legacy)")
    parser.add_argument("--ablation-extended", action="store_true", help="Run per-component ablation (9 variants)")
    parser.add_argument("--ablation-production", action="store_true", help="Run production pre-flight ablation (6 variants)")
    parser.add_argument("--stress-test", action="store_true", help="Run regime stress test periods")
    parser.add_argument("--cost-sweep", action="store_true", help="Run TC/slippage sensitivity sweep")
    parser.add_argument("--start-from", type=int, default=1, help="Start from variant N (1-indexed, for resuming ablation)")
    parser.add_argument("--end-at", type=int, default=0, help="Stop after variant N (1-indexed, 0=run all)")
    parser.add_argument("--output", default="results/backtest_results.json", help="Output file path")
    parser.add_argument("--label", default="", help="Label for this run (appended to timestamped filename)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)

    if args.download_only:
        logger.info("Download-only mode: caching all historical data...")
        from src.data.backtest_data_loader import BacktestDataLoader

        loader = BacktestDataLoader()
        loader.load_all(args.start, args.end)
        logger.info("Data download complete. Cached to data/cache/backtest/")
        return

    # Ablation suite, stress test, and/or cost sweep mode
    if args.ablation or args.ablation_extended or args.ablation_production or args.stress_test or args.cost_sweep:
        from src.backtesting.ablation_runner import AblationRunner

        runner = AblationRunner(initial_capital=args.capital)

        if args.ablation:
            logger.info(f"Running legacy ablation suite: {args.start} → {args.end}")
            ablation_results = runner.run_suite(start=args.start, end=args.end)
            print(runner.compare(ablation_results))
            path = runner.save_results(ablation_results, prefix="ablation")
            logger.info(f"Ablation results saved to {path}")

        if args.ablation_extended:
            logger.info(f"Running extended per-component ablation: {args.start} → {args.end}")
            ablation_results = runner.run_suite(
                start=args.start, end=args.end, extended=True,
                start_from=args.start_from, end_at=args.end_at,
            )
            print(runner.compare(ablation_results))
            path = runner.save_results(ablation_results, prefix="ablation_extended")
            logger.info(f"Extended ablation results saved to {path}")

        if args.ablation_production:
            logger.info(f"Running production pre-flight ablation: {args.start} → {args.end}")
            prod_variants = runner._production_variants()
            ablation_results = runner.run_suite(
                start=args.start, end=args.end, variants=prod_variants,
                start_from=args.start_from, end_at=args.end_at,
            )
            print(runner.compare(ablation_results))
            path = runner.save_results(ablation_results, prefix="ablation_production")

            # Evaluate criteria and generate report
            verdicts = runner.evaluate_ablation_criteria(ablation_results)
            report = runner.generate_ablation_report(ablation_results, verdicts)
            report_path = Path("results") / "ablation_production_report.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w") as f:
                f.write(report)
            print(f"\n  Ablation report saved to {report_path}")

            # Print verdicts
            for name, v in verdicts.items():
                status = v["verdict"]
                print(f"  {v['component']}: ΔSharpe={v['sharpe_delta']:+.3f} → {status}")

        if args.stress_test:
            logger.info("Running stress test suite across regime periods")
            stress_results = runner.run_stress_tests()
            print(runner.compare(stress_results))
            path = runner.save_results(stress_results, prefix="stress")

            # Evaluate criteria and generate report
            evaluation = runner.evaluate_stress_criteria(stress_results)
            report = runner.generate_stress_report(stress_results, evaluation)
            report_path = Path("results") / "stress_test_report.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w") as f:
                f.write(report)
            print(f"\n  Stress test report saved to {report_path}")

            if evaluation["hard_block"]:
                print("\n  *** HARD BLOCK: DO NOT GO LIVE ***")
                print("  Max drawdown exceeds 40%. Add VIX>35 halt logic first.")
            elif evaluation["go_live"]:
                print("\n  *** ALL STRESS TESTS PASSED — GO LIVE ***")
            else:
                print("\n  *** CONDITIONAL — Fix issues first ***")
                for f_msg in evaluation["failures"]:
                    print(f"    - {f_msg}")

        if args.cost_sweep:
            logger.info(f"Running TC/slippage sensitivity sweep: {args.start} → {args.end}")
            cost_results = runner.run_cost_sweep(start=args.start, end=args.end)
            print(runner.compare(cost_results))
            path = runner.save_results(cost_results, prefix="cost_sweep")
            logger.info(f"Cost sweep results saved to {path}")

        return

    # --- Main backtest run ---
    logger.info(f"Starting backtest: {args.start} → {args.end}, ${args.capital:,.0f}")

    config = _build_backtest_config()
    results = _run_single_backtest(
        start=args.start,
        end=args.end,
        capital=args.capital,
        config=config,
        mode=args.mode,
    )

    # Print performance report
    print("\n" + results.get("report", "No report generated"))

    # Print summary
    summary = results.get("summary", {})
    if summary:
        print(f"\n  Initial Capital:      ${summary.get('initial_capital', 0):>12,.2f}")
        print(f"  Final Equity:         ${summary.get('final_equity', 0):>12,.2f}")
        print(f"  Total Trades:         {summary.get('total_trades', 0):>12d}")
        print(f"  Trade Win Rate:       {summary.get('trade_win_rate', 0):>11.1f}%")

    # Print strategy breakdown
    breakdown = results.get("strategy_breakdown", {})
    if breakdown:
        print("\n  STRATEGY BREAKDOWN")
        print("  " + "-" * 60)
        for name, stats in sorted(breakdown.items()):
            print(
                f"  {name:<25s} "
                f"Trades: {stats['trades']:>3d}  "
                f"Win: {stats['win_rate']:>5.1f}%  "
                f"P&L: ${stats['total_pnl']:>8,.0f}"
            )

    # Save full results to JSON (latest)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Full results saved to {args.output}")

    # Save timestamped copy for run history
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = f"_{args.label}" if args.label else ""
    history_name = f"backtest_{ts}_{args.mode}{label}.json"
    history_path = output_path.parent / "history" / history_name
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Run history saved to {history_path}")


if __name__ == "__main__":
    main()
