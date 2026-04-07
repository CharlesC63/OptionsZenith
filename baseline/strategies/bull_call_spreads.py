"""
Bull Call Spread — Bucket A (7-14 DTE)

Buys ATM call, sells 3-5% OTM call. Used in Bull/Recovery regimes
with bullish flow confirmation and squeeze fire timing.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class BullCallSpreadStrategy(BaseStrategy):
    strategy_name = "bull_call_spreads"
    bucket = "A"
    allowed_regimes = ["Bull", "Bull_Volatile", "Recovery", "Sideways", "Bear_Mild"]  # v11.2: match YAML — regime classifies daily, per-stock squeeze handles direction

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 7,
            "entry_dte_max": 14,
            "exit_dte_max": 3,
            "profit_target_pct": 0.40,
            "stop_loss_pct": 0.40,
            "short_strike_otm_pct": 0.03,
            "width": 5,
            "delta_long": 0.50,
            "delta_short": 0.30,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        """
        Bull call spread requires:
            - IV rank < 70 (not overpaying for premium)
            - Flow not bearish
            - Gamma not strongly negative
        """
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")
        gamma = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")

        if iv_rank > 70:
            return False, f"IV rank {iv_rank:.0f} too expensive for debit spread"
        if flow_dir == "bearish":
            return False, "Flow is bearish — contradicts bullish spread"
        if gamma == "NEGATIVE_GAMMA":
            return False, "Negative gamma — elevated downside risk"

        return True, "Microstructure OK for bull call spread"

    def generate_orders(
        self,
        underlying: str,
        chain: pd.DataFrame,
        underlying_price: float,
        capital: float,
        regime: str,
        microstructure: Dict,
    ) -> List[TradeOrder]:
        if chain.empty:
            return []

        # Filter to target DTE
        dte_min = self.config["entry_dte_min"]
        dte_max = self.config["entry_dte_max"]
        eligible = chain[
            (chain["dte"] >= dte_min) & (chain["dte"] <= dte_max) & (chain["option_type"] == "call")
        ]
        if eligible.empty:
            return []

        # Select expiration closest to midpoint
        target_dte = (dte_min + dte_max) // 2
        best_dte = eligible.iloc[(eligible["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        calls = eligible[eligible["dte"] == best_dte].sort_values("strike")

        # Long leg: ATM (closest to current price)
        long_leg = calls.iloc[(calls["strike"] - underlying_price).abs().argsort().iloc[0]]

        # Short leg: ATR-based width (0.7× ATR, min $1)
        atr_width = microstructure.get("atr_14", underlying_price * 0.015)
        target_width = max(atr_width * 0.7, 1.0)
        target_short_strike = float(long_leg["strike"]) + target_width
        short_candidates = calls[calls["strike"] >= target_short_strike]
        if short_candidates.empty:
            return []
        short_leg = short_candidates.iloc[0]
        actual_width = float(short_leg["strike"]) - float(long_leg["strike"])
        if actual_width > atr_width * 2.5:
            closer = calls[(calls["strike"] > float(long_leg["strike"])) & 
                          (calls["strike"] <= float(long_leg["strike"]) + atr_width * 1.5)]
            if not closer.empty:
                short_leg = closer.iloc[-1]

        # Calculate spread metrics
        debit = float(long_leg.get("mid", long_leg.get("ask", 0))) - float(
            short_leg.get("mid", short_leg.get("bid", 0))
        )
        width = float(short_leg["strike"] - long_leg["strike"])
        max_profit = width - debit
        max_loss = debit

        if debit <= 0 or max_profit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(long_leg.get("symbol", "")),
                    "strike": float(long_leg["strike"]),
                    "expiration": str(long_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(short_leg.get("symbol", "")),
                    "strike": float(short_leg["strike"]),
                    "expiration": str(short_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "SELL",
                    "quantity": 1,
                },
            ],
            order_type="net_debit",
            limit_price=round(debit, 2),
            bucket="A",
            dte=int(best_dte),
            max_loss=round(max_loss * 100, 2),
            max_profit=round(max_profit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Bull call spread {long_leg['strike']}/{short_leg['strike']} "
                   f"for ${debit:.2f} debit, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
