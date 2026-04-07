"""
Bull Put Spread (Credit) — Bucket A (7-14 DTE)

Sells OTM put, buys further OTM put for protection.
Profits from positive theta in Bull regime with positive gamma.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class BullPutSpreadStrategy(BaseStrategy):
    strategy_name = "bull_put_spreads"
    bucket = "A"
    allowed_regimes = ["Bull", "Recovery"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 5,            # v3: shorter DTE for faster theta
            "entry_dte_max": 10,           # v3: 5-10 DTE (was 7-14)
            "exit_dte_max": 3,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.10,
            "short_strike_otm_pct": 0.00,  # v3: ATM
            "width": 5,                    # v4: $5 width
            "delta_short": -0.45,          # v3: near ATM
            "delta_long": -0.55,           # v4: slightly ITM
            "min_credit_per_contract": 0.80, # v4: $0.80+ on $5 ATM spread    # reject thin credits
            "min_credit_to_width_ratio": 0.25, # v3: 25% of width min   # min 6% of spread width
            "stop_loss_credit_multiplier": 1.5,   # stop at 1.5x credit received
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")
        gamma = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")

        if iv_rank < 30:
            return False, f"IV rank {iv_rank:.0f} too low for credit spread"
        if flow_dir == "bearish":
            return False, "Bearish flow contradicts bull put spread"
        if gamma == "NEGATIVE_GAMMA":
            return False, "Negative gamma — pin risk elevated"

        return True, "OK"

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

        dte_min = self.config["entry_dte_min"]
        dte_max = self.config["entry_dte_max"]
        puts = chain[
            (chain["dte"] >= dte_min) & (chain["dte"] <= dte_max) & (chain["option_type"] == "put")
        ]
        if puts.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = puts.iloc[(puts["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        puts = puts[puts["dte"] == best_dte].sort_values("strike", ascending=False)

        # Short put: OTM
        target_short_strike = underlying_price * (1 - self.config["short_strike_otm_pct"])
        short_candidates = puts[puts["strike"] <= target_short_strike]
        if short_candidates.empty:
            return []
        short_leg = short_candidates.iloc[0]

        # Long put: further OTM (width below short)
        target_long_strike = short_leg["strike"] - self.config["width"]
        long_candidates = puts[puts["strike"] <= target_long_strike]
        if long_candidates.empty:
            return []
        long_leg = long_candidates.iloc[0]

        credit = float(short_leg.get("mid", short_leg.get("bid", 0))) - float(
            long_leg.get("mid", long_leg.get("ask", 0))
        )
        width = float(short_leg["strike"] - long_leg["strike"])
        max_loss = width - credit
        max_profit = credit

        if credit <= 0:
            return []

        # Minimum credit filter — reject thin credits with bad risk/reward
        min_credit = self.config.get("min_credit_per_contract", 0.30)
        min_ratio = self.config.get("min_credit_to_width_ratio", 0.06)
        if credit < min_credit:
            return []
        if width > 0 and credit / width < min_ratio:
            return []

        # Credit-based stop: stop at N× credit instead of % of max_loss
        credit_mult = self.config.get("stop_loss_credit_multiplier", 1.5)
        if max_loss > 0:
            stop_loss_pct = min((credit_mult * credit) / max_loss, 0.50)
        else:
            stop_loss_pct = self.config["stop_loss_pct"]

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(short_leg.get("symbol", "")),
                    "strike": float(short_leg["strike"]),
                    "expiration": str(short_leg.get("expiration", "")),
                    "option_type": "put",
                    "action": "SELL",
                    "quantity": 1,
                },
                {
                    "symbol": str(long_leg.get("symbol", "")),
                    "strike": float(long_leg["strike"]),
                    "expiration": str(long_leg.get("expiration", "")),
                    "option_type": "put",
                    "action": "BUY",
                    "quantity": 1,
                },
            ],
            order_type="net_credit",
            limit_price=round(credit, 2),
            bucket="A",
            dte=int(best_dte),
            max_loss=round(max_loss * 100, 2),
            max_profit=round(max_profit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=stop_loss_pct,
            regime=regime,
            reason=f"Bull put spread {short_leg['strike']}/{long_leg['strike']} "
                   f"for ${credit:.2f} credit ({credit/width:.0%} of width), {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
