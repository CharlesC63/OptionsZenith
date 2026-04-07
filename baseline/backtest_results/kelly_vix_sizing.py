"""
Kelly-VIX Position Sizing — Regime & Volatility Adjusted

Implements half-Kelly position sizing with VIX-based scaling.
Higher VIX = smaller position sizes (risk-off).
"""

import numpy as np
import yaml
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class PositionSizer:
    """
    Kelly-VIX hybrid position sizing.

    Kelly criterion provides optimal bet size based on edge and odds.
    VIX scaling reduces exposure during high-volatility environments.
    Event calendar further reduces sizing around FOMC/CPI.
    """

    def __init__(self, config_path: str = "config/risk_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        kelly = config["kelly"]
        self.kelly_fraction = kelly["fraction"]
        self.min_edge = kelly["min_edge"]
        self.max_position_pct = kelly["max_position_pct"]
        self.position_limits = config["position_limits"]

        # FIX R17: Configurable per-contract cost estimate (was hardcoded $500)
        self._est_contract_cost = kelly.get("est_contract_cost", 500)

        # Parse vix_thresholds: supports nested {low: {level: 15, scale: 1.2}}
        # or flat {low: 15, medium: 25} paired with vix_scaling dict
        raw_thresh = kelly.get("vix_thresholds", {})
        first_val = next(iter(raw_thresh.values()), None) if raw_thresh else None

        if isinstance(first_val, dict):
            # Nested format: extract levels and scales, sort by level
            tiers = sorted(raw_thresh.items(), key=lambda kv: kv[1].get("level", 0))
            self._vix_tiers = [(t[1]["level"], t[1].get("scale", 1.0)) for t in tiers]
        else:
            # Flat format or missing: pair with vix_scaling dict
            raw_scale = kelly.get("vix_scaling", {})
            if isinstance(raw_scale, dict):
                self._vix_tiers = [
                    (raw_thresh.get("low", 15), raw_scale.get("low", 1.2)),
                    (raw_thresh.get("medium", 25), raw_scale.get("medium", 1.0)),
                    (raw_thresh.get("high", 35), raw_scale.get("high", 0.7)),
                    (float("inf"), raw_scale.get("extreme", 0.4)),
                ]
            else:
                # vix_scaling is a bool or missing: use defaults
                self._vix_tiers = [
                    (15, 1.2), (25, 1.0), (35, 0.7), (float("inf"), 0.4),
                ]

        # Keep legacy attributes for anything else that reads them
        self.vix_thresholds = raw_thresh
        self.vix_scaling = kelly.get("vix_scaling", True)

    def calculate_position_size(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        portfolio_value: float,
        vix: float,
        bucket: str = "A",
        event_modifier: float = 1.0,
        current_drawdown: float = 0.0,
    ) -> Dict:
        """
        Calculate position size using Kelly criterion with VIX scaling.

        Args:
            win_rate: Historical win rate (0-1)
            avg_win: Average winning trade return
            avg_loss: Average losing trade return (positive number)
            portfolio_value: Total portfolio value
            vix: Current VIX level
            bucket: 'A' or 'B'
            event_modifier: Position size multiplier from event calendar (0-1)

        Returns:
            position_size: dollar amount to risk
            contracts: approximate number of contracts
            kelly_pct: raw Kelly percentage
            adjusted_pct: final adjusted percentage
        """
        # --- Kelly Criterion ---
        # FIX R7: Clamp win_rate to [0.1, 0.95] — extreme values are data artifacts
        win_rate = max(0.1, min(0.95, win_rate))

        if avg_loss == 0:
            kelly_pct = 0
        else:
            b = avg_win / avg_loss  # Win/loss ratio
            p = win_rate
            q = 1 - p
            kelly_pct = (b * p - q) / b

        # FIX R7: Cap at quarter-Kelly absolute maximum regardless of inputs
        kelly_pct = min(kelly_pct, 0.25)

        # Check minimum edge
        if kelly_pct < self.min_edge:
            return {
                "position_size": 0,
                "contracts": 0,
                "kelly_pct": kelly_pct,
                "adjusted_pct": 0,
                "reason": f"Edge {kelly_pct:.3f} below minimum {self.min_edge}",
            }

        # Apply half-Kelly
        half_kelly = kelly_pct * self.kelly_fraction

        # --- VIX Scaling ---
        vix_scale = self._get_vix_scale(vix)

        # --- Drawdown Scaling ---
        dd_scale = self._get_drawdown_scale(current_drawdown)

        # --- Bucket limits ---
        bucket_max = (
            self.position_limits["bucket_a_pct"]
            if bucket == "A"
            else self.position_limits["bucket_b_pct"]
        )

        # --- Kelly-scaled percentage ---
        kelly_scaled_pct = half_kelly * vix_scale * event_modifier * dd_scale

        # --- 1% floor: minimal allocation unless safety overrides ---
        # FIX R7: Reduced floor from 5% to 1% — Kelly zero means no edge,
        # forcing 5% allocation on zero-edge trades was burning capital.
        floor_pct = 0.01
        if dd_scale < 1.0 or vix_scale <= 0.4:
            # Drawdown or extreme VIX active — let Kelly go below floor
            adjusted_pct = min(kelly_scaled_pct, bucket_max, self.max_position_pct)
        else:
            # Normal conditions — enforce floor, Kelly can boost above it
            adjusted_pct = min(
                max(floor_pct, kelly_scaled_pct),
                bucket_max,
                self.max_position_pct,
            )

        position_size = portfolio_value * adjusted_pct

        # Guard against NaN from missing VIX or other data gaps
        if not np.isfinite(position_size) or position_size <= 0:
            return {
                "position_size": 0,
                "contracts": 0,
                "kelly_pct": kelly_pct if np.isfinite(kelly_pct) else 0,
                "adjusted_pct": 0,
                "reason": "Position size invalid (NaN or non-positive)",
            }

        return {
            "position_size": round(position_size, 2),
            # FIX R17: Use configurable per-contract cost (was hardcoded $500)
            "contracts": max(1, int(position_size / max(1, self._est_contract_cost))),
            "kelly_pct": round(kelly_pct, 4),
            "half_kelly_pct": round(half_kelly, 4),
            "vix_scale": vix_scale,
            "dd_scale": dd_scale,
            "event_modifier": event_modifier,
            "adjusted_pct": round(adjusted_pct, 4),
            "reason": "Sized",
        }

    def _get_drawdown_scale(self, drawdown: float) -> float:
        """Granular position scaling based on current drawdown."""
        if drawdown < 0.05:
            return 1.0
        elif drawdown < 0.12:
            return 0.75
        elif drawdown < 0.18:
            return 0.50
        else:
            return 0.25

    def _get_vix_scale(self, vix: float) -> float:
        """Get position size multiplier based on VIX level.

        Uses sorted tier list of (threshold, scale) tuples.
        Returns the scale for the first tier where vix < threshold.

        FIX R18: Caps at 1.0 — low VIX should NOT increase position size.
        VIX < 15 often precedes mean-reversion spikes; rewarding complacency
        with larger positions is dangerous.
        """
        for threshold, scale in self._vix_tiers:
            if vix < threshold:
                return min(scale, 1.0)  # FIX R18: never scale UP
        # Fallback: return the last (most conservative) scale
        return min(self._vix_tiers[-1][1], 1.0) if self._vix_tiers else 0.4

    def check_portfolio_heat(
        self,
        current_exposure: float,
        portfolio_value: float,
        new_position_size: float,
    ) -> Dict:
        """
        Check if adding a new position would exceed portfolio heat limits.
        """
        current_heat = current_exposure / portfolio_value if portfolio_value > 0 else 0
        new_heat = (current_exposure + new_position_size) / portfolio_value

        max_heat = self.position_limits["portfolio_heat"]

        return {
            "current_heat": round(current_heat, 4),
            "new_heat": round(new_heat, 4),
            "max_heat": max_heat,
            "approved": new_heat <= max_heat,
            "reason": (
                "OK" if new_heat <= max_heat
                else f"Heat {new_heat:.1%} would exceed max {max_heat:.1%}"
            ),
        }
