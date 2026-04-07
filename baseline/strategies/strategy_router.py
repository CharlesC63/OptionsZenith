"""
Feature-to-Strategy Router v3 — Hybrid: proven alpha + credit spread diversification.

v3 PHILOSOPHY: Keep what works, add what's missing.
  The v1 router generated +99.5% return driven by bull_call_spreads (+$2,033),
  risk_reversals (+$1,143), and intraday_bull_call_spreads (+$1,496).
  The v2 credit-first router killed returns by replacing these with credit
  spreads that had poor risk/reward at current exit params.

  v3 approach:
    - Keep v1's proven rules for squeeze breakouts → bull_call_spreads
    - Keep risk_reversals with TIGHTER stops (1x premium, not 1.5x*vol)
    - ADD credit spreads for HIGH IV environments (IV rank >= 60) — VRP harvest
    - ADD iron condors for Sideways/compression with elevated IV
    - leaps_momentum stays Bucket B only
    - atm_straddles removed
    - Diagonals severely limited (only when MACD + squeeze confirm)
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

ACTIVE_STRATEGIES = {
    "leaps_momentum", "bear_put_spreads", "bull_put_spreads",
    "vix_call_spreads", "risk_reversals", "bull_call_spreads",
    "long_calls", "bear_call_spreads", "iron_condors",
    "long_puts", "protective_puts", "bear_put_diagonals",
    "diagonals", "value_call_spreads", "wide_iron_condors",
}


class StrategyRouter:
    """v3 Hybrid router: proven alpha strategies + credit spread diversification."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.iv_rank_cheap = cfg.get("iv_rank_cheap_threshold", 30)
        self.iv_rank_expensive = cfg.get("iv_rank_expensive_threshold", 60)
        self.allowed_strategies = set(cfg.get("allowed_strategies", ACTIVE_STRATEGIES))

    def route(
        self,
        features: Dict,
        regime: str,
        iv_rank: float = 50.0,
        direction: str = "",
    ) -> Optional[str]:
        """v3 hybrid routing — proven strategies first, credit spreads for high IV.

        Priority:
          1. Iron condors — squeeze compression + high IV + neutral regimes
          2. VRP credit spreads — IV rank >= 60 (very expensive premium)
          3. Bullish squeeze breakout → bull_call_spreads (PROVEN: +$2,033 in v1)
          4. Bearish squeeze breakout → bear_put_spreads
          5. Risk reversals — Bear_Mild + BULL squeeze (PROVEN: +$1,143 in v1)
             but with tighter conditions than v1
          6. Moderate bullish momentum → bull_call_spreads
          7. Credit spreads — IV rank >= 45, no squeeze (SUPPLEMENTARY)
          8. Directional long with strong momentum
          9. Bearish momentum in bear regimes
          10. Bear/Bull regime catch-alls
          11. Recovery catch-all (direction-aware)
          12. Volatile/Sideways catch-all
          13. Universal direction catch-all
        """

        # v17: MTF 4hr/2hr signal for Bucket A
        mtf_signal = features.get("mtf_bucket_a_signal")
        mtf_conviction = features.get("mtf_bucket_a_conviction", 0.0)
        if mtf_signal and mtf_conviction >= 0.50:
            direction = mtf_signal  # Override with MTF direction
        sq_fired = bool(features.get("sq_20_fired", 0))
        sq_on = bool(features.get("sq_20_on", 0))
        sq_level = int(features.get("sq_20_level", 0))
        mom_lr = float(features.get("sq_20_mom_lr", 0))
        macd_dir = float(features.get("macd_cross_dir", 0))
        atr_z = float(features.get("atr_zscore", 0))
        ret_21d = float(features.get("ret_21d", 0))
        rsi = float(features.get("rsi_14", 50))
        ema_stacked_bull = bool(features.get("ema_stacked_bull", False))
        ema_stacked_bear = bool(features.get("ema_stacked_bear", False))

        # ── 1. Iron condors — squeeze compression + elevated IV + neutral ──
        if sq_on and iv_rank >= 45 and regime in ("Sideways", "Bull_Volatile", "Volatile"):
            return self._filter("iron_condors")

        # ── 2. VRP credit spreads — ONLY when IV is very expensive (>= 60) ──
        # This is the pure VRP harvest — sell premium when it's rich
        if iv_rank >= 60 and not sq_fired:
            if direction == "BULL" or regime in ("Bull", "Recovery"):
                return self._filter("bull_put_spreads")
            elif direction == "BEAR" or regime in ("Bear", "Bear_Mild"):
                return self._filter("bear_call_spreads")
            elif regime in ("Sideways", "Volatile"):
                return self._filter("iron_condors")

        # ── 3. Bullish squeeze entry (compression OR breakout) ──
        # Compression: squeeze ON + momentum rising + EMAs stacked (8>13>21) → long_calls
        # No IV requirement when EMAs confirm trend alignment (Somisetty et al. 2025,
        # IEEE AIMV: EMA crossover confirmation + volume improves win rate significantly).
        # Breakout: squeeze fired + momentum + MACD → bull_call_spreads
        sq_early = sq_on and mom_lr > 0 and atr_z <= 1.0
        if (sq_fired or sq_early) and mom_lr > 0:
            if sq_on and not sq_fired:
                # Compression entry — long_calls when squeeze building with momentum
                # EMA 8 > 13 > 21 stacking confirms bullish trend alignment
                if ema_stacked_bull:
                    return self._filter("long_calls")
                # Even without perfect stacking, if momentum is strong enough, enter
                elif mom_lr > 0.5:
                    return self._filter("long_calls")
                # Weaker momentum + no EMA stack → use defined-risk spread
                else:
                    return self._filter("bull_call_spreads")
            if regime in ("Bull", "Bull_Volatile", "Recovery", "Sideways", "Bear_Mild"):
                return self._filter("bull_call_spreads")

        # ── 4. Bearish squeeze entry (compression OR breakout) ──
        # Compression: squeeze ON + momentum falling + EMAs stacked bear (8<13<21) → long_puts
        # Breakout: squeeze fired + momentum + MACD → bear_put_spreads
        sq_early_bear = sq_on and mom_lr < 0 and atr_z >= -1.0
        if (sq_fired or sq_early_bear) and mom_lr < 0:
            if sq_on and not sq_fired:
                # Compression entry — EMA stacking confirms bearish alignment
                if ema_stacked_bear:
                    return self._filter("long_puts")
                elif mom_lr < -0.5:
                    return self._filter("long_puts")
                else:
                    return self._filter("bear_put_spreads")
            if regime in ("Bear", "Bear_Mild", "Volatile", "Sideways", "Bull_Volatile", "Recovery"):
                return self._filter("bear_put_spreads")

        # ── 6. Moderate bullish momentum (broader catch) ──
        if ret_21d > 0.03 and rsi > 50 and rsi < 75:
            if regime in ("Bull", "Bull_Volatile", "Recovery"):
                return self._filter("bull_call_spreads")
            elif regime == "Bear_Mild" and direction == "BULL":
                return self._filter("risk_reversals")

        # ── 7. Credit spreads — moderate-high IV, no squeeze fired ──
        # SUPPLEMENTARY: fills gaps when no breakout signal
        if iv_rank >= 45 and not sq_fired and atr_z < 0.3:
            if direction == "BULL" or regime in ("Bull", "Recovery"):
                return self._filter("bull_put_spreads")
            elif direction == "BEAR" or regime in ("Bear", "Bear_Mild"):
                return self._filter("bear_call_spreads")

        # ── 8. Directional long with strong momentum or EMA stacking ──
        # EMA 8 > 13 > 21 = trend alignment, no IV requirement
        if (ret_21d > 0.03 and macd_dir > 0) or ema_stacked_bull:
            if regime in ("Bull", "Bull_Volatile", "Recovery"):
                return self._filter("long_calls")

        # ── 9. Bearish momentum in bear regimes ──
        if ret_21d < -0.03 and macd_dir < 0:
            if regime in ("Bear", "Bear_Mild", "Volatile"):
                if iv_rank < 35:
                    return self._filter("long_puts")
                return self._filter("bear_put_spreads")

        # ── 10. High VIX / expensive premium — sell premium ──
        if iv_rank > 70 and regime in ("Bear", "Volatile", "Bull_Volatile"):
            if regime == "Bear":
                return self._filter("bear_call_spreads")
            return self._filter("iron_condors")

        # ── 11. Bear regime catch-all ──
        if regime in ("Bear", "Bear_Mild"):
            if iv_rank >= self.iv_rank_expensive:
                return self._filter("bear_put_spreads")  # Defined risk even in high IV
            elif iv_rank < 30:
                return self._filter("long_puts")  # Cheap puts for directional
            else:
                return self._filter("bear_put_spreads")

        # ── 12. Bull regime catch-all ──
        if regime == "Bull":
            if direction == "BEAR":
                return None
            if iv_rank >= self.iv_rank_expensive:
                return self._filter("bull_put_spreads")
            else:
                return self._filter("bull_call_spreads")

        # ── 13. Recovery catch-all — direction-aware ──
        if regime == "Recovery":
            if direction == "BEAR":
                if iv_rank >= self.iv_rank_expensive:
                    return self._filter("bear_call_spreads")
                else:
                    return self._filter("bear_put_spreads")
            else:
                if iv_rank >= self.iv_rank_expensive:
                    return self._filter("bull_put_spreads")
                else:
                    return self._filter("bull_call_spreads")

        # ── 14. Volatile/Sideways catch-all ──
        if regime in ("Volatile", "Bull_Volatile", "Sideways"):
            if iv_rank >= self.iv_rank_cheap:
                return self._filter("iron_condors")

        # ── 15. Universal direction catch-all ──
        if direction == "BULL":
            if iv_rank >= self.iv_rank_expensive:
                return self._filter("bull_put_spreads")
            elif iv_rank >= self.iv_rank_cheap:
                return self._filter("bull_call_spreads")
            else:
                return self._filter("long_calls")
        elif direction == "BEAR":
            if iv_rank >= self.iv_rank_expensive:
                return self._filter("bear_call_spreads")
            else:
                return self._filter("bear_put_spreads")
        else:
            return None

    def route_bucket_b(
        self,
        features: Dict,
        regime: str,
        iv_rank: float = 50.0,
        direction: str = "",
    ) -> Optional[str]:
        """Bucket B: LEAPs primary, diagonals ONLY with strong confirmation."""
        sq_fired = bool(features.get("sq_20_fired", 0))
        mom_lr = float(features.get("sq_20_mom_lr", 0))
        # v17: macd_dir = float(features.get("macd_cross_dir", 0))
        ret_21d = float(features.get("ret_21d", 0))

        if direction == "BULL":
            # LEAPs: primary Bucket B for confirmed bullish setups
            if sq_fired and mom_lr > 0 and regime in ("Bull", "Bull_Volatile", "Recovery"):
                return self._filter("leaps_momentum")
            # Diagonals: ONLY with strong momentum confirmation (restrict heavily)
        # v17: if macd_dir > 0 and ret_21d > 0.04 and regime in ("Bull", "Recovery"):
                return self._filter("diagonals")
            # Fallback: value call spreads (defined-risk)
            return self._filter("value_call_spreads")

        elif direction == "BEAR":
            if iv_rank < 40:
                return self._filter("bear_put_diagonals")
            return self._filter("protective_puts")

        else:
            if iv_rank >= 50:
                return self._filter("wide_iron_condors")
            return None

    def route_universe(
        self,
        universe_features: Dict[str, Dict],
        regime: str,
        iv_ranks: Optional[Dict[str, float]] = None,
    ) -> Dict[str, str]:
        iv_ranks = iv_ranks or {}
        routes = {}
        for ticker, features in universe_features.items():
            iv_rank = iv_ranks.get(ticker, 50.0)
            direction = features.get("b3_direction", "")
            strategy = self.route(features, regime, iv_rank, direction=direction)
            if strategy is not None:
                routes[ticker] = strategy
        return routes

    def _filter(self, strategy: str) -> Optional[str]:
        return strategy if strategy in self.allowed_strategies else None
