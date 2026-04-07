#!/usr/bin/env python3
"""
bktst-v2.0 Validated Entry Filter

The ONLY entry conditions that survived 7-stage validation:
  1. EMA(8) > EMA(13) > EMA(21) — bullish EMA stacking
  2. B3 Score >= 10

Everything else was KILLED:
  - Squeeze fire (Stage 1: no better than random)
  - Regime gating (Stage 3: made results worse)
  - Bear signals (Stage 4: bear strategies unprofitable)
"""
import logging
logger = logging.getLogger(__name__)


def is_valid_v2_entry(b3_data: dict, squeeze_data: dict = None) -> dict:
    """
    Check if a ticker qualifies for entry under v2.0 validated rules.
    
    Args:
        b3_data: dict from B3ScoreCalculator.get_score()
        squeeze_data: dict from SqueezeUltra.get_signal() (optional, used for EMA)
    
    Returns:
        dict with: qualifies (bool), reason (str), b3_score (int), strategy (str)
    """
    if b3_data is None:
        return {"qualifies": False, "reason": "no_b3_data"}
    
    b3_score = b3_data.get("b3_score", 0)
    
    # Check 1: B3 >= 10
    if b3_score < 10:
        return {"qualifies": False, "reason": f"b3_score={b3_score}<10"}
    
    # Check 2: EMA stacking (8 > 13 > 21)
    # Try squeeze_data first (has ultra_ema8/13/21)
    if squeeze_data:
        ema8 = squeeze_data.get("ultra_ema8", 0)
        ema13 = squeeze_data.get("ultra_ema13", 0)
        ema21 = squeeze_data.get("ultra_ema21", 0)
    else:
        # Fallback to b3_data EMAs
        ema8 = b3_data.get("ema8", 0)
        ema13 = b3_data.get("ema13", b3_data.get("ema21", 0))  # B3 may not have ema13
        ema21 = b3_data.get("ema21", 0)
    
    if not (ema8 > ema13 > ema21 > 0):
        return {"qualifies": False, "reason": f"ema_not_stacked({ema8:.2f}>{ema13:.2f}>{ema21:.2f})"}
    
    # QUALIFIES — determine strategy
    # Alternate between BCS and BPS (caller should track rotation)
    return {
        "qualifies": True,
        "reason": "ema_stacked+b3>=10",
        "b3_score": b3_score,
        "ema_stacked": True,
        "suggested_strategies": ["bull_call_spreads", "bull_put_spreads"],
    }
