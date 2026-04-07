"""
Squeeze Stats Engine — per-ticker historical squeeze analysis.
Translated from ST_SqueezeUltra_Stats (Simpler Trading).

Computes for each ticker:
  - squeeze_count: total number of squeezes that have fired
  - fired_long / fired_short: directional bias
  - avg_squeeze_length: bars in compression before fire
  - avg_post_squeeze_run: bars of momentum continuation after fire
  - avg_post_squeeze_move_pct: average price move % after fire
  - biggest_post_squeeze_move_pct: max historical move
  - avg_rising_hist_cycle / avg_falling_hist_cycle

Three squeeze levels: Low (KC=2.0), Mid (KC=1.5), High (KC=1.0)
BB: 2.0 std dev, EMA-based. Length: 21 (daily).

Usage:
    engine = SqueezeStatsEngine()
    stats = engine.compute(daily_bars)
    # stats["mid"]["avg_post_squeeze_move_pct"] → 3.2%
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class SqueezeStatsEngine:

    def __init__(self, length: int = 21, bb_mult: float = 2.0):
        self.length = length
        self.bb_mult = bb_mult
        self.kc_mults = {"low": 2.0, "mid": 1.5, "high": 1.0}

    def compute(self, bars: pd.DataFrame) -> Dict[str, Dict]:
        """Compute squeeze stats for all three levels (low/mid/high).
        
        Args:
            bars: DataFrame with columns: open, high, low, close. 
                  At least self.length + 10 rows needed.
        
        Returns:
            Dict with keys "low", "mid", "high", each containing stats dict.
        """
        if len(bars) < self.length + 10:
            return {}

        close = bars["close"].values.astype(float)
        high = bars["high"].values.astype(float)
        low = bars["low"].values.astype(float)

        results = {}
        for level, kc_mult in self.kc_mults.items():
            results[level] = self._compute_level(close, high, low, kc_mult)

        return results

    def compute_single(self, bars: pd.DataFrame, level: str = "mid") -> Dict:
        """Compute squeeze stats for a single level."""
        if len(bars) < self.length + 10:
            return {}
        close = bars["close"].values.astype(float)
        high = bars["high"].values.astype(float)
        low = bars["low"].values.astype(float)
        kc_mult = self.kc_mults.get(level, 1.5)
        return self._compute_level(close, high, low, kc_mult)

    def _compute_level(self, close: np.ndarray, high: np.ndarray, 
                       low: np.ndarray, kc_mult: float) -> Dict:
        n = len(close)
        length = self.length

        # EMA
        ema = self._ema(close, length)

        # Bollinger Bands (EMA-based)
        bb_std = self._rolling_std(close, length)
        bb_upper = ema + self.bb_mult * bb_std

        # Keltner Channels (ATR-based)
        tr = np.maximum(high[1:] - low[1:],
                        np.maximum(np.abs(high[1:] - close[:-1]),
                                   np.abs(low[1:] - close[:-1])))
        tr = np.insert(tr, 0, high[0] - low[0])
        atr = self._ema(tr, length)
        kc_upper = ema + kc_mult * atr

        # Squeeze: BB inside KC
        squeeze_on = bb_upper < kc_upper

        # TTM Squeeze momentum (linear regression of close - midline)
        midline = (self._highest(high, length) + self._lowest(low, length)) / 2
        midline = (midline + ema) / 2
        momentum = self._linreg(close - midline, length)

        # Detect squeeze fires
        fired = np.zeros(n, dtype=bool)
        for i in range(1, n):
            fired[i] = not squeeze_on[i] and squeeze_on[i - 1]

        # Fired long vs short
        fired_long = fired & (momentum > 0)
        fired_short = fired & (momentum <= 0)

        # Squeeze length (bars in compression before fire)
        squeeze_lengths = []
        current_len = 0
        for i in range(n):
            if squeeze_on[i]:
                current_len += 1
            else:
                if current_len > 0 and fired[i]:
                    squeeze_lengths.append(current_len)
                current_len = 0

        # Post-squeeze run (bars after fire until momentum reverses)
        post_runs = []
        post_moves = []
        i = 0
        while i < n:
            if fired[i]:
                fire_price = close[i]
                run_len = 0
                # Track momentum direction at fire
                is_long = momentum[i] > 0
                j = i + 1
                while j < n:
                    if is_long and momentum[j] < momentum[j - 1] and momentum[j - 1] >= momentum[max(0, j - 2)]:
                        break  # Rising momentum reversed
                    elif not is_long and momentum[j] > momentum[j - 1] and momentum[j - 1] <= momentum[max(0, j - 2)]:
                        break  # Falling momentum reversed
                    if squeeze_on[j]:
                        break  # New squeeze started
                    run_len += 1
                    j += 1
                post_runs.append(run_len)
                if fire_price > 0:
                    move_pct = abs(close[min(j - 1, n - 1)] - fire_price) / fire_price * 100
                    post_moves.append(move_pct)
                i = j
            else:
                i += 1

        # Momentum cycle lengths
        rising_cycles = []
        falling_cycles = []
        current_rising = 0
        current_falling = 0
        for i in range(1, n):
            if momentum[i] > momentum[i - 1]:
                current_rising += 1
                if current_falling > 0:
                    falling_cycles.append(current_falling)
                    current_falling = 0
            else:
                current_falling += 1
                if current_rising > 0:
                    rising_cycles.append(current_rising)
                    current_rising = 0

        squeeze_count = int(fired.sum())
        return {
            "squeeze_count": squeeze_count,
            "fired_long": int(fired_long.sum()),
            "fired_short": int(fired_short.sum()),
            "long_ratio": float(fired_long.sum() / max(squeeze_count, 1)),
            "avg_squeeze_length": float(np.mean(squeeze_lengths)) if squeeze_lengths else 0.0,
            "avg_post_squeeze_run": float(np.mean(post_runs)) if post_runs else 0.0,
            "avg_post_squeeze_move_pct": float(np.mean(post_moves)) if post_moves else 0.0,
            "biggest_post_squeeze_move_pct": float(np.max(post_moves)) if post_moves else 0.0,
            "avg_rising_cycle": float(np.mean(rising_cycles)) if rising_cycles else 0.0,
            "avg_falling_cycle": float(np.mean(falling_cycles)) if falling_cycles else 0.0,
        }

    # --- Helpers ---

    @staticmethod
    def _ema(data: np.ndarray, period: int) -> np.ndarray:
        alpha = 2.0 / (period + 1)
        result = np.empty_like(data, dtype=float)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result

    @staticmethod
    def _rolling_std(data: np.ndarray, period: int) -> np.ndarray:
        result = np.empty_like(data, dtype=float)
        for i in range(len(data)):
            window = data[max(0, i - period + 1):i + 1]
            result[i] = np.std(window, ddof=0) if len(window) > 1 else 0.0
        return result

    @staticmethod
    def _highest(data: np.ndarray, period: int) -> np.ndarray:
        result = np.empty_like(data, dtype=float)
        for i in range(len(data)):
            result[i] = np.max(data[max(0, i - period + 1):i + 1])
        return result

    @staticmethod
    def _lowest(data: np.ndarray, period: int) -> np.ndarray:
        result = np.empty_like(data, dtype=float)
        for i in range(len(data)):
            result[i] = np.min(data[max(0, i - period + 1):i + 1])
        return result

    @staticmethod
    def _linreg(data: np.ndarray, period: int) -> np.ndarray:
        """Linear regression value (last point of best-fit line over window)."""
        result = np.empty_like(data, dtype=float)
        x = np.arange(period)
        x_mean = x.mean()
        x_var = ((x - x_mean) ** 2).sum()
        for i in range(len(data)):
            window = data[max(0, i - period + 1):i + 1]
            if len(window) < period:
                result[i] = window[-1] if len(window) > 0 else 0
            else:
                y_mean = window.mean()
                slope = ((x - x_mean) * (window - y_mean)).sum() / max(x_var, 1e-10)
                result[i] = y_mean + slope * (period - 1 - x_mean)
        return result
