"""
Momentum Continuation Filter — translated from ST_MomentumContinuation.

Buy signal: price touched upper BB within N bars AND volume > 50-bar avg AND MACD histogram >= 0
Sell signal: price touched lower BB within N bars AND volume > 50-bar avg AND MACD histogram <= 0

Usage:
    mc = MomentumContinuation()
    result = mc.evaluate(daily_bars)
    # result = {"buy": True, "sell": False, "conviction": 0.85}
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional


class MomentumContinuation:

    def __init__(self, bb_period: int = 20, bb_std: float = 2.0,
                 vol_period: int = 50, signal_window: int = 5):
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.vol_period = vol_period
        self.signal_window = signal_window

    def evaluate(self, bars: pd.DataFrame) -> Dict:
        """Evaluate momentum continuation signals."""
        if len(bars) < max(self.bb_period, self.vol_period) + self.signal_window:
            return {"buy": False, "sell": False, "conviction": 0.0}

        close = bars["close"].values.astype(float)
        high = bars["high"].values.astype(float)
        low = bars["low"].values.astype(float)
        volume = bars["volume"].values.astype(float) if "volume" in bars.columns else np.ones(len(close))

        # Bollinger Bands (SMA-based, matching TOS)
        sma = self._sma(close, self.bb_period)
        std = self._rolling_std(close, self.bb_period)
        upper_bb = sma + self.bb_std * std
        lower_bb = sma - self.bb_std * std

        # Volume average
        vol_avg = self._sma(volume, self.vol_period)

        # MACD histogram (12/26/9)
        ema12 = self._ema(close, 12)
        ema26 = self._ema(close, 26)
        macd = ema12 - ema26
        signal = self._ema(macd, 9)
        histogram = macd - signal

        # Check signals in the last signal_window bars
        n = len(close)
        window = slice(n - self.signal_window, n)

        # Price touched upper BB within window
        touched_upper = np.any(high[window] >= upper_bb[window])
        # Price touched lower BB within window
        touched_lower = np.any(low[window] <= lower_bb[window])
        # Volume above average (current bar)
        vol_above = volume[-1] > vol_avg[-1] if vol_avg[-1] > 0 else True
        # MACD histogram direction
        hist_positive = histogram[-1] >= 0
        hist_negative = histogram[-1] <= 0

        buy = bool(touched_upper and vol_above and hist_positive)
        sell = bool(touched_lower and vol_above and hist_negative)

        # Conviction: how strong is the signal
        conviction = 0.0
        if buy or sell:
            # Bars since BB touch (closer = higher conviction)
            if buy:
                touches = [i for i in range(n - self.signal_window, n) if high[i] >= upper_bb[i]]
            else:
                touches = [i for i in range(n - self.signal_window, n) if low[i] <= lower_bb[i]]
            recency = 1.0 - (n - 1 - max(touches)) / self.signal_window if touches else 0.5
            vol_strength = min(volume[-1] / vol_avg[-1], 2.0) / 2.0 if vol_avg[-1] > 0 else 0.5
            conviction = (recency + vol_strength) / 2.0

        return {"buy": buy, "sell": sell, "conviction": round(conviction, 3)}

    @staticmethod
    def _sma(data, period):
        result = np.empty_like(data, dtype=float)
        for i in range(len(data)):
            w = data[max(0, i - period + 1):i + 1]
            result[i] = w.mean()
        return result

    @staticmethod
    def _ema(data, period):
        alpha = 2.0 / (period + 1)
        result = np.empty_like(data, dtype=float)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result

    @staticmethod
    def _rolling_std(data, period):
        result = np.empty_like(data, dtype=float)
        for i in range(len(data)):
            w = data[max(0, i - period + 1):i + 1]
            result[i] = np.std(w, ddof=0) if len(w) > 1 else 0.0
        return result
