"""
Weekly Squeeze Prioritization — multi-timeframe squeeze stacking.

Computes squeeze status on weekly bars. When a weekly squeeze is ON or just
FIRED, daily squeeze candidates get a score multiplier.

Weekly squeeze firing + daily squeeze firing = MAXIMUM conviction.
Monthly squeeze + weekly + daily = even higher (2.0x multiplier).

Usage:
    ws = WeeklySqueeze()
    result = ws.evaluate(daily_bars)  # auto-resamples to weekly
    # result = {"weekly_squeeze_on": True, "weekly_squeeze_fired": False,
    #           "monthly_squeeze_on": False, "score_multiplier": 1.5}
"""
import numpy as np
import pandas as pd
from typing import Dict


class WeeklySqueeze:

    def __init__(self, length: int = 21, bb_mult: float = 2.0, kc_mult: float = 1.5):
        self.length = length
        self.bb_mult = bb_mult
        self.kc_mult = kc_mult

    def evaluate(self, daily_bars: pd.DataFrame) -> Dict:
        """Evaluate weekly and monthly squeeze status from daily bars."""
        result = {
            "weekly_squeeze_on": False,
            "weekly_squeeze_fired": False,
            "weekly_momentum_positive": False,
            "monthly_squeeze_on": False,
            "monthly_squeeze_fired": False,
            "score_multiplier": 1.0,
        }

        if len(daily_bars) < 60:
            return result

        # Resample to weekly
        weekly = self._resample(daily_bars, "W")
        if len(weekly) >= self.length + 2:
            w_sq_on, w_sq_fired, w_mom_pos = self._squeeze_status(weekly)
            result["weekly_squeeze_on"] = w_sq_on
            result["weekly_squeeze_fired"] = w_sq_fired
            result["weekly_momentum_positive"] = w_mom_pos

        # Resample to monthly
        monthly = self._resample(daily_bars, "ME")
        if len(monthly) >= self.length + 2:
            m_sq_on, m_sq_fired, _ = self._squeeze_status(monthly)
            result["monthly_squeeze_on"] = m_sq_on
            result["monthly_squeeze_fired"] = m_sq_fired

        # Compute score multiplier
        mult = 1.0
        if result["weekly_squeeze_on"]:
            mult *= 1.3  # Weekly compression = building energy
        if result["weekly_squeeze_fired"]:
            mult *= 1.5  # Weekly breakout = high conviction
        if result["monthly_squeeze_on"]:
            mult *= 1.5  # Monthly compression = massive energy
        if result["monthly_squeeze_fired"]:
            mult *= 2.0  # Monthly breakout = rare, highest conviction
        result["score_multiplier"] = round(mult, 2)

        return result

    def _squeeze_status(self, bars):
        """Returns (squeeze_on, squeeze_just_fired, momentum_positive) for the last bar."""
        close = bars["close"].values.astype(float)
        high = bars["high"].values.astype(float)
        low = bars["low"].values.astype(float)

        # EMA
        ema = self._ema(close, self.length)

        # BB upper
        std = self._rolling_std(close, self.length)
        bb_upper = ema + self.bb_mult * std

        # KC upper (ATR-based)
        tr = np.maximum(high[1:] - low[1:],
                        np.maximum(np.abs(high[1:] - close[:-1]),
                                   np.abs(low[1:] - close[:-1])))
        tr = np.insert(tr, 0, high[0] - low[0])
        atr = self._ema(tr, self.length)
        kc_upper = ema + self.kc_mult * atr

        # Squeeze: BB inside KC
        squeeze_on = bb_upper[-1] < kc_upper[-1]
        squeeze_prev = bb_upper[-2] < kc_upper[-2] if len(bb_upper) >= 2 else False
        squeeze_fired = not squeeze_on and squeeze_prev

        # Momentum (linear regression of close - midline)
        midline = (self._highest(high, self.length) + self._lowest(low, self.length)) / 2
        midline = (midline + ema) / 2
        momentum = close[-1] - midline[-1]
        momentum_positive = momentum > 0

        return squeeze_on, squeeze_fired, momentum_positive

    def _resample(self, daily_bars, freq):
        """Resample daily bars to weekly or monthly."""
        df = daily_bars.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            if "date" in df.columns:
                df.index = pd.to_datetime(df["date"])
            else:
                df.index = pd.to_datetime(df.index)
        
        resampled = df.resample(freq).agg({
            "open": "first", "high": "max", "low": "min", "close": "last"
        }).dropna()
        return resampled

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

    @staticmethod
    def _highest(data, period):
        result = np.empty_like(data, dtype=float)
        for i in range(len(data)):
            result[i] = np.max(data[max(0, i - period + 1):i + 1])
        return result

    @staticmethod
    def _lowest(data, period):
        result = np.empty_like(data, dtype=float)
        for i in range(len(data)):
            result[i] = np.min(data[max(0, i - period + 1):i + 1])
        return result
