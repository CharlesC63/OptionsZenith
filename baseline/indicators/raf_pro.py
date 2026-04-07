"""
Ready Aim Fire Pro (RAF Pro) Oscillator — translated from ST_Ready_Aim_Fire_Pro.
Copyright David H. Starr / Managematics LLC (thinkScript). Python translation for OptionsUltra.

Components:
  - K1: StochasticFull(5, 3, EMA) — fast
  - K2: StochasticFull(8, 5, EMA) — medium
  - K3: StochasticFull(17, 5, EMA) — slow
  - TEMA(28) with ATR envelope for trend state (bullish/bearish/neutral)
  - ADX for trend strength signal
  - Fisher Transform on K3 for "Major" trend line
  - Ready/Aim/Fire counter (SC) for sequential signal confirmation

Signals:
  READY (SC=1 or -1): First stochastic crossover — initial alert
  AIM (SC>1 or <-1): Consecutive crossover in same direction — higher conviction
  MAJOR BUY: Fisher transform Major line turns up from below
  MAJOR SELL: Fisher transform Major line turns down from above
  OVERBOUGHT: Major > +1.2
  OVERSOLD: Major < -1.2

Credit spread usage:
  - Sell bear call spread when: Major overbought (>1.2) + Aim Sell + savgstate != 1
  - Sell bull put spread when: Major oversold (<-1.2) + Aim Buy + savgstate != -1
  - Iron condor when: Major between -0.8 and 0.8, no Aim signal, ADX < 20

Usage:
    raf = RAFPro()
    result = raf.evaluate(daily_bars)
"""
import numpy as np
import pandas as pd
from typing import Dict


class RAFPro:

    def __init__(self, pro_length: int = 28, ob_os: float = 1.2):
        self.pro_length = pro_length
        self.ob_os = ob_os

    def evaluate(self, bars: pd.DataFrame) -> Dict:
        """Evaluate RAF Pro signals on daily bars."""
        if len(bars) < max(self.pro_length, 26) + 10:
            return self._empty_result()

        close = bars["close"].values.astype(float)
        high = bars["high"].values.astype(float)
        low = bars["low"].values.astype(float)
        n = len(close)

        # --- Stochastics (normalized to -1..+1) ---
        k1v = self._stochastic_full(high, low, close, 5, 3) / 50.01
        k2v = self._stochastic_full(high, low, close, 8, 5) / 50.01
        k3v = self._stochastic_full(high, low, close, 17, 5) / 50.01

        # --- TEMA + ATR envelope for trend state ---
        tema = self._tema(close, self.pro_length)
        savg = np.roll(tema, self.pro_length // 2)
        savg[:self.pro_length // 2] = tema[:self.pro_length // 2]
        matr = 0.5 * self._atr(high, low, close, 10)

        savgstate = np.zeros(n, dtype=int)
        for i in range(n):
            if low[i] > savg[i] + matr[i]:
                savgstate[i] = 1   # Bullish
            elif high[i] < savg[i] - matr[i]:
                savgstate[i] = -1  # Bearish
            else:
                savgstate[i] = 0   # Neutral

        # --- Ready/Aim counter (SC) ---
        sc = np.zeros(n, dtype=int)
        for i in range(1, n):
            if k2v[i] > 0:
                count_chg = -1 if (k1v[i] <= k2v[i] and k1v[i-1] > k2v[i-1] and k2v[i-1] > 0) else 0
                sc[i] = min(0, sc[i-1]) + count_chg
            else:
                count_chg = 1 if (k1v[i] >= k2v[i] and k1v[i-1] < k2v[i-1] and k2v[i-1] <= 0) else 0
                sc[i] = max(0, sc[i-1]) + count_chg

        # --- Fisher Transform on K3 (Major line) ---
        f3 = np.zeros(n, dtype=float)
        for i in range(1, n):
            k3_clamped = max(-0.999, min(0.999, k3v[i]))
            fisher_val = 0.5 * np.log((1 + k3_clamped) / (1 - k3_clamped))
            f3[i] = 0.5 * (fisher_val + f3[i-1])

        # --- Major Buy/Sell arrows ---
        major_buy = False
        major_sell = False
        if n >= 3:
            sign_curr = np.sign(f3[-1] - f3[-2])
            sign_prev = np.sign(f3[-2] - f3[-3])
            major_buy = sign_curr > sign_prev  # Turning up
            major_sell = sign_curr < sign_prev  # Turning down

        # --- ADX trend strength ---
        adx = self._adx(high, low, close, self.pro_length // 2)

        # --- Current state ---
        current_sc = int(sc[-1])
        current_major = float(f3[-1])
        current_savgstate = int(savgstate[-1])
        current_adx = float(adx[-1]) if len(adx) > 0 else 0

        overbought = current_major > self.ob_os
        oversold = current_major < -self.ob_os

        ready_buy = current_sc == 1
        aim_buy = current_sc > 1
        ready_sell = current_sc == -1
        aim_sell = current_sc < -1

        # --- Credit spread signals ---
        # Sell bear call spread: overbought OR aim_sell + not in strong uptrend
        sell_bear_call = (overbought or aim_sell) and current_savgstate != 1
        # Sell bull put spread: oversold OR aim_buy + not in strong downtrend
        sell_bull_put = (oversold or aim_buy) and current_savgstate != -1
        # Iron condor: neutral zone, no strong trend
        sell_iron_condor = (abs(current_major) < 0.8 and 
                           not aim_buy and not aim_sell and 
                           current_adx < 20)

        return {
            "sc": current_sc,
            "major": round(current_major, 3),
            "major_buy": major_buy,
            "major_sell": major_sell,
            "overbought": overbought,
            "oversold": oversold,
            "ready_buy": ready_buy,
            "aim_buy": aim_buy,
            "ready_sell": ready_sell,
            "aim_sell": aim_sell,
            "savgstate": current_savgstate,  # 1=bullish, -1=bearish, 0=neutral
            "adx": round(current_adx, 1),
            # Credit spread entry signals
            "sell_bear_call": sell_bear_call,
            "sell_bull_put": sell_bull_put,
            "sell_iron_condor": sell_iron_condor,
        }

    def _empty_result(self):
        return {
            "sc": 0, "major": 0.0, "major_buy": False, "major_sell": False,
            "overbought": False, "oversold": False,
            "ready_buy": False, "aim_buy": False,
            "ready_sell": False, "aim_sell": False,
            "savgstate": 0, "adx": 0.0,
            "sell_bear_call": False, "sell_bull_put": False, "sell_iron_condor": False,
        }

    def _stochastic_full(self, high, low, close, k_period, slowing):
        """Stochastic Full %K with EMA slowing, normalized to -100..+100 centered at 0."""
        n = len(close)
        raw_k = np.zeros(n)
        for i in range(k_period - 1, n):
            hh = np.max(high[i - k_period + 1:i + 1])
            ll = np.min(low[i - k_period + 1:i + 1])
            if hh - ll > 0:
                raw_k[i] = ((close[i] - ll) / (hh - ll)) * 100
            else:
                raw_k[i] = 50
        # EMA slowing
        smoothed = self._ema(raw_k, slowing)
        # Center at 0, clamp to -100..+100
        result = np.clip(smoothed - 50, -100, 100)
        return result

    @staticmethod
    def _ema(data, period):
        alpha = 2.0 / (period + 1)
        result = np.empty_like(data, dtype=float)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result

    def _tema(self, data, period):
        """Triple EMA."""
        ema1 = self._ema(data, period)
        ema2 = self._ema(ema1, period)
        ema3 = self._ema(ema2, period)
        return 3 * ema1 - 3 * ema2 + ema3

    def _atr(self, high, low, close, period):
        n = len(close)
        tr = np.zeros(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
        return self._ema(tr, period)

    def _adx(self, high, low, close, period):
        """Simplified ADX."""
        n = len(close)
        if n < period + 1:
            return np.zeros(n)
        
        plus_dm = np.zeros(n)
        minus_dm = np.zeros(n)
        tr = np.zeros(n)
        
        for i in range(1, n):
            up = high[i] - high[i-1]
            down = low[i-1] - low[i]
            plus_dm[i] = up if (up > down and up > 0) else 0
            minus_dm[i] = down if (down > up and down > 0) else 0
            tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
        
        atr = self._ema(tr, period)
        plus_di = 100 * self._ema(plus_dm, period) / np.maximum(atr, 1e-10)
        minus_di = 100 * self._ema(minus_dm, period) / np.maximum(atr, 1e-10)
        
        dx = 100 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-10)
        adx = self._ema(dx, period)
        return adx
