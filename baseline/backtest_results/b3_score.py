"""
B3 Score Calculator — 15-Factor Trend Confluence Scoring

Translated from ThinkOrSwim ThinkScript B3 Scanner.

B3 Score = BullScore - BearScore (range: ~-15 to ~+15, group-weighted)
A+ Bull Setup = B3Score >= threshold AND squeeze active
A+ Bear Setup = B3Score <= -threshold AND squeeze active

FIX H-3: Factor group weighting applied to reduce collinearity.
7 MA-ordering factors (Bull/Bear 5,9-14) are heavily correlated; they now
share a 25% group weight instead of getting 47% (7/15) under equal weighting.

Uses only OHLCV data — fully self-contained, no external data dependencies.
"""

import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class B3Result:
    """B3 Score analysis for one ticker on one date."""
    ticker: str
    b3_score: int           # -15 to +15
    bull_score: int         # 0 to 15
    bear_score: int         # 0 to 15
    squeeze: bool           # BB inside KC
    aplus_bull: bool        # squeeze AND b3 >= threshold
    aplus_bear: bool        # squeeze AND b3 <= -threshold
    atrs_from_ema21: float  # proximity to EMA21 in ATR units
    adx: float              # trend strength
    atr_trail: float        # modified ATR trailing stop level
    atr_state: int          # +1 = long, -1 = short
    close: float
    ema21: float
    momentum: float         # MACD histogram value
    volume_ratio: float     # current volume / 20d avg
    sector: str
    is_hardcoded: bool


class B3ScoreCalculator:
    """
    Computes B3 Score for all tickers at backtest init (vectorized).

    15 Bull/Bear factors measuring trend alignment across multiple
    timeframes: EMAs (5/8/21/34), SMAs (50/200), MACD (24/52/9),
    modified ATR trailing stop, and squeeze detection.

    Pre-computes all indicators once per ticker over the full date range,
    then provides O(1) lookups per ticker per date.
    """

    def __init__(self, config: dict = None):
        cfg = config or {}

        # MACD parameters (non-standard: 24/52/9 EMA, matching ToS)
        self.macd_fast = cfg.get("macd_fast", 24)
        self.macd_slow = cfg.get("macd_slow", 52)
        self.macd_signal = cfg.get("macd_signal", 9)

        # Squeeze: BB(20, 2.0) inside KC(20, 1.5) — FIX M-5: TTM Squeeze standard
        self.bb_length = cfg.get("bb_length", 20)
        self.bb_mult = cfg.get("bb_mult", 2.0)
        self.kc_length = cfg.get("kc_length", 20)
        self.kc_mult = cfg.get("kc_mult", 1.5)  # FIX M-5: Standardized to match Carter TTM Squeeze spec (was 1.75)

        # ATR Trailing Stop
        self.atr_period = cfg.get("atr_period", 9)
        self.atr_factor = cfg.get("atr_factor", 2.4)

        # B3 thresholds
        self.bull_threshold = cfg.get("bull_threshold", 10)
        self.bear_threshold = cfg.get("bear_threshold", -10)

        # Pre-computed scores: {ticker: DataFrame with B3 columns}
        self._cache: Dict[str, pd.DataFrame] = {}

    def precompute(
        self,
        all_ohlcv: Dict[str, pd.DataFrame],
        metadata: Optional[pd.DataFrame] = None,
    ) -> None:
        """
        Pre-compute B3 scores for all tickers over their full history.

        Called once at backtest start. Each ticker's DataFrame gets new
        columns: B3Score, BullScore, BearScore, APLUS_BULL, APLUS_BEAR,
        ATRs_from_EMA21, ADX, ATR_trail, ATR_state, EMA21, etc.
        """
        total = len(all_ohlcv)
        computed = 0
        for ticker, ohlcv in all_ohlcv.items():
            if ohlcv is None or ohlcv.empty:
                continue
            # FIX M-4: SURVIVORSHIP BIAS WARNING
            # Skipping tickers with <200 bars excludes recently listed AND delisted stocks.
            # For backtesting, use a point-in-time universe. For live trading, this is acceptable.
            if len(ohlcv) < 200:  # Need 200 bars for SMA200
                logger.debug("Skipping %s: only %d bars (survivorship bias risk in backtest)", ticker, len(ohlcv))
                continue
            try:
                df = self._compute_b3_score(ohlcv.copy())
                self._cache[ticker] = df
                computed += 1
            except Exception as e:
                logger.debug(f"B3 precompute failed for {ticker}: {e}")
        logger.info(f"B3 Score pre-computed for {computed}/{total} tickers")

    def get_score(self, ticker: str, date: str) -> Optional[dict]:
        """
        Get pre-computed B3 data for a ticker on a specific date.

        Returns dict with all B3 fields, or None if not available.
        """
        df = self._cache.get(ticker)
        if df is None:
            return None

        dt = pd.Timestamp(date)
        # Defensive: strip tz if present (should already be tz-naive from cache)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
            self._cache[ticker] = df  # Update cache so this only happens once
        # Find the row for this date (or the most recent before it)
        mask = df.index <= dt
        if not mask.any():
            return None
        row = df.loc[mask].iloc[-1]

        if pd.isna(row.get("B3Score")):
            return None

        return {
            "b3_score": int(row["B3Score"]),
            "bull_score": int(row["BullScore"]),
            "bear_score": int(row["BearScore"]),
            "squeeze": bool(row["squeeze"]),
            "aplus_bull": bool(row["APLUS_BULL"]),
            "aplus_bear": bool(row["APLUS_BEAR"]),
            "atrs_from_ema21": float(row["ATRs_from_EMA21"]) if not pd.isna(row["ATRs_from_EMA21"]) else 99.0,
            "adx": float(row["ADX"]) if not pd.isna(row["ADX"]) else 15.0,
            "atr_trail": float(row["ATR_trail"]),
            "atr_state": int(row["ATR_state"]),
            "close": float(row["close"]),
            "ema21": float(row["EMA21"]),
            "ema5": float(row["EMA5"]),
            "ema8": float(row["EMA8"]),
            "momentum": float(row["MACD_histogram"]) if not pd.isna(row["MACD_histogram"]) else 0.0,
            "volume_ratio": float(row["volume_ratio"]) if not pd.isna(row.get("volume_ratio")) else 1.0,
            "sma200_pct": float(row["SMA200_pct"]) if not pd.isna(row.get("SMA200_pct")) else 0.0,
            # v3 setup fields
            "v3_setup": bool(row.get("V3_SETUP", False)),
            "ema_stacked": bool(row.get("ema_stacked", False)),
            "squeeze_dot_count": int(row.get("squeeze_dot_count", 0)),
            "squeeze_momentum": float(row.get("squeeze_momentum", 0.0)),
            "sq_mom_up_2d": bool(row.get("sq_mom_up_2d", False)),
            "sq_mom_down_2d": bool(row.get("sq_mom_down_2d", False)),
            "macd_increasing": bool(row.get("macd_increasing", False)),
        }

    # ------------------------------------------------------------------
    # Core computation (vectorized over full DataFrame)
    # ------------------------------------------------------------------

    def _compute_b3_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute the full B3 Score for all rows in a DataFrame."""
        # Normalize column names
        col_map = {}
        for c in df.columns:
            col_map[c] = c.lower() if isinstance(c, str) else c
        df.columns = [col_map.get(c, c) for c in df.columns]

        # Handle multi-level columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]

        df = self._compute_all_mas(df)
        df = self._compute_modified_atr_trailing_stop(df)
        df = self._compute_squeeze(df)
        df = self._compute_adx(df)
        df = self._compute_volume_ratio(df)

        # ── 15 Bull Factors ──
        df["Bull1"] = (df["MACD_histogram"] > 0).astype(int)
        df["Bull2"] = (df["SMA50"] > df["SMA50"].shift(1)).astype(int)
        df["Bull3"] = (df["EMA21"] > df["EMA21"].shift(1)).astype(int)
        df["Bull4"] = (df["SMA200"] > df["SMA200"].shift(1)).astype(int)
        df["Bull5"] = (
            (df["EMA5"] > df["EMA8"])
            & (df["EMA8"] > df["EMA21"])
            & (df["EMA21"] > df["EMA34"])
            & (df["EMA21"] > df["SMA50"])
        ).astype(int)
        df["Bull6"] = (df["close"] > df["EMA21"]).astype(int)
        df["Bull7"] = (df["close"] > df["SMA50"]).astype(int)
        df["Bull8"] = (df["close"] > df["SMA200"]).astype(int)
        df["Bull9"] = (df["EMA8"] > df["EMA21"]).astype(int)
        df["Bull10"] = (df["EMA8"] > df["SMA50"]).astype(int)
        df["Bull11"] = (df["EMA8"] > df["SMA200"]).astype(int)
        df["Bull12"] = (df["EMA21"] > df["SMA50"]).astype(int)
        df["Bull13"] = (df["EMA21"] > df["SMA200"]).astype(int)
        df["Bull14"] = (df["SMA50"] > df["SMA200"]).astype(int)  # Golden Cross
        df["Bull15"] = (df["close"] > df["ATR_trail"]).astype(int)

        # FIX H-3: Factor group weighting to address collinearity.
        # 15 factors were equally weighted, but 7 test MA ordering variants
        # (Bull 5,9,10,11,12,13,14), overweighting trend. Group weights:
        #   momentum (1,15):       0.25 total → 0.125 each  (2 factors)
        #   ma_slope (2,3,4):      0.20 total → 0.0667 each (3 factors)
        #   price_vs_ma (6,7,8):   0.20 total → 0.0667 each (3 factors)
        #   ma_ordering (5,9-14):  0.25 total → 0.0357 each (7 factors)
        #   atr_trend (15 alias):  already in momentum
        # Rescaled so max BullScore ≈ 15 for backward compatibility.
        _BULL_WEIGHTS = {
            1: 1.875,   # momentum: MACD histogram
            2: 1.000,   # ma_slope: SMA50 rising
            3: 1.000,   # ma_slope: EMA21 rising
            4: 1.000,   # ma_slope: SMA200 rising
            5: 0.536,   # ma_ordering: full EMA stack (collinear cluster)
            6: 1.000,   # price_vs_ma: close > EMA21
            7: 1.000,   # price_vs_ma: close > SMA50
            8: 1.000,   # price_vs_ma: close > SMA200
            9: 0.536,   # ma_ordering: EMA8 > EMA21 (collinear with 5)
            10: 0.536,  # ma_ordering: EMA8 > SMA50 (collinear with 5)
            11: 0.536,  # ma_ordering: EMA8 > SMA200 (collinear with 5)
            12: 0.536,  # ma_ordering: EMA21 > SMA50 (collinear with 5)
            13: 0.536,  # ma_ordering: EMA21 > SMA200 (collinear with 5)
            14: 0.536,  # ma_ordering: Golden Cross (collinear with 5)
            15: 1.875,  # momentum: close > ATR trailing stop
        }
        df["BullScore"] = sum(
            df[f"Bull{i}"] * _BULL_WEIGHTS[i] for i in range(1, 16)
        )

        # ── 15 Bear Factors (fixed: Bear10 = EMA8 < SMA50, not duplicate) ──
        df["Bear1"] = (df["MACD_histogram"] < 0).astype(int)
        df["Bear2"] = (df["SMA50"] < df["SMA50"].shift(1)).astype(int)
        df["Bear3"] = (df["EMA21"] < df["EMA21"].shift(1)).astype(int)
        df["Bear4"] = (df["SMA200"] < df["SMA200"].shift(1)).astype(int)
        df["Bear5"] = (
            (df["EMA5"] < df["EMA8"])
            & (df["EMA8"] < df["EMA21"])
            & (df["EMA21"] < df["EMA34"])
            & (df["EMA21"] < df["SMA50"])
        ).astype(int)
        df["Bear6"] = (df["close"] < df["EMA21"]).astype(int)
        df["Bear7"] = (df["close"] < df["SMA50"]).astype(int)
        df["Bear8"] = (df["close"] < df["SMA200"]).astype(int)
        df["Bear9"] = (df["EMA8"] < df["EMA21"]).astype(int)
        df["Bear10"] = (df["EMA8"] < df["SMA50"]).astype(int)  # Fixed: mirrors Bull10
        df["Bear11"] = (df["EMA8"] < df["SMA200"]).astype(int)
        df["Bear12"] = (df["EMA21"] < df["SMA50"]).astype(int)
        df["Bear13"] = (df["EMA21"] < df["SMA200"]).astype(int)
        df["Bear14"] = (df["SMA50"] < df["SMA200"]).astype(int)  # Death Cross
        df["Bear15"] = (df["close"] < df["ATR_trail"]).astype(int)

        # FIX H-3: Apply same group weights to bear factors
        df["BearScore"] = sum(
            df[f"Bear{i}"] * _BULL_WEIGHTS[i] for i in range(1, 16)
        )

        # ── B3 Score ──
        df["B3Score"] = df["BullScore"] - df["BearScore"]

        # ── A+ Setups ──
        df["APLUS_BULL"] = df["squeeze"] & (df["B3Score"] >= self.bull_threshold)
        df["APLUS_BEAR"] = df["squeeze"] & (df["B3Score"] <= self.bear_threshold)

        # ── v3 Setup Criteria (pre-computed for O(1) lookup) ──
        # Stacked EMAs: EMA8 > EMA21 > EMA34
        df["ema_stacked"] = (
            (df["EMA8"] > df["EMA21"]) & (df["EMA21"] > df["EMA34"])
        )

        # Squeeze momentum increasing 2+ consecutive days
        sq_mom = df["squeeze_momentum"]
        df["sq_mom_up_1d"] = sq_mom > sq_mom.shift(1)
        df["sq_mom_up_2d"] = df["sq_mom_up_1d"] & (sq_mom.shift(1) > sq_mom.shift(2))

        # Squeeze momentum declining 2+ consecutive days (for exit)
        df["sq_mom_down_1d"] = sq_mom < sq_mom.shift(1)
        df["sq_mom_down_2d"] = df["sq_mom_down_1d"] & (sq_mom.shift(1) < sq_mom.shift(2))

        # MACD histogram increasing
        df["macd_increasing"] = df["MACD_histogram"] > df["MACD_histogram"].shift(1)

        # v3 A+ Setup: stacked EMAs + 5 dots + momentum↑ 2d + MACD↑
        df["V3_SETUP"] = (
            df["ema_stacked"]
            & (df["squeeze_dot_count"] >= 5)
            & df["sq_mom_up_2d"]
            & df["macd_increasing"]
        )

        # ── ATRs from EMA21 (entry proximity measure) ──
        tr = pd.DataFrame({
            "hl": df["high"] - df["low"],
            "hc": (df["high"] - df["close"].shift(1)).abs(),
            "lc": (df["low"] - df["close"].shift(1)).abs(),
        }).max(axis=1)
        atr_14 = tr.rolling(14).mean()
        df["ATRs_from_EMA21"] = (df["close"] - df["EMA21"]) / atr_14.replace(0, np.nan)

        # ── Price distance from SMA200 (%) ──
        df["SMA200_pct"] = (df["close"] - df["SMA200"]) / df["SMA200"].replace(0, np.nan) * 100

        return df

    # ------------------------------------------------------------------
    # Moving averages
    # ------------------------------------------------------------------

    def _compute_all_mas(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all EMAs and SMAs needed for B3 Score."""
        df["EMA5"] = df["close"].ewm(span=5, adjust=False).mean()
        df["EMA8"] = df["close"].ewm(span=8, adjust=False).mean()
        df["EMA21"] = df["close"].ewm(span=21, adjust=False).mean()
        df["EMA34"] = df["close"].ewm(span=34, adjust=False).mean()
        df["SMA50"] = df["close"].rolling(50).mean()
        df["SMA200"] = df["close"].rolling(200).mean()

        # MACD (24/52/9 EMA — non-standard, matching ToS)
        ema_fast = df["close"].ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=self.macd_slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.macd_signal, adjust=False).mean()
        df["MACD_histogram"] = macd_line - signal_line

        return df

    # ------------------------------------------------------------------
    # Modified ATR Trailing Stop (ToS translation)
    # ------------------------------------------------------------------

    def _compute_modified_atr_trailing_stop(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Modified ATR Trailing Stop from ThinkOrSwim.
        Uses modified true range: Min(H-L, 1.5*Avg(H-L, period))
        with gap-adjusted HRef/LRef.
        """
        high = df["high"].values
        low = df["low"].values
        close = df["close"].values
        n = len(df)

        avg_hl = pd.Series(high - low).rolling(self.atr_period).mean().values

        true_range = np.zeros(n)
        for i in range(1, n):
            hl = high[i] - low[i]
            avg = avg_hl[i] if not np.isnan(avg_hl[i]) else hl
            hilo = min(hl, 1.5 * avg)

            # Gap-adjusted high reference
            if low[i] <= high[i - 1]:
                href = high[i] - close[i - 1]
            else:
                href = (high[i] - close[i - 1]) - 0.5 * (low[i] - high[i - 1])

            # Gap-adjusted low reference
            if high[i] >= low[i - 1]:
                lref = close[i - 1] - low[i]
            else:
                lref = (close[i - 1] - low[i]) - 0.5 * (low[i - 1] - high[i])

            true_range[i] = max(hilo, max(href, lref))

        # EMA of modified true range
        tr_series = pd.Series(true_range)
        atr_ema = tr_series.ewm(span=self.atr_period, adjust=False).mean().values
        loss = self.atr_factor * atr_ema

        # Trailing stop state machine
        trail = np.zeros(n)
        state = np.zeros(n)  # 1=long, -1=short

        state[0] = 1
        trail[0] = close[0] - loss[0]

        for i in range(1, n):
            if state[i - 1] == 1:  # Long state
                if close[i] > trail[i - 1]:
                    state[i] = 1
                    trail[i] = max(trail[i - 1], close[i] - loss[i])
                else:
                    state[i] = -1
                    trail[i] = close[i] + loss[i]
            else:  # Short state
                if close[i] < trail[i - 1]:
                    state[i] = -1
                    trail[i] = min(trail[i - 1], close[i] + loss[i])
                else:
                    state[i] = 1
                    trail[i] = close[i] - loss[i]

        df["ATR_trail"] = trail
        df["ATR_state"] = state.astype(int)
        return df

    # ------------------------------------------------------------------
    # Squeeze detection
    # ------------------------------------------------------------------

    def _compute_squeeze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        B3 Squeeze: BB(20, 2.0) inside KC(20, 1.5).
        Squeeze = True when BB upper < KC upper.
        """
        sma = df["close"].rolling(self.bb_length).mean()
        std = df["close"].rolling(self.bb_length).std()
        bb_upper = sma + self.bb_mult * std

        tr = pd.DataFrame({
            "hl": df["high"] - df["low"],
            "hc": (df["high"] - df["close"].shift(1)).abs(),
            "lc": (df["low"] - df["close"].shift(1)).abs(),
        }).max(axis=1)
        atr = tr.rolling(self.kc_length).mean()
        kc_mid = df["close"].rolling(self.kc_length).mean()
        kc_upper = kc_mid + self.kc_mult * atr

        df["squeeze"] = bb_upper < kc_upper

        # v3: Squeeze momentum (close - KC midline)
        df["squeeze_momentum"] = df["close"] - kc_mid

        # v3: Consecutive squeeze dot count (vectorized)
        squeeze_vals = df["squeeze"].values
        dot_counts = np.zeros(len(squeeze_vals), dtype=int)
        count = 0
        for i in range(len(squeeze_vals)):
            if squeeze_vals[i]:
                count += 1
            else:
                count = 0
            dot_counts[i] = count
        df["squeeze_dot_count"] = dot_counts

        return df

    # ------------------------------------------------------------------
    # ADX (vectorized)
    # ------------------------------------------------------------------

    def _compute_adx(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Compute ADX as a column on the DataFrame."""
        high = df["high"]
        low = df["low"]
        close = df["close"]

        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
            index=df.index,
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
            index=df.index,
        )

        tr = pd.DataFrame({
            "hl": high - low,
            "hc": (high - close.shift(1)).abs(),
            "lc": (low - close.shift(1)).abs(),
        }).max(axis=1)

        # Wilder smoothing (EWM with alpha=1/period)
        atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
        plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, 1)
        minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, 1)

        di_sum = plus_di + minus_di
        dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0, 1)
        df["ADX"] = dx.ewm(alpha=1.0 / period, adjust=False).mean()

        return df

    # ------------------------------------------------------------------
    # Volume ratio
    # ------------------------------------------------------------------

    def _compute_volume_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        """Current volume / 20-day average volume."""
        vol_col = "volume" if "volume" in df.columns else None
        if vol_col is None:
            df["volume_ratio"] = 1.0
            return df
        avg_vol = df[vol_col].rolling(20).mean()
        df["volume_ratio"] = df[vol_col] / avg_vol.replace(0, 1)
        return df
