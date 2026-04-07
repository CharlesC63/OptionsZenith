"""Live Indicator Engine -- orchestrates all incremental indicators.

Warm-up protocol:
  1. On startup: fetch 250 bars of daily history from DataManager.
  2. Feed bars through ``initialize()`` to warm up all indicators.
  3. After warm-up: switch to incremental mode.
  4. Log: "Warm-up complete. All indicators initialized. Ready for live signals."
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from .incremental_indicators import (
    IncrementalADX,
    IncrementalATR,
    IncrementalBollingerBands,
    IncrementalEMA,
    IncrementalKeltnerChannels,
    IncrementalMACD,
    IncrementalRSI,
    IncrementalSMA,
    IncrementalSqueeze,
    IncrementalVolumeSMA,
)

logger = logging.getLogger("optionsultra.indicators.engine")


class LiveIndicatorEngine:
    """Orchestrates all incremental indicators for live trading.

    Instantiate with a config dict, then call :meth:`warm_up` once with
    historical data.  After that, call :meth:`update` on each new bar for
    O(1) indicator updates.

    Attributes:
        ema_5 .. ema_34: Exponential moving averages.
        sma_20 / sma_50 / sma_200: Simple moving averages.
        macd: MACD(24,52,9) custom configuration.
        atr_14 / atr_20: Average True Range.
        adx: ADX(14).
        bb: Bollinger Bands(20, 2.0).
        kc_low / kc_mid / kc_high: Keltner Channels at mult 2.0 / 1.5 / 1.0.
        squeeze: TTM Squeeze detection.
        vol_sma: Volume SMA(20).
        rsi: RSI(14).
    """

    def __init__(self, config: Optional[dict] = None, timeframe: str = "daily") -> None:
        # v17: Per-timeframe indicator periods
        # ThinkScript: length = 13 for intraday, 21 for daily
        if timeframe in ("30min", "60min", "1h", "30m", "60m"):
            self._sq_period = 13
        elif timeframe in ("2h", "4h", "2hr", "4hr"):
            self._sq_period = 13  # intraday-class
        else:
            self._sq_period = 21  # daily/weekly
        self._config = config or {}

        # --- EMAs ---
        self.ema_5 = IncrementalEMA(5)
        self.ema_8 = IncrementalEMA(8)
        self.ema_13 = IncrementalEMA(13)
        self.ema_21 = IncrementalEMA(21)
        self.ema_34 = IncrementalEMA(34)

        # --- SMAs ---
        self.sma_20 = IncrementalSMA(20)
        self.sma_50 = IncrementalSMA(50)
        self.sma_200 = IncrementalSMA(200)

        # --- MACD (custom 24/52/9) ---
        self.macd = IncrementalMACD(24, 52, 9)

        # --- ATR ---
        self.atr_14 = IncrementalATR(14)
        self.atr_20 = IncrementalATR(20)

        # --- ADX ---
        self.adx = IncrementalADX(14)

        # --- Bollinger Bands ---
        self.bb = IncrementalBollingerBands(self._sq_period, 2.0)  # v17: period from timeframe

        # --- Keltner Channels ---
        self.kc_low = IncrementalKeltnerChannels(self._sq_period, 2.0)  # v17
        self.kc_mid = IncrementalKeltnerChannels(self._sq_period, 1.5)  # v17
        self.kc_high = IncrementalKeltnerChannels(self._sq_period, 1.0)  # v17

        # --- Squeeze ---
        self.squeeze = IncrementalSqueeze(
            self.bb, self.kc_low, self.kc_mid, self.kc_high
        )

        # --- Volume SMA ---
        self.vol_sma = IncrementalVolumeSMA(20)

        # --- RSI ---
        self.rsi = IncrementalRSI(14)

        # Collect all for batch operations
        self._all_indicators = [
            self.ema_5, self.ema_8, self.ema_13, self.ema_21, self.ema_34,
            self.sma_20, self.sma_50, self.sma_200,
            self.macd,
            self.atr_14, self.atr_20,
            self.adx,
            self.bb,
            self.kc_low, self.kc_mid, self.kc_high,
            # squeeze handled separately (depends on bb/kc)
            self.vol_sma,
            self.rsi,
        ]

        self._warm = False
        self._last_bar: Optional[Dict[str, Any]] = None
        self._last_close: Optional[float] = None

        # For slope computation (store last N EMA values)
        self._ema_history: Dict[str, List[float]] = {
            "ema_8": [], "ema_13": [], "ema_21": [],
        }
        self._ema_history_maxlen = 5

    # ------------------------------------------------------------------
    # Warm-up
    # ------------------------------------------------------------------

    async def warm_up(self, data_manager: Any, symbol: str) -> bool:
        """Fetch 250 daily bars and initialize all indicators.

        Args:
            data_manager: DataManager instance with ``get_bars`` method.
            symbol: Ticker symbol.

        Returns:
            True if warm-up succeeded, False otherwise.
        """
        logger.info("Starting warm-up for %s (fetching 250 daily bars)...", symbol)

        try:
            bars: pd.DataFrame = await data_manager.get_bars(
                symbol, timeframe="1d", count=250,
            )
        except Exception as exc:
            logger.error("Failed to fetch historical bars for %s: %s", symbol, exc)
            return False

        if bars.empty or len(bars) < 50:
            logger.error(
                "Insufficient historical data for %s: got %d bars (need >= 50)",
                symbol,
                len(bars),
            )
            return False

        self.initialize(bars)
        logger.info(
            "Warm-up complete. All indicators initialized. "
            "Ready for live signals. (%d bars, symbol=%s)",
            len(bars),
            symbol,
        )
        return True

    def initialize(self, historical_bars: pd.DataFrame) -> None:
        """Initialize all indicators from a DataFrame of historical bars.

        This walks each bar sequentially so that incremental state is
        built correctly (matching batch computation exactly).
        """
        # Reset everything
        for ind in self._all_indicators:
            ind.reset()
        self.squeeze.reset()
        self._ema_history = {k: [] for k in self._ema_history}
        self._last_bar = None
        self._last_close = None

        # Feed one bar at a time to all indicators
        for _, row in historical_bars.iterrows():
            bar = {
                "open": float(row.get("open", row["close"])),
                "high": float(row.get("high", row["close"])),
                "low": float(row.get("low", row["close"])),
                "close": float(row["close"]),
                "volume": float(row.get("volume", 0)),
            }
            self._update_single(bar)

        self._warm = True

    def _update_single(self, bar: Dict[str, Any]) -> None:
        """Internal: feed one bar to all indicators (no return)."""
        # EMA
        self.ema_5.update(bar)
        self.ema_8.update(bar)
        self.ema_13.update(bar)
        self.ema_21.update(bar)
        self.ema_34.update(bar)

        # SMA
        self.sma_20.update(bar)
        self.sma_50.update(bar)
        self.sma_200.update(bar)

        # MACD
        self.macd.update(bar)

        # ATR
        self.atr_14.update(bar)
        self.atr_20.update(bar)

        # ADX
        self.adx.update(bar)

        # Bollinger Bands
        self.bb.update(bar)

        # Keltner Channels
        self.kc_low.update(bar)
        self.kc_mid.update(bar)
        self.kc_high.update(bar)

        # Squeeze (sub-indicators already updated above)
        self.squeeze.update(bar)

        # Volume SMA
        self.vol_sma.update(bar)

        # RSI
        self.rsi.update(bar)

        # Track last bar
        self._last_bar = bar
        self._last_close = bar["close"]

        # Track EMA history for slope computation
        for key, ind in [
            ("ema_8", self.ema_8),
            ("ema_13", self.ema_13),
            ("ema_21", self.ema_21),
        ]:
            if ind.is_ready:
                hist = self._ema_history[key]
                hist.append(ind.value)  # type: ignore[arg-type]
                if len(hist) > self._ema_history_maxlen:
                    hist.pop(0)

    # ------------------------------------------------------------------
    # Live update
    # ------------------------------------------------------------------

    def update(self, bar: Dict[str, Any]) -> Dict[str, Any]:
        """Update all indicators with a new bar.

        Args:
            bar: Dict with ``open``, ``high``, ``low``, ``close``, ``volume``.

        Returns:
            Full state dict with all indicator values.
        """
        self._update_single(bar)
        return self.get_full_state()

    def get_full_state(self) -> Dict[str, Any]:
        """Return current values of all indicators."""
        state: Dict[str, Any] = {}

        # EMAs
        state["ema_5"] = self.ema_5.value
        state["ema_8"] = self.ema_8.value
        state["ema_13"] = self.ema_13.value
        state["ema_21"] = self.ema_21.value
        state["ema_34"] = self.ema_34.value

        # SMAs
        state["sma_20"] = self.sma_20.value
        state["sma_50"] = self.sma_50.value
        state["sma_200"] = self.sma_200.value

        # MACD
        macd_st = self.macd.get_state()
        state["macd_line"] = macd_st["macd_line"]
        state["macd_signal"] = macd_st["signal_line"]
        state["macd_histogram"] = macd_st["histogram"]

        # ATR
        state["atr_14"] = self.atr_14.value
        state["atr_20"] = self.atr_20.value

        # ADX
        adx_st = self.adx.get_state()
        state["adx"] = adx_st["adx"]
        state["plus_di"] = adx_st["plus_di"]
        state["minus_di"] = adx_st["minus_di"]

        # Bollinger Bands
        bb_st = self.bb.get_state()
        state["bb_upper"] = bb_st["bb_upper"]
        state["bb_middle"] = bb_st["bb_middle"]
        state["bb_lower"] = bb_st["bb_lower"]

        # Keltner Channels
        for label, kc in [
            ("kc_2.0", self.kc_low),
            ("kc_1.5", self.kc_mid),
            ("kc_1.0", self.kc_high),
        ]:
            kc_st = kc.get_state()
            state[f"{label}_upper"] = kc_st["kc_upper"]
            state[f"{label}_lower"] = kc_st["kc_lower"]

        # Squeeze
        sq_st = self.squeeze.get_state()
        state["squeeze_on"] = sq_st["squeeze_on"]
        state["squeeze_type"] = sq_st["squeeze_type"]
        state["bars_in_squeeze"] = sq_st["bars_in_squeeze"]

        # Volume
        state["volume_sma_20"] = self.vol_sma.value

        # RSI
        state["rsi"] = self.rsi.value

        # Last close
        state["close"] = self._last_close

        return state

    # ------------------------------------------------------------------
    # B3 Scoring
    # ------------------------------------------------------------------

    def get_b3_signals(self) -> Dict[str, Any]:
        """Compute B3 bull/bear score components from current indicator state.

        Bull factors (15 total):
          1.  Close > EMA(8)
          2.  Close > EMA(21)
          3.  Close > SMA(50)
          4.  Close > SMA(200)
          5.  EMA(8) > EMA(21)
          6.  EMA(21) > SMA(50)
          7.  SMA(50) > SMA(200) (golden cross)
          8.  MACD histogram > 0
          9.  MACD line > signal
          10. ADX > 20 (trending)
          11. RSI > 50
          12. Close > BB middle
          13. Volume > Volume SMA
          14. ATR expanding (current > 14-period avg)
          15. Squeeze firing bullish

        Bear factors: inverse of each above.

        Returns:
            Dict with ``bull_score``, ``bear_score``, ``factors`` list.
        """
        state = self.get_full_state()
        close = state.get("close")

        if close is None:
            return {"bull_score": 0, "bear_score": 0, "factors": []}

        factors: List[Dict[str, Any]] = []

        def _check(name: str, bull_cond: bool, bear_cond: bool) -> None:
            factors.append({
                "name": name,
                "bull": bull_cond,
                "bear": bear_cond,
            })

        ema8 = state.get("ema_8")
        ema21 = state.get("ema_21")
        sma50 = state.get("sma_50")
        sma200 = state.get("sma_200")
        macd_hist = state.get("macd_histogram")
        macd_line = state.get("macd_line")
        macd_sig = state.get("macd_signal")
        adx_val = state.get("adx")
        rsi_val = state.get("rsi")
        bb_mid = state.get("bb_middle")
        vol_sma = state.get("volume_sma_20")
        atr14 = state.get("atr_14")
        atr20 = state.get("atr_20")
        volume = self._last_bar.get("volume", 0) if self._last_bar else 0
        sq_on = state.get("squeeze_on", False)
        sq_type = state.get("squeeze_type", "none")

        # 1. Close > EMA(8)
        if ema8 is not None:
            _check("close_vs_ema8", close > ema8, close < ema8)
        # 2. Close > EMA(21)
        if ema21 is not None:
            _check("close_vs_ema21", close > ema21, close < ema21)
        # 3. Close > SMA(50)
        if sma50 is not None:
            _check("close_vs_sma50", close > sma50, close < sma50)
        # 4. Close > SMA(200)
        if sma200 is not None:
            _check("close_vs_sma200", close > sma200, close < sma200)
        # 5. EMA(8) > EMA(21)
        if ema8 is not None and ema21 is not None:
            _check("ema8_vs_ema21", ema8 > ema21, ema8 < ema21)
        # 6. EMA(21) > SMA(50)
        if ema21 is not None and sma50 is not None:
            _check("ema21_vs_sma50", ema21 > sma50, ema21 < sma50)
        # 7. SMA(50) > SMA(200) (golden cross)
        if sma50 is not None and sma200 is not None:
            _check("sma50_vs_sma200", sma50 > sma200, sma50 < sma200)
        # 8. MACD histogram > 0
        if macd_hist is not None:
            _check("macd_histogram", macd_hist > 0, macd_hist < 0)
        # 9. MACD line > signal
        if macd_line is not None and macd_sig is not None:
            _check("macd_line_vs_signal", macd_line > macd_sig, macd_line < macd_sig)
        # 10. ADX > 20
        if adx_val is not None:
            _check("adx_trending", adx_val > 20, adx_val > 20)  # ADX trending is neutral
        # 11. RSI > 50
        if rsi_val is not None:
            _check("rsi_above_50", rsi_val > 50, rsi_val < 50)
        # 12. Close > BB middle
        if bb_mid is not None:
            _check("close_vs_bb_mid", close > bb_mid, close < bb_mid)
        # 13. Volume > Volume SMA
        if vol_sma is not None:
            _check("volume_above_sma", volume > vol_sma, volume < vol_sma)
        # 14. ATR expanding
        if atr14 is not None and atr20 is not None:
            _check("atr_expanding", atr14 > atr20, atr14 < atr20)
        # 15. Squeeze firing bullish
        if macd_hist is not None:
            squeeze_bull = sq_on and macd_hist > 0
            squeeze_bear = sq_on and macd_hist < 0
            _check("squeeze_firing", squeeze_bull, squeeze_bear)

        bull_score = sum(1 for f in factors if f["bull"])
        bear_score = sum(1 for f in factors if f["bear"])

        return {
            "bull_score": bull_score,
            "bear_score": bear_score,
            "total_factors": len(factors),
            "bull_pct": round(bull_score / max(len(factors), 1) * 100, 1),
            "bear_pct": round(bear_score / max(len(factors), 1) * 100, 1),
            "factors": factors,
        }

    # ------------------------------------------------------------------
    # Squeeze analysis
    # ------------------------------------------------------------------

    def get_squeeze_state(self) -> Dict[str, Any]:
        """Return current squeeze analysis.

        Returns:
            Dict with:
            - squeeze_on: bool
            - squeeze_type: "none" | "low" | "mid" | "high"
            - ideal_bull: bool (mid squeeze + EMA8>EMA13>EMA21 + slopes up)
            - ideal_bear: bool (mid squeeze + EMA8<EMA13<EMA21 + slopes down)
            - momentum: float (MACD histogram as proxy)
            - bars_in_squeeze: int
        """
        sq = self.squeeze.get_state()
        # v17: TTM momentum = LinReg of (close - midline)
        # Midline = (highest_high + lowest_low)/2 averaged with SMA
        # Fallback to MACD if not enough history
        macd_st = self.macd.get_state()
        macd_momentum = macd_st.get("histogram", 0.0) or 0.0
        
        # Try TTM momentum from BB/SMA data
        if self.sma_20.is_ready and self._last_close is not None:
            sma_val = self.sma_20.value
            bb_mid = self.bb.get_state().get("bb_middle")
            if sma_val and bb_mid:
                # Simplified TTM: close - average(bb_middle, sma)
                midline = (bb_mid + sma_val) / 2.0
                momentum = self._last_close - midline
            else:
                momentum = macd_momentum
        else:
            momentum = macd_momentum

        ema8 = self.ema_8.value
        ema13 = self.ema_13.value
        ema21 = self.ema_21.value

        # EMA alignment
        bull_aligned = (
            ema8 is not None
            and ema13 is not None
            and ema21 is not None
            and ema8 > ema13 > ema21
        )
        bear_aligned = (
            ema8 is not None
            and ema13 is not None
            and ema21 is not None
            and ema8 < ema13 < ema21
        )

        # Slope detection from EMA history
        def _slope_up(key: str) -> bool:
            hist = self._ema_history.get(key, [])
            if len(hist) < 3:
                return False
            return hist[-1] > hist[-2] > hist[-3]

        def _slope_down(key: str) -> bool:
            hist = self._ema_history.get(key, [])
            if len(hist) < 3:
                return False
            return hist[-1] < hist[-2] < hist[-3]

        slopes_up = _slope_up("ema_13") and _slope_up("ema_21")  # v17: ThinkScript — only EMA13/21
        slopes_down = _slope_down("ema_13") and _slope_down("ema_21")  # v17: ThinkScript — only EMA13/21

        is_mid_squeeze = sq["squeeze_type"] == "mid"

        ideal_bull = is_mid_squeeze and bull_aligned and slopes_up
        ideal_bear = is_mid_squeeze and bear_aligned and slopes_down

        return {
            "squeeze_on": sq["squeeze_on"],
            "squeeze_type": sq["squeeze_type"],
            "ideal_bull": ideal_bull,
            "ideal_bear": ideal_bear,
            "momentum": momentum,
            "bars_in_squeeze": sq["bars_in_squeeze"],
            "ema_aligned_bull": bull_aligned,
            "ema_aligned_bear": bear_aligned,
            "slopes_up": slopes_up,
            "slopes_down": slopes_down,
        }

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @property
    def is_warm(self) -> bool:
        """Whether the engine has completed warm-up."""
        return self._warm

    def reset(self) -> None:
        """Reset all indicators."""
        for ind in self._all_indicators:
            ind.reset()
        self.squeeze.reset()
        self._warm = False
        self._last_bar = None
        self._last_close = None
        self._ema_history = {k: [] for k in self._ema_history}

    def __repr__(self) -> str:
        ready = sum(1 for ind in self._all_indicators if ind.is_ready)
        total = len(self._all_indicators)
        return f"<LiveIndicatorEngine warm={self._warm} ready={ready}/{total}>"
