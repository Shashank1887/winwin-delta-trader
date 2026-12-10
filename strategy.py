"""Technical indicator computation and 15m EMA/RSI/ATR signal generation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

try:
    import pandas_ta as ta  # type: ignore
except ImportError:
    ta = None


def _compute_ema(series: pd.Series, length: int) -> pd.Series:
    """Compute EMA using pandas_ta when available, otherwise exact pandas ewm."""
    if ta is not None:
        result = ta.ema(series, length=length)
        if result is not None:
            return result
    return series.ewm(span=length, adjust=False).mean()


def _compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Compute Wilder's RSI(14) using pandas_ta when available, otherwise exact RMA."""
    if ta is not None:
        result = ta.rsi(series, length=length)
        if result is not None:
            return result

    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def _compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Compute Wilder's ATR(14) for volatility-aware SL/TP sizing."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    if ta is not None:
        result = ta.atr(high, low, close, length=length)
        if result is not None:
            return result

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append EMA(9), EMA(21), EMA(200), RSI(14), and ATR(14) to an OHLCV DataFrame."""
    if df.empty:
        out = df.copy()
        for col in ("ema_9", "ema_21", "ema_200", "rsi_14", "atr_14"):
            out[col] = pd.Series(dtype=float)
        return out

    out = df.copy()
    if "timestamp" in out.columns:
        out = out.sort_values("timestamp").reset_index(drop=True)

    close = out["close"].astype(float)
    out["ema_9"] = _compute_ema(close, 9)
    out["ema_21"] = _compute_ema(close, 21)
    out["ema_200"] = _compute_ema(close, 200)
    out["rsi_14"] = _compute_rsi(close, 14)
    out["atr_14"] = _compute_atr(out, 14)
    return out


def compute_strategic_sl_tp_pct(
    close: float,
    atr_14: float | None,
    min_sl_pct: float = 0.6,
    max_sl_pct: float = 1.5,
    rr_ratio: float = 2.5,
) -> tuple[float, float]:
    """Compute volatility-scaled SL% (clamped) and 2.5x reward TP% from 15m ATR."""
    if close <= 0 or atr_14 is None or pd.isna(atr_14) or atr_14 <= 0:
        return 1.0, 2.5
    atr_pct = (float(atr_14) / float(close)) * 100.0
    sl_pct = round(max(min_sl_pct, min(max_sl_pct, atr_pct * 1.2)), 2)
    tp_pct = round(sl_pct * rr_ratio, 2)
    return sl_pct, tp_pct


def generate_signal(df: pd.DataFrame, strict_mode: bool = False) -> Dict[str, Any]:
    """Evaluate BUY / SELL / HOLD rules on 15m candles and compute strategic SL/TP%.

    Base Rules:
    - BUY (Long): Close > 200 EMA, 9 EMA crosses above 21 EMA, and RSI(14) > 55.
    - SELL (Short): Close < 200 EMA, 9 EMA crosses below 21 EMA, and RSI(14) < 45.

    When strict_mode=True (recommended for LIVE):
    - Confirms crossover on the last completed 15m candle (anti-whipsaw).
    - Requires 200 EMA slope alignment and healthy RSI band (55-74 BUY / 26-45 SELL).
    """
    enriched = compute_indicators(df)
    if len(enriched) < 22:
        return {
            "signal": "HOLD",
            "close": float(enriched["close"].iloc[-1]) if not enriched.empty else 0.0,
            "ema_9": None,
            "ema_21": None,
            "ema_200": None,
            "rsi_14": None,
            "atr_14": None,
            "auto_sl_pct": 1.0,
            "auto_tp_pct": 2.5,
            "trend": "UNKNOWN",
            "crossover": "NONE",
            "reason": "Waiting for sufficient candle history",
            "df": enriched,
        }

    eval_idx = -2 if (strict_mode and len(enriched) >= 24) else -1
    curr = enriched.iloc[eval_idx]
    prev = enriched.iloc[eval_idx - 1]
    latest = enriched.iloc[-1]

    close = float(curr["close"])
    ema_9 = float(curr["ema_9"])
    ema_21 = float(curr["ema_21"])
    ema_200 = float(curr["ema_200"])
    rsi_14 = float(curr["rsi_14"]) if pd.notna(curr["rsi_14"]) else 50.0
    atr_14 = float(curr["atr_14"]) if pd.notna(curr["atr_14"]) else None

    auto_sl_pct, auto_tp_pct = compute_strategic_sl_tp_pct(
        float(latest["close"]), atr_14
    )

    prev_ema_9 = float(prev["ema_9"])
    prev_ema_21 = float(prev["ema_21"])

    bullish_cross = prev_ema_9 <= prev_ema_21 and ema_9 > ema_21
    bearish_cross = prev_ema_9 >= prev_ema_21 and ema_9 < ema_21

    trend = "BULLISH" if close > ema_200 else "BEARISH"
    if bullish_cross:
        crossover = "BULLISH_CROSS"
    elif bearish_cross:
        crossover = "BEARISH_CROSS"
    else:
        crossover = "NONE"

    signal = "HOLD"
    if strict_mode:
        still_bull = float(latest["ema_9"]) > float(latest["ema_21"])
        still_bear = float(latest["ema_9"]) < float(latest["ema_21"])
        slope_anchor = float(enriched["ema_200"].iloc[max(-len(enriched), eval_idx - 4)])
        slope_up = ema_200 >= slope_anchor
        slope_down = ema_200 <= slope_anchor

        vol_ok = True
        if "volume" in enriched.columns and len(enriched) >= 22:
            avg_vol = float(enriched["volume"].iloc[-21:-1].mean())
            curr_vol = float(curr["volume"])
            if avg_vol > 0:
                vol_ok = curr_vol >= avg_vol * 0.75

        if (
            close > ema_200
            and slope_up
            and bullish_cross
            and still_bull
            and 55.0 < rsi_14 < 74.0
            and vol_ok
        ):
            signal = "BUY"
            reason = (
                f"Closed 15m BUY: >200 EMA, 9/21 cross, RSI {rsi_14:.1f}, "
                f"SL {auto_sl_pct:.1f}% / TP {auto_tp_pct:.1f}%"
            )
        elif (
            close < ema_200
            and slope_down
            and bearish_cross
            and still_bear
            and 26.0 < rsi_14 < 45.0
            and vol_ok
        ):
            signal = "SELL"
            reason = (
                f"Closed 15m SELL: <200 EMA, 9/21 cross, RSI {rsi_14:.1f}, "
                f"SL {auto_sl_pct:.1f}% / TP {auto_tp_pct:.1f}%"
            )
        else:
            checks = [
                "Above 200 EMA" if close > ema_200 else "Below 200 EMA",
                "9/21 Bull Cross"
                if bullish_cross
                else ("9/21 Bear Cross" if bearish_cross else "No 9/21 cross"),
                f"RSI {rsi_14:.1f}",
            ]
            if not vol_ok:
                checks.append("Low vol")
            reason = " | ".join(checks)
    else:
        if close > ema_200 and bullish_cross and rsi_14 > 55.0:
            signal = "BUY"
            reason = f"Close > 200 EMA, 9/21 EMA bullish cross, RSI {rsi_14:.1f} > 55"
        elif close < ema_200 and bearish_cross and rsi_14 < 45.0:
            signal = "SELL"
            reason = f"Close < 200 EMA, 9/21 EMA bearish cross, RSI {rsi_14:.1f} < 45"
        else:
            checks = [
                "Above 200 EMA" if close > ema_200 else "Below 200 EMA",
                "9/21 Bullish Cross"
                if bullish_cross
                else ("9/21 Bearish Cross" if bearish_cross else "No 9/21 cross"),
                f"RSI {rsi_14:.1f}",
            ]
            reason = " | ".join(checks)

    return {
        "signal": signal,
        "close": float(latest["close"]),
        "ema_9": float(latest["ema_9"]),
        "ema_21": float(latest["ema_21"]),
        "ema_200": float(latest["ema_200"]),
        "rsi_14": float(latest["rsi_14"]) if pd.notna(latest["rsi_14"]) else 50.0,
        "atr_14": atr_14,
        "auto_sl_pct": auto_sl_pct,
        "auto_tp_pct": auto_tp_pct,
        "trend": "BULLISH" if float(latest["close"]) > float(latest["ema_200"]) else "BEARISH",
        "crossover": crossover,
        "reason": reason,
        "df": enriched,
    }
