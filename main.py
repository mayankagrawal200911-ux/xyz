import os
import time
import math
import logging
from typing import Optional, Dict, Any, List

import requests
import pandas as pd
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("nifty")

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
app = FastAPI(title="Nifty 50 Project", version="1.0.0")

# Static files are optional at startup so a missing UI does not crash the API.
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
UPSTOX_INSTRUMENT_KEY = os.getenv(
    "UPSTOX_INSTRUMENT_KEY", "NSE_INDEX|Nifty 50"
).strip()
UPSTOX_API_BASE = "https://api.upstox.com/v2"

def fetch_upstox_candles(interval: str = "1minute") -> Optional[pd.DataFrame]:
    """Fetch recent authorized candle data. Requires a valid Upstox access token."""
    if not UPSTOX_ACCESS_TOKEN:
        return None
    url = f"{UPSTOX_API_BASE}/historical-candle/{requests.utils.quote(UPSTOX_INSTRUMENT_KEY, safe='')}/{interval}/2026-12-19/2026-12-01"
    # Upstox instrument keys are path segments; quote with safe='|' can vary by API.
    url = f"{UPSTOX_API_BASE}/historical-candle/{UPSTOX_INSTRUMENT_KEY}/{interval}/2026-12-19/2026-12-01"
    headers = {"Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}", "Accept": "application/json"}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        candles = response.json().get("data", {}).get("candles", [])
        if not candles:
            return None
        df = pd.DataFrame(candles, columns=["time", "open", "high", "low", "close", "volume", "oi"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.sort_values("time").dropna(subset=["close"]).reset_index(drop=True)
    except Exception as exc:
        log.warning("Upstox candle fetch failed: %s", exc)
        return None

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close, high, low = df["close"], df["high"], df["low"]
    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    df["ema21"] = close.ewm(span=21, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["bb_mid"] = close.rolling(20).mean()
    std = close.rolling(20).std()
    df["bb_upper"], df["bb_lower"] = df["bb_mid"] + 2*std, df["bb_mid"] - 2*std
    prev_close = close.shift(1)
    tr = pd.concat([high-low, (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    # Approximate volume-weighted price from available candle volume.
    typical = (high + low + close) / 3
    vol = df["volume"].fillna(0)
    df["vwap"] = (typical * vol).rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)
    # ADX calculation
    up, down = high.diff(), -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr14 = tr.rolling(14).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.rolling(14).sum() / atr14
    minus_di = 100 * minus_dm.rolling(14).sum() / atr14
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    df["adx"] = dx.rolling(14).mean()
    return df

def pattern_score(df: pd.DataFrame) -> Dict[str, Any]:
    """A transparent multi-indicator heuristic, not a guarantee or trained model."""
    row = df.iloc[-1]
    score = 0.0
    checks = []
    def add(condition, weight, label):
        nonlocal score
        if condition:
            score += weight
            checks.append(label)
    add(row.ema9 > row.ema21, 1.0, "EMA9 above EMA21")
    add(row.ema21 > row.ema50, 0.8, "EMA21 above EMA50")
    add(row.macd > row.macd_signal, 1.0, "MACD bullish")
    add(row.rsi > 52, 0.6, "RSI momentum positive")
    add(row.close > row.bb_mid, 0.5, "Price above Bollinger midline")
    add(pd.notna(row.vwap) and row.close > row.vwap, 0.5, "Price above rolling VWAP")
    add(pd.notna(row.adx) and row.adx > 20 and row.ema9 > row.ema21, 0.4, "ADX trend strength")
    score = max(-4.8, min(4.8, score - 2.4))
    return {"score": score, "signals": checks}

def forecast(df: pd.DataFrame, minutes: int) -> Dict[str, Any]:
    df = add_indicators(df)
    row = df.iloc[-1]
    current = float(row.close)
    sig = pattern_score(df)
    # Volatility-scaled short horizon projection with conservative bounded move.
    atr = float(row.atr) if pd.notna(row.atr) and row.atr > 0 else current * 0.001
    direction = math.tanh(sig["score"] / 2.0)
    horizon_scale = math.sqrt(minutes)
    expected_move = direction * atr * 0.20 * horizon_scale
    cap = current * 0.004 * horizon_scale
    expected_move = max(-cap, min(cap, expected_move))
    target = current + expected_move
    confidence = 50 + min(25, abs(sig["score"]) * 5)
    if abs(sig["score"]) < 0.45:
        direction_label = "SIDEWAYS / UNCERTAIN"
    elif sig["score"] > 0:
        direction_label = "UP"
    else:
        direction_label = "DOWN"
    return {
        "horizon_minutes": minutes,
        "direction": direction_label,
        "current_price": round(current, 2),
        "expected_price": round(target, 2),
        "expected_change": round(expected_move, 2),
        "model_confidence_score": round(confidence, 1),
        "confidence_note": "Heuristic confidence score; not a measured win probability.",
        "indicator_snapshot": {
            "RSI14": round(float(row.rsi), 2) if pd.notna(row.rsi) else None,
            "EMA9": round(float(row.ema9), 2),
            "EMA21": round(float(row.ema21), 2),
            "EMA50": round(float(row.ema50), 2),
            "MACD": round(float(row.macd), 4),
            "MACD_signal": round(float(row.macd_signal), 4),
            "Bollinger_upper": round(float(row.bb_upper), 2) if pd.notna(row.bb_upper) else None,
            "Bollinger_lower": round(float(row.bb_lower), 2) if pd.notna(row.bb_lower) else None,
            "ATR14": round(float(row.atr), 2) if pd.notna(row.atr) else None,
            "rolling_VWAP": round(float(row.vwap), 2) if pd.notna(row.vwap) else None,
            "ADX14": round(float(row.adx), 2) if pd.notna(row.adx) else None,
        },
        "signals": sig["signals"]
    }

@app.get("/api/status")
def status():
    return {
        "provider": "Upstox API" if UPSTOX_ACCESS_TOKEN else None,
        "live_data_connected": bool(UPSTOX_ACCESS_TOKEN),
        "instrument": UPSTOX_INSTRUMENT_KEY,
        "message": "Live market data requires a valid authorized provider token. No synthetic live price is shown."
    }

@app.get("/api/predictions")
def predictions():
    df = fetch_upstox_candles()
    if df is None or len(df) < 30:
        return {
            "status": "no_live_data",
            "message": "No authorized live candle data available. Add a valid UPSTOX_ACCESS_TOKEN in Render Environment Variables.",
            "predictions": []
        }
    return {
        "status": "live_data",
        "last_candle_time": df.iloc[-1]["time"].isoformat(),
        "predictions": [forecast(df, m) for m in [1, 2, 5]],
        "disclaimer": "Probabilistic estimates only; no method can guarantee market direction or 90%+ accuracy."
    }

@app.get("/", response_class=HTMLResponse)
def homepage():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        return HTMLResponse("<h2>Nifty 50 Project UI missing</h2><p>Ensure static/index.html is committed at repository root.</p>", status_code=500)
    return HTMLResponse(index.read_text(encoding="utf-8"))
