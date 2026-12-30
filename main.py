import os
import json
import time
import math
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import requests
import pandas as pd
import numpy as np

# =========================
# CONFIG (v8.7 BALANCED ANTI-TRAP)
# =========================
VERSION = "v8.7"
LOG_LEVEL = logging.INFO

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("CHAT_ID", "").strip()

BITGET_BASE = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

# Custom watchlist + Gold
GOLD = "XAUUSDT"
PREFERRED = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "ZECUSDT",
    "SUIUSDT",
]

# State files
BOT_STATE_FILE = "bot_state.json"
ACTIVE_TRADES_FILE = "active_trades_state.json"
TRADE_HISTORY_FILE = "trade_history.json"
ASTRO_STATE_FILE = "astro_watch_state.json"

# Market filters
MIN_QUOTE_VOLUME = 10_000_000  # 10M USDT 24h quote volume
CANDLE_LIMIT_15M = 260
CANDLE_LIMIT_1H = 240

# Strategy parameters (Balanced: catch moves, avoid chop)
USE_1H_TREND_FILTER = True
EMA_FAST = 21
EMA_MID = 50
EMA_SLOW = 200
PULLBACK_TOLERANCE = 0.006  # 0.6% band around EMA21 for sharp moves

RSI_PERIOD = 14
RSI_SHORT_MAX = 48.0
RSI_SHORT_MIN = 25.0
RSI_LONG_MIN = 52.0
RSI_LONG_MAX = 75.0

VOL_MA_PERIOD = 20
VOL_RATIO_MIN = 1.20
MIN_BODY_RATIO = 0.42

# Extreme Funding / Squeeze Guard (in percent, e.g., 0.15 = +0.15%)
USE_FUNDING_GUARD = True
MAX_FUNDING_LONG_PCT = 0.15
MIN_FUNDING_SHORT_PCT = -0.15

# Soft sweep flag (kept False as hard block so clean pullbacks aren't missed)
REQUIRE_SWEEP_OR_REJECTION = False
MIN_REJECTION_WICK_RATIO = 0.15
SL_BUFFER_ATR = 0.15

# Risk Management
ATR_PERIOD = 14
SL_ATR_MULT = 1.35
TP1_R = 1.2
TP2_R = 2.0
SWING_LOOKBACK = 6

# Cooldowns & 1-SL 1h Wait
SIGNAL_COOLDOWN_SEC = 2 * 3600          # 2h per symbol+side after signal
SL_COOLDOWN_SEC = 0                     # No 6h hard cooldown
SINGLE_SL_WAIT_SEC = 3600               # 1h wait after 1+ SL on same symbol+side
ASTRO_COOLDOWN_SEC = 24 * 3600          # 24h guard for astro watch

# =========================
# LOGGING
# =========================
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("SignalBot")


# =========================
# FILE HELPERS
# =========================
def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# =========================
# TELEGRAM
# =========================
def send_telegram(text: str) -> bool:
    if not TELEGRAM_TOKEN or not CHAT_ID:
        logger.warning("Telegram credentials missing; skipping send.")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": CHAT_ID, "text": text, "disable_web_page_preview": True},
            timeout=15,
        )
        if r.status_code == 200:
            return True
        logger.error(f"Telegram error {r.status_code}: {r.text}")
        return False
    except Exception as e:
        logger.error(f"Telegram exception: {e}")
        return False


def fmt_price(p: float) -> str:
    if p >= 1000:
        return f"{p:,.2f}"
    if p >= 1:
        return f"{p:,.4f}"
    return f"{p:.5f}"


def format_close_msg(tr: dict, result: str, exit_price: float) -> str:
    if result == "SL":
        icon = "🛑 SL HIT"
    elif result == "BE":
        icon = "⚖️ BE HIT"
    else:
        icon = "🏆 TP2 HIT"
    return (
        f"{icon} | {tr['symbol']} ({tr['side']}) | {VERSION}\n\n"
        f"Entry: {fmt_price(float(tr['entry']))}\n"
        f"Exit / Level: {fmt_price(exit_price)}\n"
        f"TP1 Hit Before: {'Yes' if tr.get('tp1_hit') else 'No'}"
    )


# =========================
# BITGET API
# =========================
def bitget_get(path: str, params: dict) -> dict:
    url = f"{BITGET_BASE}{path}"
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def fetch_contracts() -> Dict[str, dict]:
    data = bitget_get("/api/v2/mix/market/contracts", {"productType": PRODUCT_TYPE})
    out = {}
    for item in data.get("data", []):
        sym = item.get("symbol", "")
        if sym:
            out[sym] = item
    return out


def fetch_tickers() -> Dict[str, dict]:
    data = bitget_get("/api/v2/mix/market/tickers", {"productType": PRODUCT_TYPE})
    out = {}
    for item in data.get("data", []):
        sym = item.get("symbol", "")
        if sym:
            out[sym] = item
    return out


def valid_crypto_contract(contract: dict) -> bool:
    status = str(contract.get("symbolStatus", "")).lower()
    if status and status != "normal":
        return False
    symbol_type = str(contract.get("symbolType", "")).lower()
    if "perpetual" not in symbol_type and symbol_type != "":
        return False
    return True


def select_symbols() -> List[str]:
    contracts = fetch_contracts()
    tickers = fetch_tickers()

    gold_ok = GOLD in contracts and GOLD in tickers
    selected = []

    for sym in PREFERRED:
        c = contracts.get(sym)
        t = tickers.get(sym)
        if not c or not t:
            logger.info(f"Drop {sym}: missing contract/ticker")
            continue
        if not valid_crypto_contract(c):
            logger.info(f"Drop {sym}: invalid contract status")
            continue
        quote_vol = float(t.get("quoteVolume", 0) or 0)
        if quote_vol < MIN_QUOTE_VOLUME:
            logger.info(f"Drop {sym}: low quoteVolume ({quote_vol:,.0f})")
            continue
        selected.append(sym)

    return ([GOLD] if gold_ok else []) + selected


def fetch_candles(symbol: str, granularity: str, limit: int) -> pd.DataFrame:
    data = bitget_get(
        "/api/v2/mix/market/candles",
        {
            "symbol": symbol,
            "productType": PRODUCT_TYPE,
            "granularity": granularity,
            "limit": str(limit),
        },
    )
    rows = data.get("data", [])
    if not rows:
        return pd.DataFrame()

    cols = ["ts", "open", "high", "low", "close", "base_vol", "quote_vol"]
    df = pd.DataFrame(rows, columns=cols[: len(rows[0])])
    for col in ["ts", "open", "high", "low", "close", "base_vol", "quote_vol"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("ts").reset_index(drop=True)
    return df


def fetch_funding_rate(symbol: str) -> Optional[float]:
    try:
        data = bitget_get(
            "/api/v2/mix/market/current-fund-rate",
            {"symbol": symbol, "productType": PRODUCT_TYPE},
        )
        rows = data.get("data", [])
        if rows:
            return float(rows[0].get("fundingRate", 0)) * 100.0
    except Exception:
        pass
    return None


# =========================
# INDICATORS
# =========================
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema21"] = ema(df["close"], EMA_FAST)
    df["ema50"] = ema(df["close"], EMA_MID)
    df["ema200"] = ema(df["close"], EMA_SLOW)
    df["rsi14"] = rsi(df["close"], RSI_PERIOD)
    df["atr14"] = atr(df, ATR_PERIOD)
    df["vol_ma20"] = df["base_vol"].rolling(VOL_MA_PERIOD).mean()
    df["vol_ratio"] = df["base_vol"] / df["vol_ma20"].replace(0, np.nan)
    return df


# =========================
# ACTIVE TRADE TRACKING
# =========================
def record_close_streak(bot_state: dict, symbol: str, side: str, result: str, now_ts: int) -> None:
    streaks = bot_state.get("sl_streaks")
    if not isinstance(streaks, dict):
        streaks = {}
        bot_state["sl_streaks"] = streaks

    key = f"{symbol}:{side}"
    entry = streaks.get(key)
    if not isinstance(entry, dict):
        entry = {"count": 0, "last_sl_ts": 0}

    if result == "SL":
        entry["count"] = int(entry.get("count", 0) or 0) + 1
        entry["last_sl_ts"] = now_ts
    else:
        entry["count"] = 0
        entry["last_sl_ts"] = 0

    streaks[key] = entry


def update_active_trades(
    active: dict, history: list, bot_state: dict
) -> Tuple[dict, list, dict]:
    if not isinstance(active, dict):
        active = {}
    if not isinstance(history, list):
        history = []
    if not isinstance(bot_state, dict):
        bot_state = {}

    now_ts = int(time.time())
    to_remove = []

    for key, tr in active.items():
        if not isinstance(tr, dict):
            logger.warning(f"Dropping non-dict active trade entry: {key}")
            to_remove.append(key)
            continue

        symbol = tr.get("symbol") or (key.split(":")[0] if ":" in str(key) else "")
        side = tr.get("side")
        if not symbol or side not in ("LONG", "SHORT"):
            logger.warning(f"Dropping malformed active trade entry: {key}")
            to_remove.append(key)
            continue

        try:
            sl = float(tr["sl"])
            tp1 = float(tr["tp1"])
            tp2 = float(tr["tp2"])
            entry = float(tr.get("entry", sl))
        except (KeyError, TypeError, ValueError):
            logger.warning(f"Dropping active trade with invalid levels: {key}")
            to_remove.append(key)
            continue

        tr["symbol"] = symbol
        tp1_hit = bool(tr.get("tp1_hit", False))
        opened_ts = int(tr.get("opened_ts", 0) or 0)

        try:
            df = fetch_candles(symbol, "15m", 30)
            if df.empty:
                continue
            candles = df.iloc[:-1]
            for _, row in candles.iterrows():
                c_ts = int(row["ts"] // 1000) if row["ts"] > 10**12 else int(row["ts"])
                if c_ts < opened_ts:
                    continue
                hi = float(row["high"])
                lo = float(row["low"])

                if side == "LONG":
                    if lo <= sl:
                        result = "BE" if tp1_hit else "SL"
                        tr["status"] = result
                        tr["closed_ts"] = now_ts
                        tr["exit_price"] = sl
                        history.append(tr)
                        record_close_streak(bot_state, symbol, side, result, now_ts)
                        send_telegram(format_close_msg(tr, result, sl))
                        to_remove.append(key)
                        break
                    if hi >= tp2:
                        tr["status"] = "TP2"
                        tr["closed_ts"] = now_ts
                        tr["exit_price"] = tp2
                        history.append(tr)
                        record_close_streak(bot_state, symbol, side, "TP2", now_ts)
                        send_telegram(format_close_msg(tr, "TP2", tp2))
                        to_remove.append(key)
                        break
                    if not tp1_hit and hi >= tp1:
                        tp1_hit = True
                        tr["tp1_hit"] = True
                        sl = entry
                        tr["sl"] = entry  # Silent move SL to BE (no TP1 alert)
                else:  # SHORT
                    if hi >= sl:
                        result = "BE" if tp1_hit else "SL"
                        tr["status"] = result
                        tr["closed_ts"] = now_ts
                        tr["exit_price"] = sl
                        history.append(tr)
                        record_close_streak(bot_state, symbol, side, result, now_ts)
                        send_telegram(format_close_msg(tr, result, sl))
                        to_remove.append(key)
                        break
                    if lo <= tp2:
                        tr["status"] = "TP2"
                        tr["closed_ts"] = now_ts
                        tr["exit_price"] = tp2
                        history.append(tr)
                        record_close_streak(bot_state, symbol, side, "TP2", now_ts)
                        send_telegram(format_close_msg(tr, "TP2", tp2))
                        to_remove.append(key)
                        break
                    if not tp1_hit and lo <= tp1:
                        tp1_hit = True
                        tr["tp1_hit"] = True
                        sl = entry
                        tr["sl"] = entry  # Silent move SL to BE (no TP1 alert)
        except Exception as e:
            logger.warning(f"Trade track error for {symbol}: {e}")

    for k in to_remove:
        active.pop(k, None)

    return active, history, bot_state


# =========================
# ASTRO WATCH (7D + 15D + OUTLOOK)
# =========================
def compute_astro_watch_windows(dt: datetime) -> dict:
    ref = datetime(2025, 1, 29, 12, 36, tzinfo=timezone.utc)
    synodic = 29.530588853
    days_since_new = ((dt - ref).total_seconds() / 86400.0) % synodic
    bias = "LONG" if days_since_new < (synodic / 2.0) else "SHORT"
    week_num = int(days_since_new // 7) + 1
    window_id = f"{dt.year}-W{week_num}-{bias}"
    return {
        "window_id": window_id,
        "bias": bias,
        "days_since_new": round(days_since_new, 2),
        "week_num": week_num,
    }


def build_astro_watch_message(info: dict) -> str:
    phase = "Waxing (Bullish tilt)" if info["bias"] == "LONG" else "Waning (Bearish tilt)"
    return (
        f"🌙 ASTRO WATCH [Observation Only]\n"
        f"Window: {info['window_id']}\n"
        f"Lunar Bias: {info['bias']} ({phase})\n"
        f"Days Since New Moon: {info['days_since_new']}\n\n"
        f"🧭 OUTLOOK (ROUGH ESTIMATE)\n"
        f"7D View: {info['bias']} bias watch (strictly pair with chart confirmation)\n"
        f"15D View: Next flip expected around half-cycle (~14.8 days from New/Full Moon)."
    )


def run_astro_watch_check() -> int:
    state = load_json(ASTRO_STATE_FILE, {})
    if not isinstance(state, dict):
        state = {}
    now_dt = datetime.now(timezone.utc)
    now_ts = int(now_dt.timestamp())
    info = compute_astro_watch_windows(now_dt)

    last_window = state.get("last_window_id")
    last_sent_ts = int(state.get("last_sent_ts", 0) or 0)

    if last_window == info["window_id"]:
        return 0
    if now_ts - last_sent_ts < ASTRO_COOLDOWN_SEC:
        return 0

    msg = build_astro_watch_message(info)
    if send_telegram(msg):
        state["last_window_id"] = info["window_id"]
        state["last_sent_ts"] = now_ts
        state["last_bias"] = info["bias"]
        save_json(ASTRO_STATE_FILE, state)
        return 1
    return 0


# =========================
# SIGNAL LOGIC (v8.7)
# =========================
def get_1h_trend(symbol: str) -> Optional[str]:
    df1h = fetch_candles(symbol, "1H", CANDLE_LIMIT_1H)
    if df1h.empty or len(df1h) < 210:
        return None
    df1h = enrich(df1h)
    c = df1h.iloc[-2]
    if c["ema50"] > c["ema200"] and c["close"] >= c["ema50"] * (1.0 - PULLBACK_TOLERANCE):
        return "LONG"
    if c["ema50"] < c["ema200"] and c["close"] <= c["ema50"] * (1.0 + PULLBACK_TOLERANCE):
        return "SHORT"
    return None


def has_sweep_or_rejection(side: str, c: pd.Series, p: pd.Series, ema21: float) -> bool:
    c_hi, c_lo, c_op, c_cl = float(c["high"]), float(c["low"]), float(c["open"]), float(c["close"])
    p_hi, p_lo = float(p["high"]), float(p["low"])
    c_rng = max(c_hi - c_lo, 1e-12)

    if side == "LONG":
        swept_prev_low = c_lo < p_lo and c_cl > p_lo
        lower_wick = max(0.0, min(c_op, c_cl) - c_lo)
        rejected_ema = (c_lo <= ema21 * (1.0 + PULLBACK_TOLERANCE)) and (lower_wick / c_rng >= MIN_REJECTION_WICK_RATIO)
        return swept_prev_low or rejected_ema
    else:
        swept_prev_high = c_hi > p_hi and c_cl < p_hi
        upper_wick = max(0.0, c_hi - max(c_op, c_cl))
        rejected_ema = (c_hi >= ema21 * (1.0 - PULLBACK_TOLERANCE)) and (upper_wick / c_rng >= MIN_REJECTION_WICK_RATIO)
        return swept_prev_high or rejected_ema


def check_symbol(symbol: str, bot_state: dict) -> Tuple[Optional[dict], Optional[str]]:
    df = fetch_candles(symbol, "15m", CANDLE_LIMIT_15M)
    if df.empty or len(df) < 210:
        return None, "insufficient_data"

    df = enrich(df)
    c = df.iloc[-2]     # Last closed 15M candle
    p = df.iloc[-3]     # Previous closed 15M candle
    swing = df.iloc[-(SWING_LOOKBACK + 2) : -2]

    close_p = float(c["close"])
    open_p = float(c["open"])
    high_p = float(c["high"])
    low_p = float(c["low"])
    ema21 = float(c["ema21"])
    ema50 = float(c["ema50"])
    ema200 = float(c["ema200"])
    rsi_val = float(c["rsi14"])
    atr_val = float(c["atr14"])
    vol_ratio = float(c["vol_ratio"]) if not math.isnan(c["vol_ratio"]) else 0.0

    candle_range = max(high_p - low_p, 1e-12)
    body_ratio = abs(close_p - open_p) / candle_range

    # 1. Trend & Pullback (balanced tolerance so sharp moves aren't missed)
    side = None
    if ema50 > ema200 and low_p <= ema21 * (1.0 + PULLBACK_TOLERANCE) and high_p >= ema21 * (1.0 - PULLBACK_TOLERANCE):
        side = "LONG"
    elif ema50 < ema200 and high_p >= ema21 * (1.0 - PULLBACK_TOLERANCE) and low_p <= ema21 * (1.0 + PULLBACK_TOLERANCE):
        side = "SHORT"
    else:
        return None, "no_trend_or_pullback"

    # 2. 1H Trend Alignment
    if USE_1H_TREND_FILTER:
        h1_trend = get_1h_trend(symbol)
        if h1_trend != side:
            return None, "h1_trend_mismatch"

    # 3. Signal cooldown + 1h wait after 1+ SL on same symbol+side
    now_ts = int(time.time())
    cd_key = f"{symbol}:{side}"
    sig_cooldowns = bot_state.get("signal_cooldowns", {}) if isinstance(bot_state.get("signal_cooldowns"), dict) else {}
    last_sig_ts = int(sig_cooldowns.get(cd_key, 0) or 0)
    if now_ts - last_sig_ts < SIGNAL_COOLDOWN_SEC:
        return None, "signal_cooldown"

    streaks = bot_state.get("sl_streaks", {}) if isinstance(bot_state.get("sl_streaks"), dict) else {}
    st = streaks.get(cd_key, {}) if isinstance(streaks.get(cd_key), dict) else {}
    if int(st.get("count", 0) or 0) >= 1 and SINGLE_SL_WAIT_SEC > 0:
        last_sl_ts = int(st.get("last_sl_ts", 0) or 0)
        if now_ts - last_sl_ts < SINGLE_SL_WAIT_SEC:
            return None, "sl_1h_wait"

    # 4. Candle confirmation + previous candle break + RSI
    if side == "LONG":
        if not (close_p > open_p and close_p > float(p["high"]) and close_p > ema21 * (1.0 - PULLBACK_TOLERANCE)):
            return None, "no_confirmation_skip"
        if not (RSI_LONG_MIN <= rsi_val <= RSI_LONG_MAX):
            return None, "rsi_filter"
    else:
        if not (close_p < open_p and close_p < float(p["low"]) and close_p < ema21 * (1.0 + PULLBACK_TOLERANCE)):
            return None, "no_confirmation_skip"
        if not (RSI_SHORT_MIN <= rsi_val <= RSI_SHORT_MAX):
            return None, "rsi_filter"

    # 5. Optional sweep/rejection block
    if REQUIRE_SWEEP_OR_REJECTION and not has_sweep_or_rejection(side, c, p, ema21):
        return None, "no_sweep_or_rejection"

    # 6. Body & Volume quality
    if body_ratio < MIN_BODY_RATIO or vol_ratio < VOL_RATIO_MIN:
        return None, "weak_candle_or_volume"

    # 7. Extreme Funding / Squeeze Guard
    funding = fetch_funding_rate(symbol)
    if USE_FUNDING_GUARD and funding is not None:
        if side == "LONG" and funding > MAX_FUNDING_LONG_PCT:
            return None, "funding_squeeze_guard"
        if side == "SHORT" and funding < MIN_FUNDING_SHORT_PCT:
            return None, "funding_squeeze_guard"

    # 8. Structure-aware SL & TP with ATR buffer
    buffer_dist = SL_BUFFER_ATR * atr_val
    if side == "LONG":
        swing_low = float(swing["low"].min())
        sl_atr = close_p - (SL_ATR_MULT * atr_val)
        sl = min(sl_atr, swing_low) - buffer_dist
        risk = close_p - sl
        if risk <= 0:
            return None, "invalid_risk"
        tp1 = close_p + risk * TP1_R
        tp2 = close_p + risk * TP2_R
    else:
        swing_high = float(swing["high"].max())
        sl_atr = close_p + (SL_ATR_MULT * atr_val)
        sl = max(sl_atr, swing_high) + buffer_dist
        risk = sl - close_p
        if risk <= 0:
            return None, "invalid_risk"
        tp1 = close_p - risk * TP1_R
        tp2 = close_p - risk * TP2_R

    return {
        "symbol": symbol,
        "side": side,
        "entry": close_p,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "ema21": ema21,
        "rsi": rsi_val,
        "vol_ratio": vol_ratio,
        "funding": funding,
        "opened_ts": now_ts,
        "engine": "SIMPLE_PULLBACK",
        "status": "OPEN",
        "tp1_hit": False,
    }, None


def format_signal_msg(sig: dict) -> str:
    icon = "🟢 LONG" if sig["side"] == "LONG" else "🔴 SHORT"
    trend_txt = "Uptrend (EMA50 > EMA200)" if sig["side"] == "LONG" else "Downtrend (EMA50 < EMA200)"
    fund_txt = f"{sig['funding']:.4f}%" if sig["funding"] is not None else "N/A"
    return (
        f"🎯 SIMPLE TREND PULLBACK SIGNAL (15M CLOSE | {VERSION})\n\n"
        f"Coin: {sig['symbol']} ({icon})\n"
        f"Trend: {trend_txt} + 1H Aligned\n"
        f"EMA21 Pullback Level: {fmt_price(sig['ema21'])}\n\n"
        f"Entry (15M Close): {fmt_price(sig['entry'])}\n"
        f"Stop Loss: {fmt_price(sig['sl'])}\n"
        f"TP1 ({TP1_R}R): {fmt_price(sig['tp1'])}\n"
        f"TP2 ({TP2_R}R): {fmt_price(sig['tp2'])}\n\n"
        f"Volume Ratio (15M): x{sig['vol_ratio']:.2f} | RSI (14): {sig['rsi']:.1f}\n"
        f"Funding Rate: {fund_txt}\n"
        f"Setup: 15M EMA21 Pullback + Extreme Funding Guard + 1H Align\n\n"
        f"Risk Note: TP1 par partial profit + break-even SL aur position size strictly manage karein."
    )


def summarize_history(history: list) -> str:
    tp1 = sum(1 for x in history if isinstance(x, dict) and x.get("status") == "TP1")
    tp2 = sum(1 for x in history if isinstance(x, dict) and x.get("status") == "TP2")
    be = sum(1 for x in history if isinstance(x, dict) and x.get("status") == "BE")
    sl = sum(1 for x in history if isinstance(x, dict) and x.get("status") == "SL")
    return f"SIMPLE_PULLBACK[TP1:{tp1} TP2:{tp2} BE:{be} SL:{sl}]"


def main():
    logger.info(f"Running Simple Trend Pullback Bot {VERSION} (Balanced Anti-Trap, SL/BE/TP2 Alerts)")

    bot_state = load_json(BOT_STATE_FILE, {})
    active_trades = load_json(ACTIVE_TRADES_FILE, {})
    trade_history = load_json(TRADE_HISTORY_FILE, [])

    if not isinstance(bot_state, dict):
        bot_state = {}
    if not isinstance(active_trades, dict):
        active_trades = {}
    if not isinstance(trade_history, list):
        trade_history = []

    # 1. Update open trades first (SL/BE/TP2 alerts only)
    active_trades, trade_history, bot_state = update_active_trades(
        active_trades, trade_history, bot_state
    )

    # 2. Select symbols
    symbols = select_symbols()
    logger.info(f"Scanning {len(symbols)} symbols: {', '.join(symbols)}")

    # 3. Scan symbols
    skips: Dict[str, int] = {}
    matches = 0
    sent = 0

    for sym in symbols:
        sig, skip_reason = check_symbol(sym, bot_state)
        if skip_reason:
            skips[skip_reason] = skips.get(skip_reason, 0) + 1
            continue
        if sig:
            matches += 1
            msg = format_signal_msg(sig)
            if send_telegram(msg):
                sent += 1
                cd_key = f"{sig['symbol']}:{sig['side']}"
                bot_state.setdefault("signal_cooldowns", {})[cd_key] = int(time.time())
                active_trades[f"{sig['symbol']}:{sig['opened_ts']}"] = sig

    # 4. Astro Watch check
    astro_sent = run_astro_watch_check()
    logger.info(f"Astro watch check completed (7D + 15D). Sent={astro_sent} [Observation Only]")

    # 5. Save state
    save_json(BOT_STATE_FILE, bot_state)
    save_json(ACTIVE_TRADES_FILE, active_trades)
    save_json(TRADE_HISTORY_FILE, trade_history)

    logger.info(f"Simple Pullback scan completed. Matches={matches}, Telegram sent={sent} | Skips={skips}")
    logger.info(f"Engine performance summary -> {summarize_history(trade_history)}")


if __name__ == "__main__":
    main()
