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
# CONFIG (v9.0 NO-SIDEWAYS + EARLY BREAKOUT)
# =========================
VERSION = "v9.0"
LOG_LEVEL = logging.INFO

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("CHAT_ID", "").strip()

BITGET_BASE = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

GOLD = "XAUUSDT"
PREFERRED = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "ZECUSDT", "SUIUSDT",
]

BOT_STATE_FILE = "bot_state.json"
ACTIVE_TRADES_FILE = "active_trades_state.json"
TRADE_HISTORY_FILE = "trade_history.json"
ASTRO_STATE_FILE = "astro_watch_state.json"

MIN_QUOTE_VOLUME = 10_000_000
CANDLE_LIMIT_15M = 600   # zyada candles = EMA200 zyada accurate
CANDLE_LIMIT_1H = 600

EMA_FAST, EMA_MID, EMA_SLOW = 21, 50, 200
PULLBACK_TOLERANCE = 0.006
RSI_PERIOD = 14
ATR_PERIOD = 14
ADX_PERIOD = 14
CHOP_PERIOD = 14
VOL_MA_PERIOD = 20

# --- Engine 1: BREAKOUT (move shuru hote hi) ---
BO_LOOKBACK = 20             # pichli 20 candles ki range
BO_VOL_RATIO_MIN = 1.50
BO_MIN_BODY_RATIO = 0.55
BO_MIN_RANGE_ATR = 1.10      # breakout candle average se badi ho
BO_MAX_RANGE_ATR = 3.00      # bohat badi candle = late entry
BO_MAX_EXTENSION_ATR = 1.00  # level se zyada door nikal chuka ho to skip
BO_ADX_MIN = 18.0            # ADX is se upar AUR barh raha ho
BO_RSI_LONG = (55.0, 80.0)
BO_RSI_SHORT = (20.0, 45.0)

# --- Engine 2: TREND PULLBACK (sirf strong trend mein) ---
PB_ADX_MIN = 22.0
PB_CHOP_MAX = 55.0           # CHOP is se upar = sideways
PB_MIN_EMA_GAP_ATR = 0.30    # EMA21-EMA50 chipke hue = sideways
PB_MIN_BODY_RATIO = 0.42
PB_VOL_RATIO_MIN = 1.20
PB_RSI_LONG = (52.0, 75.0)
PB_RSI_SHORT = (25.0, 48.0)

USE_FUNDING_GUARD = True
MAX_FUNDING_LONG_PCT = 0.15
MIN_FUNDING_SHORT_PCT = -0.15

SL_BUFFER_ATR = 0.15
SL_ATR_MULT = 1.35
TP1_R = 1.2
TP2_R = 2.0
SWING_LOOKBACK = 6
MAX_RISK_ATR = 3.0           # SL bohat door ho to signal skip

SIGNAL_COOLDOWN_SEC = 2 * 3600
SINGLE_SL_WAIT_SEC = 3600
ASTRO_COOLDOWN_SEC = 24 * 3600

logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s | %(levelname)s | %(message)s")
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
    except Exception as e:
        logger.warning(f"Could not read {path}: {e}")
        return default


def save_json(path: str, data) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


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
        # URL mein token hota hai, is liye poori exception log nahin karte
        logger.error(f"Telegram exception: {type(e).__name__}")
        return False


def fmt_price(p: float) -> str:
    if p >= 1000:
        return f"{p:,.2f}"
    if p >= 1:
        return f"{p:,.4f}"
    return f"{p:.5f}"


def format_close_msg(tr: dict, result: str, exit_price: float) -> str:
    icon = {"SL": "🛑 SL HIT", "BE": "⚖️ BE HIT"}.get(result, "🏆 TP2 HIT")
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
    r = requests.get(f"{BITGET_BASE}{path}", params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def fetch_market(path: str) -> Dict[str, dict]:
    data = bitget_get(path, {"productType": PRODUCT_TYPE})
    return {i["symbol"]: i for i in data.get("data", []) if i.get("symbol")}


def valid_crypto_contract(contract: dict) -> bool:
    status = str(contract.get("symbolStatus", "")).lower()
    if status and status != "normal":
        return False
    symbol_type = str(contract.get("symbolType", "")).lower()
    return symbol_type == "" or "perpetual" in symbol_type


def select_symbols() -> List[str]:
    contracts = fetch_market("/api/v2/mix/market/contracts")
    tickers = fetch_market("/api/v2/mix/market/tickers")
    selected = [GOLD] if GOLD in contracts and GOLD in tickers else []

    for sym in PREFERRED:
        c, t = contracts.get(sym), tickers.get(sym)
        if not c or not t or not valid_crypto_contract(c):
            logger.info(f"Drop {sym}: missing/invalid contract")
            continue
        quote_vol = float(t.get("quoteVolume", 0) or 0)
        if quote_vol < MIN_QUOTE_VOLUME:
            logger.info(f"Drop {sym}: low quoteVolume ({quote_vol:,.0f})")
            continue
        selected.append(sym)
    return selected


def fetch_candles(symbol: str, granularity: str, limit: int) -> pd.DataFrame:
    data = bitget_get(
        "/api/v2/mix/market/candles",
        {"symbol": symbol, "productType": PRODUCT_TYPE,
         "granularity": granularity, "limit": str(limit)},
    )
    rows = data.get("data", [])
    if not rows:
        return pd.DataFrame()
    cols = ["ts", "open", "high", "low", "close", "base_vol", "quote_vol"]
    df = pd.DataFrame(rows, columns=cols[: len(rows[0])])
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return (df.dropna(subset=["ts", "open", "high", "low", "close"])
              .sort_values("ts").reset_index(drop=True))


def fetch_funding_rate(symbol: str) -> Optional[float]:
    try:
        data = bitget_get("/api/v2/mix/market/current-fund-rate",
                          {"symbol": symbol, "productType": PRODUCT_TYPE})
        rows = data.get("data", [])
        if rows:
            return float(rows[0].get("fundingRate", 0)) * 100.0
    except Exception as e:
        logger.warning(f"Funding error {symbol}: {e}")
    return None


# =========================
# INDICATORS
# =========================
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    avg_gain = wilder(delta.clip(lower=0), period)
    avg_loss = wilder((-delta).clip(lower=0), period)
    total = avg_gain + avg_loss
    return (100 * avg_gain / total.replace(0, np.nan)).fillna(50)


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema21"] = ema(df["close"], EMA_FAST)
    df["ema50"] = ema(df["close"], EMA_MID)
    df["ema200"] = ema(df["close"], EMA_SLOW)
    df["rsi14"] = rsi(df["close"], RSI_PERIOD)

    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr14"] = wilder(tr, ATR_PERIOD)

    # ADX / DI: trend ki taqat aur direction
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr_safe = wilder(tr, ADX_PERIOD).replace(0, np.nan)
    df["plus_di"] = 100 * wilder(plus_dm, ADX_PERIOD) / atr_safe
    df["minus_di"] = 100 * wilder(minus_dm, ADX_PERIOD) / atr_safe
    di_sum = (df["plus_di"] + df["minus_di"]).replace(0, np.nan)
    dx = 100 * (df["plus_di"] - df["minus_di"]).abs() / di_sum
    df["adx"] = wilder(dx.fillna(0), ADX_PERIOD)

    # Choppiness Index: zyada value = sideways
    span = (df["high"].rolling(CHOP_PERIOD).max()
            - df["low"].rolling(CHOP_PERIOD).min()).replace(0, np.nan)
    df["chop"] = 100 * np.log10(tr.rolling(CHOP_PERIOD).sum() / span) / np.log10(CHOP_PERIOD)

    # Volume average current candle ko shamil kiye baghair
    vol_ma = df["base_vol"].shift(1).rolling(VOL_MA_PERIOD).mean()
    df["vol_ratio"] = df["base_vol"] / vol_ma.replace(0, np.nan)
    return df


# =========================
# ACTIVE TRADE TRACKING
# =========================
def record_close_streak(bot_state: dict, symbol: str, side: str, result: str, now_ts: int) -> None:
    streaks = bot_state.get("sl_streaks")
    if not isinstance(streaks, dict):
        streaks = bot_state["sl_streaks"] = {}
    key = f"{symbol}:{side}"
    entry = streaks.get(key)
    if not isinstance(entry, dict):
        entry = {"count": 0, "last_sl_ts": 0}
    if result == "SL":
        entry = {"count": int(entry.get("count", 0) or 0) + 1, "last_sl_ts": now_ts}
    else:
        entry = {"count": 0, "last_sl_ts": 0}
    streaks[key] = entry


def update_active_trades(active: dict, history: list, bot_state: dict) -> Tuple[dict, list, dict]:
    now_ts = int(time.time())
    to_remove = []

    for key, tr in active.items():
        try:
            symbol = tr.get("symbol") or str(key).split(":")[0]
            side = tr["side"]
            sl, tp1, tp2 = float(tr["sl"]), float(tr["tp1"]), float(tr["tp2"])
            entry = float(tr["entry"])
            if side not in ("LONG", "SHORT"):
                raise ValueError("bad side")
        except (AttributeError, KeyError, TypeError, ValueError):
            logger.warning(f"Dropping malformed active trade: {key}")
            to_remove.append(key)
            continue

        tr["symbol"] = symbol
        tp1_hit = bool(tr.get("tp1_hit", False))
        opened_ts = int(tr.get("opened_ts", 0) or 0)
        last_checked = int(tr.get("last_checked_ts", 0) or 0)

        try:
            df = fetch_candles(symbol, "15m", 200)
            if df.empty:
                continue
            for _, row in df.iloc[:-1].iterrows():
                c_ts = int(row["ts"] // 1000) if row["ts"] > 10**12 else int(row["ts"])
                # Purani candles dobara check na hon (false BE se bachao)
                if c_ts < opened_ts or c_ts <= last_checked:
                    continue
                tr["last_checked_ts"] = c_ts
                hi, lo = float(row["high"]), float(row["low"])
                is_long = side == "LONG"

                result, exit_price = None, None
                if (lo <= sl) if is_long else (hi >= sl):
                    result, exit_price = ("BE" if tp1_hit else "SL"), sl
                elif (hi >= tp2) if is_long else (lo <= tp2):
                    result, exit_price = "TP2", tp2

                if result:
                    tr.update(status=result, closed_ts=now_ts, exit_price=exit_price)
                    history.append(tr)
                    record_close_streak(bot_state, symbol, side, result, now_ts)
                    send_telegram(format_close_msg(tr, result, exit_price))
                    to_remove.append(key)
                    break

                if not tp1_hit and ((hi >= tp1) if is_long else (lo <= tp1)):
                    tp1_hit = True
                    tr["tp1_hit"] = True
                    sl = tr["sl"] = entry  # Silent SL to BE
        except Exception as e:
            logger.warning(f"Trade track error for {symbol}: {e}")

    for k in to_remove:
        active.pop(k, None)
    return active, history, bot_state


# =========================
# ASTRO WATCH (Observation only, signals par koi asar nahin)
# =========================
def compute_astro_watch_windows(dt: datetime) -> dict:
    ref = datetime(2025, 1, 29, 12, 36, tzinfo=timezone.utc)
    synodic = 29.530588853
    days = ((dt - ref).total_seconds() / 86400.0) % synodic
    bias = "LONG" if days < synodic / 2.0 else "SHORT"
    week_num = int(days // 7) + 1
    return {"window_id": f"{dt.year}-W{week_num}-{bias}", "bias": bias,
            "days_since_new": round(days, 2), "week_num": week_num}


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

    if state.get("last_window_id") == info["window_id"]:
        return 0
    if now_ts - int(state.get("last_sent_ts", 0) or 0) < ASTRO_COOLDOWN_SEC:
        return 0
    if not send_telegram(build_astro_watch_message(info)):
        return 0
    state.update(last_window_id=info["window_id"], last_sent_ts=now_ts, last_bias=info["bias"])
    save_json(ASTRO_STATE_FILE, state)
    return 1


# =========================
# SIGNAL LOGIC
# =========================
def get_1h_bias(symbol: str) -> Dict[str, bool]:
    """breakout: 1H against na ho. pullback: 1H poora aligned ho."""
    out = {"bo_long": False, "bo_short": False, "pb_long": False, "pb_short": False}
    df = fetch_candles(symbol, "1H", CANDLE_LIMIT_1H)
    if df.empty or len(df) < 210:
        return out
    df = enrich(df)
    c, old = df.iloc[-2], df.iloc[-5]
    out["bo_long"] = c["close"] > c["ema50"] and c["ema21"] > old["ema21"]
    out["bo_short"] = c["close"] < c["ema50"] and c["ema21"] < old["ema21"]
    out["pb_long"] = c["ema50"] > c["ema200"] and c["close"] >= c["ema50"] * (1 - PULLBACK_TOLERANCE)
    out["pb_short"] = c["ema50"] < c["ema200"] and c["close"] <= c["ema50"] * (1 + PULLBACK_TOLERANCE)
    return out


def candle_stats(c: pd.Series) -> Tuple[float, float, float]:
    rng = max(float(c["high"] - c["low"]), 1e-12)
    body = abs(float(c["close"] - c["open"])) / rng
    vol = 0.0 if math.isnan(c["vol_ratio"]) else float(c["vol_ratio"])
    return rng, body, vol


def detect_breakout(df: pd.DataFrame) -> Tuple[Optional[str], Optional[float]]:
    c = df.iloc[-2]
    prev_atr = float(df["atr14"].iloc[-3])
    window = df.iloc[-(BO_LOOKBACK + 2):-2]      # breakout candle se pehle
    range_high = float(window["high"].max())
    range_low = float(window["low"].min())
    rng, body, vol = candle_stats(c)

    if not (BO_MIN_RANGE_ATR * prev_atr <= rng <= BO_MAX_RANGE_ATR * prev_atr):
        return None, None
    if body < BO_MIN_BODY_RATIO or vol < BO_VOL_RATIO_MIN:
        return None, None
    if not (c["adx"] >= BO_ADX_MIN and c["adx"] > df["adx"].iloc[-5]):
        return None, None

    close = float(c["close"])
    if (close > range_high and close > c["open"] and c["plus_di"] > c["minus_di"]
            and BO_RSI_LONG[0] <= c["rsi14"] <= BO_RSI_LONG[1]
            and close - range_high <= BO_MAX_EXTENSION_ATR * prev_atr):
        return "LONG", range_high
    if (close < range_low and close < c["open"] and c["minus_di"] > c["plus_di"]
            and BO_RSI_SHORT[0] <= c["rsi14"] <= BO_RSI_SHORT[1]
            and range_low - close <= BO_MAX_EXTENSION_ATR * prev_atr):
        return "SHORT", range_low
    return None, None


def detect_pullback(df: pd.DataFrame) -> Tuple[Optional[str], str]:
    c, p = df.iloc[-2], df.iloc[-3]

    # Sideways filter
    if not (c["adx"] >= PB_ADX_MIN and c["chop"] <= PB_CHOP_MAX
            and abs(c["ema21"] - c["ema50"]) >= PB_MIN_EMA_GAP_ATR * c["atr14"]):
        return None, "sideways"

    ema21 = float(c["ema21"])
    touched = (c["low"] <= ema21 * (1 + PULLBACK_TOLERANCE)
               and c["high"] >= ema21 * (1 - PULLBACK_TOLERANCE))
    if not touched:
        return None, "no_pullback"

    _, body, vol = candle_stats(c)
    if body < PB_MIN_BODY_RATIO or vol < PB_VOL_RATIO_MIN:
        return None, "weak_candle_or_volume"

    if (c["ema21"] > c["ema50"] > c["ema200"] and c["plus_di"] > c["minus_di"]
            and c["close"] > c["open"] and c["close"] > p["high"]
            and c["close"] > ema21
            and PB_RSI_LONG[0] <= c["rsi14"] <= PB_RSI_LONG[1]):
        return "LONG", ""
    if (c["ema21"] < c["ema50"] < c["ema200"] and c["minus_di"] > c["plus_di"]
            and c["close"] < c["open"] and c["close"] < p["low"]
            and c["close"] < ema21
            and PB_RSI_SHORT[0] <= c["rsi14"] <= PB_RSI_SHORT[1]):
        return "SHORT", ""
    return None, "no_confirmation"


def check_symbol(symbol: str, bot_state: dict) -> Tuple[Optional[dict], Optional[str]]:
    df = fetch_candles(symbol, "15m", CANDLE_LIMIT_15M)
    if df.empty or len(df) < 210:
        return None, "insufficient_data"
    df = enrich(df)
    c = df.iloc[-2]  # last closed candle

    engine = "BREAKOUT"
    side, level = detect_breakout(df)
    if not side:
        engine = "PULLBACK"
        side, reason = detect_pullback(df)
        if not side:
            return None, reason
        level = float(c["ema21"])

    bias = get_1h_bias(symbol)
    prefix = "bo" if engine == "BREAKOUT" else "pb"
    if not bias[f"{prefix}_{side.lower()}"]:
        return None, "h1_mismatch"

    now_ts = int(time.time())
    cd_key = f"{symbol}:{side}"
    if now_ts - int(bot_state.get("signal_cooldowns", {}).get(cd_key, 0) or 0) < SIGNAL_COOLDOWN_SEC:
        return None, "signal_cooldown"
    st = bot_state.get("sl_streaks", {}).get(cd_key, {})
    if st.get("count", 0) and now_ts - int(st.get("last_sl_ts", 0) or 0) < SINGLE_SL_WAIT_SEC:
        return None, "sl_1h_wait"

    funding = fetch_funding_rate(symbol)
    if USE_FUNDING_GUARD and funding is not None:
        if (side == "LONG" and funding > MAX_FUNDING_LONG_PCT) or \
           (side == "SHORT" and funding < MIN_FUNDING_SHORT_PCT):
            return None, "funding_squeeze_guard"

    close = float(c["close"])
    atr_val = float(c["atr14"])
    sign = 1 if side == "LONG" else -1

    if engine == "BREAKOUT":
        # SL: ATR ya breakout candle ke beech (jo tight ho), noise se kam az kam 1 ATR door
        candle_stop = float(c["low"] if sign == 1 else c["high"]) - sign * SL_BUFFER_ATR * atr_val
        dist = min(sign * (close - candle_stop), SL_ATR_MULT * atr_val)
        sl = close - sign * max(dist, atr_val)
    else:
        swing = df.iloc[-(SWING_LOOKBACK + 2):-1]  # signal candle shamil
        if sign == 1:
            sl = min(close - SL_ATR_MULT * atr_val, float(swing["low"].min())) - SL_BUFFER_ATR * atr_val
        else:
            sl = max(close + SL_ATR_MULT * atr_val, float(swing["high"].max())) + SL_BUFFER_ATR * atr_val

    risk = sign * (close - sl)
    if risk <= 0 or risk > MAX_RISK_ATR * atr_val:
        return None, "invalid_risk"

    return {
        "symbol": symbol, "side": side, "entry": close, "sl": sl,
        "tp1": close + sign * risk * TP1_R, "tp2": close + sign * risk * TP2_R,
        "level": level, "rsi": float(c["rsi14"]), "adx": float(c["adx"]),
        "chop": float(c["chop"]), "vol_ratio": float(c["vol_ratio"]),
        "funding": funding, "opened_ts": now_ts, "engine": engine,
        "status": "OPEN", "tp1_hit": False,
    }, None


def format_signal_msg(sig: dict) -> str:
    icon = "🟢 LONG" if sig["side"] == "LONG" else "🔴 SHORT"
    if sig["engine"] == "BREAKOUT":
        title, level_txt = "⚡ BREAKOUT (Move Start)", "Breakout Level"
    else:
        title, level_txt = "🎯 TREND PULLBACK", "EMA21 Level"
    fund_txt = f"{sig['funding']:.4f}%" if sig["funding"] is not None else "N/A"
    return (
        f"{title} | 15M | {VERSION}\n\n"
        f"Coin: {sig['symbol']} ({icon})\n"
        f"{level_txt}: {fmt_price(sig['level'])}\n\n"
        f"Entry (15M Close): {fmt_price(sig['entry'])}\n"
        f"Stop Loss: {fmt_price(sig['sl'])}\n"
        f"TP1 ({TP1_R}R): {fmt_price(sig['tp1'])}\n"
        f"TP2 ({TP2_R}R): {fmt_price(sig['tp2'])}\n\n"
        f"ADX: {sig['adx']:.1f} | CHOP: {sig['chop']:.1f}\n"
        f"Volume: x{sig['vol_ratio']:.2f} | RSI: {sig['rsi']:.1f}\n"
        f"Funding Rate: {fund_txt}\n\n"
        f"Risk Note: TP1 par partial profit + break-even SL, position size manage karein."
    )


def summarize_history(history: list) -> str:
    parts = []
    for engine in ("BREAKOUT", "PULLBACK"):
        rows = [x for x in history if isinstance(x, dict) and x.get("engine") == engine]
        n = {s: sum(1 for x in rows if x.get("status") == s) for s in ("TP2", "BE", "SL")}
        parts.append(f"{engine}[TP2:{n['TP2']} BE:{n['BE']} SL:{n['SL']}]")
    return " ".join(parts)


def main():
    logger.info(f"Running Signal Bot {VERSION} (No-Sideways + Breakout)")

    bot_state = load_json(BOT_STATE_FILE, {})
    active = load_json(ACTIVE_TRADES_FILE, {})
    history = load_json(TRADE_HISTORY_FILE, [])
    bot_state = bot_state if isinstance(bot_state, dict) else {}
    active = active if isinstance(active, dict) else {}
    history = history if isinstance(history, list) else []

    active, history, bot_state = update_active_trades(active, history, bot_state)
    save_json(ACTIVE_TRADES_FILE, active)
    save_json(TRADE_HISTORY_FILE, history)
    save_json(BOT_STATE_FILE, bot_state)

    symbols = select_symbols()
    logger.info(f"Scanning {len(symbols)} symbols: {', '.join(symbols)}")

    skips: Dict[str, int] = {}
    matches = sent = 0
    for sym in symbols:
        # Jab tak coin ka trade open hai, naya signal nahin
        if any(t.get("symbol") == sym for t in active.values()):
            skips["trade_open"] = skips.get("trade_open", 0) + 1
            continue
        try:
            sig, reason = check_symbol(sym, bot_state)
        except Exception as e:
            logger.warning(f"Scan error {sym}: {e}")
            sig, reason = None, "error"
        if reason:
            skips[reason] = skips.get(reason, 0) + 1
            continue
        matches += 1
        if send_telegram(format_signal_msg(sig)):
            sent += 1
            bot_state.setdefault("signal_cooldowns", {})[f"{sym}:{sig['side']}"] = int(time.time())
            active[f"{sym}:{sig['opened_ts']}"] = sig
            save_json(ACTIVE_TRADES_FILE, active)
            save_json(BOT_STATE_FILE, bot_state)

    astro_sent = run_astro_watch_check()
    logger.info(f"Astro watch check done. Sent={astro_sent}")
    logger.info(f"Scan done. Matches={matches}, Sent={sent} | Skips={skips}")
    logger.info(f"Performance -> {summarize_history(history)}")


if __name__ == "__main__":
    main()
