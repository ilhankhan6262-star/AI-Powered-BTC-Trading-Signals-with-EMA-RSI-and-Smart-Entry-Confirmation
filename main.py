import os
import json
import time
import math
import logging
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import numpy as np


# ============================================================
# SIMPLE TREND PULLBACK BOT v8.4 (ADAPTIVE PULLBACK & MOMENTUM)
# Clean, Balanced Strategy on 15M Candle Close:
# 1. Trend + Slope Filter: EMA(50) vs EMA(200) + EMA(50) slope check
# 2. Pullback Zone: Adaptive touch near EMA(21) + healthy RSI(14) + chase guard
# 3. Confirmation: Balanced close quality + volume >= 1.15x + 24h & funding guards
# 4. Balanced SL & Realistic Market-Aware TP1/TP2:
#    - SL with ATR breathing room + capped at MAX_SL_PCT
#    - TP1 & TP2 adapted to ATR and capped before nearest swing high/low
# + Separate Observation-Only ASTRO_WATCH Alert (7D + 15D Rough Estimate)
# Bitget USDT-M Futures | ALERT ONLY
# ============================================================


BOT_VERSION = "v8.4"
BASE_URL = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

STATE_FILE = os.getenv("STATE_FILE", "bot_state.json")
ACTIVE_TRADES_FILE = os.getenv("ACTIVE_TRADES_FILE", "active_trades_state.json")
TRADE_HISTORY_FILE = os.getenv("TRADE_HISTORY_FILE", "trade_history.json")
ASTRO_STATE_FILE = os.getenv("ASTRO_STATE_FILE", "astro_watch_state.json")

TOKEN = (
    os.getenv("TELEGRAM_BOT_TOKEN")
    or os.getenv("TELEGRAM_TOKEN")
    or ""
).strip()

CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID")
    or os.getenv("CHAT_ID")
    or ""
).strip()

GOLD = "XAUUSDT"
TOP_N = 10

MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "10000000"))
CANDLE_LIMIT = 300

MAX_WORKERS = max(1, int(os.getenv("MAX_WORKERS", "2")))
API_INTERVAL = float(os.getenv("API_MIN_INTERVAL", "0.35"))
DIRECTION_COOLDOWN_SEC = int(os.getenv("DIRECTION_COOLDOWN_SEC", "5400"))
ASTRO_COOLDOWN_SEC = int(os.getenv("ASTRO_COOLDOWN_SEC", str(24 * 3600)))

TIMEOUT = 20
RETRIES = 4


# ============================================================
# STRATEGY PARAMETERS v8.4 (15M CLOSE)
# ============================================================

PULLBACK_TOLERANCE_ATR = float(os.getenv("PULLBACK_TOLERANCE_ATR", "0.38"))
MAX_CHASE_ATR = float(os.getenv("MAX_CHASE_ATR", "0.68"))
MIN_BODY_RATIO = float(os.getenv("MIN_BODY_RATIO", "0.40"))
MIN_VOLUME_RATIO = float(os.getenv("MIN_VOLUME_RATIO", "1.15"))
STRONG_CANDLE_VOL_FLOOR = float(os.getenv("STRONG_CANDLE_VOL_FLOOR", "1.05"))
MAX_FUNDING_ABS = float(os.getenv("MAX_FUNDING_ABS", "0.0012"))

LONG_MIN_CLV = float(os.getenv("LONG_MIN_CLV", "0.54"))
SHORT_MAX_CLV = float(os.getenv("SHORT_MAX_CLV", "0.46"))

LONG_RSI_MIN = float(os.getenv("LONG_RSI_MIN", "38.0"))
LONG_RSI_MAX = float(os.getenv("LONG_RSI_MAX", "63.0"))
SHORT_RSI_MIN = float(os.getenv("SHORT_RSI_MIN", "37.0"))
SHORT_RSI_MAX = float(os.getenv("SHORT_RSI_MAX", "62.0"))

MAX_24H_CHANGE_PCT = float(os.getenv("MAX_24H_CHANGE_PCT", "32.0"))

SL_ATR_MULT = float(os.getenv("SL_ATR_MULT", "1.45"))
SWING_SL_BUFFER_ATR = float(os.getenv("SWING_SL_BUFFER_ATR", "0.40"))
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0040"))
GOLD_MIN_SL_PCT = float(os.getenv("GOLD_MIN_SL_PCT", "0.0020"))
MAX_SL_PCT = float(os.getenv("MAX_SL_PCT", "0.0320"))

# Realistic market-adaptive TP caps
MAX_TP1_ATR_MULT = float(os.getenv("MAX_TP1_ATR_MULT", "1.35"))
MAX_TP2_ATR_MULT = float(os.getenv("MAX_TP2_ATR_MULT", "2.35"))
MIN_TP1_RISK_RATIO = float(os.getenv("MIN_TP1_RISK_RATIO", "0.65"))
SWING_CUSHION_PCT = float(os.getenv("SWING_CUSHION_PCT", "0.0035"))

RR_TP1 = float(os.getenv("RR_TP1", "1.2"))
RR_TP2 = float(os.getenv("RR_TP2", "2.0"))
SWING_LOOKBACK = int(os.getenv("SWING_LOOKBACK", "24"))


# ============================================================
# SYMBOL FILTERS
# ============================================================

PREFERRED = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT"
]

EXCLUDED_BASES = {
    "USDT", "USDC", "BUSD", "FDUSD", "TUSD", "USDE", "DAI",
    "USDD", "UST", "EUR", "GBP", "JPY", "XAG"
}

BLOCKED_BASES = set(
    """
    NVDA TSLA AAPL MSFT AMZN META GOOG GOOGL
    SNDK SOXL SOXS SPCX KORU SNXX MU SKHY
    SKHYNIX OPENAI QQQ MSTR AMD TQQQ SQQQ
    UPRO SPXU UVXY SVXY LABU LABD NVDL NVDU
    TSLL TSLS CONL CONI FNGU FNGD BITX ETHU
    ETHD YINN YANG ARKK IWM SPY DIA VXX
    """.split()
)

BLOCKED_SYMBOLS = {base + "USDT" for base in BLOCKED_BASES}

BLOCKED_TERMS = (
    "tokenized stock", "tokenised stock", "stock token", "equity token",
    "share token", "stock", "equity", "shares", "etf", "leveraged",
    "inverse etf", "exchange traded fund", "ultra long", "ultra short",
    "commodity", "forex"
)

BLOCKED_SUFFIXES = (
    "3LUSDT", "3SUSDT", "5LUSDT", "5SUSDT", "2LUSDT", "2SUSDT",
    "BULLUSDT", "BEARUSDT", "UPUSDT", "DOWNUSDT"
)


# ============================================================
# LOGGING AND SESSION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("simple-pullback-bot")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SimplePullbackBot/8.4"})

API_LOCK = threading.Lock()
LAST_API_CALL = 0.0


# ============================================================
# API REQUEST WITH RATE LIMITING
# ============================================================

def api_get(path, params=None):
    global LAST_API_CALL
    last_error = None

    for attempt in range(RETRIES):
        wait = min(2 ** (attempt + 1), 30)
        try:
            with API_LOCK:
                delay = API_INTERVAL - (time.monotonic() - LAST_API_CALL)
                if delay > 0:
                    time.sleep(delay)

                response = SESSION.get(BASE_URL + path, params=params, timeout=TIMEOUT)
                LAST_API_CALL = time.monotonic()

            if response.status_code == 400:
                raise ValueError(f"Bitget HTTP 400: {path} | {response.text[:300]}")
            if response.status_code == 429:
                raise requests.HTTPError("Bitget rate limit 429")
            if response.status_code in (500, 502, 503, 504):
                raise requests.HTTPError(f"Bitget server error {response.status_code}")

            response.raise_for_status()
            payload = response.json()

            if str(payload.get("code")) != "00000":
                code = str(payload.get("code"))
                msg = str(payload.get("msg"))
                raise RuntimeError(f"Bitget API error {code}: {msg}")

            return payload.get("data", [])
        except Exception as exc:
            last_error = exc
            if attempt + 1 < RETRIES:
                time.sleep(wait)

    raise RuntimeError(f"Bitget request failed: {path}: {last_error}")


# ============================================================
# CONTRACTS, TICKERS, 24H CHANGE & FUNDING RATE FETCHER
# ============================================================

def get_contracts_tickers():
    contracts = api_get("/api/v2/mix/market/contracts", {"productType": PRODUCT_TYPE})
    tickers = api_get("/api/v2/mix/market/tickers", {"productType": PRODUCT_TYPE})
    return contracts, tickers


def get_24h_change_map(tickers):
    change_map = {}
    if not isinstance(tickers, list):
        return change_map
    for item in tickers:
        sym = str(item.get("symbol", "")).upper()
        if not sym:
            continue
        raw_chg = item.get("change24h")
        if raw_chg is None or raw_chg == "":
            raw_chg = item.get("chgUtc")
        if raw_chg is not None and raw_chg != "":
            try:
                val = float(raw_chg)
                change_map[sym] = val * 100.0 if abs(val) < 5.0 else val
            except (TypeError, ValueError):
                continue
    return change_map


def get_funding_rates(tickers=None, symbols=None):
    funding_map = {}
    try:
        ticker_rows = tickers
        if ticker_rows is None:
            ticker_rows = api_get("/api/v2/mix/market/tickers", {"productType": PRODUCT_TYPE})

        if isinstance(ticker_rows, list):
            for item in ticker_rows:
                sym = str(item.get("symbol", "")).upper()
                raw_rate = item.get("fundingRate")
                if sym and raw_rate is not None and raw_rate != "":
                    try:
                        funding_map[sym] = float(raw_rate)
                    except (TypeError, ValueError):
                        continue

        if not funding_map and symbols:
            for sym in symbols:
                try:
                    res = api_get(
                        "/api/v2/mix/market/current-fund-rate",
                        {"symbol": sym, "productType": PRODUCT_TYPE},
                    )
                    if isinstance(res, list) and res:
                        raw_rate = res[0].get("fundingRate")
                        if raw_rate is not None and raw_rate != "":
                            funding_map[sym] = float(raw_rate)
                    elif isinstance(res, dict) and res.get("fundingRate") is not None:
                        funding_map[sym] = float(res["fundingRate"])
                except Exception as sym_exc:
                    log.debug("Funding fallback failed for %s: %s", sym, sym_exc)
    except Exception as exc:
        log.warning("Could not fetch funding rates: %s", exc)
    return funding_map


def valid_crypto_contract(contract):
    symbol = str(contract.get("symbol", "")).upper()
    base = str(contract.get("baseCoin", "")).upper()
    quote = str(contract.get("quoteCoin", "")).upper()

    if not symbol.endswith("USDT") or quote != "USDT" or not base:
        return False
    if base in EXCLUDED_BASES or base in BLOCKED_BASES or symbol in BLOCKED_SYMBOLS:
        return False
    if any(symbol.endswith(suffix) for suffix in BLOCKED_SUFFIXES):
        return False
    if any(term in str(contract).lower() for term in BLOCKED_TERMS):
        return False
    return True


def select_symbols(contracts=None, tickers=None):
    if contracts is None or tickers is None:
        contracts, tickers = get_contracts_tickers()
    contract_map = {str(c.get("symbol", "")).upper(): c for c in contracts if c.get("symbol")}
    ticker_map = {str(t.get("symbol", "")).upper(): t for t in tickers if t.get("symbol")}

    gold_ok = bool(GOLD in contract_map and GOLD in ticker_map)
    ranked = []

    for symbol, contract in contract_map.items():
        if symbol == GOLD or not valid_crypto_contract(contract):
            continue
        ticker = ticker_map.get(symbol)
        if not ticker:
            continue
        try:
            volume = float(ticker.get("quoteVolume", 0) or 0)
            price = float(ticker.get("lastPr", 0) or 0)
        except (TypeError, ValueError):
            continue

        if price > 0 and volume >= MIN_QUOTE_VOLUME:
            ranked.append((symbol, volume))

    ranked_dict = dict(ranked)
    selected = [s for s in PREFERRED if s in ranked_dict][:TOP_N]
    for symbol, volume in sorted(ranked, key=lambda x: x[1], reverse=True):
        if len(selected) >= TOP_N:
            break
        if symbol not in selected:
            selected.append(symbol)

    return ([GOLD] if gold_ok else []) + selected


# ============================================================
# INDICATORS & ADAPTIVE PULLBACK ENGINE v8.4 (15M CLOSE)
# ============================================================

def add_indicators(df):
    df = df.copy()
    for period in (21, 50, 200):
        df[f"ema{period}"] = df.close.ewm(span=period, adjust=False).mean()

    delta = df.close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    prev_close = df.close.shift(1)
    true_range = pd.concat(
        [df.high - df.low, (df.high - prev_close).abs(), (df.low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    avg_vol = df.volume.rolling(20, min_periods=10).mean()
    df["volume_ratio"] = (df.volume / avg_vol.replace(0, np.nan)).fillna(0)

    candle_range = (df.high - df.low).replace(0, np.nan)
    df["body_ratio"] = ((df.close - df.open).abs() / candle_range).fillna(0)
    df["clv"] = ((df.close - df.low) / candle_range).fillna(0.5)
    return df


def fetch_candles(symbol, granularity, limit=CANDLE_LIMIT):
    data = api_get(
        "/api/v2/mix/market/candles",
        {"symbol": symbol, "productType": PRODUCT_TYPE, "granularity": granularity, "limit": str(limit)},
    )
    if not data:
        raise RuntimeError(f"No candle data: {symbol} {granularity}")

    rows = [
        [int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6]) if len(r) > 6 else 0.0]
        for r in data
        if len(r) >= 6
    ]
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"])

    intervals = {"5m": 300000, "15m": 900000, "1H": 3600000, "4H": 14400000}
    now_ms = int(time.time() * 1000)
    df = df[df.timestamp + intervals.get(granularity, 300000) <= now_ms].copy()

    if len(df) < 210:
        raise RuntimeError(f"Not enough closed candles for {symbol} {granularity}: {len(df)}")

    return add_indicators(df.reset_index(drop=True))


def analyze_symbol_simple_pullback(symbol, d15, funding_rate, change_24h_pct=0.0):
    """
    Upgraded v8.4 adaptive trend-following pullback strategy on 15M candle close
    with balanced volume/pullback filters and realistic, market-aware TP1/TP2
    targets capped to ATR & nearby swing levels.
    """
    reasons = {
        "no_trend_or_pullback": 0,
        "chasing_entry_skip": 0,
        "weak_candle_or_volume": 0,
        "extreme_funding_skip": 0,
        "overextended_24h_skip": 0,
        "sl_too_wide_skip": 0,
        "tp_room_too_tight": 0,
    }

    c15 = d15.iloc[-1]
    prev1 = d15.iloc[-2]
    prev2 = d15.iloc[-3]

    entry = float(c15.close)
    atr = max(float(c15.atr), entry * 0.001)
    ema21 = float(c15.ema21)
    ema50 = float(c15.ema50)
    ema50_prev = float(d15.iloc[-4].ema50)
    ema200 = float(c15.ema200)
    rsi = float(c15.rsi)
    vol_ratio = float(c15.volume_ratio)
    body_ratio = float(c15.body_ratio)
    clv = float(c15.clv)

    recent_low = min(float(c15.low), float(prev1.low), float(prev2.low))
    recent_high = max(float(c15.high), float(prev1.high), float(prev2.high))

    side = None

    bull_trend = (ema50 >= ema200 * 0.996) and (ema50 >= ema50_prev * 0.9985)
    bear_trend = (ema50 <= ema200 * 1.004) and (ema50 <= ema50_prev * 1.0015)

    if (
        bull_trend
        and entry > ema50 * 0.997
        and recent_low <= ema21 + PULLBACK_TOLERANCE_ATR * atr
        and entry >= ema21 - 0.35 * atr
        and float(c15.close) > float(c15.open)
        and clv >= LONG_MIN_CLV
        and LONG_RSI_MIN <= rsi <= LONG_RSI_MAX
    ):
        side = "LONG"

    elif (
        bear_trend
        and entry < ema50 * 1.003
        and recent_high >= ema21 - PULLBACK_TOLERANCE_ATR * atr
        and entry <= ema21 + 0.35 * atr
        and float(c15.close) < float(c15.open)
        and clv <= SHORT_MAX_CLV
        and SHORT_RSI_MIN <= rsi <= SHORT_RSI_MAX
    ):
        side = "SHORT"

    if side is None:
        reasons["no_trend_or_pullback"] += 1
        return [], reasons

    if side == "LONG" and change_24h_pct > MAX_24H_CHANGE_PCT:
        reasons["overextended_24h_skip"] += 1
        return [], reasons
    if side == "SHORT" and change_24h_pct < -MAX_24H_CHANGE_PCT:
        reasons["overextended_24h_skip"] += 1
        return [], reasons

    if side == "LONG" and entry > ema21 + MAX_CHASE_ATR * atr:
        reasons["chasing_entry_skip"] += 1
        return [], reasons
    if side == "SHORT" and entry < ema21 - MAX_CHASE_ATR * atr:
        reasons["chasing_entry_skip"] += 1
        return [], reasons

    if side == "LONG" and funding_rate > MAX_FUNDING_ABS:
        reasons["extreme_funding_skip"] += 1
        return [], reasons
    if side == "SHORT" and funding_rate < -MAX_FUNDING_ABS:
        reasons["extreme_funding_skip"] += 1
        return [], reasons

    clean_candle = (
        body_ratio >= 0.48
        and ((clv >= 0.64) if side == "LONG" else (clv <= 0.36))
    )
    volume_ok = (vol_ratio >= MIN_VOLUME_RATIO) or (
        clean_candle and (vol_ratio >= STRONG_CANDLE_VOL_FLOOR)
    )

    if body_ratio < MIN_BODY_RATIO or not volume_ok:
        reasons["weak_candle_or_volume"] += 1
        return [], reasons

    min_pct = GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT
    base_risk = max(SL_ATR_MULT * atr, entry * min_pct)
    swing_window = d15.iloc[-SWING_LOOKBACK:]

    if side == "LONG":
        structural_stop = min(recent_low, ema21) - SWING_SL_BUFFER_ATR * atr
        sl = min(entry - base_risk, structural_stop)
        risk = max(entry - sl, entry * min_pct)
        if (risk / entry) > MAX_SL_PCT:
            reasons["sl_too_wide_skip"] += 1
            return [], reasons
        sl = entry - risk

        # Realistic TP1 & TP2: bounded by RR, ATR reach, and nearest resistance swing high
        raw_tp1 = min(entry + RR_TP1 * risk, entry + MAX_TP1_ATR_MULT * atr)
        raw_tp2 = min(entry + RR_TP2 * risk, entry + MAX_TP2_ATR_MULT * atr)

        nearest_resistance = float(swing_window.high.max())
        if nearest_resistance > entry * 1.002:
            capped_resistance = nearest_resistance * (1.0 - SWING_CUSHION_PCT)
            if capped_resistance > entry:
                raw_tp1 = min(raw_tp1, capped_resistance)
                raw_tp2 = min(raw_tp2, max(capped_resistance, nearest_resistance * 0.999))

        if raw_tp2 < raw_tp1:
            raw_tp2 = raw_tp1

        if (raw_tp1 - entry) < (MIN_TP1_RISK_RATIO * risk):
            reasons["tp_room_too_tight"] += 1
            return [], reasons

        tp1 = raw_tp1
        tp2 = raw_tp2
        tp1_r = (tp1 - entry) / risk
        tp2_r = (tp2 - entry) / risk
        trend_label = "Uptrend (EMA50 >= EMA200)"
    else:
        structural_stop = max(recent_high, ema21) + SWING_SL_BUFFER_ATR * atr
        sl = max(entry + base_risk, structural_stop)
        risk = max(sl - entry, entry * min_pct)
        if (risk / entry) > MAX_SL_PCT:
            reasons["sl_too_wide_skip"] += 1
            return [], reasons
        sl = entry + risk

        # Realistic TP1 & TP2: bounded by RR, ATR reach, and nearest support swing low
        raw_tp1 = max(entry - RR_TP1 * risk, entry - MAX_TP1_ATR_MULT * atr)
        raw_tp2 = max(entry - RR_TP2 * risk, entry - MAX_TP2_ATR_MULT * atr)

        nearest_support = float(swing_window.low.min())
        if nearest_support < entry * 0.998:
            capped_support = nearest_support * (1.0 + SWING_CUSHION_PCT)
            if capped_support < entry:
                raw_tp1 = max(raw_tp1, capped_support)
                raw_tp2 = max(raw_tp2, min(capped_support, nearest_support * 1.001))

        if raw_tp2 > raw_tp1:
            raw_tp2 = raw_tp1

        if (entry - raw_tp1) < (MIN_TP1_RISK_RATIO * risk):
            reasons["tp_room_too_tight"] += 1
            return [], reasons

        tp1 = raw_tp1
        tp2 = raw_tp2
        tp1_r = (entry - tp1) / risk
        tp2_r = (entry - tp2) / risk
        trend_label = "Downtrend (EMA50 <= EMA200)"

    sl_pct = (risk / entry) * 100.0

    signal = {
        "engine": "SIMPLE_PULLBACK",
        "symbol": symbol,
        "side": side,
        "score": 10,
        "entry": entry,
        "sl": sl,
        "sl_pct": sl_pct,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp2,
        "tp1_r": tp1_r,
        "tp2_r": tp2_r,
        "candle_ts": int(c15.timestamp),
        "rsi15": rsi,
        "volume_ratio15": vol_ratio,
        "ema21": ema21,
        "change_24h": change_24h_pct,
        "trend_label": trend_label,
        "confirmation": f"15M Close Pullback to EMA21 ({fmt(ema21)}) in {trend_label}",
        "funding_rate": funding_rate,
    }
    return [signal], reasons


# ============================================================
# SEPARATE OBSERVATION-ONLY ASTRO WATCH (7D + 15D ROUGH ESTIMATE)
# ============================================================

def compute_astro_watch_windows(symbol, close_price, atr_val, now_ts=None):
    ts = int(time.time()) if now_ts is None else int(now_ts)
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)

    synodic_month = 29.530588
    known_new_moon = datetime(2026, 1, 18, 19, 52, tzinfo=timezone.utc).timestamp()
    days_since_new = ((ts - known_new_moon) / 86400.0) % synodic_month

    if days_since_new < (synodic_month * 0.5):
        bias = "LONG"
        cycle_label = "Waxing Lunar Window"
    else:
        bias = "SHORT"
        cycle_label = "Waning Lunar Window"

    safe_price = max(float(close_price), 1e-8)
    safe_atr = max(float(atr_val), safe_price * 0.005)

    est_7d_move = safe_atr * math.sqrt(7.0) * 2.2
    est_15d_move = safe_atr * math.sqrt(15.0) * 2.2

    if bias == "LONG":
        est_7d_level = safe_price + est_7d_move
        est_15d_level = safe_price + est_15d_move
    else:
        est_7d_level = max(1e-8, safe_price - est_7d_move)
        est_15d_level = max(1e-8, safe_price - est_15d_move)

    window_id = f"{dt.year}-W{int(days_since_new // 7) + 1}-{bias}"

    return {
        "window_id": window_id,
        "symbol": symbol,
        "bias": bias,
        "cycle_label": cycle_label,
        "current_price": safe_price,
        "est_7d_level": est_7d_level,
        "est_15d_level": est_15d_level,
        "utc_str": dt.strftime("%Y-%m-%d %H:%M UTC"),
    }


def build_astro_watch_message(watch):
    return (
        f"🔮 ASTRO WATCH (OBSERVATION ONLY — NOT A TRADE SIGNAL)\n\n"
        f"Coin: {watch['symbol']} ({watch['bias']} Bias)\n"
        f"Cycle Window: {watch['cycle_label']} ({watch['utc_str']})\n"
        f"Reference Price: {fmt(watch['current_price'])}\n"
        f"7-Day (1 Hafta) Rough Est. Level: {fmt(watch['est_7d_level'])}\n"
        f"15-Day Rough Est. Level: {fmt(watch['est_15d_level'])}\n\n"
        f"Note: Yeh sirf time/cycle observation aur rough volatility estimate hai; "
        f"asli trades Simple Trend Pullback (15M Close) setup par hi depend karte hain."
    )


def run_astro_watch_check(symbols, price_map, now_ts):
    if not symbols or not price_map:
        return 0
    astro_state = load_state(ASTRO_STATE_FILE, dict)
    if not isinstance(astro_state, dict):
        astro_state = {}

    sent = 0
    changed = False

    ref_sym = "BTCUSDT" if "BTCUSDT" in price_map else symbols[0]
    p_info = price_map.get(ref_sym)
    if not p_info or float(p_info.get("close", 0.0) or 0.0) <= 0:
        return 0

    watch = compute_astro_watch_windows(
        symbol=ref_sym,
        close_price=float(p_info["close"]),
        atr_val=float(p_info.get("atr15", p_info["close"] * 0.01) or p_info["close"] * 0.01),
        now_ts=now_ts,
    )

    state_key = f"ASTRO:{ref_sym}"
    last_entry = astro_state.get(state_key)
    last_win = ""
    last_ts = 0
    if isinstance(last_entry, dict):
        last_win = str(last_entry.get("window_id", ""))
        last_ts = int(last_entry.get("ts", 0) or 0)

    if watch["window_id"] != last_win and (now_ts - last_ts) >= ASTRO_COOLDOWN_SEC:
        if send_telegram(build_astro_watch_message(watch)):
            astro_state[state_key] = {"window_id": watch["window_id"], "ts": now_ts}
            changed = True
            sent += 1

    if changed:
        save_state(astro_state, ASTRO_STATE_FILE)

    return sent


# ============================================================
# STATE, TP1/TP2/SL TRACKER, HISTORY & TELEGRAM DISPATCH
# ============================================================

def load_state(path, default_type=dict):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if default_type is list and isinstance(data, list):
                return data
            if default_type is dict and isinstance(data, dict):
                return data
            return default_type()
    except Exception:
        return default_type()


def save_state(state, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def fmt(val):
    val = float(val)
    return f"{val:,.2f}" if val >= 1000 else f"{val:.5f}".rstrip("0").rstrip(".")


def record_trade_outcome(history, trade, outcome, exit_price):
    if not isinstance(history, list):
        return
    history.append({
        "ts": int(time.time()),
        "symbol": trade.get("symbol"),
        "engine": trade.get("engine", "SIMPLE_PULLBACK"),
        "side": trade.get("side"),
        "entry": float(trade.get("entry", 0) or 0),
        "exit": float(exit_price),
        "outcome": outcome,
    })
    if len(history) > 250:
        del history[:-250]


def summarize_history_by_engine(history):
    if not isinstance(history, list) or not history:
        return "No closed trade stats yet"
    stats = {}
    for item in history:
        eng = str(item.get("engine", "SIMPLE_PULLBACK"))
        out = str(item.get("outcome", ""))
        row = stats.setdefault(eng, {"TP1": 0, "TP2": 0, "SL": 0})
        if out in row:
            row[out] += 1
    parts = []
    for eng, c in sorted(stats.items()):
        parts.append(f"{eng}[TP1:{c['TP1']} TP2:{c['TP2']} SL:{c['SL']}]")
    return " | ".join(parts)


def check_active_trades_for_break_even(symbol, candle_high, candle_low, close_price, active_trades_state, history):
    alerts = []
    changed = False
    history_changed = False
    if close_price <= 0 or not isinstance(active_trades_state, dict):
        return alerts, changed, history_changed

    high_p = candle_high if candle_high > 0 else close_price
    low_p = candle_low if candle_low > 0 else close_price

    matching_keys = [
        k for k, v in active_trades_state.items()
        if isinstance(v, dict) and (k == symbol or str(v.get("symbol", "")).upper() == symbol)
    ]

    for key in matching_keys:
        trade = active_trades_state[key]
        side = trade.get("side")
        entry = float(trade.get("entry", 0) or 0)
        tp1 = float(trade.get("tp1", 0) or 0)
        tp2 = float(trade.get("tp2", 0) or 0)
        sl = float(trade.get("sl", 0) or 0)
        be_alerted = bool(trade.get("be_alerted", False))

        if side not in ("LONG", "SHORT") or entry <= 0:
            continue

        hit_sl = (side == "LONG" and sl > 0 and low_p <= sl) or (
            side == "SHORT" and sl > 0 and high_p >= sl
        )
        hit_tp2 = (side == "LONG" and tp2 > 0 and high_p >= tp2) or (
            side == "SHORT" and tp2 > 0 and low_p <= tp2
        )

        if hit_sl:
            del active_trades_state[key]
            changed = True
            record_trade_outcome(history, trade, "SL", sl if sl > 0 else close_price)
            history_changed = True
            alerts.append(
                f"🛑 STOP LOSS HIT ALERT!\n\n"
                f"Coin: {symbol} ({side} | Simple Pullback)\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"Stop Loss Level: {fmt(sl)}\n"
                f"Current Price: {fmt(close_price)}\n\n"
                f"👉 Trade closed cleanly. Next clean 15M pullback ka intezar karein."
            )
            continue

        if hit_tp2:
            del active_trades_state[key]
            changed = True
            record_trade_outcome(history, trade, "TP2", tp2)
            history_changed = True
            alerts.append(
                f"🏆 TAKE-PROFIT 2 (FINAL TARGET) HIT!\n\n"
                f"Coin: {symbol} ({side} | Simple Pullback)\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP2 Target: {fmt(tp2)}\n"
                f"Current Price: {fmt(close_price)}\n\n"
                f"👉 Final target achieved! Trade cycle complete."
            )
            continue

        hit_tp1 = tp1 > 0 and (
            (side == "LONG" and high_p >= tp1) or (side == "SHORT" and low_p <= tp1)
        )

        if not be_alerted and hit_tp1:
            trade["be_alerted"] = True
            trade["sl"] = entry
            changed = True
            record_trade_outcome(history, trade, "TP1", tp1)
            history_changed = True
            alerts.append(
                f"🔔 BREAK-EVEN / TAKE-PROFIT 1 ALERT!\n\n"
                f"Coin: {symbol} ({side} | Simple Pullback)\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP1 Target: {fmt(tp1)} (Current: {fmt(close_price)})\n\n"
                f"👉 Action: Partial profit book karein aur SL ko Entry ({fmt(entry)}) par shift kar dein. Baaki hissa TP2 tak ride karein."
            )

    return alerts, changed, history_changed


def build_signal_message(signal):
    side_icon = "🟢 LONG" if signal["side"] == "LONG" else "🔴 SHORT"
    return (
        f"🎯 SIMPLE TREND PULLBACK SIGNAL {BOT_VERSION} (15M CLOSE)\n\n"
        f"Coin: {signal['symbol']} ({side_icon})\n"
        f"Trend: {signal['trend_label']}\n"
        f"EMA21 Pullback Level: {fmt(signal['ema21'])}\n\n"
        f"Entry (15M Close): {fmt(signal['entry'])}\n"
        f"Stop Loss: {fmt(signal['sl'])} ({signal['sl_pct']:.2f}%)\n"
        f"TP1 ({signal['tp1_r']:.1f}R): {fmt(signal['tp1'])}\n"
        f"TP2 ({signal['tp2_r']:.1f}R): {fmt(signal['tp2'])}\n\n"
        f"Volume Ratio (15M): x{signal['volume_ratio15']:.2f} | RSI (14): {signal['rsi15']:.1f}\n"
        f"24h Change: {signal['change_24h']:+.2f}% | Funding: {signal['funding_rate']*100:.4f}%\n"
        f"Setup: {signal['confirmation']}\n\n"
        f"Risk Note: TP1 par partial profit + break-even SL aur position size strictly manage karein."
    )


def send_telegram(message):
    if not TOKEN or not CHAT_ID:
        log.warning("TELEGRAM_TOKEN or CHAT_ID missing; logging signal instead:\n%s", message)
        return False
    try:
        res = SESSION.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            json={"chat_id": CHAT_ID, "text": message},
            timeout=TIMEOUT,
        )
        res.raise_for_status()
        return True
    except Exception as exc:
        log.error("Telegram failed: %s", exc)
        return False


def process_symbol(symbol, funding_map, change_map):
    try:
        d15 = fetch_candles(symbol, "15m")
        fr = funding_map.get(symbol, 0.0)
        chg_24h = change_map.get(symbol, 0.0)
        signals, reasons = analyze_symbol_simple_pullback(symbol, d15, fr, chg_24h)
        c15 = d15.iloc[-1]
        price_info = {
            "high": float(c15.high),
            "low": float(c15.low),
            "close": float(c15.close),
            "atr15": float(c15.atr),
        }
        return symbol, signals, reasons, price_info
    except Exception as exc:
        log.warning("Failed processing %s: %s", symbol, exc)
        return symbol, [], {}, {"high": 0.0, "low": 0.0, "close": 0.0, "atr15": 0.0}


def register_active_trade(active_trades, signal):
    sym = signal["symbol"]
    trade_key = f"SIMPLE_PULLBACK:{sym}:{signal['side']}:{signal['candle_ts']}"
    active_trades[trade_key] = {
        "symbol": sym,
        "engine": "SIMPLE_PULLBACK",
        "side": signal["side"],
        "entry": signal["entry"],
        "sl": signal["sl"],
        "tp1": signal["tp1"],
        "tp2": signal["tp2"],
        "be_alerted": False,
    }
    return True


def is_in_direction_cooldown(cooldowns, symbol, side, now_ts):
    dir_key = f"SIMPLE_PULLBACK:{symbol}:{side}"
    last_ts = int(cooldowns.get(dir_key, 0) or 0)
    return (now_ts - last_ts) < DIRECTION_COOLDOWN_SEC


def main():
    log.info("Running Simple Trend Pullback Bot %s (15M Close)", BOT_VERSION)
    if not TOKEN or not CHAT_ID:
        log.warning("Telegram credentials not set (TOKEN=%s, CHAT_ID=%s)", bool(TOKEN), bool(CHAT_ID))

    try:
        contracts, tickers = get_contracts_tickers()
        symbols = select_symbols(contracts=contracts, tickers=tickers)
        funding_map = get_funding_rates(tickers=tickers, symbols=symbols)
        change_map = get_24h_change_map(tickers=tickers)
        log.info("Scanning %d symbols: %s", len(symbols), ", ".join(symbols))
    except Exception as exc:
        log.error("Initialization failed: %s", exc)
        return

    bot_state = load_state(STATE_FILE, dict)
    active_trades = load_state(ACTIVE_TRADES_FILE, dict)
    trade_history = load_state(TRADE_HISTORY_FILE, list)
    dir_cooldowns = active_trades.get("_direction_cooldowns", {})
    if not isinstance(dir_cooldowns, dict):
        dir_cooldowns = {}

    now_ts = int(time.time())
    all_signals = []
    total_reasons = {}
    latest_price_map = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_symbol, s, funding_map, change_map): s for s in symbols}
        for f in as_completed(futures):
            symbol, sigs, reasons, price_info = f.result()
            latest_price_map[symbol] = price_info

            for k, v in reasons.items():
                total_reasons[k] = total_reasons.get(k, 0) + v

            close_p = float(price_info.get("close", 0.0) or 0.0)
            high_p = float(price_info.get("high", close_p) or close_p)
            low_p = float(price_info.get("low", close_p) or close_p)

            if close_p > 0:
                be_alerts, trades_changed, hist_changed = check_active_trades_for_break_even(
                    symbol, high_p, low_p, close_p, active_trades, trade_history
                )
                for alert in be_alerts:
                    if send_telegram(alert):
                        trades_changed = True
                if trades_changed:
                    save_state(active_trades, ACTIVE_TRADES_FILE)
                if hist_changed:
                    save_state(trade_history, TRADE_HISTORY_FILE)

            all_signals.extend(sigs)

    sent_count = 0
    cooldown_changed = False

    for signal in all_signals:
        sym = signal["symbol"]
        side = signal["side"]
        key = f"SIMPLE_PULLBACK:{sym}:{side}"
        ts = str(signal["candle_ts"])

        if bot_state.get(key) == ts:
            log.info("Skipping duplicate SIMPLE_PULLBACK signal for %s %s on candle %s", sym, side, ts)
            continue

        if is_in_direction_cooldown(dir_cooldowns, sym, side, now_ts):
            log.info("Skipping SIMPLE_PULLBACK %s %s due to active cooldown (%ds)", sym, side, DIRECTION_COOLDOWN_SEC)
            continue

        if send_telegram(build_signal_message(signal)):
            sent_count += 1
            bot_state[key] = ts
            save_state(bot_state, STATE_FILE)
            dir_cooldowns[f"SIMPLE_PULLBACK:{sym}:{side}"] = now_ts
            cooldown_changed = True
            register_active_trade(active_trades, signal)
            active_trades["_direction_cooldowns"] = dir_cooldowns
            save_state(active_trades, ACTIVE_TRADES_FILE)
            log.info(
                "SIMPLE_PULLBACK Signal dispatched -> %s %s | Entry=%s SL=%s (%.2f%%) TP1=%s (%.2fR) TP2=%s (%.2fR) RSI=%.1f Vol=x%.2f 24h=%+.2f%%",
                sym, side,
                fmt(signal["entry"]), fmt(signal["sl"]), signal["sl_pct"],
                fmt(signal["tp1"]), signal["tp1_r"],
                fmt(signal["tp2"]), signal["tp2_r"],
                signal["rsi15"], signal["volume_ratio15"], signal["change_24h"],
            )
        elif cooldown_changed:
            active_trades["_direction_cooldowns"] = dir_cooldowns
            save_state(active_trades, ACTIVE_TRADES_FILE)

    astro_sent = run_astro_watch_check(symbols, latest_price_map, now_ts)
    log.info("Astro watch check completed (7D + 15D). Sent=%d [Observation Only]", astro_sent)

    active_skips = {k: v for k, v in total_reasons.items() if v > 0}
    log.info(
        "Simple Pullback scan completed. Matches=%d, Telegram sent=%d | Skips=%s",
        len(all_signals),
        sent_count,
        active_skips,
    )
    log.info("Engine performance summary -> %s", summarize_history_by_engine(trade_history))


if __name__ == "__main__":
    main()
