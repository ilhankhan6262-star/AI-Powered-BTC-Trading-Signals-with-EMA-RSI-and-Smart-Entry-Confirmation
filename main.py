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
# TRAP-AWARE TREND PULLBACK BOT v9.0.0-SHADOW (BASED ON v8.6.0)
# Keeps v8.6.0 core (5 Core + 5 High-Vol + Gold, Funding, Retry Queue,
# Candle-by-candle TP/SL Walk, R Metrics, Astro Watch)
# + Adds Dual-Engine Shadow Mode + Opposite-SL Flip Guard
# Bitget USDT-M Futures | ALERT / SHADOW ONLY
# ============================================================

BOT_VERSION = "9.0.0-shadow"

BASE_URL = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

SHADOW_MODE = os.getenv("SHADOW_MODE", "true").strip().lower() in ("1", "true", "yes")
FLIP_COOLDOWN_SEC = int(os.getenv("FLIP_COOLDOWN_SEC", "7200"))

STATE_FILE = os.getenv("STATE_FILE", "shadow_v9_bot_state.json" if SHADOW_MODE else "bot_state.json")
ACTIVE_TRADES_FILE = os.getenv("ACTIVE_TRADES_FILE", "shadow_v9_active_trades.json" if SHADOW_MODE else "active_trades_state.json")
TRADE_HISTORY_FILE = os.getenv("TRADE_HISTORY_FILE", "shadow_v9_trade_history.json" if SHADOW_MODE else "trade_history.json")
ASTRO_STATE_FILE = os.getenv("ASTRO_STATE_FILE", "shadow_v9_astro_state.json" if SHADOW_MODE else "astro_watch_state.json")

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
CORE_COINS = 5
HIGH_VOL_COINS = 5
TOP_N = CORE_COINS + HIGH_VOL_COINS

MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "10000000"))
CANDLE_LIMIT = 300
H1_CANDLE_LIMIT = 240
CANDLE_MS_15M = 900000

MAX_WORKERS = max(1, int(os.getenv("MAX_WORKERS", "2")))
API_INTERVAL = float(os.getenv("API_MIN_INTERVAL", "0.35"))
DIRECTION_COOLDOWN_SEC = int(os.getenv("DIRECTION_COOLDOWN_SEC", "5400"))
ASTRO_COOLDOWN_SEC = int(os.getenv("ASTRO_COOLDOWN_SEC", str(24 * 3600)))
ASTRO_ENABLED = os.getenv("ASTRO_ENABLED", "true").strip().lower() in ("1", "true", "yes")

# Default 1 so correlated batches like DOGE+ETH+ANT don't all fire together
BATCH_CAP_PER_SIDE = max(0, int(os.getenv("BATCH_CAP_PER_SIDE", "1")))
ENABLE_SHADOW_SWEEP_ENGINE = os.getenv("ENABLE_SHADOW_SWEEP_ENGINE", "true").strip().lower() in ("1", "true", "yes")

# Fraction of the position assumed closed at TP1 (used only for R statistics in history)
TP1_CLOSE_FRACTION = float(os.getenv("TP1_CLOSE_FRACTION", "0.5"))
MAX_PENDING_ALERTS = 50
HISTORY_LIMIT = 1000

TIMEOUT = 20
RETRIES = 4


# ============================================================
# TRAP-AWARE STRATEGY PARAMETERS (15M CLOSE + 1H + BTC GUARD)
# ============================================================

REQUIRE_1H_TREND_STRICT = os.getenv("REQUIRE_1H_TREND_STRICT", "true").strip().lower() in ("1", "true", "yes")
H1_REQUIRE_PRICE_SIDE = os.getenv("H1_REQUIRE_PRICE_SIDE", "false").strip().lower() in ("1", "true", "yes")
BTC_TRAP_GUARD = os.getenv("BTC_TRAP_GUARD", "true").strip().lower() in ("1", "true", "yes")
REQUIRE_SWEEP_RECLAIM = os.getenv("REQUIRE_SWEEP_RECLAIM", "true").strip().lower() in ("1", "true", "yes")

PULLBACK_TOLERANCE_ATR = float(os.getenv("PULLBACK_TOLERANCE_ATR", "0.35"))
MAX_CHASE_ATR = float(os.getenv("MAX_CHASE_ATR", "0.85"))
MIN_EMA_SPREAD_PCT = float(os.getenv("MIN_EMA_SPREAD_PCT", "0.0025"))
SWING_LOOKBACK = max(3, int(os.getenv("SWING_LOOKBACK", "6")))
MIN_BODY_RATIO = float(os.getenv("MIN_BODY_RATIO", "0.45"))
MIN_VOLUME_RATIO = float(os.getenv("MIN_VOLUME_RATIO", "1.05"))
MAX_VOLUME_RATIO = float(os.getenv("MAX_VOLUME_RATIO", "2.60"))
MAX_FUNDING_ABS = float(os.getenv("MAX_FUNDING_ABS", "0.0012"))

SL_ATR_MULT = float(os.getenv("SL_ATR_MULT", "2.0"))
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0080"))
GOLD_MIN_SL_PCT = float(os.getenv("GOLD_MIN_SL_PCT", "0.0015"))
MAX_SL_PCT = float(os.getenv("MAX_SL_PCT", "0.0600"))
GOLD_MAX_SL_PCT = float(os.getenv("GOLD_MAX_SL_PCT", "0.0250"))
RR_TP1 = float(os.getenv("RR_TP1", "1.2"))
RR_TP2 = float(os.getenv("RR_TP2", "2.0"))


# ============================================================
# SYMBOL FILTERS & 5 CORE + 5 HIGH-VOLUME CONFIG
# ============================================================

FIXED_CORE_SLOTS = [
    ("BTCUSDT",),
    ("ETHUSDT",),
    ("XRPUSDT",),
    ("DOGEUSDT",),
    ("SOLUSDT",),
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

log = logging.getLogger("trap-pullback-bot")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": f"TrapPullbackBot/{BOT_VERSION}"})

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
        except ValueError as exc:
            last_error = exc
            break
        except Exception as exc:
            last_error = exc
            if attempt + 1 < RETRIES:
                time.sleep(wait)

    raise RuntimeError(f"Bitget request failed: {path}: {last_error}")


# ============================================================
# CONTRACTS, TICKERS & FUNDING RATE FETCHER
# ============================================================

def get_contracts_tickers():
    contracts = api_get("/api/v2/mix/market/contracts", {"productType": PRODUCT_TYPE})
    tickers = api_get("/api/v2/mix/market/tickers", {"productType": PRODUCT_TYPE})
    return contracts, tickers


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

    ranked_sorted = sorted(ranked, key=lambda x: x[1], reverse=True)
    ranked_dict = dict(ranked)

    core_selected = []
    for slot in FIXED_CORE_SLOTS:
        chosen = None
        for candidate in slot:
            if candidate in ranked_dict and candidate not in core_selected:
                chosen = candidate
                break
        if chosen is None:
            for candidate in slot:
                if candidate in contract_map and candidate in ticker_map and candidate not in core_selected:
                    chosen = candidate
                    break
        if chosen:
            core_selected.append(chosen)

    high_vol_selected = []
    for symbol, _volume in ranked_sorted:
        if len(high_vol_selected) >= HIGH_VOL_COINS:
            break
        if symbol not in core_selected and symbol not in high_vol_selected:
            high_vol_selected.append(symbol)

    selected = (core_selected + high_vol_selected)[:TOP_N]
    if len(selected) < TOP_N:
        for symbol, _volume in ranked_sorted:
            if len(selected) >= TOP_N:
                break
            if symbol not in selected:
                selected.append(symbol)

    log.info("Core(5): %s | HighVol(%d): %s", core_selected, len(high_vol_selected), high_vol_selected)
    return ([GOLD] if gold_ok else []) + selected


# ============================================================
# INDICATORS & TRAP-AWARE PULLBACK ENGINE (15M + 1H + BTC)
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
    df["body_ratio"] = ((df.close - df.open).abs() / (df.high - df.low).replace(0, np.nan)).fillna(0)
    return df


def fetch_candles(symbol, granularity, limit=CANDLE_LIMIT, min_rows=210):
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
    df = df.drop_duplicates("timestamp").sort_values("timestamp")

    intervals = {"5m": 300000, "15m": 900000, "1H": 3600000, "4H": 14400000}
    now_ms = int(time.time() * 1000)
    df = df[df.timestamp + intervals.get(granularity, 300000) <= now_ms].copy()

    if len(df) < min_rows:
        raise RuntimeError(f"Not enough closed candles for {symbol} {granularity}: {len(df)}")

    return add_indicators(df.reset_index(drop=True))


def get_h1_trend(d1h):
    if d1h is None or len(d1h) < 205:
        return "NEUTRAL", "1H Unverified"

    c1h = d1h.iloc[-1]
    close_1h = float(c1h.close)
    ema50_1h = float(c1h.ema50)
    ema200_1h = float(c1h.ema200)

    if ema50_1h > ema200_1h and (not H1_REQUIRE_PRICE_SIDE or close_1h >= ema50_1h):
        return "BULLISH", "1H Bullish (EMA50 > EMA200)"
    if ema50_1h < ema200_1h and (not H1_REQUIRE_PRICE_SIDE or close_1h <= ema50_1h):
        return "BEARISH", "1H Bearish (EMA50 < EMA200)"
    return "NEUTRAL", "1H Mixed/Neutral"


def get_btc_regime(d15_btc):
    if d15_btc is None or len(d15_btc) < 210:
        return "NEUTRAL"
    c = d15_btc.iloc[-1]
    prev = d15_btc.iloc[-2]
    close = float(c.close)
    ema21 = float(c.ema21)
    ema50 = float(c.ema50)
    ema200 = float(c.ema200)
    prev_close = float(prev.close)

    if ema50 > ema200 and close >= ema21 and close >= prev_close * 0.996:
        return "BULLISH"
    if ema50 < ema200 and close <= ema21 and close <= prev_close * 1.004:
        return "BEARISH"
    return "NEUTRAL"


def has_sweep_and_reclaim(d15, side, ema21):
    if len(d15) < SWING_LOOKBACK + 2:
        return False, "No sweep data"
    c = d15.iloc[-1]
    prior = d15.iloc[-(SWING_LOOKBACK + 1):-1]

    c_open = float(c.open)
    c_close = float(c.close)
    c_high = float(c.high)
    c_low = float(c.low)

    if side == "LONG":
        prior_low = float(prior.low.min())
        swept = c_low < prior_low
        reclaimed = c_close > prior_low and c_close >= ema21 * 0.997 and c_close > c_open
        return (swept and reclaimed), "Low sweep + reclaim above EMA21"
    else:
        prior_high = float(prior.high.max())
        swept = c_high > prior_high
        reclaimed = c_close < prior_high and c_close <= ema21 * 1.003 and c_close < c_open
        return (swept and reclaimed), "High sweep + reclaim below EMA21"


def analyze_symbol_simple_pullback(symbol, d15, funding_rate, d1h=None, btc_regime="NEUTRAL"):
    reasons = {
        "no_trend_or_pullback": 0,
        "flat_trend_chop_skip": 0,
        "chasing_entry_skip": 0,
        "weak_candle_or_volume": 0,
        "exhaustion_volume_skip": 0,
        "no_sweep_reclaim_skip": 0,
        "btc_regime_mismatch_skip": 0,
        "extreme_funding_skip": 0,
        "h1_unavailable_skip": 0,
        "h1_trend_mismatch_skip": 0,
        "wide_sl_skip": 0,
    }

    c15 = d15.iloc[-1]
    swing_slice = d15.iloc[-SWING_LOOKBACK:]

    entry = float(c15.close)
    atr = max(float(c15.atr), entry * 0.001)
    ema21 = float(c15.ema21)
    ema50 = float(c15.ema50)
    ema200 = float(c15.ema200)
    rsi = float(c15.rsi)
    vol_ratio = float(c15.volume_ratio)
    body_ratio = float(c15.body_ratio)

    ema_spread_pct = abs(ema50 - ema200) / max(entry, 1e-8)
    recent_low = float(swing_slice.low.min())
    recent_high = float(swing_slice.high.max())

    side = None

    if (
        ema50 > ema200
        and entry > ema50
        and recent_low <= ema21 + PULLBACK_TOLERANCE_ATR * atr
        and entry >= ema21 - 0.20 * atr
        and float(c15.close) > float(c15.open)
        and 35.0 <= rsi <= 65.0
    ):
        side = "LONG"

    elif (
        ema50 < ema200
        and entry < ema50
        and recent_high >= ema21 - PULLBACK_TOLERANCE_ATR * atr
        and entry <= ema21 + 0.20 * atr
        and float(c15.close) < float(c15.open)
        and 35.0 <= rsi <= 65.0
    ):
        side = "SHORT"

    if side is None:
        reasons["no_trend_or_pullback"] += 1
        return [], reasons

    if BTC_TRAP_GUARD and symbol not in ("BTCUSDT", GOLD):
        if side == "LONG" and btc_regime == "BEARISH":
            reasons["btc_regime_mismatch_skip"] += 1
            return [], reasons
        if side == "SHORT" and btc_regime == "BULLISH":
            reasons["btc_regime_mismatch_skip"] += 1
            return [], reasons

    h1_bias, h1_label = get_h1_trend(d1h)
    if REQUIRE_1H_TREND_STRICT:
        if h1_bias == "NEUTRAL":
            reasons["h1_unavailable_skip"] += 1
            return [], reasons
        if side == "LONG" and h1_bias != "BULLISH":
            reasons["h1_trend_mismatch_skip"] += 1
            return [], reasons
        if side == "SHORT" and h1_bias != "BEARISH":
            reasons["h1_trend_mismatch_skip"] += 1
            return [], reasons

    if ema_spread_pct < MIN_EMA_SPREAD_PCT:
        reasons["flat_trend_chop_skip"] += 1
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

    if body_ratio < MIN_BODY_RATIO or vol_ratio < MIN_VOLUME_RATIO:
        reasons["weak_candle_or_volume"] += 1
        return [], reasons

    if vol_ratio > MAX_VOLUME_RATIO:
        reasons["exhaustion_volume_skip"] += 1
        return [], reasons

    sweep_ok, sweep_desc = has_sweep_and_reclaim(d15, side, ema21)
    if REQUIRE_SWEEP_RECLAIM and not sweep_ok:
        reasons["no_sweep_reclaim_skip"] += 1
        return [], reasons

    min_pct = GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT
    max_pct = GOLD_MAX_SL_PCT if symbol == GOLD else MAX_SL_PCT
    risk = max(SL_ATR_MULT * atr, entry * min_pct)

    if side == "LONG":
        sl = min(entry - risk, recent_low - 0.35 * atr)
        risk = max(entry - sl, entry * min_pct)
        sl = entry - risk
        tp1 = entry + RR_TP1 * risk
        tp2 = entry + RR_TP2 * risk
        trend_label = "Uptrend (EMA50 > EMA200)"
    else:
        sl = max(entry + risk, recent_high + 0.35 * atr)
        risk = max(sl - entry, entry * min_pct)
        sl = entry + risk
        tp1 = entry - RR_TP1 * risk
        tp2 = entry - RR_TP2 * risk
        trend_label = "Downtrend (EMA50 < EMA200)"

    sl_pct = (risk / entry) if entry > 0 else 0.0
    if sl_pct > max_pct:
        reasons["wide_sl_skip"] += 1
        return [], reasons

    h1_tag = h1_label
    if h1_bias != "NEUTRAL":
        aligned = (side == "LONG" and h1_bias == "BULLISH") or (side == "SHORT" and h1_bias == "BEARISH")
        h1_tag = f"{h1_label} [ALIGNED]" if aligned else f"{h1_label} [COUNTER]"

    signal = {
        "engine": "SIMPLE_PULLBACK",
        "symbol": symbol,
        "side": side,
        "score": 10,
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp2,
        "candle_ts": int(c15.timestamp),
        "rsi15": rsi,
        "volume_ratio15": vol_ratio,
        "ema21": ema21,
        "trend_label": trend_label,
        "h1_trend": h1_tag,
        "btc_regime": btc_regime,
        "confirmation": f"{sweep_desc} | {trend_label} | {h1_tag}",
        "funding_rate": funding_rate,
    }
    return [signal], reasons


def analyze_symbol_sweep_shadow(symbol, d15, funding_rate, d1h=None, btc_regime="NEUTRAL"):
    """Second shadow engine: liquidity sweep + reclaim (even if SIMPLE_PULLBACK missed it)."""
    if not ENABLE_SHADOW_SWEEP_ENGINE or len(d15) < SWING_LOOKBACK + 3:
        return []

    c15 = d15.iloc[-1]
    prior = d15.iloc[-(SWING_LOOKBACK + 2):-1]
    entry = float(c15.close)
    atr = max(float(c15.atr), entry * 0.001)
    ema21 = float(c15.ema21)
    rsi = float(c15.rsi)
    vol_ratio = float(c15.volume_ratio)
    body_ratio = float(c15.body_ratio)

    if body_ratio < MIN_BODY_RATIO or not (MIN_VOLUME_RATIO <= vol_ratio <= MAX_VOLUME_RATIO):
        return []

    prior_low = float(prior.low.min())
    prior_high = float(prior.high.max())
    h1_bias, h1_label = get_h1_trend(d1h)

    side = None
    if float(c15.low) < prior_low and entry > prior_low and entry > float(c15.open) and entry >= ema21 * 0.995:
        if not (BTC_TRAP_GUARD and symbol not in ("BTCUSDT", GOLD) and btc_regime == "BEARISH"):
            if abs(funding_rate) <= MAX_FUNDING_ABS * 1.25:
                side = "LONG"
    elif float(c15.high) > prior_high and entry < prior_high and entry < float(c15.open) and entry <= ema21 * 1.005:
        if not (BTC_TRAP_GUARD and symbol not in ("BTCUSDT", GOLD) and btc_regime == "BULLISH"):
            if abs(funding_rate) <= MAX_FUNDING_ABS * 1.25:
                side = "SHORT"

    if side is None:
        return []

    min_pct = GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT
    max_pct = GOLD_MAX_SL_PCT if symbol == GOLD else MAX_SL_PCT
    if side == "LONG":
        sl = min(entry - SL_ATR_MULT * atr, float(c15.low) - 0.25 * atr)
        risk = max(entry - sl, entry * min_pct)
        sl = entry - risk
        tp1 = entry + RR_TP1 * risk
        tp2 = entry + (RR_TP2 + 0.2) * risk
    else:
        sl = max(entry + SL_ATR_MULT * atr, float(c15.high) + 0.25 * atr)
        risk = max(sl - entry, entry * min_pct)
        sl = entry + risk
        tp1 = entry - RR_TP1 * risk
        tp2 = entry - (RR_TP2 + 0.2) * risk

    if (risk / entry) > max_pct:
        return []

    aligned = (side == "LONG" and h1_bias == "BULLISH") or (side == "SHORT" and h1_bias == "BEARISH")
    h1_tag = f"{h1_label} [{'ALIGNED' if aligned else 'COUNTER'}]" if h1_bias != "NEUTRAL" else h1_label

    return [{
        "engine": "SWEEP_RECLAIM_SHADOW",
        "symbol": symbol,
        "side": side,
        "score": 8,
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp2,
        "candle_ts": int(c15.timestamp),
        "rsi15": rsi,
        "volume_ratio15": vol_ratio,
        "ema21": ema21,
        "trend_label": "Shadow Sweep Reclaim",
        "h1_trend": h1_tag,
        "btc_regime": btc_regime,
        "confirmation": f"Shadow sweep+reclaim | {h1_tag}",
        "funding_rate": funding_rate,
    }]


# ============================================================
# ASTRO WATCH (ENABLED BY DEFAULT) + FORWARD OUTLOOK SYNTHESIS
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


def build_forward_outlook(watch, price_info, funding_rate=0.0):
    price = float(price_info.get("close", watch["current_price"]) or watch["current_price"])
    ema50 = float(price_info.get("ema50", price) or price)
    ema200 = float(price_info.get("ema200", price) or price)
    rsi = float(price_info.get("rsi", 50.0) or 50.0)
    atr = max(float(price_info.get("atr15", price * 0.01) or price * 0.01), price * 0.002)

    tech_bias = "BULLISH" if (ema50 > ema200 and price >= ema50) else (
        "BEARISH" if (ema50 < ema200 and price <= ema50) else "MIXED / RANGE"
    )
    astro_bias = watch["bias"]
    aligned = (astro_bias == "LONG" and tech_bias == "BULLISH") or (
        astro_bias == "SHORT" and tech_bias == "BEARISH"
    )

    if aligned:
        alignment_note = "Astro + Trend dono ek rukh dikha rahe hain."
    elif tech_bias == "MIXED / RANGE":
        alignment_note = "Market range/transition mein hai."
    else:
        alignment_note = "Astro cycle aur current trend alag rukh mein hain."

    momentum_note = f"RSI ({rsi:.1f}) neutral/healthy zone mein hai."
    funding_note = f"Funding {funding_rate*100:.4f}%."
    return {
        "tech_bias": tech_bias,
        "alignment_note": alignment_note,
        "momentum_note": momentum_note,
        "funding_note": funding_note,
        "range_24h_low": max(1e-8, price - atr * math.sqrt(96.0) * 0.65),
        "range_24h_high": price + atr * math.sqrt(96.0) * 0.65,
    }


def build_astro_watch_message(watch, outlook=None):
    tag = "[SHADOW] " if SHADOW_MODE else ""
    msg = (
        f"🔮 {tag}ASTRO WATCH (OBSERVATION ONLY — NOT A TRADE SIGNAL)\n\n"
        f"Coin: {watch['symbol']} ({watch['bias']} Bias)\n"
        f"Cycle Window: {watch['cycle_label']} ({watch['utc_str']})\n"
        f"Reference Price: {fmt(watch['current_price'])}\n"
        f"7-Day Rough Est. Level: {fmt(watch['est_7d_level'])}\n"
        f"15-Day Rough Est. Level: {fmt(watch['est_15d_level'])}"
    )
    if outlook:
        msg += (
            f"\n\n🧭 OUTLOOK\n"
            f"• Tech: {outlook['tech_bias']}\n"
            f"• 24H Band: {fmt(outlook['range_24h_low'])} – {fmt(outlook['range_24h_high'])}\n"
            f"• {outlook['alignment_note']}"
        )
    return msg


def run_astro_watch_check(symbols, price_map, now_ts, funding_map=None):
    if not symbols or not price_map:
        return 0
    astro_state = load_state(ASTRO_STATE_FILE, dict)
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
    outlook = build_forward_outlook(watch, p_info, funding_rate=float((funding_map or {}).get(ref_sym, 0.0) or 0.0))
    state_key = f"ASTRO:{ref_sym}"
    last_entry = astro_state.get(state_key, {})
    last_win = str(last_entry.get("window_id", "")) if isinstance(last_entry, dict) else ""
    last_ts = int(last_entry.get("ts", 0) or 0) if isinstance(last_entry, dict) else 0

    if watch["window_id"] != last_win and (now_ts - last_ts) >= ASTRO_COOLDOWN_SEC:
        if send_telegram(build_astro_watch_message(watch, outlook=outlook)):
            astro_state[state_key] = {"window_id": watch["window_id"], "ts": now_ts}
            save_state(astro_state, ASTRO_STATE_FILE)
            return 1
    return 0


# ============================================================
# STATE, TP1/TP2/BE_AFTER_TP1/SL TRACKER, HISTORY & TELEGRAM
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
    except FileNotFoundError:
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


def trade_r_multiple(trade, outcome):
    entry = float(trade.get("entry", 0) or 0)
    risk = float(trade.get("risk", 0) or 0)
    tp1 = float(trade.get("tp1", 0) or 0)
    tp2 = float(trade.get("tp2", 0) or 0)
    if entry <= 0 or risk <= 0:
        return None
    rr1 = abs(tp1 - entry) / risk
    rr2 = abs(tp2 - entry) / risk
    if outcome == "SL":
        return -1.0
    if outcome == "BE_AFTER_TP1":
        return TP1_CLOSE_FRACTION * rr1
    if outcome == "TP2":
        return TP1_CLOSE_FRACTION * rr1 + (1.0 - TP1_CLOSE_FRACTION) * rr2
    return None


def record_trade_outcome(history, trade, outcome, exit_price):
    r = trade_r_multiple(trade, outcome)
    history.append({
        "ts": int(time.time()),
        "opened_ts": trade.get("last_open_ts"),
        "symbol": trade.get("symbol"),
        "engine": trade.get("engine", "SIMPLE_PULLBACK"),
        "shadow": bool(trade.get("shadow", SHADOW_MODE)),
        "side": trade.get("side"),
        "entry": float(trade.get("entry", 0) or 0),
        "exit": float(exit_price),
        "outcome": outcome,
        "tp1_hit": bool(trade.get("be_alerted", False)) or outcome == "TP2",
        "r_gross": None if r is None else round(r, 4),
    })
    if len(history) > HISTORY_LIMIT:
        del history[:-HISTORY_LIMIT]


def summarize_history_by_engine(history):
    if not isinstance(history, list) or not history:
        return "No closed trade stats yet"
    stats = {}
    for item in history:
        eng = str(item.get("engine", "SIMPLE_PULLBACK"))
        out = str(item.get("outcome", ""))
        row = stats.setdefault(eng, {"TP2": 0, "BE_AFTER_TP1": 0, "SL": 0, "r": []})
        if out in ("TP2", "BE_AFTER_TP1", "SL"):
            row[out] += 1
            if item.get("r_gross") is not None:
                row["r"].append(float(item["r_gross"]))
    parts = []
    for eng, c in sorted(stats.items()):
        total = c["TP2"] + c["BE_AFTER_TP1"] + c["SL"]
        avg_r = (sum(c["r"]) / len(c["r"])) if c["r"] else float("nan")
        parts.append(f"{eng}[TP2:{c['TP2']} BE:{c['BE_AFTER_TP1']} SL:{c['SL']} | n:{total} avgR:{avg_r:+.2f}]")
    return " | ".join(parts)


def check_active_trades_for_break_even(symbol, d15, active_trades_state, history, flip_locks):
    alerts = []
    changed = False
    history_changed = False
    if d15 is None or len(d15) == 0 or not isinstance(active_trades_state, dict):
        return alerts, changed, history_changed

    last_candle_ts = int(d15.timestamp.iloc[-1])
    matching_keys = [
        k for k, v in active_trades_state.items()
        if isinstance(v, dict) and str(v.get("symbol", "")).upper() == symbol
    ]

    for key in matching_keys:
        trade = active_trades_state[key]
        side = trade.get("side")
        entry = float(trade.get("entry", 0) or 0)
        tp1 = float(trade.get("tp1", 0) or 0)
        tp2 = float(trade.get("tp2", 0) or 0)
        if side not in ("LONG", "SHORT") or entry <= 0:
            continue

        start_ts = int(trade.get("last_ts", last_candle_ts - CANDLE_MS_15M))
        new_candles = d15[d15.timestamp > start_ts]
        if new_candles.empty:
            continue

        closed = False
        for row in new_candles.itertuples(index=False):
            high_p, low_p, close_p = float(row.high), float(row.low), float(row.close)
            sl = float(trade.get("sl", 0) or 0)
            be_alerted = bool(trade.get("be_alerted", False))

            hit_sl = (side == "LONG" and sl > 0 and low_p <= sl) or (side == "SHORT" and sl > 0 and high_p >= sl)
            hit_tp2 = (side == "LONG" and tp2 > 0 and high_p >= tp2) or (side == "SHORT" and tp2 > 0 and low_p <= tp2)

            if hit_sl:
                outcome = "BE_AFTER_TP1" if be_alerted else "SL"
                record_trade_outcome(history, trade, outcome, sl if sl > 0 else close_p)
                history_changed = True
                if outcome == "SL":
                    flip_locks[symbol] = {"side": side, "ts": int(row.timestamp)}
                alerts.append(
                    f"{'↩️ BE_AFTER_TP1' if be_alerted else '🛑 SL HIT'} | {symbol} {side} | Entry: {fmt(entry)} | Now: {fmt(close_p)}"
                )
                closed = True
                break

            if hit_tp2:
                record_trade_outcome(history, trade, "TP2", tp2)
                history_changed = True
                alerts.append(f"🏆 TP2 HIT | {symbol} {side} | Entry: {fmt(entry)} | TP2: {fmt(tp2)}")
                closed = True
                break

            hit_tp1 = tp1 > 0 and ((side == "LONG" and high_p >= tp1) or (side == "SHORT" and low_p <= tp1))
            if not be_alerted and hit_tp1:
                trade["be_alerted"] = True
                trade["sl"] = entry
                alerts.append(f"🔔 TP1 HIT — SL TO BE | {symbol} {side} | Entry: {fmt(entry)} | TP1: {fmt(tp1)}")

            trade["last_ts"] = int(row.timestamp)

        if closed:
            del active_trades_state[key]
        changed = True

    return alerts, changed, history_changed


def build_signal_message(signal, batch_peers=None):
    tag = "[SHADOW] " if SHADOW_MODE else ""
    side_icon = "🟢 LONG" if signal["side"] == "LONG" else "🔴 SHORT"
    entry, sl, tp1, tp2 = float(signal["entry"]), float(signal["sl"]), float(signal["tp1"]), float(signal["tp2"])
    sl_pct = abs(entry - sl) / entry * 100.0 if entry > 0 else 0.0
    tp1_pct = abs(tp1 - entry) / entry * 100.0 if entry > 0 else 0.0
    tp2_pct = abs(tp2 - entry) / entry * 100.0 if entry > 0 else 0.0
    msg = (
        f"🎯 {tag}{signal['symbol']} {side_icon} ({signal['engine']})\n"
        f"Entry: {fmt(entry)} | SL: {fmt(sl)} (-{sl_pct:.2f}%)\n"
        f"TP1: {fmt(tp1)} (+{tp1_pct:.2f}%) | TP2: {fmt(tp2)} (+{tp2_pct:.2f}%)\n"
        f"1H: {signal.get('h1_trend')} | BTC: {signal.get('btc_regime')} | FR: {signal['funding_rate']*100:.4f}%"
    )
    if batch_peers:
        msg += f"\nPeers: {', '.join(batch_peers)}"
    return msg


def send_telegram(message):
    if not TOKEN or not CHAT_ID:
        log.warning("TELEGRAM_TOKEN or CHAT_ID missing; logging signal:\n%s", message)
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


def queue_failed_alert(active_trades, message):
    pending = active_trades.get("_pending_alerts", [])
    if not isinstance(pending, list):
        pending = []
    pending.append(message)
    active_trades["_pending_alerts"] = pending[-MAX_PENDING_ALERTS:]


def flush_pending_alerts(active_trades):
    pending = active_trades.get("_pending_alerts")
    if not isinstance(pending, list) or not pending:
        return False
    remaining = []
    for msg in pending:
        if remaining or not send_telegram(msg):
            remaining.append(msg)
    if remaining:
        active_trades["_pending_alerts"] = remaining
    else:
        active_trades.pop("_pending_alerts", None)
    return len(remaining) != len(pending)


def fetch_symbol_data(symbol):
    d15 = fetch_candles(symbol, "15m", limit=CANDLE_LIMIT, min_rows=210)
    d1h = None
    try:
        d1h = fetch_candles(symbol, "1H", limit=H1_CANDLE_LIMIT, min_rows=205)
    except Exception as h1_exc:
        log.warning("1H fetch failed for %s: %s", symbol, h1_exc)
    c15 = d15.iloc[-1]
    price_info = {
        "high": float(c15.high),
        "low": float(c15.low),
        "close": float(c15.close),
        "atr15": float(c15.atr),
        "ema50": float(c15.ema50),
        "ema200": float(c15.ema200),
        "rsi": float(c15.rsi),
    }
    return symbol, d15, d1h, price_info


def register_active_trade(active_trades, signal):
    sym = signal["symbol"]
    trade_key = f"{signal['engine']}:{sym}:{signal['side']}:{signal['candle_ts']}"
    active_trades[trade_key] = {
        "symbol": sym,
        "engine": signal["engine"],
        "shadow": SHADOW_MODE,
        "side": signal["side"],
        "entry": signal["entry"],
        "sl": signal["sl"],
        "tp1": signal["tp1"],
        "tp2": signal["tp2"],
        "risk": abs(float(signal["entry"]) - float(signal["sl"])),
        "be_alerted": False,
        "last_ts": int(signal["candle_ts"]),
        "last_open_ts": int(signal["candle_ts"]),
    }


def is_in_direction_cooldown(cooldowns, engine, symbol, side, now_ts):
    dir_key = f"{engine}:{symbol}:{side}"
    last_ts = int(cooldowns.get(dir_key, 0) or 0)
    remaining = DIRECTION_COOLDOWN_SEC - (now_ts - last_ts)
    return remaining > 0, max(0, remaining)


def main():
    log.info("Running Trap-Aware Trend Pullback Bot v%s (SHADOW_MODE=%s)", BOT_VERSION, SHADOW_MODE)
    try:
        contracts, tickers = get_contracts_tickers()
        symbols = select_symbols(contracts=contracts, tickers=tickers)
        funding_map = get_funding_rates(tickers=tickers, symbols=symbols)
    except Exception as exc:
        log.error("Initialization failed: %s", exc)
        return

    bot_state = load_state(STATE_FILE, dict)
    active_trades = load_state(ACTIVE_TRADES_FILE, dict)
    trade_history = load_state(TRADE_HISTORY_FILE, list)
    dir_cooldowns = active_trades.get("_direction_cooldowns", {})
    flip_locks = active_trades.get("_flip_locks", {})
    if not isinstance(dir_cooldowns, dict):
        dir_cooldowns = {}
    if not isinstance(flip_locks, dict):
        flip_locks = {}

    if flush_pending_alerts(active_trades):
        save_state(active_trades, ACTIVE_TRADES_FILE)

    now_ts = int(time.time())
    candle_cache, latest_price_map = {}, {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_symbol_data, s): s for s in symbols}
        for f in as_completed(futures):
            sym = futures[f]
            try:
                symbol, d15, d1h, price_info = f.result()
                candle_cache[symbol] = (d15, d1h)
                latest_price_map[symbol] = price_info
            except Exception as exc:
                log.warning("Failed fetching %s: %s", sym, exc)

    btc_regime = get_btc_regime(candle_cache["BTCUSDT"][0]) if "BTCUSDT" in candle_cache else "NEUTRAL"
    all_signals, total_reasons = [], {}

    for symbol in symbols:
        if symbol not in candle_cache:
            continue
        d15, d1h = candle_cache[symbol]

        be_alerts, trades_changed, hist_changed = check_active_trades_for_break_even(
            symbol, d15, active_trades, trade_history, flip_locks
        )
        for alert in be_alerts:
            if not send_telegram(alert):
                queue_failed_alert(active_trades, alert)
                trades_changed = True
        if trades_changed:
            active_trades["_flip_locks"] = flip_locks
            save_state(active_trades, ACTIVE_TRADES_FILE)
        if hist_changed:
            save_state(trade_history, TRADE_HISTORY_FILE)

        fr = funding_map.get(symbol, 0.0)
        sigs, reasons = analyze_symbol_simple_pullback(symbol, d15, fr, d1h=d1h, btc_regime=btc_regime)
        for k, v in reasons.items():
            total_reasons[k] = total_reasons.get(k, 0) + v
        all_signals.extend(sigs)
        all_signals.extend(analyze_symbol_sweep_shadow(symbol, d15, fr, d1h=d1h, btc_regime=btc_regime))

    all_signals.sort(
        key=lambda s: (
            0 if s.get("engine") == "SIMPLE_PULLBACK" else 1,
            0 if "[ALIGNED]" in s.get("h1_trend", "") else 1,
            -s.get("volume_ratio15", 0.0),
        )
    )

    side_symbols = {"LONG": [], "SHORT": []}
    for s in all_signals:
        side_symbols.setdefault(s["side"], []).append(s["symbol"])

    sent_count = 0
    sent_per_side = {"LONG": 0, "SHORT": 0}

    for signal in all_signals:
        sym, side, eng = signal["symbol"], signal["side"], signal["engine"]
        dedup_key = f"{eng}:{sym}:{side}"
        ts = str(signal["candle_ts"])

        if bot_state.get(dedup_key) == ts:
            continue
        in_cd, _ = is_in_direction_cooldown(dir_cooldowns, eng, sym, side, now_ts)
        if in_cd:
            continue

        last_sl = flip_locks.get(sym)
        if isinstance(last_sl, dict) and last_sl.get("side") != side and (now_ts - int(last_sl.get("ts", 0))) < FLIP_COOLDOWN_SEC:
            log.info("SKIP (flip_lock) %s %s %s", eng, sym, side)
            continue

        if eng == "SIMPLE_PULLBACK" and BATCH_CAP_PER_SIDE > 0 and sent_per_side.get(side, 0) >= BATCH_CAP_PER_SIDE:
            continue

        peers = [p for p in side_symbols.get(side, []) if p != sym]
        if send_telegram(build_signal_message(signal, batch_peers=peers)):
            sent_count += 1
            if eng == "SIMPLE_PULLBACK":
                sent_per_side[side] = sent_per_side.get(side, 0) + 1
            bot_state[dedup_key] = ts
            save_state(bot_state, STATE_FILE)
            dir_cooldowns[dedup_key] = now_ts
            active_trades["_direction_cooldowns"] = dir_cooldowns
            register_active_trade(active_trades, signal)
            save_state(active_trades, ACTIVE_TRADES_FILE)

    if ASTRO_ENABLED:
        astro_sent = run_astro_watch_check(symbols, latest_price_map, now_ts, funding_map=funding_map)
        log.info("Astro check completed. Sent=%d", astro_sent)

    log.info("Scan completed. Matches=%d, Sent=%d", len(all_signals), sent_count)
    log.info("Engine performance summary -> %s", summarize_history_by_engine(trade_history))


if __name__ == "__main__":
    main()
