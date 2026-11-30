import os
import json
import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import numpy as np


# ============================================================
# MASTER GOLD + TOP 10 CRYPTO MULTI-SETUP BOT v6.1
# (Market Regime Classifier + Trend, Dual-Side Pullback,
#  Breakout & SMC Liquidity Sweep Engines)
# Bitget USDT-M Futures
# 4H / 1H / 15M / 5M
# ALERT ONLY - NO AUTOMATIC TRADING
# ============================================================


BASE_URL = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

STATE_FILE = os.getenv("STATE_FILE", "bot_state.json")
MOMENTUM_STATE_FILE = os.getenv("MOMENTUM_STATE_FILE", "momentum_bot_state.json")
ACTIVE_TRADES_FILE = os.getenv("ACTIVE_TRADES_FILE", "active_trades_state.json")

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

TIMEOUT = 20
RETRIES = 4


# ============================================================
# SHARED QUALITY, ANTI-TRAP & VOLATILITY SETTINGS
# ============================================================

MIN_SCORE = int(os.getenv("MIN_SCORE", "7"))
MIN_VOLATILITY_EXPANSION = float(os.getenv("MIN_VOLATILITY_EXPANSION", "1.03"))
MAX_OPPOSITE_WICK_RATIO = float(os.getenv("MAX_OPPOSITE_WICK_RATIO", "0.46"))
SL_ATR_MULTIPLIER = float(os.getenv("SL_ATR_MULTIPLIER", "1.55"))
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0020"))
GOLD_MIN_SL_PCT = float(os.getenv("GOLD_MIN_SL_PCT", "0.0012"))

# Setup-specific thresholds
MIN_TREND_BODY_RATIO = float(os.getenv("MIN_TREND_BODY_RATIO", "0.42"))
MIN_TREND_VOLUME_RATIO = float(os.getenv("MIN_TREND_VOLUME_RATIO", "1.05"))
MAX_TREND_EXTENSION = float(os.getenv("MAX_TREND_EXTENSION", "2.40"))

MIN_PULLBACK_BODY_RATIO = float(os.getenv("MIN_PULLBACK_BODY_RATIO", "0.35"))
MIN_PULLBACK_VOLUME_RATIO = float(os.getenv("MIN_PULLBACK_VOLUME_RATIO", "0.90"))
MAX_PULLBACK_EXTENSION = float(os.getenv("MAX_PULLBACK_EXTENSION", "2.60"))

MIN_BREAKOUT_BODY_RATIO = float(os.getenv("MIN_BREAKOUT_BODY_RATIO", "0.52"))
MIN_BREAKOUT_VOLUME_RATIO = float(os.getenv("MIN_BREAKOUT_VOLUME_RATIO", "1.25"))

MIN_SMC_BODY_RATIO = float(os.getenv("MIN_SMC_BODY_RATIO", "0.36"))
MIN_SMC_VOLUME_RATIO = float(os.getenv("MIN_SMC_VOLUME_RATIO", "0.92"))

# Pullback RSI windows (Dual-side retracement bounce & rejection)
LONG_PULLBACK_RSI_MIN = 25.0
LONG_PULLBACK_RSI_MAX = 68.0
SHORT_PULLBACK_RSI_MIN = 32.0
SHORT_PULLBACK_RSI_MAX = 76.0

# Market structure settings
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
STRUCTURE_MAX_AGE = 6
STRUCTURE_ATR_BUFFER = 0.04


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

log = logging.getLogger("master-multi-setup-bot")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Master-Multi-Setup-Bot/6.1"})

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

    ranked_dict = dict(ranked)
    selected = [s for s in PREFERRED if s in ranked_dict][:TOP_N]
    for symbol, volume in sorted(ranked, key=lambda x: x[1], reverse=True):
        if len(selected) >= TOP_N:
            break
        if symbol not in selected:
            selected.append(symbol)

    return ([GOLD] if gold_ok else []) + selected


# ============================================================
# INDICATORS, MARKET STRUCTURE & REGIME CLASSIFIER
# ============================================================

def add_indicators(df):
    df = df.copy()
    for period in (9, 21, 50, 200):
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

    up = df.high.diff()
    down = -df.low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    safe_atr = df.atr.replace(0, np.nan)

    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / safe_atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / safe_atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)

    df["plus_di"] = plus_di.fillna(0)
    df["minus_di"] = minus_di.fillna(0)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)

    avg_vol = df.volume.rolling(20, min_periods=10).mean()
    df["volume_ratio"] = (df.volume / avg_vol.replace(0, np.nan)).fillna(0)
    df["body_ratio"] = ((df.close - df.open).abs() / (df.high - df.low).replace(0, np.nan)).fillna(0)

    bb_sma = df.close.rolling(20).mean()
    bb_std = df.close.rolling(20).std()
    df["bb_width"] = (4 * bb_std) / bb_sma.replace(0, np.nan)
    df["volatility_expansion"] = df["bb_width"] / df["bb_width"].rolling(20).mean().replace(0, np.nan)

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

    if len(df) < 220:
        raise RuntimeError(f"Not enough closed candles for {symbol} {granularity}: {len(df)}")

    return add_indicators(df.reset_index(drop=True))


def ema_direction(df):
    row = df.iloc[-1]
    if row.close > row.ema50 > row.ema200 and row.ema9 > row.ema21:
        return "BULLISH"
    if row.close < row.ema50 < row.ema200 and row.ema9 < row.ema21:
        return "BEARISH"
    return "MIXED"


def is_trap_candle(candle, side, max_wick_ratio=MAX_OPPOSITE_WICK_RATIO):
    """Rejects candles with an oversized wick against the intended trade direction."""
    high = float(candle.high)
    low = float(candle.low)
    open_p = float(candle.open)
    close_p = float(candle.close)
    total_range = max(high - low, 1e-12)

    upper_wick = high - max(open_p, close_p)
    lower_wick = min(open_p, close_p) - low

    if side == "LONG":
        return (upper_wick / total_range) > max_wick_ratio
    if side == "SHORT":
        return (lower_wick / total_range) > max_wick_ratio
    return False


def confirmed_pivots(df):
    highs, lows = [], []
    for i in range(PIVOT_LEFT, len(df) - PIVOT_RIGHT):
        left, right = df.iloc[i - PIVOT_LEFT:i], df.iloc[i + 1:i + PIVOT_RIGHT + 1]
        h_val, l_val = float(df.iloc[i].high), float(df.iloc[i].low)
        if h_val > float(left.high.max()) and h_val >= float(right.high.max()):
            highs.append((i, h_val))
        if l_val < float(left.low.min()) and l_val <= float(right.low.min()):
            lows.append((i, l_val))
    return highs, lows


def structure_bias(highs, lows):
    if len(highs) < 2 or len(lows) < 2:
        return "UNKNOWN"
    if highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]:
        return "BULLISH"
    if highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]:
        return "BEARISH"
    return "RANGE"


def market_structure(df):
    empty = {
        "bos_up": False,
        "bos_down": False,
        "choch_up": False,
        "choch_down": False,
        "swing_high": 0.0,
        "swing_low": 0.0,
        "bias": "UNKNOWN",
        "event_type": "NONE",
    }
    if len(df) < 50:
        return empty

    for age in range(1, STRUCTURE_MAX_AGE + 1):
        event_prefix = df.iloc[:-age].reset_index(drop=True)
        if len(event_prefix) < 35:
            continue
        highs, lows = confirmed_pivots(event_prefix)
        if not highs or not lows:
            continue

        swing_high, swing_low = float(highs[-1][1]), float(lows[-1][1])
        bias_before = structure_bias(highs, lows)
        event, prev = event_prefix.iloc[-1], event_prefix.iloc[-2]
        atr_buf = max(float(event.atr), 1e-12) * STRUCTURE_ATR_BUFFER

        broke_up = float(event.close) > swing_high + atr_buf and float(prev.close) <= swing_high
        broke_down = float(event.close) < swing_low - atr_buf and float(prev.close) >= swing_low

        if not broke_up and not broke_down:
            continue

        if broke_up:
            event_type = "CHOCH_UP" if bias_before == "BEARISH" else "BOS_UP"
            return {
                "bos_up": event_type == "BOS_UP",
                "choch_up": event_type == "CHOCH_UP",
                "swing_high": swing_high,
                "swing_low": swing_low,
                "bias": "BULLISH",
                "event_type": event_type,
            }
        if broke_down:
            event_type = "CHOCH_DOWN" if bias_before == "BULLISH" else "BOS_DOWN"
            return {
                "bos_down": event_type == "BOS_DOWN",
                "choch_down": event_type == "CHOCH_DOWN",
                "swing_high": swing_high,
                "swing_low": swing_low,
                "bias": "BEARISH",
                "event_type": event_type,
            }

    highs, lows = confirmed_pivots(df)
    if highs and lows:
        empty.update({
            "swing_high": float(highs[-1][1]),
            "swing_low": float(lows[-1][1]),
            "bias": structure_bias(highs, lows),
        })
    return empty


def premium_discount(df, lookback=50):
    recent = df.iloc[-lookback:]
    high, low = float(recent.high.
