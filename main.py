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
# MASTER GOLD + TOP 10 CRYPTO MULTI-SETUP BOT v6.6
# (Market Regime Classifier + Trend, HTF-Aligned Pullback,
#  Breakout, SMC Liquidity Sweep, Swing & Zone Engines)
# Bitget USDT-M Futures
# 4H / 1H / 15M / 5M
# ALERT ONLY - NO AUTOMATIC TRADING
# ============================================================


BASE_URL = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

STATE_FILE = os.getenv("STATE_FILE", "bot_state.json")
MOMENTUM_STATE_FILE = os.getenv("MOMENTUM_STATE_FILE", "momentum_bot_state.json")
ACTIVE_TRADES_FILE = os.getenv("ACTIVE_TRADES_FILE", "active_trades_state.json")
TRADE_HISTORY_FILE = os.getenv("TRADE_HISTORY_FILE", "trade_history.json")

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
DIRECTION_COOLDOWN_SEC = int(os.getenv("DIRECTION_COOLDOWN_SEC", "3600"))
SWING_COOLDOWN_SEC = int(os.getenv("SWING_COOLDOWN_SEC", "21600"))

TIMEOUT = 20
RETRIES = 4


# ============================================================
# SHARED QUALITY, ANTI-TRAP & VOLATILITY SETTINGS
# ============================================================

MIN_SCORE = int(os.getenv("MIN_SCORE", "6"))
MIN_VOLATILITY_EXPANSION = float(os.getenv("MIN_VOLATILITY_EXPANSION", "1.00"))
MAX_OPPOSITE_WICK_RATIO = float(os.getenv("MAX_OPPOSITE_WICK_RATIO", "0.48"))
SL_ATR_MULTIPLIER = float(os.getenv("SL_ATR_MULTIPLIER", "1.45"))
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0020"))
GOLD_MIN_SL_PCT = float(os.getenv("GOLD_MIN_SL_PCT", "0.0012"))

# Swing-specific SL & trend thresholds (kept wide & strong)
SWING_MIN_SL_PCT = float(os.getenv("SWING_MIN_SL_PCT", "0.012"))
GOLD_SWING_MIN_SL_PCT = float(os.getenv("GOLD_SWING_MIN_SL_PCT", "0.0045"))
MIN_SWING_ADX_4H = float(os.getenv("MIN_SWING_ADX_4H", "20.0"))
MIN_SWING_BODY_RATIO = float(os.getenv("MIN_SWING_BODY_RATIO", "0.40"))
MIN_SWING_VOLUME_RATIO = float(os.getenv("MIN_SWING_VOLUME_RATIO", "0.95"))

# Funding rate crowding guard (0.0008 = 0.08%)
MAX_CROWDED_FUNDING_RATE = float(os.getenv("MAX_CROWDED_FUNDING_RATE", "0.0008"))

# Balanced setup-specific thresholds
MIN_TREND_BODY_RATIO = float(os.getenv("MIN_TREND_BODY_RATIO", "0.38"))
MIN_TREND_VOLUME_RATIO = float(os.getenv("MIN_TREND_VOLUME_RATIO", "0.92"))
MAX_TREND_EXTENSION = float(os.getenv("MAX_TREND_EXTENSION", "2.40"))

MIN_PULLBACK_BODY_RATIO = float(os.getenv("MIN_PULLBACK_BODY_RATIO", "0.30"))
MIN_PULLBACK_VOLUME_RATIO = float(os.getenv("MIN_PULLBACK_VOLUME_RATIO", "0.82"))
MAX_PULLBACK_EXTENSION = float(os.getenv("MAX_PULLBACK_EXTENSION", "2.60"))

MIN_BREAKOUT_BODY_RATIO = float(os.getenv("MIN_BREAKOUT_BODY_RATIO", "0.45"))
MIN_BREAKOUT_VOLUME_RATIO = float(os.getenv("MIN_BREAKOUT_VOLUME_RATIO", "1.12"))
MIN_BREAKOUT_15M_VOL_RATIO = float(os.getenv("MIN_BREAKOUT_15M_VOL_RATIO", "0.85"))

MIN_SMC_BODY_RATIO = float(os.getenv("MIN_SMC_BODY_RATIO", "0.32"))
MIN_SMC_VOLUME_RATIO = float(os.getenv("MIN_SMC_VOLUME_RATIO", "0.85"))

# Bounce Zone & Down Zone engine thresholds
MIN_ZONE_BODY_RATIO = float(os.getenv("MIN_ZONE_BODY_RATIO", "0.34"))
MIN_ZONE_VOLUME_RATIO = float(os.getenv("MIN_ZONE_VOLUME_RATIO", "0.88"))
ZONE_PROXIMITY_ATR = float(os.getenv("ZONE_PROXIMITY_ATR", "0.85"))
LONG_ZONE_RSI_MAX = float(os.getenv("LONG_ZONE_RSI_MAX", "65.0"))
SHORT_ZONE_RSI_MIN = float(os.getenv("SHORT_ZONE_RSI_MIN", "35.0"))

# Pullback RSI windows
LONG_PULLBACK_RSI_MIN = 28.0
LONG_PULLBACK_RSI_MAX = 66.0
SHORT_PULLBACK_RSI_MIN = 34.0
SHORT_PULLBACK_RSI_MAX = 72.0

# Breakout RSI anti-exhaustion guards
LONG_BREAKOUT_RSI_MAX = 70.0
SHORT_BREAKOUT_RSI_MIN = 30.0

# Market structure settings
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
STRUCTURE_MAX_AGE = 6
STRUCTURE_ATR_BUFFER = 0.03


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
SESSION.headers.update({"User-Agent": "Master-Multi-Setup-Bot/6.6"})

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


def is_crowded_funding(side, funding_rate):
    if side == "LONG" and funding_rate > MAX_CROWDED_FUNDING_RATE:
        return True
    if side == "SHORT" and funding_rate < -MAX_CROWDED_FUNDING_RATE:
        return True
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
                "bos_down": False,
                "choch_up": event_type == "CHOCH_UP",
                "choch_down": False,
                "swing_high": swing_high,
                "swing_low": swing_low,
                "bias": "BULLISH",
                "event_type": event_type,
            }
        if broke_down:
            event_type = "CHOCH_DOWN" if bias_before == "BULLISH" else "BOS_DOWN"
            return {
                "bos_up": False,
                "bos_down": event_type == "BOS_DOWN",
                "choch_up": False,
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
    high, low = float(recent.high.max()), float(recent.low.min())
    eq = (high + low) / 2
    price = float(df.iloc[-1].close)
    return {"zone": "DISCOUNT" if price < eq else "PREMIUM", "high": high, "low": low, "equilibrium": eq}


def liquidity_analysis(df, lookback=25):
    recent = df.iloc[-lookback - 1:-1]
    current = df.iloc[-1]

    eq_high = float(recent.high.max())
    eq_low = float(recent.low.min())

    sweep_high = bool(current.high > eq_high and current.close < eq_high)
    sweep_low = bool(current.low < eq_low and current.close > eq_low)

    return {
        "sweep_high": sweep_high,
        "sweep_low": sweep_low,
        "equal_high": eq_high,
        "equal_low": eq_low,
        "trap_detected": sweep_high or sweep_low,
    }


def classify_market_regime(d4, d1, d15, d5):
    trend4 = ema_direction(d4)
    trend1 = ema_direction(d1)
    c5 = d5.iloc[-1]
    c15 = d15.iloc[-1]

    vol_exp = float(c5.get("volatility_expansion", 1.0))
    adx5 = float(c5.get("adx", 0.0))
    adx15 = float(c15.get("adx", 0.0))

    recent15 = d15.iloc[-20:-1]
    range_high = float(recent15.high.max())
    range_low = float(recent15.low.min())
    atr15 = max(float(c15.atr), 1e-12)
    tight_consolidation = ((range_high - range_low) / atr15) < 4.5 and float(c15.get("volatility_expansion", 1.0)) <= 1.15

    if trend4 == "BULLISH" and trend1 == "BULLISH" and max(adx5, adx15) >= 16.0:
        regime = "TREND_UP"
    elif trend4 == "BEARISH" and trend1 == "BEARISH" and max(adx5, adx15) >= 16.0:
        regime = "TREND_DOWN"
    elif tight_consolidation and vol_exp >= MIN_VOLATILITY_EXPANSION:
        regime = "BREAKOUT_READY"
    elif float(c5.close) > float(c5.open) and (trend4 == "BEARISH" or float(c5.close) < float(c5.ema50)):
        regime = "PULLBACK_BOUNCE"
    elif float(c5.close) < float(c5.open) and (trend4 == "BULLISH" or float(c5.close) > float(c5.ema50)):
        regime = "PULLBACK_DOWN"
    elif vol_exp < 0.92:
        regime = "RANGE_LOW_VOL"
    else:
        regime = "TRANSITION"

    return {
        "regime": regime,
        "trend4": trend4,
        "trend1": trend1,
        "vol_exp": vol_exp,
        "adx5": adx5,
        "adx15": adx15,
        "range_high": range_high,
        "range_low": range_low,
    }


# ============================================================
# SETUP-SPECIFIC RISK & TARGET CALCULATORS
# ============================================================

def build_levels_from_risk(entry, sl, atr, rr1, rr2, rr3, side, symbol="", is_swing=False):
    if is_swing:
        min_pct = GOLD_SWING_MIN_SL_PCT if symbol == GOLD else SWING_MIN_SL_PCT
        atr_floor = atr * 1.5
    else:
        min_pct = GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT
        atr_floor = atr * 0.75

    if side == "LONG":
        risk = max(entry - sl, max(atr_floor, entry * min_pct))
        clean_sl = entry - risk
        return {
            "entry": entry,
            "sl": clean_sl,
            "tp1": entry + rr1 * risk,
            "tp2": entry + rr2 * risk,
            "tp3": entry + rr3 * risk,
        }

    risk = max(sl - entry, max(atr_floor, entry * min_pct))
    clean_sl = entry + risk
    return {
        "entry": entry,
        "sl": clean_sl,
        "tp1": entry - rr1 * risk,
        "tp2": entry - rr2 * risk,
        "tp3": entry - rr3 * risk,
    }


def setup_levels(df5, side, setup_type, symbol=""):
    current = df5.iloc[-1]
    entry = float(current.close)
    atr = max(float(current.atr), entry * 0.0005)
    swing_low = float(df5.iloc[-6:].low.min())
    swing_high = float(df5.iloc[-6:].high.max())

    if setup_type == "TREND":
        if side == "LONG":
            raw_sl = min(swing_low - 0.30 * atr, entry - 1.45 * atr)
            sl = max(raw_sl, entry - 1.95 * atr)
        else:
            raw_sl = max(swing_high + 0.30 * atr, entry + 1.45 * atr)
            sl = min(raw_sl, entry + 1.95 * atr)
        return build_levels_from_risk(entry, sl, atr, 1.2, 2.0, 3.0, side, symbol=symbol)

    if setup_type == "PULLBACK":
        if side == "LONG":
            raw_sl = min(swing_low - 0.25 * atr, entry - 1.25 * atr)
            sl = max(raw_sl, entry - 1.75 * atr)
        else:
            raw_sl = max(swing_high + 0.25 * atr, entry + 1.25 * atr)
            sl = min(raw_sl, entry + 1.75 * atr)
        return build_levels_from_risk(entry, sl, atr, 1.0, 1.7, 2.5, side, symbol=symbol)

    if setup_type == "BREAKOUT":
        if side == "LONG":
            raw_sl = min(swing_low - 0.30 * atr, entry - 1.35 * atr)
            sl = max(raw_sl, entry - 1.90 * atr)
        else:
            raw_sl = max(swing_high + 0.30 * atr, entry + 1.35 * atr)
            sl = min(raw_sl, entry + 1.90 * atr)
        return build_levels_from_risk(entry, sl, atr, 1.2, 2.0, 2.9, side, symbol=symbol)

    if setup_type == "ZONE":
        if side == "LONG":
            raw_sl = min(swing_low - 0.30 * atr, entry - 1.35 * atr)
            sl = max(raw_sl, entry - 1.85 * atr)
        else:
            raw_sl = max(swing_high + 0.30 * atr, entry + 1.35 * atr)
            sl = min(raw_sl, entry + 1.85 * atr)
        return build_levels_from_risk(entry, sl, atr, 1.1, 1.9, 2.8, side, symbol=symbol)

    min_pct = GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT
    if side == "LONG":
        raw_sl = min(swing_low - 0.25 * atr, entry - max(1.40 * atr, entry * min_pct))
        sl = max(raw_sl, entry - 2.00 * atr)
    else:
        raw_sl = max(swing_high + 0.25 * atr, entry + max(1.40 * atr, entry * min_pct))
        sl = min(raw_sl, entry + 2.00 * atr)
    return build_levels_from_risk(entry, sl, atr, 1.3, 2.2, 3.2, side, symbol=symbol)


def swing_levels(d1, d5, side, symbol=""):
    """Calculates wide higher-timeframe SL and multi-day TP1/TP2/TP3 for swing trades."""
    entry = float(d5.iloc[-1].close)
    c1 = d1.iloc[-1]
    atr1h = max(float(c1.atr), entry * 0.002)
    h1_swing_low = float(d1.iloc[-12:].low.min())
    h1_swing_high = float(d1.iloc[-12:].high.max())

    if side == "LONG":
        raw_sl = min(h1_swing_low - 0.50 * atr1h, entry - 2.2 * atr1h)
        sl = max(raw_sl, entry - 3.4 * atr1h)
    else:
        raw_sl = max(h1_swing_high + 0.50 * atr1h, entry + 2.2 * atr1h)
        sl = min(raw_sl, entry + 3.4 * atr1h)

    return build_levels_from_risk(entry, sl, atr1h, 2.0, 3.8, 6.0, side, symbol=symbol, is_swing=True)


# ============================================================
# 6 SPECIALIZED SIGNAL ENGINES
# ============================================================

def evaluate_trend_engine(symbol, d4, d1, d15, d5, regime_info, funding_rate, reasons):
    c5 = d5.iloc[-1]
    prev = d5.iloc[-2]
    c15 = d15.iloc[-1]
    price = float(c5.close)
    open_p = float(c5.open)
    rsi = float(c5.rsi)
    atr = max(float(c5.atr), 1e-12)
    recent_low = float(d5.iloc[-6:].low.min())
    recent_high = float(d5.iloc[-6:].high.max())

    trend4 = regime_info["trend4"]
    trend1 = regime_info["trend1"]
    m15_bull = float(c15.close) >= float(c15.ema21) and float(c15.rsi) >= 46.0
    m15_bear = float(c15.close) <= float(c15.ema21) and float(c15.rsi) <= 54.0

    side = None
    if (
        trend4 == "BULLISH"
        and trend1 == "BULLISH"
        and m15_bull
        and price > open_p
        and price >= float(prev.close) * 0.9995
        and 44.0 <= rsi <= 72.0
        and (recent_high - price) / atr <= 1.5
    ):
        side = "LONG"
    elif (
        trend4 == "BEARISH"
        and trend1 == "BEARISH"
        and m15_bear
        and price < open_p
        and price <= float(prev.close) * 1.0005
        and 28.0 <= rsi <= 56.0
        and (price - recent_low) / atr <= 1.5
    ):
        side = "SHORT"

    if not side:
        reasons["trend_no_setup"] += 1
        return None
    if is_crowded_funding(side, funding_rate):
        reasons["crowded_funding_skip"] += 1
        return None
    if is_trap_candle(c5, side):
        reasons["trend_wick_trap"] += 1
        return None
    if float(c5.volume_ratio) < MIN_TREND_VOLUME_RATIO or float(c5.body_ratio) < MIN_TREND_BODY_RATIO:
        reasons["trend_weak_candle"] += 1
        return None
    if abs(price - float(c5.ema21)) / atr > MAX_TREND_EXTENSION:
        reasons["trend_extended"] += 1
        return None

    levels = setup_levels(d5, side, "TREND", symbol=symbol)
    return {
        "engine": "TREND",
        "symbol": symbol,
        "side": side,
        "score": 8,
        **levels,
        "candle_ts": int(c5.timestamp),
        "regime": regime_info["regime"],
        "rsi5": rsi,
        "volume_ratio5": float(c5.volume_ratio),
        "confirmation": f"4H/1H/15M {side} Aligned + 5M Continuation Candle",
        "funding_rate": funding_rate,
    }


def evaluate_pullback_engine(symbol, d1, d5, regime_info, funding_rate, reasons):
    c5 = d5.iloc[-1]
    prev = d5.iloc[-2]
    price = float(c5.close)
    open_p = float(c5.open)
    rsi = float(c5.rsi)
    atr = max(float(c5.atr), 1e-12)

    h1_base = max(float(d1.iloc[-5].close), 1e-12)
    h1_change = ((price - h1_base) / h1_base) * 100.0
    trend4 = regime_info["trend4"]
    trend1 = regime_info["trend1"]

    bullish_context = (
        trend4 == "BULLISH"
        and trend1 in ("BULLISH", "MIXED")
        and (-2.2 <= h1_change <= 1.5)
        and price > float(d1.iloc[-1].ema50)
    )
    bearish_context = (
        trend4 == "BEARISH"
        and trend1 in ("BEARISH", "MIXED")
        and (-1.5 <= h1_change <= 2.2)
        and price < float(d1.iloc[-1].ema50)
    )

    long_bounce = (
        bullish_context
        and (price > open_p)
        and (price >= float(prev.close))
        and (LONG_PULLBACK_RSI_MIN <= rsi <= LONG_PULLBACK_RSI_MAX)
    )
    short_down = (
        bearish_context
        and (price < open_p)
        and (price <= float(prev.close))
        and (SHORT_PULLBACK_RSI_MIN <= rsi <= SHORT_PULLBACK_RSI_MAX)
    )

    if not long_bounce and not short_down:
        reasons["pullback_no_trigger"] += 1
        return None

    side = "LONG" if long_bounce else "SHORT"
    if is_crowded_funding(side, funding_rate):
        reasons["crowded_funding_skip"] += 1
        return None
    if is_trap_candle(c5, side):
        reasons["pullback_wick_trap"] += 1
        return None
    if float(c5.volume_ratio) < MIN_PULLBACK_VOLUME_RATIO or float(c5.body_ratio) < MIN_PULLBACK_BODY_RATIO:
        reasons["pullback_weak_candle"] += 1
        return None
    if abs(price - float(c5.ema21)) / atr > MAX_PULLBACK_EXTENSION:
        reasons["pullback_extended"] += 1
        return None

    label = "PULLBACK BOUNCE" if side == "LONG" else "PULLBACK DOWN"
    levels = setup_levels(d5, side, "PULLBACK", symbol=symbol)
    return {
        "engine": "PULLBACK",
        "symbol": symbol,
        "side": side,
        "score": 8,
        **levels,
        "candle_ts": int(c5.timestamp),
        "regime": regime_info["regime"],
        "rsi5": rsi,
        "volume_ratio5": float(c5.volume_ratio),
        "confirmation": f"5M {label} + HTF Trend Aligned",
        "funding_rate": funding_rate,
    }


def evaluate_breakout_engine(symbol, d15, d5, regime_info, funding_rate, reasons):
    c5 = d5.iloc[-1]
    c15 = d15.iloc[-1]
    price = float(c5.close)
    open_p = float(c5.open)
    rsi5 = float(c5.rsi)
    range_high = float(regime_info["range_high"])
    range_low = float(regime_info["range_low"])
    atr5 = max(float(c5.atr), 1e-12)

    side = None
    if (
        price > open_p
        and price > range_high + 0.04 * atr5
        and float(c15.close) > range_high * 0.999
        and rsi5 <= LONG_BREAKOUT_RSI_MAX
        and regime_info["trend4"] != "BEARISH"
    ):
        side = "LONG"
    elif (
        price < open_p
        and price < range_low - 0.04 * atr5
        and float(c15.close) < range_low * 1.001
        and rsi5 >= SHORT_BREAKOUT_RSI_MIN
        and regime_info["trend4"] != "BULLISH"
    ):
        side = "SHORT"

    if not side:
        reasons["breakout_no_level_break"] += 1
        return None
    if is_crowded_funding(side, funding_rate):
        reasons["crowded_funding_skip"] += 1
        return None
    if float(c15.volume_ratio) < MIN_BREAKOUT_15M_VOL_RATIO:
        reasons["breakout_weak_15m_vol"] += 1
        return None
    if is_trap_candle(c5, side, max_wick_ratio=0.44):
        reasons["breakout_wick_trap"] += 1
        return None
    if float(c5.volume_ratio) < MIN_BREAKOUT_VOLUME_RATIO or float(c5.body_ratio) < MIN_BREAKOUT_BODY_RATIO:
        reasons["breakout_weak_impulse"] += 1
        return None

    levels = setup_levels(d5, side, "BREAKOUT", symbol=symbol)
    return {
        "engine": "BREAKOUT",
        "symbol": symbol,
        "side": side,
        "score": 8,
        **levels,
        "candle_ts": int(c5.timestamp),
        "regime": regime_info["regime"],
        "rsi5": rsi5,
        "volume_ratio5": float(c5.volume_ratio),
        "confirmation": f"15M/5M Range Break + High-Volume Impulse ({side})",
        "funding_rate": funding_rate,
    }


def evaluate_smc_engine(symbol, d15, d5, regime_info, funding_rate, reasons):
    c5 = d5.iloc[-1]
    c15 = d15.iloc[-1]
    structure = market_structure(d15)
    pd_zone = premium_discount(d15)
    liquidity = liquidity_analysis(d15)

    bearish_breakdown = regime_info["regime"] == "TREND_DOWN" and structure["bos_down"]
    bullish_breakout = regime_info["regime"] == "TREND_UP" and structure["bos_up"]

    side = None
    if (
        pd_zone["zone"] == "DISCOUNT"
        and not bearish_breakdown
        and (structure["choch_up"] or structure["bos_up"] or (liquidity["sweep_low"] and regime_info["trend4"] != "BEARISH"))
        and float(c15.close) > float(c15.open)
        and float(c5.rsi) <= 67.0
    ):
        side = "LONG"

    if (
        not side
        and pd_zone["zone"] == "PREMIUM"
        and not bullish_breakout
        and (structure["choch_down"] or structure["bos_down"] or (liquidity["sweep_high"] and regime_info["trend4"] != "BULLISH"))
        and float(c15.close) < float(c15.open)
        and float(c5.rsi) >= 33.0
    ):
        side = "SHORT"

    if not side:
        reasons["smc_no_sweep_or_shift"] += 1
        return None
    if is_crowded_funding(side, funding_rate):
        reasons["crowded_funding_skip"] += 1
        return None
    if is_trap_candle(c15, side):
        reasons["smc_wick_trap"] += 1
        return None
    if (
        float(c15.volume_ratio) < MIN_SMC_VOLUME_RATIO
        or float(c5.volume_ratio) < MIN_SMC_VOLUME_RATIO
        or float(c15.body_ratio) < MIN_SMC_BODY_RATIO
    ):
        reasons["smc_weak_candle"] += 1
        return None

    score = (
        6
        + int(liquidity["trap_detected"])
        + int(structure["event_type"] != "NONE")
        + int(pd_zone["zone"] == ("DISCOUNT" if side == "LONG" else "PREMIUM"))
    )
    if score < MIN_SCORE:
        reasons["smc_low_score"] += 1
        return None

    levels = setup_levels(d5, side, "SMC", symbol=symbol)
    return {
        "engine": "SMC",
        "symbol": symbol,
        "side": side,
        "score": score,
        **levels,
        "candle_ts": int(c15.timestamp),
        "regime": regime_info["regime"],
        "rsi5": float(c5.rsi),
        "volume_ratio5": float(c5.volume_ratio),
        "confirmation": f"15M {structure['event_type']} / Sweep + {pd_zone['zone']}",
        "funding_rate": funding_rate,
    }


def evaluate_zone_engine(symbol, d15, d5, regime_info, funding_rate, reasons):
    """Identifies Bounce Zones (LONG) and Down Zones (SHORT) from swing levels, liquidity & EMA rejection."""
    c5 = d5.iloc[-1]
    prev5 = d5.iloc[-2]
    price = float(c5.close)
    open_p = float(c5.open)
    low_p = float(c5.low)
    high_p = float(c5.high)
    rsi5 = float(c5.rsi)
    atr5 = max(float(c5.atr), 1e-12)

    recent15 = d15.iloc[-25:-1]
    support_zone = float(recent15.low.min())
    resistance_zone = float(recent15.high.max())
    liq15 = liquidity_analysis(d15, lookback=20)
    ema21_15 = float(d15.iloc[-1].ema21)
    ema50_15 = float(d15.iloc[-1].ema50)

    near_bounce_zone = (
        abs(low_p - support_zone) <= ZONE_PROXIMITY_ATR * atr5
        or abs(low_p - ema21_15) <= 0.55 * atr5
        or abs(low_p - ema50_15) <= 0.55 * atr5
        or bool(liq15["sweep_low"])
    )
    near_down_zone = (
        abs(high_p - resistance_zone) <= ZONE_PROXIMITY_ATR * atr5
        or abs(high_p - ema21_15) <= 0.55 * atr5
        or abs(high_p - ema50_15) <= 0.55 * atr5
        or bool(liq15["sweep_high"])
    )

    bounce_trigger = (
        near_bounce_zone
        and price > open_p
        and price >= float(prev5.close) * 0.9995
        and low_p <= float(prev5.low) * 1.002
        and rsi5 <= LONG_ZONE_RSI_MAX
        and regime_info["trend4"] != "BEARISH"
    )
    down_trigger = (
        near_down_zone
        and price < open_p
        and price <= float(prev5.close) * 1.0005
        and high_p >= float(prev5.high) * 0.998
        and rsi5 >= SHORT_ZONE_RSI_MIN
        and regime_info["trend4"] != "BULLISH"
    )

    if not bounce_trigger and not down_trigger:
        reasons["zone_no_setup"] += 1
        return None

    side = "LONG" if bounce_trigger else "SHORT"
    if is_crowded_funding(side, funding_rate):
        reasons["crowded_funding_skip"] += 1
        return None
    if is_trap_candle(c5, side, max_wick_ratio=0.45):
        reasons["zone_wick_trap"] += 1
        return None
    if float(c5.volume_ratio) < MIN_ZONE_VOLUME_RATIO or float(c5.body_ratio) < MIN_ZONE_BODY_RATIO:
        reasons["zone_weak_candle"] += 1
        return None

    zone_type = "BOUNCE ZONE" if side == "LONG" else "DOWN ZONE"
    zone_ref = support_zone if side == "LONG" else resistance_zone
    levels = setup_levels(d5, side, "ZONE", symbol=symbol)
    return {
        "engine": "ZONE",
        "symbol": symbol,
        "side": side,
        "score": 8,
        **levels,
        "candle_ts": int(c5.timestamp),
        "regime": regime_info["regime"],
        "rsi5": rsi5,
        "volume_ratio5": float(c5.volume_ratio),
        "confirmation": f"{zone_type} Rejection ({side}) near {fmt(zone_ref)} / 15M EMA",
        "funding_rate": funding_rate,
    }


def evaluate_swing_engine(symbol, d4, d1, d15, d5, regime_info, funding_rate, reasons):
    """Multi-day / multi-session Swing Trading engine using 4H + 1H trend & structure."""
    c4 = d4.iloc[-1]
    c1 = d1.iloc[-1]
    prev1 = d1.iloc[-2]
    c15 = d15.iloc[-1]
    c5 = d5.iloc[-1]

    adx4 = float(c4.get("adx", 0.0))
    adx1 = float(c1.get("adx", 0.0))
    if adx4 < MIN_SWING_ADX_4H or adx1 < 18.0:
        reasons["swing_sideways_skip"] += 1
        return None

    trend4 = regime_info["trend4"]
    trend1 = regime_info["trend1"]
    rsi1 = float(c1.rsi)
    atr1 = max(float(c1.atr), 1e-12)

    near_1h_value = abs(float(c1.close) - float(c1.ema21)) <= 1.8 * atr1
    m15_bull = float(c15.close) > float(c15.ema21)
    m15_bear = float(c15.close) < float(c15.ema21)

    side = None
    if (
        trend4 == "BULLISH"
        and trend1 == "BULLISH"
        and near_1h_value
        and m15_bull
        and float(c1.close) > float(c1.open)
        and float(c1.close) > float(prev1.close)
        and 42.0 <= rsi1 <= 66.0
    ):
        side = "LONG"
    elif (
        trend4 == "BEARISH"
        and trend1 == "BEARISH"
        and near_1h_value
        and m15_bear
        and float(c1.close) < float(c1.open)
        and float(c1.close) < float(prev1.close)
        and 34.0 <= rsi1 <= 58.0
    ):
        side = "SHORT"

    if not side:
        reasons["swing_no_setup"] += 1
        return None
    if is_crowded_funding(side, funding_rate):
        reasons["crowded_funding_skip"] += 1
        return None
    if is_trap_candle(c1, side):
        reasons["swing_wick_trap"] += 1
        return None
    if float(c1.volume_ratio) < MIN_SWING_VOLUME_RATIO or float(c1.body_ratio) < MIN_SWING_BODY_RATIO:
        reasons["swing_weak_candle"] += 1
        return None

    levels = swing_levels(d1, d5, side, symbol=symbol)
    return {
        "engine": "SWING",
        "symbol": symbol,
        "side": side,
        "score": 9,
        **levels,
        "candle_ts": int(c1.timestamp),
        "regime": f"SWING_{regime_info['regime']}",
        "rsi5": float(c5.rsi),
        "rsi1h": rsi1,
        "adx4h": adx4,
        "volume_ratio5": float(c1.volume_ratio),
        "confirmation": f"4H/1H Swing Trend (ADX {adx4:.1f}) + 1H EMA21 Continuation ({side})",
        "funding_rate": funding_rate,
    }


def analyze_symbol_multi_setup(symbol, d4, d1, d15, d5, funding_rate):
    reasons = {
        "low_volatility": 0,
        "crowded_funding_skip": 0,
        "trend_no_setup": 0,
        "trend_wick_trap": 0,
        "trend_weak_candle": 0,
        "trend_extended": 0,
        "pullback_no_trigger": 0,
        "pullback_wick_trap": 0,
        "pullback_weak_candle": 0,
        "pullback_extended": 0,
        "breakout_transition_skip": 0,
        "breakout_no_level_break": 0,
        "breakout_weak_15m_vol": 0,
        "breakout_wick_trap": 0,
        "breakout_weak_impulse": 0,
        "smc_no_sweep_or_shift": 0,
        "smc_wick_trap": 0,
        "smc_weak_candle": 0,
        "smc_low_score": 0,
        "zone_no_setup": 0,
        "zone_wick_trap": 0,
        "zone_weak_candle": 0,
        "swing_sideways_skip": 0,
        "swing_no_setup": 0,
        "swing_wick_trap": 0,
        "swing_weak_candle": 0,
    }

    regime_info = classify_market_regime(d4, d1, d15, d5)

    swing_sig = evaluate_swing_engine(symbol, d4, d1, d15, d5, regime_info, funding_rate, reasons)

    signals = []
    if swing_sig:
        signals.append(swing_sig)

    if regime_info["vol_exp"] < MIN_VOLATILITY_EXPANSION and regime_info["regime"] == "RANGE_LOW_VOL":
        reasons["low_volatility"] += 1
        return signals, reasons

    intraday_signals = []
    for evaluator in (
        lambda: evaluate_trend_engine(symbol, d4, d1, d15, d5, regime_info, funding_rate, reasons),
        lambda: evaluate_pullback_engine(symbol, d1, d5, regime_info, funding_rate, reasons),
        lambda: evaluate_breakout_engine(symbol, d15, d5, regime_info, funding_rate, reasons),
        lambda: evaluate_smc_engine(symbol, d15, d5, regime_info, funding_rate, reasons),
        lambda: evaluate_zone_engine(symbol, d15, d5, regime_info, funding_rate, reasons),
    ):
        sig = evaluator()
        if sig:
            intraday_signals.append(sig)

    deduped = {}
    for sig in intraday_signals:
        pair_key = f"{sig['symbol']}:{sig['side']}"
        existing = deduped.get(pair_key)
        if not existing or int(sig.get("score", 0)) > int(existing.get("score", 0)):
            deduped[pair_key] = sig

    signals.extend(deduped.values())
    return signals, reasons


# ============================================================
# STATE, TP1/TP2/SL/TP3 TRACKER, HISTORY & TELEGRAM DISPATCH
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
        "engine": trade.get("engine", "TRADE"),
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
        eng = str(item.get("engine", "OTHER"))
        out = str(item.get("outcome", ""))
        row = stats.setdefault(eng, {"TP1": 0, "TP2": 0, "TP3": 0, "SL": 0})
        if out in row:
            row[out] += 1
    parts = []
    for eng, c in sorted(stats.items()):
        parts.append(f"{eng}[TP1:{c['TP1']} TP2:{c['TP2']} TP3:{c['TP3']} SL:{c['SL']}]")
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
        tp3 = float(trade.get("tp3", 0) or 0)
        sl = float(trade.get("sl", 0) or 0)
        be_alerted = bool(trade.get("be_alerted", False))
        tp2_alerted = bool(trade.get("tp2_alerted", False))

        if side not in ("LONG", "SHORT") or entry <= 0:
            continue

        hit_sl = (side == "LONG" and sl > 0 and low_p <= sl) or (
            side == "SHORT" and sl > 0 and high_p >= sl
        )
        hit_tp3 = (side == "LONG" and tp3 > 0 and high_p >= tp3) or (
            side == "SHORT" and tp3 > 0 and low_p <= tp3
        )

        if hit_sl:
            del active_trades_state[key]
            changed = True
            record_trade_outcome(history, trade, "SL", sl if sl > 0 else close_price)
            history_changed = True
            alerts.append(
                f"🛑 STOP LOSS HIT ALERT!\n\n"
                f"Coin: {symbol} ({side} | {trade.get('engine', 'TRADE')})\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"Stop Loss Level: {fmt(sl)}\n"
                f"Current Price: {fmt(close_price)}\n\n"
                f"👉 Trade closed cleanly. Wait for fresh high-probability setup."
            )
            continue

        if hit_tp3:
            del active_trades_state[key]
            changed = True
            record_trade_outcome(history, trade, "TP3", tp3)
            history_changed = True
            alerts.append(
                f"🏆 TAKE-PROFIT 3 (FINAL TARGET) HIT!\n\n"
                f"Coin: {symbol} ({side} | {trade.get('engine', 'TRADE')})\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP3 Target: {fmt(tp3)}\n"
                f"Current Price: {fmt(close_price)}\n\n"
                f"👉 All targets achieved! Trade cycle completed."
            )
            continue

        hit_tp1 = tp1 > 0 and (
            (side == "LONG" and high_p >= tp1) or (side == "SHORT" and low_p <= tp1)
        )
        hit_tp2 = tp2 > 0 and (
            (side == "LONG" and high_p >= tp2) or (side == "SHORT" and low_p <= tp2)
        )

        if not tp2_alerted and hit_tp2:
            trade["tp2_alerted"] = True
            trade["be_alerted"] = True
            if tp1 > 0:
                trade["sl"] = tp1
            changed = True
            record_trade_outcome(history, trade, "TP2", tp2)
            history_changed = True
            alerts.append(
                f"🎯 TAKE-PROFIT 2 ALERT!\n\n"
                f"Coin: {symbol} ({side} | {trade.get('engine', 'TRADE')})\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP2 Target: {fmt(tp2)} (Current: {fmt(close_price)})\n\n"
                f"👉 Action: Book more profit and trail Stop Loss to TP1 ({fmt(tp1)})! Riding final portion to TP3."
            )
        elif not be_alerted and hit_tp1:
            trade["be_alerted"] = True
            trade["sl"] = entry
            changed = True
            record_trade_outcome(history, trade, "TP1", tp1)
            history_changed = True
            alerts.append(
                f"🔔 BREAK-EVEN / TAKE-PROFIT 1 ALERT!\n\n"
                f"Coin: {symbol} ({side} | {trade.get('engine', 'TRADE')})\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP1 Target: {fmt(tp1)} (Current: {fmt(close_price)})\n\n"
                f"👉 Action: Move Stop Loss to Entry Price ({fmt(entry)}) (Zero Risk) and secure partial profits! Riding to TP2 & TP3."
            )

    return alerts, changed, history_changed


def build_signal_message(signal):
    side_icon = "🟢 LONG" if signal["side"] == "LONG" else "🔴 SHORT"
    engine_titles = {
        "TREND": "📈 TREND CONTINUATION SIGNAL",
        "PULLBACK": "🔄 DUAL-SIDE PULLBACK SIGNAL",
        "BREAKOUT": "⚡ BREAKOUT EXPANSION SIGNAL",
        "SMC": "🎯 SMC LIQUIDITY & STRUCTURE SIGNAL",
        "ZONE": "🧱 BOUNCE / DOWN ZONE SIGNAL",
        "SWING": "🌊 SWING TRADING SIGNAL (HTF 4H/1H)",
    }
    header = engine_titles.get(signal["engine"], "📊 MULTI-SETUP SIGNAL")

    extra_line = ""
    if signal["engine"] == "SWING":
        extra_line = (
            f"Timeframe Horizon: Multi-Session / Swing (4H + 1H)\n"
            f"1H Volume Ratio: x{signal['volume_ratio5']:.2f} | RSI (1H): {signal.get('rsi1h', 50):.1f}\n"
        )
    else:
        extra_line = (
            f"Volume Expansion: x{signal['volume_ratio5']:.2f}\n"
            f"RSI (5M): {signal['rsi5']:.1f}\n"
        )

    return (
        f"{header}\n\n"
        f"Coin: {signal['symbol']} ({side_icon} | {signal['engine']})\n"
        f"Market Regime: {signal['regime']}\n\n"
        f"Entry: {fmt(signal['entry'])}\n"
        f"Stop Loss: {fmt(signal['sl'])}\n"
        f"TP1: {fmt(signal['tp1'])}\n"
        f"TP2: {fmt(signal['tp2'])}\n"
        f"TP3: {fmt(signal['tp3'])}\n\n"
        f"{extra_line}"
        f"Funding Rate: {signal['funding_rate']*100:.4f}%\n"
        f"Setup: {signal['confirmation']}\n\n"
        f"Risk Note: Algorithmic setup, manage position size and SL strictly."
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


def process_symbol(symbol, funding_map):
    try:
        d4 = fetch_candles(symbol, "4H")
        d1 = fetch_candles(symbol, "1H")
        d15 = fetch_candles(symbol, "15m")
        d5 = fetch_candles(symbol, "5m")

        fr = funding_map.get(symbol, 0.0)
        signals, reasons = analyze_symbol_multi_setup(symbol, d4, d1, d15, d5, fr)
        c5 = d5.iloc[-1]
        price_info = {
            "high": float(c5.high),
            "low": float(c5.low),
            "close": float(c5.close),
        }
        return symbol, signals, reasons, price_info
    except Exception as exc:
        log.warning("Failed processing %s: %s", symbol, exc)
        return symbol, [], {}, {"high": 0.0, "low": 0.0, "close": 0.0}


def register_active_trade(active_trades, signal):
    sym = signal["symbol"]
    trade_key = f"{signal['engine']}:{sym}:{signal['side']}:{signal['candle_ts']}"
    active_trades[trade_key] = {
        "symbol": sym,
        "engine": signal["engine"],
        "side": signal["side"],
        "entry": signal["entry"],
        "sl": signal["sl"],
        "tp1": signal["tp1"],
        "tp2": signal["tp2"],
        "tp3": signal["tp3"],
        "be_alerted": False,
        "tp2_alerted": False,
    }
    return True


def is_in_direction_cooldown(cooldowns, engine, symbol, side, now_ts):
    if engine == "SWING":
        dir_key = f"SWING:{symbol}:{side}"
        last_ts = int(cooldowns.get(dir_key, 0) or 0)
        return (now_ts - last_ts) < SWING_COOLDOWN_SEC
    dir_key = f"{symbol}:{side}"
    last_ts = int(cooldowns.get(dir_key, 0) or 0)
    return (now_ts - last_ts) < DIRECTION_COOLDOWN_SEC


def main():
    log.info("Running Master SMC & Multi-Regime Bot v6.6 (Trend, Pullback, Breakout, SMC, Zone & Swing)")
    if not TOKEN or not CHAT_ID:
        log.warning("Telegram credentials not set (TOKEN=%s, CHAT_ID=%s)", bool(TOKEN), bool(CHAT_ID))

    try:
        contracts, tickers = get_contracts_tickers()
        symbols = select_symbols(contracts=contracts, tickers=tickers)
        funding_map = get_funding_rates(tickers=tickers, symbols=symbols)
        log.info("Scanning %d symbols: %s", len(symbols), ", ".join(symbols))
    except Exception as exc:
        log.error("Initialization failed: %s", exc)
        return

    smc_state = load_state(STATE_FILE, dict)
    mom_state = load_state(MOMENTUM_STATE_FILE, dict)
    active_trades = load_state(ACTIVE_TRADES_FILE, dict)
    trade_history = load_state(TRADE_HISTORY_FILE, list)
    dir_cooldowns = active_trades.get("_direction_cooldowns", {})
    if not isinstance(dir_cooldowns, dict):
        dir_cooldowns = {}

    now_ts = int(time.time())
    all_signals = []
    total_reasons = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_symbol, s, funding_map): s for s in symbols}
        for f in as_completed(futures):
            symbol, sigs, reasons, price_info = f.result()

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
    smc_count = 0
    swing_count = 0
    mom_count = 0
    cooldown_changed = False

    for signal in all_signals:
        eng = signal["engine"]
        sym = signal["symbol"]
        side = signal["side"]
        key = f"{eng}:{sym}:{side}"
        ts = str(signal["candle_ts"])

        state_store = smc_state if eng == "SMC" else mom_state
        state_path = STATE_FILE if eng == "SMC" else MOMENTUM_STATE_FILE

        if state_store.get(key) == ts:
            log.info("Skipping duplicate %s signal for %s %s on candle %s", eng, sym, side, ts)
            continue

        if is_in_direction_cooldown(dir_cooldowns, eng, sym, side, now_ts):
            cd_sec = SWING_COOLDOWN_SEC if eng == "SWING" else DIRECTION_COOLDOWN_SEC
            log.info("Skipping %s %s %s due to active cooldown (%ds)", eng, sym, side, cd_sec)
            continue

        if send_telegram(build_signal_message(signal)):
            sent_count += 1
            if eng == "SMC":
                smc_count += 1
            elif eng == "SWING":
                swing_count += 1
            else:
                mom_count += 1
            state_store[key] = ts
            save_state(state_store, state_path)
            cd_key = f"SWING:{sym}:{side}" if eng == "SWING" else f"{sym}:{side}"
            dir_cooldowns[cd_key] = now_ts
            cooldown_changed = True
            register_active_trade(active_trades, signal)
            active_trades["_direction_cooldowns"] = dir_cooldowns
            save_state(active_trades, ACTIVE_TRADES_FILE)
            log.info(
                "Signal dispatched -> %s | %s %s | Entry=%s SL=%s TP1=%s TP2=%s TP3=%s",
                eng, sym, side,
                fmt(signal["entry"]), fmt(signal["sl"]),
                fmt(signal["tp1"]), fmt(signal["tp2"]), fmt(signal["tp3"]),
            )
        elif cooldown_changed:
            active_trades["_direction_cooldowns"] = dir_cooldowns
            save_state(active_trades, ACTIVE_TRADES_FILE)

    active_skips = {k: v for k, v in total_reasons.items() if v > 0}
    log.info(
        "Advanced scan completed successfully. SMC matches=%d, SWING matches=%d, MOM/OTHER matches=%d, Telegram sent=%d | Skips=%s",
        smc_count,
        swing_count,
        mom_count,
        sent_count,
        active_skips,
    )
    log.info("Engine performance summary -> %s", summarize_history_by_engine(trade_history))


if __name__ == "__main__":
    main()
