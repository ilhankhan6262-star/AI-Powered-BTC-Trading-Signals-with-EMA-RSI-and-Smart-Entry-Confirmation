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
# MASTER GOLD + TOP 10 CRYPTO SMC & RAPID MOMENTUM BOT v5.9
# (Dual-Side Pullback Bounce & Pullback Down + Anti-Trap + Big TPs)
# Bitget USDT-M Futures
# 4H / 1H / 15M / 5M / 30M / 2H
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

MIN_QUOTE_VOLUME = float(
    os.getenv("MIN_QUOTE_VOLUME", "10000000")
)

CANDLE_LIMIT = 300

MAX_WORKERS = max(
    1, int(os.getenv("MAX_WORKERS", "1"))
)

API_INTERVAL = float(
    os.getenv("API_MIN_INTERVAL", "0.60")
)

TIMEOUT = 20
RETRIES = 4


# ============================================================
# SIGNAL QUALITY & ANTI-TRAP SETTINGS
# ============================================================

MIN_SCORE = int(os.getenv("MIN_SCORE", "8"))
MIN_ADX = 14.0

MIN_BODY_RATIO_R1 = 0.34
MIN_VOLUME_RATIO_R1 = 0.92
MIN_BODY_ATR_R1 = 0.24

MIN_BODY_RATIO_R2 = 0.52
MIN_BODY_ATR_R2 = 0.45
MIN_VOLUME_RATIO_R2 = 1.15

# Balanced Volatility Filter
MIN_VOLATILITY_EXPANSION = float(os.getenv("MIN_VOLATILITY_EXPANSION", "1.04"))

# Anti-Trap Opposite Wick Threshold (0.45 = 45% of total candle range)
MAX_OPPOSITE_WICK_RATIO = float(os.getenv("MAX_OPPOSITE_WICK_RATIO", "0.45"))

# Safe Stop-Loss Risk Settings (SMC)
SL_ATR_MULTIPLIER = float(os.getenv("SL_ATR_MULTIPLIER", "1.6"))
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0022"))


# ============================================================
# RAPID MOMENTUM SYSTEM SETTINGS (PULLBACK BOUNCE & PULLBACK DOWN)
# ============================================================

MOMENTUM_THRESHOLDS = {
    "30M": (6, 0.20),
    "1H": (12, 0.32),
    "2H": (24, 0.55),
}

MIN_MOMENTUM_BODY_RATIO = float(os.getenv("MIN_MOMENTUM_BODY_RATIO", "0.40"))
MIN_MOMENTUM_VOLUME_RATIO = float(os.getenv("MIN_MOMENTUM_VOLUME_RATIO", "1.10"))
MAX_MOMENTUM_EXTENSION = float(os.getenv("MAX_MOMENTUM_EXTENSION", "2.30"))

# Pullback Bounce (LONG) & Pullback Down (SHORT) RSI Windows
LONG_RSI_MIN = 28.0
LONG_RSI_MAX = 68.0
SHORT_RSI_MIN = 32.0
SHORT_RSI_MAX = 75.0


# ============================================================
# MARKET STRUCTURE SETTINGS
# ============================================================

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

log = logging.getLogger("master-smc-momentum-bot")

SESSION = requests.Session()

SESSION.headers.update({
    "User-Agent": "Master-SMC-Momentum-Bot/5.9"
})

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
# INDICATORS & VOLATILITY FILTER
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


def is_trap_candle(candle, side):
    """Detects rejection/trap wicks against the intended trade direction."""
    high = float(candle.high)
    low = float(candle.low)
    open_p = float(candle.open)
    close_p = float(candle.close)
    total_range = max(high - low, 1e-12)

    upper_wick = high - max(open_p, close_p)
    lower_wick = min(open_p, close_p) - low

    if side == "LONG":
        return (upper_wick / total_range) > MAX_OPPOSITE_WICK_RATIO
    if side == "SHORT":
        return (lower_wick / total_range) > MAX_OPPOSITE_WICK_RATIO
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
                "hold_ok": True,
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
                "hold_ok": True,
            }

    highs, lows = confirmed_pivots(df)
    if highs and lows:
        empty.update({"swing_high": float(highs[-1][1]), "swing_low": float(lows[-1][1]), "bias": structure_bias(highs, lows)})
    return empty


def premium_discount(df, lookback=50):
    recent = df.iloc[-lookback:]
    high, low = float(recent.high.max()), float(recent.low.min())
    eq = (high + low) / 2
    price = float(df.iloc[-1].close)
    return {"zone": "DISCOUNT" if price < eq else "PREMIUM", "high": high, "low": low, "equilibrium": eq}


# ============================================================
# LIQUIDITY SWEEP & TRAP DETECTOR
# ============================================================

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


def candle_confirmation_routes(df, side):
    current = df.iloc[-1]
    if is_trap_candle(current, side):
        return False, "Rejected by opposite-wick trap filter"

    body = abs(float(current.close - current.open))
    atr = max(float(current.atr), 1e-12)
    body_ratio = float(current.body_ratio)
    vol_ratio = float(current.volume_ratio)

    if side == "LONG":
        directional = current.close > current.open
        if directional and body_ratio >= MIN_BODY_RATIO_R2 and body >= MIN_BODY_ATR_R2 * atr and vol_ratio >= MIN_VOLUME_RATIO_R2:
            return True, "Route 2: Post-Trap Strong Impulse Reversal"
        if directional and body_ratio >= MIN_BODY_RATIO_R1 and body >= MIN_BODY_ATR_R1 * atr and vol_ratio >= MIN_VOLUME_RATIO_R1:
            return True, "Route 1: Standard Trap Reversal Confirmation"
    else:
        directional = current.close < current.open
        if directional and body_ratio >= MIN_BODY_RATIO_R2 and body >= MIN_BODY_ATR_R2 * atr and vol_ratio >= MIN_VOLUME_RATIO_R2:
            return True, "Route 2: Post-Trap Strong Impulse Reversal"
        if directional and body_ratio >= MIN_BODY_RATIO_R1 and body >= MIN_BODY_ATR_R1 * atr and vol_ratio >= MIN_VOLUME_RATIO_R1:
            return True, "Route 1: Standard Trap Reversal Confirmation"

    return False, "No valid confirmation"


def trade_levels(df, side):
    """SMC levels with expanded TP1 / TP2 / TP3 targets."""
    current = df.iloc[-1]
    entry = float(current.close)
    atr = max(float(current.atr), entry * 0.0005)
    risk = max(SL_ATR_MULTIPLIER * atr, entry * MIN_SL_PCT)

    if side == "LONG":
        return {
            "entry": entry,
            "area_low": entry - 0.15 * atr,
            "area_high": entry + 0.10 * atr,
            "sl": entry - risk,
            "tp1": entry + 1.8 * risk,
            "tp2": entry + 3.5 * risk,
            "tp3": entry + 5.5 * risk,
        }

    return {
        "entry": entry,
        "area_low": entry - 0.10 * atr,
        "area_high": entry + 0.15 * atr,
        "sl": entry + risk,
        "tp1": entry - 1.8 * risk,
        "tp2": entry - 3.5 * risk,
        "tp3": entry - 5.5 * risk,
    }


def momentum_trade_levels(df5, side):
    """Safe SL outside recent swing + bigger TP1/TP2/TP3 targets for momentum moves."""
    current = df5.iloc[-1]
    entry = float(current.close)
    atr = max(float(current.atr), entry * 0.0005)
    recent_swing = df5.iloc[-5:]
    swing_low = float(recent_swing.low.min())
    swing_high = float(recent_swing.high.max())

    if side == "LONG":
        raw_sl = min(swing_low - (0.35 * atr), entry - (1.35 * atr))
        sl = max(raw_sl, entry - (2.10 * atr))
        risk = max(entry - sl, atr * 0.80)
        return {
            "entry": entry,
            "area_low": entry - 0.15 * atr,
            "area_high": entry + 0.10 * atr,
            "sl": sl,
            "tp1": entry + (1.4 * risk),
            "tp2": entry + (2.6 * risk),
            "tp3": entry + (4.2 * risk),
        }

    raw_sl = max(swing_high + (0.35 * atr), entry + (1.35 * atr))
    sl = min(raw_sl, entry + (2.10 * atr))
    risk = max(sl - entry, atr * 0.80)
    return {
        "entry": entry,
        "area_low": entry - 0.10 * atr,
        "area_high": entry + 0.15 * atr,
        "sl": sl,
        "tp1": entry - (1.4 * risk),
        "tp2": entry - (2.6 * risk),
        "tp3": entry - (4.2 * risk),
    }


def momentum_analysis(df5):
    output = {}
    price = float(df5.iloc[-1].close)
    for label, (bars, threshold) in MOMENTUM_THRESHOLDS.items():
        start = float(df5.iloc[-bars - 1].close)
        change = ((price - start) / start * 100) if start > 0 else 0.0
        window = df5.iloc[-bars:]
        baseline = df5.iloc[-(bars + 21):-bars]
        expansion = float(window.volume.mean() / baseline.volume.mean()) if float(baseline.volume.mean()) > 0 else 0.0
        output[label] = {
            "direction": "UP" if change > 0 else "DOWN" if change < 0 else "NONE",
            "change_pct": change,
            "volume_expansion": expansion,
            "strong": bool(abs(change) >= threshold and expansion >= 0.95),
        }
    return output


# ============================================================
# ANALYZE SYMBOL: SMC SYSTEM (15M CONFIRMATION + ANTI-TRAP)
# ============================================================

def analyze_symbol_smc(symbol, d4, d1, d15, d5, funding_rate):
    try:
        current = d5.iloc[-1]
        current15 = d15.iloc[-1]

        vol_exp = float(current.get("volatility_expansion", 1.0))
        if vol_exp < MIN_VOLATILITY_EXPANSION:
            return None

        trend4, trend1 = ema_direction(d4), ema_direction(d1)
        structure = market_structure(d15)
        pd_zone = premium_discount(d15)
        liquidity = liquidity_analysis(d15)

        has_sweep = liquidity["trap_detected"]

        side = None
        if trend4 == "BULLISH" and (structure["bias"] == "BULLISH" or liquidity["sweep_low"]):
            side = "LONG"
        elif trend4 == "BEARISH" and (structure["bias"] == "BEARISH" or liquidity["sweep_high"]):
            side = "SHORT"
        else:
            return None

        if side == "LONG" and funding_rate > 0.02:
            if not liquidity["sweep_low"]:
                return None
        elif side == "SHORT" and funding_rate < -0.02:
            if not liquidity["sweep_high"]:
                return None

        conf_ok, conf_reason = candle_confirmation_routes(d15, side)
        if not conf_ok:
            return None

        score = (
            7
            + int(has_sweep)
            + int(structure["event_type"] != "NONE")
            + int(pd_zone["zone"] == ("DISCOUNT" if side == "LONG" else "PREMIUM"))
        )
        if score < MIN_SCORE:
            return None

        return {
            "symbol": symbol,
            "side": side,
            "score": score,
            **trade_levels(d5, side),
            "candle_ts": int(current15.timestamp),
            "trend4": trend4,
            "trend1": trend1,
            "pd_zone": pd_zone,
            "liquidity": liquidity,
            "structure": structure,
            "confirmation": f"15M {conf_reason}",
            "rsi5": float(current.rsi),
            "adx5": float(current.adx),
            "volume_ratio5": float(current.volume_ratio),
            "funding_rate": funding_rate,
        }
    except Exception as exc:
        log.exception("SMC Analysis error for %s: %s", symbol, exc)
        return None


# ============================================================
# ANALYZE SYMBOL: RAPID MOMENTUM SYSTEM (DUAL-SIDE PULLBACK)
# ============================================================

def analyze_symbol_momentum(symbol, d4, d1, d5, funding_rate):
    try:
        current = d5.iloc[-1]
        prev = d5.iloc[-2]

        vol_exp = float(current.get("volatility_expansion", 1.0))
        if vol_exp < MIN_VOLATILITY_EXPANSION:
            return None

        trend4 = ema_direction(d4)
        trend1 = ema_direction(d1)
        momentum = momentum_analysis(d5)

        price = float(current.close)
        open_p = float(current.open)
        prev_close = float(prev.close)
        prev_high = float(prev.high)
        prev_low = float(prev.low)
        rsi = float(current.rsi)

        # Dual-side pullback ignition: supports both pullback bounce (LONG) and pullback down (SHORT)
        long_pullback_bounce = (
            (price > open_p)
            and (price > prev_high or price > prev_close)
            and (LONG_RSI_MIN <= rsi <= LONG_RSI_MAX)
        )
        short_pullback_down = (
            (price < open_p)
            and (price < prev_low or price < prev_close)
            and (SHORT_RSI_MIN <= rsi <= SHORT_RSI_MAX)
        )

        if not long_pullback_bounce and not short_pullback_down:
            return None

        side = "LONG" if long_pullback_bounce else "SHORT"

        # Anti-trap opposite wick check on pullback candle
        if is_trap_candle(current, side):
            return None

        m30 = momentum["30M"]
        m1h = momentum["1H"]
        required_dir = "UP" if side == "LONG" else "DOWN"

        # Allow pullback signals when 30M or 1H shows directional pull move without overextension
        dir_aligned = (m30["direction"] == required_dir) or (m1h["direction"] == required_dir)
        if not dir_aligned:
            return None

        if not m30["strong"] and not m1h["strong"]:
            return None

        if current.volume_ratio < MIN_MOMENTUM_VOLUME_RATIO or current.body_ratio < MIN_MOMENTUM_BODY_RATIO:
            return None

        atr = max(float(current.atr), 1e-12)
        extension = abs(price - float(current.ema21)) / atr
        if extension > MAX_MOMENTUM_EXTENSION:
            return None

        levels = momentum_trade_levels(d5, side)
        pullback_label = "PULLBACK BOUNCE" if side == "LONG" else "PULLBACK DOWN"

        return {
            "symbol": symbol,
            "side": side,
            **levels,
            "candle_ts": int(current.timestamp),
            "trend4": trend4,
            "trend1": trend1,
            "momentum": momentum,
            "rsi5": rsi,
            "adx5": float(current.adx),
            "volume_ratio5": float(current.volume_ratio),
            "extension_atr": extension,
            "confirmation": f"5M {pullback_label} + Anti-Trap + 30M/1H Pull Move",
            "funding_rate": funding_rate,
        }
    except Exception as exc:
        log.exception("Momentum Analysis error for %s: %s", symbol, exc)
        return None


# ============================================================
# STATE, BREAK-EVEN TRACKER & TELEGRAM DISPATCH
# ============================================================

def load_state(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state(state, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def fmt(val):
    val = float(val)
    return f"{val:,.2f}" if val >= 1000 else f"{val:.5f}".rstrip("0").rstrip(".")


def check_active_trades_for_break_even(symbol, current_price, active_trades_state):
    alerts = []
    if current_price <= 0 or symbol not in active_trades_state:
        return alerts

    trade = active_trades_state[symbol]
    side = trade["side"]
    entry = float(trade["entry"])
    tp1 = float(trade["tp1"])
    be_alerted = bool(trade.get("be_alerted", False))

    if not be_alerted:
        hit_tp1 = (side == "LONG" and current_price >= tp1) or (side == "SHORT" and current_price <= tp1)
        if hit_tp1:
            trade["be_alerted"] = True
            alerts.append(
                f"🔔 BREAK-EVEN / TAKE-PROFIT 1 ALERT!\n\n"
                f"Coin: {symbol} ({side})\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP1 Reached at: {fmt(current_price)}\n\n"
                f"👉 Action: Move Stop Loss to Entry Price (Zero Risk) and secure partial profits! Now riding to Mota Targets TP2 & TP3."
            )
    return alerts


def build_smc_message(signal):
    direction = "🟢 LONG (TRAP REVERSAL)" if signal["side"] == "LONG" else "🔴 SHORT (TRAP REVERSAL)"
    return (
        f"🎯 SMART MONEY TRAP & LIQUIDITY REVERSAL\n\n"
        f"Coin: {signal['symbol']} ({direction})\n\n"
        f"Entry: {fmt(signal['entry'])}\n"
        f"Stop Loss: {fmt(signal['sl'])} (Protected behind sweep wick)\n"
        f"TP1: {fmt(signal['tp1'])}\n"
        f"TP2: {fmt(signal['tp2'])} (Mota Profit)\n"
        f"TP3: {fmt(signal['tp3'])} (Max RR Target)\n\n"
        f"Setup: {signal['confirmation']}\n"
        f"Funding Rate: {signal['funding_rate']*100:.4f}%\n"
        f"Score: {signal['score']}/10\n\n"
        f"Risk Note: Algorithmic setup, manage lot size properly."
    )


def build_momentum_message(signal):
    direction = "🟢 LONG (PULLBACK BOUNCE)" if signal["side"] == "LONG" else "🔴 SHORT (PULLBACK DOWN)"
    return (
        f"🚀 RAPID MOMENTUM PULLBACK SIGNAL\n\n"
        f"Coin: {signal['symbol']} ({direction})\n\n"
        f"Entry: {fmt(signal['entry'])}\n"
        f"Stop Loss: {fmt(signal['sl'])} (Safe swing + ATR buffer)\n"
        f"TP1: {fmt(signal['tp1'])}\n"
        f"TP2: {fmt(signal['tp2'])} (Extended Target)\n"
        f"TP3: {fmt(signal['tp3'])} (Big Move Target)\n\n"
        f"Volume Expansion: x{signal['volume_ratio5']:.2f}\n"
        f"Funding Rate: {signal['funding_rate']*100:.4f}%\n"
        f"Confirmation: {signal['confirmation']}\n\n"
        f"Risk Note: High-speed pullback alert, manage risk properly."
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

        smc_res = analyze_symbol_smc(symbol, d4, d1, d15, d5, fr)
        mom_res = analyze_symbol_momentum(symbol, d4, d1, d5, fr)

        current_price = float(d5.iloc[-1].close)
        return symbol, smc_res, mom_res, current_price
    except Exception as exc:
        log.warning("Failed processing %s: %s", symbol, exc)
        return symbol, None, None, 0.0


def register_active_trade(active_trades, signal):
    sym = signal["symbol"]
    active_trades[sym] = {
        "side": signal["side"],
        "entry": signal["entry"],
        "tp1": signal["tp1"],
        "be_alerted": False,
    }
    return True


def main():
    log.info("Running Master SMC & Rapid Momentum Bot v5.9 (Dual-Side Pullback & Big TPs)")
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

    smc_state = load_state(STATE_FILE)
    mom_state = load_state(MOMENTUM_STATE_FILE)
    active_trades = load_state(ACTIVE_TRADES_FILE)

    smc_signals, mom_signals = [], []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_symbol, s, funding_map): s for s in symbols}
        for f in as_completed(futures):
            symbol, smc_res, mom_res, current_price = f.result()

            if symbol in active_trades and current_price > 0:
                be_alerts = check_active_trades_for_break_even(symbol, current_price, active_trades)
                for alert in be_alerts:
                    if send_telegram(alert):
                        save_state(active_trades, ACTIVE_TRADES_FILE)

            if smc_res:
                smc_signals.append(smc_res)
            if mom_res:
                mom_signals.append(mom_res)

    sent_count = 0

    for signal in smc_signals:
        sym = signal["symbol"]
        side = signal["side"]
        key = f"SMC:{sym}:{side}"
        ts = str(signal["candle_ts"])
        if smc_state.get(key) == ts:
            log.info("Skipping duplicate SMC signal for %s %s on candle %s", sym, side, ts)
            continue
        if send_telegram(build_smc_message(signal)):
            sent_count += 1
            smc_state[key] = ts
            save_state(smc_state, STATE_FILE)
            if register_active_trade(active_trades, signal):
                save_state(active_trades, ACTIVE_TRADES_FILE)

    for signal in mom_signals:
        sym = signal["symbol"]
        side = signal["side"]
        key = f"MOM:{sym}:{side}"
        ts = str(signal["candle_ts"])
        if mom_state.get(key) == ts:
            log.info("Skipping duplicate MOM signal for %s %s on candle %s", sym, side, ts)
            continue
        if send_telegram(build_momentum_message(signal)):
            sent_count += 1
            mom_state[key] = ts
            save_state(mom_state, MOMENTUM_STATE_FILE)
            if register_active_trade(active_trades, signal):
                save_state(active_trades, ACTIVE_TRADES_FILE)

    log.info(
        "Advanced scan completed successfully. SMC matches=%d, MOM matches=%d, Telegram sent=%d",
        len(smc_signals),
        len(mom_signals),
        sent_count,
    )


if __name__ == "__main__":
    main()
