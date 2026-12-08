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
# MASTER AMD + BALANCE PRICE RANGE (POC RETEST) BOT v7.3
# Adaptive Regime + Single-Engine Precision Setup (15M Close):
# 1. Market Regime Detection (LOW_VOL / NORMAL_VOL / HIGH_VOL)
# 2. Balance Price Range (Accumulation Box on 15M)
# 3. Balance Price Range Volume Profile -> POC (Point of Control)
# 4. Manipulation Sweep + Support/POC Absorption Guard
# 5. Reclaim + POC Retest + 15M Delta & Absorption Proxy
# 6. Adaptive SL / TP1 / TP2 / TP3 Exit Levels
# + Separate Observation-Only ASTRO_WATCH Alert (7D + 15D Rough Estimate)
# Bitget USDT-M Futures | ALERT ONLY
# ============================================================


BASE_URL = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

STATE_FILE = os.getenv("STATE_FILE", "bot_state.json")
MOMENTUM_STATE_FILE = os.getenv("MOMENTUM_STATE_FILE", "momentum_bot_state.json")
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
DIRECTION_COOLDOWN_SEC = int(os.getenv("DIRECTION_COOLDOWN_SEC", "3600"))
ASTRO_COOLDOWN_SEC = int(os.getenv("ASTRO_COOLDOWN_SEC", str(24 * 3600)))

TIMEOUT = 20
RETRIES = 4


# ============================================================
# BALANCE PRICE RANGE + POC ENGINE PARAMETERS
# ============================================================

# Balance Price Range (Accumulation Box) parameters on 15M
BALANCE_MIN_BARS = int(os.getenv("BALANCE_MIN_BARS", "14"))
BALANCE_MAX_BARS = int(os.getenv("BALANCE_MAX_BARS", "32"))
BALANCE_MAX_HEIGHT_ATR = float(os.getenv("BALANCE_MAX_HEIGHT_ATR", "5.2"))
BPR_VP_BINS = int(os.getenv("BPR_VP_BINS", "36"))

# Manipulation Sweep & Reclaim parameters
MIN_SWEEP_ATR = float(os.getenv("MIN_SWEEP_ATR", "0.15"))
MAX_SWEEP_ATR = float(os.getenv("MAX_SWEEP_ATR", "2.60"))
MAX_SWEEP_AGE_BARS = int(os.getenv("MAX_SWEEP_AGE_BARS", "10"))

# POC Retest Entry Confirmation parameters on 15M Candle Close
POC_TOUCH_TOLERANCE_ATR = float(os.getenv("POC_TOUCH_TOLERANCE_ATR", "0.45"))
MIN_ENTRY_BODY_RATIO = float(os.getenv("MIN_ENTRY_BODY_RATIO", "0.32"))
MIN_SHORT_BODY_RATIO = float(os.getenv("MIN_SHORT_BODY_RATIO", "0.42"))
MIN_ENTRY_VOLUME_RATIO = float(os.getenv("MIN_ENTRY_VOLUME_RATIO", "0.85"))
MAX_OPPOSITE_WICK_RATIO = float(os.getenv("MAX_OPPOSITE_WICK_RATIO", "0.48"))
MAX_LONG_LOWER_WICK_ABSORPTION = float(os.getenv("MAX_LONG_LOWER_WICK_ABSORPTION", "0.38"))
MAX_OPPOSITE_DELTA_PCT = float(os.getenv("MAX_OPPOSITE_DELTA_PCT", "35.0"))
MAX_CROWDED_FUNDING_RATE = float(os.getenv("MAX_CROWDED_FUNDING_RATE", "0.0008"))

# Base Risk & Reward
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0022"))
GOLD_MIN_SL_PCT = float(os.getenv("GOLD_MIN_SL_PCT", "0.0012"))
RR_TP1 = float(os.getenv("RR_TP1", "1.5"))
RR_TP2 = float(os.getenv("RR_TP2", "2.5"))
RR_TP3 = float(os.getenv("RR_TP3", "4.0"))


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

log = logging.getLogger("bpr-poc-bot")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "BalancePriceRange-POC-Bot/7.3"})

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
# INDICATORS, REGIME ADAPTATION, FLOW & BALANCE PRICE RANGE (POC)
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


def detect_market_regime(d15):
    """
    Adapts volatility & exit scaling to current 15M market regime
    without running heavy per-tick backtest loops.
    """
    c15 = d15.iloc[-1]
    close_p = max(float(c15.close), 1e-8)
    atr_p = max(float(c15.atr), close_p * 0.001)
    atr_pct = (atr_p / close_p) * 100.0

    hist_atr_pct = ((d15["atr"].iloc[-60:] / d15["close"].iloc[-60:].replace(0, np.nan)) * 100.0).dropna()
    med_atr_pct = float(hist_atr_pct.median()) if len(hist_atr_pct) > 0 else atr_pct

    if atr_pct >= med_atr_pct * 1.25 or atr_pct >= 1.15:
        regime = "HIGH_VOL"
        return {
            "regime": regime,
            "mode_label": "Wide Buffer + Extended TP",
            "poc_tol_mult": 1.20,
            "sl_buffer_mult": 1.25,
            "tp1_mult": RR_TP1,
            "tp2_mult": RR_TP2 + 0.35,
            "tp3_mult": RR_TP3 + 0.75,
        }

    if atr_pct <= med_atr_pct * 0.78 or atr_pct <= 0.35:
        regime = "LOW_VOL"
        return {
            "regime": regime,
            "mode_label": "Tight Range + Measured TP",
            "poc_tol_mult": 0.85,
            "sl_buffer_mult": 0.90,
            "tp1_mult": max(1.2, RR_TP1 - 0.15),
            "tp2_mult": max(1.9, RR_TP2 - 0.30),
            "tp3_mult": max(3.0, RR_TP3 - 0.50),
        }

    return {
        "regime": "NORMAL_VOL",
        "mode_label": "Balanced Adaptive TP/SL",
        "poc_tol_mult": 1.00,
        "sl_buffer_mult": 1.00,
        "tp1_mult": RR_TP1,
        "tp2_mult": RR_TP2,
        "tp3_mult": RR_TP3,
    }


def compute_15m_flow_and_absorption(candle, prev_candle=None):
    """
    Approximates 15M buying vs selling pressure and wick/lower-tail absorption
    from closed candle OHLC + volume (proxy for level-by-level order flow).
    """
    high = float(candle.high)
    low = float(candle.low)
    open_p = float(candle.open)
    close_p = float(candle.close)
    vol = max(float(candle.volume), 0.0)
    spread = max(high - low, 1e-12)

    close_pos = (close_p - low) / spread
    buy_share = min(1.0, max(0.0, close_pos))
    sell_share = 1.0 - buy_share

    est_buy_vol = vol * buy_share
    est_sell_vol = vol * sell_share
    delta_pct = ((est_buy_vol - est_sell_vol) / vol * 100.0) if vol > 0 else 0.0

    lower_wick = max(0.0, min(open_p, close_p) - low)
    upper_wick = max(0.0, high - max(open_p, close_p))
    lower_wick_ratio = lower_wick / spread
    upper_wick_ratio = upper_wick / spread

    prev_red_absorption = False
    if prev_candle is not None:
        prev_open = float(prev_candle.open)
        prev_close = float(prev_candle.close)
        prev_low = float(prev_candle.low)
        prev_high = float(prev_candle.high)
        prev_spread = max(prev_high - prev_low, 1e-12)
        prev_is_red = prev_close < prev_open
        prev_lower_wick_ratio = max(0.0, min(prev_open, prev_close) - prev_low) / prev_spread
        if prev_is_red and (prev_lower_wick_ratio >= 0.30 or close_p > prev_close):
            prev_red_absorption = True

    absorption_pct = min(100.0, max(0.0, lower_wick_ratio * 100.0 + (20.0 if prev_red_absorption else 0.0)))

    if delta_pct >= 12.0:
        bias = "BUY_PRESSURE"
    elif delta_pct <= -12.0:
        bias = "SELL_PRESSURE"
    else:
        bias = "BALANCED"

    return {
        "delta_pct": delta_pct,
        "bias": bias,
        "lower_wick_ratio": lower_wick_ratio,
        "upper_wick_ratio": upper_wick_ratio,
        "absorption_pct": absorption_pct,
        "prev_red_absorption": prev_red_absorption,
    }


def compute_balance_price_range_poc(bpr_df, bins=BPR_VP_BINS):
    """
    Calculates Balance Price Range (BPR) high/low and extracts the
    Point of Control (POC — highest volume price level inside the BPR box),
    matching the volume profile histogram & POC line shown in the chart.
    """
    bpr_low = float(bpr_df.low.min())
    bpr_high = float(bpr_df.high.max())
    if bpr_high <= bpr_low:
        mid = (bpr_high + bpr_low) / 2.0
        return mid, bpr_high, bpr_low

    edges = np.linspace(bpr_low, bpr_high, bins + 1)
    vol_hist = np.zeros(bins, dtype=float)

    for row in bpr_df.itertuples():
        c_low = float(row.low)
        c_high = float(row.high)
        c_vol = max(float(row.volume), 0.0)
        if c_vol <= 0:
            continue
        if c_high <= c_low:
            idx = min(bins - 1, max(0, int((c_low - bpr_low) / (bpr_high - bpr_low) * bins)))
            vol_hist[idx] += c_vol
            continue

        overlap_low = np.maximum(edges[:-1], c_low)
        overlap_high = np.minimum(edges[1:], c_high)
        overlap = np.maximum(0.0, overlap_high - overlap_low)
        total_overlap = overlap.sum()
        if total_overlap > 0:
            vol_hist += c_vol * (overlap / total_overlap)

    poc_idx = int(np.argmax(vol_hist))
    poc_price = float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)

    total_vol = float(vol_hist.sum())
    if total_vol <= 0:
        return poc_price, bpr_high, bpr_low

    target_vol = total_vol * 0.70
    acc_vol = float(vol_hist[poc_idx])
    left = poc_idx
    right = poc_idx
    while acc_vol < target_vol and (left > 0 or right < bins - 1):
        left_vol = vol_hist[left - 1] if left > 0 else -1.0
        right_vol = vol_hist[right + 1] if right < bins - 1 else -1.0
        if right_vol >= left_vol and right < bins - 1:
            right += 1
            acc_vol += float(vol_hist[right])
        elif left > 0:
            left -= 1
            acc_vol += float(vol_hist[left])
        else:
            break

    val_price = float(edges[left])
    vah_price = float(edges[right + 1])
    return poc_price, vah_price, val_price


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


# ============================================================
# SINGLE ENGINE: ADAPTIVE BALANCE PRICE RANGE + POC RETEST (15M CLOSE)
# ============================================================

def find_best_bpr_poc_setup(d15, regime_cfg):
    """
    Searches recent 15M price action using Balance Price Range (BPR) + POC
    adapted to current 15M market volatility regime:
      1) Balance Price Range box (15M sideways consolidation)
      2) High-volume POC line inside the Balance Price Range
      3) Manipulation sweep + support/POC absorption guard
      4) Reclaim + POC retest entry confirmation on closed 15M candle
    """
    c15 = d15.iloc[-1]
    prev15 = d15.iloc[-2]
    entry = float(c15.close)
    atr15 = max(float(c15.atr), entry * 0.001)
    flow = compute_15m_flow_and_absorption(c15, prev15)

    poc_tol = POC_TOUCH_TOLERANCE_ATR * regime_cfg["poc_tol_mult"]
    sl_buf_mult = regime_cfg["sl_buffer_mult"]

    for post_bars in range(2, MAX_SWEEP_AGE_BARS + 1):
        post_df = d15.iloc[-post_bars:]
        for box_len in range(BALANCE_MIN_BARS, BALANCE_MAX_BARS + 1):
            start_idx = len(d15) - post_bars - box_len
            end_idx = len(d15) - post_bars
            if start_idx < 10:
                continue

            bpr_df = d15.iloc[start_idx:end_idx]
            bpr_high = float(bpr_df.high.max())
            bpr_low = float(bpr_df.low.min())
            bpr_height = bpr_high - bpr_low
            if bpr_height <= 0:
                continue

            if (bpr_height / atr15) > BALANCE_MAX_HEIGHT_ATR:
                continue

            inside_closes = ((bpr_df.close <= bpr_high) & (bpr_df.close >= bpr_low)).mean()
            if inside_closes < 0.85:
                continue

            poc, vah, val = compute_balance_price_range_poc(bpr_df, bins=BPR_VP_BINS)

            post_low = float(post_df.low.min())
            post_high = float(post_df.high.max())

            # BULLISH: Balance Price Range -> Sweep Below Range / Support Absorption -> Reclaim -> POC Retest LONG
            sweep_below = bpr_low - post_low
            if (
                sweep_below >= MIN_SWEEP_ATR * atr15
                and sweep_below <= MAX_SWEEP_ATR * atr15
                and post_high <= bpr_high + 1.2 * atr15
            ):
                min_pos = int(np.argmin(post_df.low.to_numpy()))
                after_sweep_df = post_df.iloc[min_pos:]
                pushed_above_poc = float(after_sweep_df.high.max()) > poc + 0.25 * atr15
                reclaimed_range = float(c15.close) > bpr_low

                touched_poc = (
                    float(c15.low) <= poc + poc_tol * atr15
                    and float(c15.low) >= bpr_low - 0.35 * atr15
                )
                bullish_confirm = (
                    float(c15.close) > float(c15.open)
                    and float(c15.close) >= poc - 0.10 * atr15
                    and float(c15.close) >= float(prev15.close) * 0.9995
                )

                if pushed_above_poc and reclaimed_range and touched_poc and bullish_confirm:
                    retest_low = min(float(c15.low), float(prev15.low))
                    raw_sl = min(
                        retest_low - 0.35 * sl_buf_mult * atr15,
                        poc - 1.15 * sl_buf_mult * atr15,
                    )
                    sl = max(raw_sl, post_low - 0.25 * sl_buf_mult * atr15)
                    return {
                        "side": "LONG",
                        "bpr_high": bpr_high,
                        "bpr_low": bpr_low,
                        "poc": poc,
                        "vah": vah,
                        "val": val,
                        "sweep_extreme": post_low,
                        "sl": sl,
                        "support_absorbed": bool(
                            flow["prev_red_absorption"] or flow["lower_wick_ratio"] >= 0.22
                        ),
                    }

            # BEARISH: Balance Price Range -> Sweep Above Range -> Reclaim -> POC Retest SHORT
            # Guarded against false short after a red candle with strong lower-wick absorption
            sweep_above = post_high - bpr_high
            if (
                sweep_above >= MIN_SWEEP_ATR * atr15
                and sweep_above <= MAX_SWEEP_ATR * atr15
                and post_low >= bpr_low - 1.2 * atr15
                and float(c15.body_ratio) >= MIN_SHORT_BODY_RATIO
                and flow["lower_wick_ratio"] <= MAX_LONG_LOWER_WICK_ABSORPTION
                and not flow["prev_red_absorption"]
            ):
                max_pos = int(np.argmax(post_df.high.to_numpy()))
                after_sweep_df = post_df.iloc[max_pos:]
                pushed_below_poc = float(after_sweep_df.low.min()) < poc - 0.25 * atr15
                reclaimed_range = float(c15.close) < bpr_high

                touched_poc = (
                    float(c15.high) >= poc - poc_tol * atr15
                    and float(c15.high) <= bpr_high + 0.35 * atr15
                )
                bearish_confirm = (
                    float(c15.close) < float(c15.open)
                    and float(c15.close) <= poc + 0.10 * atr15
                    and float(c15.close) <= float(prev15.close) * 1.0005
                )

                if pushed_below_poc and reclaimed_range and touched_poc and bearish_confirm:
                    retest_high = max(float(c15.high), float(prev15.high))
                    raw_sl = max(
                        retest_high + 0.35 * sl_buf_mult * atr15,
                        poc + 1.15 * sl_buf_mult * atr15,
                    )
                    sl = min(raw_sl, post_high + 0.25 * sl_buf_mult * atr15)
                    return {
                        "side": "SHORT",
                        "bpr_high": bpr_high,
                        "bpr_low": bpr_low,
                        "poc": poc,
                        "vah": vah,
                        "val": val,
                        "sweep_extreme": post_high,
                        "sl": sl,
                        "support_absorbed": False,
                    }

    return None


def build_bpr_levels(entry, raw_sl, atr15, bpr_high, bpr_low, side, regime_cfg, symbol=""):
    min_pct = GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT
    atr_floor = atr15 * 0.85 * regime_cfg["sl_buffer_mult"]

    tp1_rr = regime_cfg["tp1_mult"]
    tp2_rr = regime_cfg["tp2_mult"]
    tp3_rr = regime_cfg["tp3_mult"]

    if side == "LONG":
        risk = max(entry - raw_sl, max(atr_floor, entry * min_pct))
        sl = entry - risk
        tp1 = max(entry + tp1_rr * risk, bpr_high)
        tp2 = entry + tp2_rr * risk
        tp3 = entry + tp3_rr * risk
        return {"entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3}

    risk = max(raw_sl - entry, max(atr_floor, entry * min_pct))
    sl = entry + risk
    tp1 = min(entry - tp1_rr * risk, bpr_low)
    tp2 = entry - tp2_rr * risk
    tp3 = entry - tp3_rr * risk
    return {"entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3}


def analyze_symbol_bpr_poc(symbol, d15, funding_rate):
    reasons = {
        "no_bpr_poc_setup": 0,
        "crowded_funding_skip": 0,
        "wick_trap_skip": 0,
        "weak_entry_candle": 0,
        "opposite_flow_skip": 0,
    }

    regime_cfg = detect_market_regime(d15)
    setup = find_best_bpr_poc_setup(d15, regime_cfg)
    if not setup:
        reasons["no_bpr_poc_setup"] += 1
        return [], reasons

    c15 = d15.iloc[-1]
    prev15 = d15.iloc[-2]
    side = setup["side"]

    if is_crowded_funding(side, funding_rate):
        reasons["crowded_funding_skip"] += 1
        return [], reasons

    if is_trap_candle(c15, side):
        reasons["wick_trap_skip"] += 1
        return [], reasons

    min_body = MIN_SHORT_BODY_RATIO if side == "SHORT" else MIN_ENTRY_BODY_RATIO
    if float(c15.volume_ratio) < MIN_ENTRY_VOLUME_RATIO or float(c15.body_ratio) < min_body:
        reasons["weak_entry_candle"] += 1
        return [], reasons

    flow = compute_15m_flow_and_absorption(c15, prev15)
    if side == "LONG" and flow["delta_pct"] < -MAX_OPPOSITE_DELTA_PCT:
        reasons["opposite_flow_skip"] += 1
        return [], reasons
    if side == "SHORT" and flow["delta_pct"] > MAX_OPPOSITE_DELTA_PCT:
        reasons["opposite_flow_skip"] += 1
        return [], reasons

    entry = float(c15.close)
    atr15 = max(float(c15.atr), entry * 0.001)
    levels = build_bpr_levels(
        entry=entry,
        raw_sl=setup["sl"],
        atr15=atr15,
        bpr_high=setup["bpr_high"],
        bpr_low=setup["bpr_low"],
        side=side,
        regime_cfg=regime_cfg,
        symbol=symbol,
    )

    sweep_dir = "Below Balance Range" if side == "LONG" else "Above Balance Range"
    if side == "LONG":
        action_bias = (
            "LONG Bias (Support / Red-Candle Absorption Confirmed)"
            if setup.get("support_absorbed")
            else "LONG Bias (Sweep Reclaim + POC Retest)"
        )
    else:
        action_bias = "SHORT Bias (Rejection Below Range + POC Retest)"

    signal = {
        "engine": "BPR_POC",
        "symbol": symbol,
        "side": side,
        "score": 10,
        **levels,
        "candle_ts": int(c15.timestamp),
        "rsi15": float(c15.rsi),
        "volume_ratio15": float(c15.volume_ratio),
        "delta_pct15": float(flow["delta_pct"]),
        "flow_bias15": flow["bias"],
        "absorption_pct15": float(flow["absorption_pct"]),
        "action_bias": action_bias,
        "regime": regime_cfg["regime"],
        "adaptive_mode": regime_cfg["mode_label"],
        "poc": setup["poc"],
        "bpr_low": setup["bpr_low"],
        "bpr_high": setup["bpr_high"],
        "sweep_extreme": setup["sweep_extreme"],
        "confirmation": (
            f"15M Close -> Balance Range ({fmt(setup['bpr_low'])}-{fmt(setup['bpr_high'])}) -> "
            f"Sweep ({sweep_dir}: {fmt(setup['sweep_extreme'])}) -> "
            f"POC Retest ({fmt(setup['poc'])})"
        ),
        "funding_rate": funding_rate,
    }
    return [signal], reasons


# ============================================================
# SEPARATE OBSERVATION-ONLY ASTRO WATCH (7D + 15D ROUGH ESTIMATE)
# ============================================================

def compute_astro_watch_windows(symbol, close_price, atr_val, now_ts=None):
    """
    Separate informational-only Astro Watch helper for 7-day and 15-day
    rough volatility windows. Does NOT generate real trade entries, SL, or TP.
    """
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
        f"asli trades sirf Balance Price Range + POC (15M Close) setup par hi depend karte hain."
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
        "engine": trade.get("engine", "BPR_POC"),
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
        eng = str(item.get("engine", "BPR_POC"))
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
                f"Coin: {symbol} ({side} | Balance Price Range + POC)\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"Stop Loss Level: {fmt(sl)}\n"
                f"Current Price: {fmt(close_price)}\n\n"
                f"👉 Trade closed cleanly. Wait for next Balance Price Range -> Sweep -> POC Retest setup."
            )
            continue

        if hit_tp3:
            del active_trades_state[key]
            changed = True
            record_trade_outcome(history, trade, "TP3", tp3)
            history_changed = True
            alerts.append(
                f"🏆 TAKE-PROFIT 3 (FINAL TARGET) HIT!\n\n"
                f"Coin: {symbol} ({side} | Balance Price Range + POC)\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP3 Target: {fmt(tp3)}\n"
                f"Current Price: {fmt(close_price)}\n\n"
                f"👉 Distribution target achieved! Trade cycle completed."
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
                f"Coin: {symbol} ({side} | Balance Price Range + POC)\n"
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
                f"Coin: {symbol} ({side} | Balance Price Range + POC)\n"
                f"Entry Price was: {fmt(entry)}\n"
                f"TP1 Target: {fmt(tp1)} (Current: {fmt(close_price)})\n\n"
                f"👉 Action: Move Stop Loss to Entry Price ({fmt(entry)}) (Zero Risk) and secure partial profits! Riding to TP2 & TP3."
            )

    return alerts, changed, history_changed


def build_signal_message(signal):
    side_icon = "🟢 LONG" if signal["side"] == "LONG" else "🔴 SHORT"
    delta_sign = "+" if signal["delta_pct15"] >= 0 else ""
    return (
        f"🎯 BALANCE PRICE RANGE + POC SIGNAL (15M CLOSE)\n\n"
        f"Coin: {signal['symbol']} ({side_icon})\n"
        f"Action Bias: {signal['action_bias']}\n"
        f"Market Regime: {signal['regime']} ({signal['adaptive_mode']})\n"
        f"Balance Price Range: {fmt(signal['bpr_low'])} - {fmt(signal['bpr_high'])}\n"
        f"Manipulation Sweep: {fmt(signal['sweep_extreme'])}\n"
        f"POC (Point of Control): {fmt(signal['poc'])}\n\n"
        f"Entry (15M Close POC Retest): {fmt(signal['entry'])}\n"
        f"Stop Loss: {fmt(signal['sl'])}\n"
        f"TP1 (Range Edge / Adaptive): {fmt(signal['tp1'])}\n"
        f"TP2 (Adaptive): {fmt(signal['tp2'])}\n"
        f"TP3 (Adaptive Distribution): {fmt(signal['tp3'])}\n\n"
        f"Buy/Sell Proxy (15M): {signal['flow_bias15']} ({delta_sign}{signal['delta_pct15']:.1f}%) | "
        f"Absorption: {signal['absorption_pct15']:.0f}%\n"
        f"Volume Expansion (15M): x{signal['volume_ratio15']:.2f} | RSI (15M): {signal['rsi15']:.1f}\n"
        f"Funding Rate: {signal['funding_rate']*100:.4f}%\n"
        f"Setup: {signal['confirmation']}\n\n"
        f"Risk Note: Balance Range -> Sweep -> POC Retest (15M Close). Manage position size & SL strictly."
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
        d15 = fetch_candles(symbol, "15m")

        fr = funding_map.get(symbol, 0.0)
        signals, reasons = analyze_symbol_bpr_poc(symbol, d15, fr)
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
    trade_key = f"BPR_POC:{sym}:{signal['side']}:{signal['candle_ts']}"
    active_trades[trade_key] = {
        "symbol": sym,
        "engine": "BPR_POC",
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


def is_in_direction_cooldown(cooldowns, symbol, side, now_ts):
    dir_key = f"BPR_POC:{symbol}:{side}"
    last_ts = int(cooldowns.get(dir_key, 0) or 0)
    return (now_ts - last_ts) < DIRECTION_COOLDOWN_SEC


def main():
    log.info("Running Single-Engine Balance Price Range + POC Bot v7.3 (Adaptive Regime + 15M Close)")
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
        futures = {pool.submit(process_symbol, s, funding_map): s for s in symbols}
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
        key = f"BPR_POC:{sym}:{side}"
        ts = str(signal["candle_ts"])

        if bot_state.get(key) == ts:
            log.info("Skipping duplicate BPR_POC signal for %s %s on candle %s", sym, side, ts)
            continue

        if is_in_direction_cooldown(dir_cooldowns, sym, side, now_ts):
            log.info("Skipping BPR_POC %s %s due to active cooldown (%ds)", sym, side, DIRECTION_COOLDOWN_SEC)
            continue

        if send_telegram(build_signal_message(signal)):
            sent_count += 1
            bot_state[key] = ts
            save_state(bot_state, STATE_FILE)
            dir_cooldowns[f"BPR_POC:{sym}:{side}"] = now_ts
            cooldown_changed = True
            register_active_trade(active_trades, signal)
            active_trades["_direction_cooldowns"] = dir_cooldowns
            save_state(active_trades, ACTIVE_TRADES_FILE)
            log.info(
                "BPR_POC Signal dispatched -> %s %s [%s] | BPR=%s-%s POC=%s Entry=%s SL=%s TP1=%s TP2=%s TP3=%s Flow=%s Abs=%.0f%%",
                sym, side, signal["regime"],
                fmt(signal["bpr_low"]), fmt(signal["bpr_high"]), fmt(signal["poc"]),
                fmt(signal["entry"]), fmt(signal["sl"]),
                fmt(signal["tp1"]), fmt(signal["tp2"]), fmt(signal["tp3"]),
                signal["flow_bias15"], signal["absorption_pct15"],
            )
        elif cooldown_changed:
            active_trades["_direction_cooldowns"] = dir_cooldowns
            save_state(active_trades, ACTIVE_TRADES_FILE)

    astro_sent = run_astro_watch_check(symbols, latest_price_map, now_ts)
    log.info("Astro watch check completed (7D + 15D). Sent=%d [Observation Only]", astro_sent)

    active_skips = {k: v for k, v in total_reasons.items() if v > 0}
    log.info(
        "Balance Price Range + POC scan completed. Matches=%d, Telegram sent=%d | Skips=%s",
        len(all_signals),
        sent_count,
        active_skips,
    )
    log.info("Engine performance summary -> %s", summarize_history_by_engine(trade_history))


if __name__ == "__main__":
    main()
