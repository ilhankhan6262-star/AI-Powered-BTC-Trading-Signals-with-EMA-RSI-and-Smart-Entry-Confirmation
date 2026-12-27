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

# SIMPLE TREND PULLBACK BOT v8.3 | Bitget USDT-M Futures | ALERT ONLY
# 15M close + 1H trend filter: EMA50/200 trend + EMA21 pullback + RSI + candle/volume, ATR SL, TP1 1.2R, TP2 2.0R

BASE_URL = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

STATE_FILE = os.getenv("STATE_FILE", "bot_state.json")
ACTIVE_TRADES_FILE = os.getenv("ACTIVE_TRADES_FILE", "active_trades_state.json")
TRADE_HISTORY_FILE = os.getenv("TRADE_HISTORY_FILE", "trade_history.json")
ASTRO_STATE_FILE = os.getenv("ASTRO_STATE_FILE", "astro_watch_state.json")

TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()

GOLD = "XAUUSDT"
TOP_N = 9
MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "10000000"))
CANDLE_LIMIT = 1000
H1_CANDLE_LIMIT = 300
MAX_WORKERS = max(1, int(os.getenv("MAX_WORKERS", "2")))
API_INTERVAL = float(os.getenv("API_MIN_INTERVAL", "0.35"))
DIRECTION_COOLDOWN_SEC = int(os.getenv("DIRECTION_COOLDOWN_SEC", "5400"))
ASTRO_COOLDOWN_SEC = int(os.getenv("ASTRO_COOLDOWN_SEC", str(24 * 3600)))
MAX_SIGNAL_AGE_SEC = int(os.getenv("MAX_SIGNAL_AGE_SEC", "600"))
REQUIRE_1H_TREND = os.getenv("REQUIRE_1H_TREND", "true").strip().lower() in ("1", "true", "yes")
TIMEOUT = 20
RETRIES = 4

PULLBACK_TOLERANCE_ATR = float(os.getenv("PULLBACK_TOLERANCE_ATR", "0.35"))
MAX_CHASE_ATR = float(os.getenv("MAX_CHASE_ATR", "0.85"))
MIN_EMA_SPREAD_PCT = float(os.getenv("MIN_EMA_SPREAD_PCT", "0.0025"))
SWING_LOOKBACK = max(3, int(os.getenv("SWING_LOOKBACK", "6")))
MIN_BODY_RATIO = float(os.getenv("MIN_BODY_RATIO", "0.42"))
MIN_VOLUME_RATIO = float(os.getenv("MIN_VOLUME_RATIO", "0.95"))
MAX_FUNDING_ABS = float(os.getenv("MAX_FUNDING_ABS", "0.0012"))
SL_ATR_MULT = float(os.getenv("SL_ATR_MULT", "1.25"))
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0030"))
GOLD_MIN_SL_PCT = float(os.getenv("GOLD_MIN_SL_PCT", "0.0015"))
RR_TP1 = float(os.getenv("RR_TP1", "1.2"))
RR_TP2 = float(os.getenv("RR_TP2", "2.0"))

PREFERRED = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "XRPUSDT", "BNBUSDT",
    "ZECUSDT", "DOGEUSDT", "PEPEUSDT"
]
EXCLUDED_BASES = {"USDT", "USDC", "BUSD", "FDUSD", "TUSD", "USDE", "DAI",
                  "USDD", "UST", "EUR", "GBP", "JPY", "XAG"}
BLOCKED_BASES = set("""
    NVDA TSLA AAPL MSFT AMZN META GOOG GOOGL SNDK SOXL SOXS SPCX KORU SNXX MU SKHY
    SKHYNIX OPENAI QQQ MSTR AMD TQQQ SQQQ UPRO SPXU UVXY SVXY LABU LABD NVDL NVDU
    TSLL TSLS CONL CONI FNGU FNGD BITX ETHU ETHD YINN YANG ARKK IWM SPY DIA VXX
""".split())
BLOCKED_TERMS = ("tokenized stock", "tokenised stock", "stock token", "equity token",
                 "share token", "stock", "equity", "shares", "etf", "leveraged",
                 "inverse etf", "exchange traded fund", "ultra long", "ultra short",
                 "commodity", "forex")
BLOCKED_SUFFIXES = ("3LUSDT", "3SUSDT", "5LUSDT", "5SUSDT", "2LUSDT", "2SUSDT",
                    "BULLUSDT", "BEARUSDT", "UPUSDT", "DOWNUSDT")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("simple-pullback-bot")
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SimplePullbackBot/8.3"})
API_LOCK = threading.Lock()
LAST_API_CALL = 0.0


# ---------------- API ----------------
def api_get(path, params=None):
    global LAST_API_CALL
    last_error = None
    for attempt in range(RETRIES):
        try:
            with API_LOCK:
                delay = API_INTERVAL - (time.monotonic() - LAST_API_CALL)
                if delay > 0:
                    time.sleep(delay)
                response = SESSION.get(BASE_URL + path, params=params, timeout=TIMEOUT)
                LAST_API_CALL = time.monotonic()
            if response.status_code == 400:
                raise ValueError(f"Bitget HTTP 400: {path} | {response.text[:300]}")
            response.raise_for_status()
            payload = response.json()
            if str(payload.get("code")) != "00000":
                raise RuntimeError(f"Bitget API error {payload.get('code')}: {payload.get('msg')}")
            return payload.get("data", [])
        except ValueError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt + 1 < RETRIES:
                time.sleep(min(2 ** (attempt + 1), 30))
    raise RuntimeError(f"Bitget request failed: {path}: {last_error}")


def get_contracts_tickers():
    params = {"productType": PRODUCT_TYPE}
    return (api_get("/api/v2/mix/market/contracts", params),
            api_get("/api/v2/mix/market/tickers", params))


def get_funding_rates(tickers):
    funding = {}
    for item in tickers or []:
        try:
            funding[str(item["symbol"]).upper()] = float(item["fundingRate"])
        except (KeyError, TypeError, ValueError):
            continue
    return funding


def valid_crypto_contract(contract):
    symbol = str(contract.get("symbol", "")).upper()
    base = str(contract.get("baseCoin", "")).upper()
    quote = str(contract.get("quoteCoin", "")).upper()
    if not symbol.endswith("USDT") or quote != "USDT" or not base:
        return False
    if base in EXCLUDED_BASES or base in BLOCKED_BASES:
        return False
    if symbol.endswith(BLOCKED_SUFFIXES):
        return False
    return not any(term in str(contract).lower() for term in BLOCKED_TERMS)


def select_symbols(contracts, tickers):
    contract_map = {str(c.get("symbol", "")).upper(): c for c in contracts if c.get("symbol")}
    ticker_map = {str(t.get("symbol", "")).upper(): t for t in tickers if t.get("symbol")}
    selected = [s for s in PREFERRED if s in contract_map and s in ticker_map][:TOP_N]
    gold = [GOLD] if GOLD in contract_map and GOLD in ticker_map else []
    return gold + selected


# ---------------- INDICATORS + STRATEGY ----------------
def add_indicators(df):
    df = df.copy()
    for period in (21, 50, 200):
        df[f"ema{period}"] = df.close.ewm(span=period, adjust=False).mean()
    delta = df.close.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(50)
    prev = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - prev).abs(), (df.low - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    avg_vol = df.volume.rolling(20, min_periods=10).mean()
    df["volume_ratio"] = (df.volume / avg_vol.replace(0, np.nan)).fillna(0)
    df["body_ratio"] = ((df.close - df.open).abs() / (df.high - df.low).replace(0, np.nan)).fillna(0)
    return df


def fetch_candles(symbol, granularity="15m", limit=CANDLE_LIMIT, min_rows=210):
    intervals = {"15m": 900_000, "1H": 3_600_000}
    step_ms = intervals.get(granularity, 900_000)
    data = api_get("/api/v2/mix/market/candles", {
        "symbol": symbol, "productType": PRODUCT_TYPE,
        "granularity": granularity, "limit": str(limit)})
    if not data:
        raise RuntimeError(f"No candle data: {symbol} {granularity}")
    rows = [[int(r[0]), *map(float, r[1:6])] for r in data if len(r) >= 6]
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df = df[df.timestamp + step_ms <= int(time.time() * 1000)]
    if len(df) < min_rows:
        raise RuntimeError(f"Not enough closed candles for {symbol} {granularity}: {len(df)}")
    return add_indicators(df.reset_index(drop=True))


def get_h1_trend(d1h):
    if d1h is None or len(d1h) < 205:
        return "NEUTRAL", "1H Unverified"
    c1h = d1h.iloc[-1]
    if float(c1h.ema50) > float(c1h.ema200):
        return "BULLISH", "1H Bullish (EMA50 > EMA200)"
    if float(c1h.ema50) < float(c1h.ema200):
        return "BEARISH", "1H Bearish (EMA50 < EMA200)"
    return "NEUTRAL", "1H Mixed/Neutral"


def analyze_symbol(symbol, d15, funding_rate, d1h=None):
    c = d15.iloc[-1]
    swing = d15.iloc[-SWING_LOOKBACK:]
    entry = float(c.close)
    atr = max(float(c.atr), entry * 0.001)
    ema21, ema50, ema200 = float(c.ema21), float(c.ema50), float(c.ema200)
    rsi = float(c.rsi)
    low, high = float(swing.low.min()), float(swing.high.max())
    healthy = 35.0 <= rsi <= 65.0

    if (ema50 > ema200 and entry > ema50 and low <= ema21 + PULLBACK_TOLERANCE_ATR * atr
            and entry >= ema21 - 0.20 * atr and c.close > c.open and healthy):
        side, sign = "LONG", 1
    elif (ema50 < ema200 and entry < ema50 and high >= ema21 - PULLBACK_TOLERANCE_ATR * atr
            and entry <= ema21 + 0.20 * atr and c.close < c.open and healthy):
        side, sign = "SHORT", -1
    else:
        return [], {"no_trend_or_pullback": 1}

    h1_bias, h1_label = get_h1_trend(d1h)
    if REQUIRE_1H_TREND:
        if h1_bias == "NEUTRAL":
            return [], {"h1_unavailable_skip": 1}
        if side == "LONG" and h1_bias != "BULLISH":
            return [], {"h1_trend_mismatch_skip": 1}
        if side == "SHORT" and h1_bias != "BEARISH":
            return [], {"h1_trend_mismatch_skip": 1}

    if abs(ema50 - ema200) / max(entry, 1e-8) < MIN_EMA_SPREAD_PCT:
        return [], {"flat_trend_chop_skip": 1}
    if sign * (entry - ema21) > MAX_CHASE_ATR * atr:
        return [], {"chasing_entry_skip": 1}
    if sign * funding_rate > MAX_FUNDING_ABS:
        return [], {"extreme_funding_skip": 1}
    if c.body_ratio < MIN_BODY_RATIO or c.volume_ratio < MIN_VOLUME_RATIO:
        return [], {"weak_candle_or_volume": 1}

    min_risk = entry * (GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT)
    swing_dist = entry - (low - 0.25 * atr) if side == "LONG" else (high + 0.25 * atr) - entry
    risk = max(SL_ATR_MULT * atr, min_risk, swing_dist)
    trend = "Uptrend (EMA50 > EMA200)" if side == "LONG" else "Downtrend (EMA50 < EMA200)"
    signal = {
        "symbol": symbol, "side": side, "entry": entry,
        "sl": entry - sign * risk,
        "tp1": entry + sign * RR_TP1 * risk,
        "tp2": entry + sign * RR_TP2 * risk,
        "candle_ts": int(c.timestamp), "rsi15": rsi,
        "volume_ratio15": float(c.volume_ratio), "ema21": ema21,
        "trend_label": trend, "h1_trend": h1_label, "funding_rate": funding_rate,
    }
    return [signal], {}


# ---------------- ASTRO (observation only) ----------------
def astro_watch(symbol, price, atr, now_ts):
    dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
    month = 29.530588
    new_moon = datetime(2026, 1, 18, 19, 52, tzinfo=timezone.utc).timestamp()
    age = ((now_ts - new_moon) / 86400.0) % month
    bias, label = ("LONG", "Waxing Lunar Window") if age < month / 2 else ("SHORT", "Waning Lunar Window")
    sign = 1 if bias == "LONG" else -1
    return {
        "window_id": f"{dt.year}-W{int(age // 7) + 1}-{bias}",
        "symbol": symbol, "bias": bias, "cycle_label": label, "current_price": price,
        "est_7d_level": max(1e-8, price + sign * atr * math.sqrt(7 * 96)),
        "est_15d_level": max(1e-8, price + sign * atr * math.sqrt(15 * 96)),
        "utc_str": dt.strftime("%Y-%m-%d %H:%M UTC"),
    }


def astro_message(w, info, funding):
    price, atr, rsi = info["close"], info["atr15"], info["rsi"]
    if info["ema50"] > info["ema200"] and price >= info["ema50"]:
        tech = "BULLISH"
    elif info["ema50"] < info["ema200"] and price <= info["ema50"]:
        tech = "BEARISH"
    else:
        tech = "MIXED / RANGE"
    if (w["bias"], tech) in (("LONG", "BULLISH"), ("SHORT", "BEARISH")):
        align = "Astro + Trend ek rukh mein hain, phir bhi confirmation zaroori."
    elif tech == "MIXED / RANGE":
        align = "Market range mein hai, confirmation ka intezar behtar."
    else:
        align = "Astro aur trend alag rukh mein hain, fakeouts ka khayal rakhein."
    if rsi >= 68:
        momentum = f"RSI {rsi:.1f} high zone mein, pullback aa sakta hai."
    elif rsi <= 32:
        momentum = f"RSI {rsi:.1f} low zone mein, bounce aa sakta hai."
    else:
        momentum = f"RSI {rsi:.1f} neutral."
    band = atr * math.sqrt(96) * 0.65
    return (
        f"🔮 ASTRO WATCH (OBSERVATION ONLY — NOT A TRADE SIGNAL)\n\n"
        f"Coin: {w['symbol']} ({w['bias']} Bias)\n"
        f"Cycle: {w['cycle_label']} ({w['utc_str']})\n"
        f"Price: {fmt(price)}\n"
        f"7-Day Rough Level: {fmt(w['est_7d_level'])}\n"
        f"15-Day Rough Level: {fmt(w['est_15d_level'])}\n\n"
        f"🧭 OUTLOOK (ROUGH ESTIMATE)\n"
        f"• Tech: {tech}\n"
        f"• 24H Band: {fmt(max(1e-8, price - band))} – {fmt(price + band)}\n"
        f"• Alignment: {align}\n"
        f"• Momentum: {momentum}\n"
        f"• Funding: {funding * 100:.4f}%"
    )


def run_astro_check(price_map, now_ts, funding_map):
    symbol = "BTCUSDT"
    info = price_map.get(symbol)
    if not info:
        return
    w = astro_watch(symbol, info["close"], info["atr15"], now_ts)
    state = load_state(ASTRO_STATE_FILE, dict)
    last = state.get(f"ASTRO:{symbol}", {})
    if w["window_id"] == last.get("window_id") or now_ts - int(last.get("ts", 0)) < ASTRO_COOLDOWN_SEC:
        return
    if send_telegram(astro_message(w, info, funding_map.get(symbol, 0.0))):
        state[f"ASTRO:{symbol}"] = {"window_id": w["window_id"], "ts": now_ts}
        save_state(state, ASTRO_STATE_FILE)


# ---------------- STATE, TRACKER, TELEGRAM ----------------
def load_state(path, default_type=dict):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, default_type) else default_type()
    except FileNotFoundError:
        return default_type()
    except Exception as exc:
        log.warning("State file %s read failed: %s", path, exc)
        return default_type()


def save_state(state, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def fmt(val):
    val = float(val)
    return f"{val:,.2f}" if val >= 1000 else f"{val:.5f}".rstrip("0").rstrip(".")


def step(trade, high, low):
    """Ek candle check: None, 'TP1', ya final 'SL' / 'BE' / 'TP2'."""
    long = trade["side"] == "LONG"
    if (low <= trade["sl"]) if long else (high >= trade["sl"]):
        return "BE" if trade.get("be_alerted") else "SL"
    if (high >= trade["tp2"]) if long else (low <= trade["tp2"]):
        return "TP2"
    if not trade.get("be_alerted") and ((high >= trade["tp1"]) if long else (low <= trade["tp1"])):
        trade["be_alerted"] = True
        trade["sl"] = trade["entry"]
        return "TP1"
    return None


def track_trades(symbol, df, trades, history):
    alerts, changed, closed = [], False, False
    keys = [k for k, v in trades.items() if isinstance(v, dict) and v.get("symbol") == symbol]
    for key in keys:
        t = trades[key]
        if "last_ts" not in t:
            t["last_ts"] = int(df.timestamp.iloc[-1])
            t["tp1_recorded"] = bool(t.get("be_alerted"))
            changed = True
        for c in df[df.timestamp > t["last_ts"]].itertuples():
            t["last_ts"], changed = int(c.timestamp), True
            event = step(t, c.high, c.low)
            if event is None:
                continue
            head = f"{symbol} {t['side']} | Entry {fmt(t['entry'])}"
            if event == "TP1":
                alerts.append(f"🔔 TP1 HIT\n{head}\nPartial profit lein aur SL entry par le aayen.")
                continue
            outcome, price = {"SL": ("SL", t["sl"]), "BE": ("TP1", t["entry"]),
                              "TP2": ("TP2", t["tp2"])}[event]
            if not (event == "BE" and t.get("tp1_recorded")):
                history.append({"ts": int(time.time()), "symbol": symbol, "side": t["side"],
                                "entry": t["entry"], "exit": price, "outcome": outcome})
                del history[:-250]
                closed = True
            label = {"SL": "🛑 STOP LOSS", "BE": "⚪ BREAK-EVEN (TP1 ke baad)", "TP2": "🏆 TP2"}[event]
            alerts.append(f"{label}\n{head}\nTrade closed.")
            del trades[key]
            break
    return alerts, changed, closed


def summarize(history):
    count = {k: sum(h.get("outcome") == k for h in history) for k in ("TP1", "TP2", "SL")}
    total = sum(count.values())
    if not total:
        return "No closed trades yet"
    win = 100 * (count["TP1"] + count["TP2"]) / total
    return f"TP1:{count['TP1']} TP2:{count['TP2']} SL:{count['SL']} | Win rate {win:.1f}%"


def signal_message(s):
    icon = "🟢 LONG" if s["side"] == "LONG" else "🔴 SHORT"
    return (
        f"🎯 TREND PULLBACK SIGNAL (15M CLOSE)\n\n"
        f"Coin: {s['symbol']} ({icon})\n"
        f"Trend: {s['trend_label']}\n"
        f"1H: {s.get('h1_trend', '1H Unverified')}\n"
        f"EMA21: {fmt(s['ema21'])}\n\n"
        f"Entry: {fmt(s['entry'])}\n"
        f"Stop Loss: {fmt(s['sl'])}\n"
        f"TP1 ({RR_TP1}R): {fmt(s['tp1'])}\n"
        f"TP2 ({RR_TP2}R): {fmt(s['tp2'])}\n\n"
        f"Volume: x{s['volume_ratio15']:.2f} | RSI: {s['rsi15']:.1f}\n"
        f"Funding: {s['funding_rate'] * 100:.4f}%\n\n"
        f"Risk: TP1 par partial profit + break-even SL, position size chhota rakhein."
    )


def send_telegram(message):
    if not TOKEN or not CHAT_ID:
        log.warning("Telegram credentials missing:\n%s", message)
        return False
    try:
        res = SESSION.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                           json={"chat_id": CHAT_ID, "text": message}, timeout=TIMEOUT)
        res.raise_for_status()
        return True
    except Exception as exc:
        log.error("Telegram failed: %s", str(exc).replace(TOKEN, "***"))
        return False


def fetch_symbol_bundle(symbol):
    d15 = fetch_candles(symbol, "15m", limit=CANDLE_LIMIT, min_rows=210)
    d1h = None
    try:
        d1h = fetch_candles(symbol, "1H", limit=H1_CANDLE_LIMIT, min_rows=205)
    except Exception as exc:
        log.warning("1H fetch failed for %s: %s", symbol, exc)
    return d15, d1h


# ---------------- MAIN ----------------
def main():
    log.info("Running Simple Trend Pullback Bot v8.3 (REQUIRE_1H_TREND=%s)", REQUIRE_1H_TREND)
    try:
        contracts, tickers = get_contracts_tickers()
        symbols = select_symbols(contracts, tickers)
        funding_map = get_funding_rates(tickers)
    except Exception as exc:
        log.error("Initialization failed: %s", exc)
        return

    bot_state = load_state(STATE_FILE, dict)
    active = load_state(ACTIVE_TRADES_FILE, dict)
    history = load_state(TRADE_HISTORY_FILE, list)
    cooldowns = active.get("_direction_cooldowns", {})

    open_symbols = {v["symbol"] for v in active.values() if isinstance(v, dict) and "symbol" in v}
    symbols += sorted(open_symbols - set(symbols))
    log.info("Scanning %d symbols: %s", len(symbols), ", ".join(symbols))

    frames = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_symbol_bundle, s): s for s in symbols}
        for f in as_completed(futures):
            try:
                frames[futures[f]] = f.result()
            except Exception as exc:
                log.warning("Failed processing %s: %s", futures[f], exc)

    price_map, skips, sent = {}, {}, 0
    for symbol, (df, d1h) in frames.items():
        c = df.iloc[-1]
        price_map[symbol] = {"close": float(c.close), "atr15": float(c.atr), "rsi": float(c.rsi),
                             "ema50": float(c.ema50), "ema200": float(c.ema200)}

        alerts, changed, closed = track_trades(symbol, df, active, history)
        if closed:
            save_state(history, TRADE_HISTORY_FILE)
        if changed:
            save_state(active, ACTIVE_TRADES_FILE)
        for alert in alerts:
            send_telegram(alert)

        signals, reasons = analyze_symbol(symbol, df, funding_map.get(symbol, 0.0), d1h=d1h)
        for k, v in reasons.items():
            skips[k] = skips.get(k, 0) + v

        for s in signals:
            now_ts = int(time.time())
            key = f"SIMPLE_PULLBACK:{symbol}:{s['side']}"
            stale = now_ts - (s["candle_ts"] // 1000 + 900) > MAX_SIGNAL_AGE_SEC
            busy = any(isinstance(t, dict) and t.get("symbol") == symbol for t in active.values())
            cooling = now_ts - int(cooldowns.get(key, 0)) < DIRECTION_COOLDOWN_SEC
            if stale or busy or cooling or bot_state.get(key) == str(s["candle_ts"]):
                continue
            if not send_telegram(signal_message(s)):
                continue
            sent += 1
            bot_state[key] = str(s["candle_ts"])
            cooldowns[key] = now_ts
            active[f"{key}:{s['candle_ts']}"] = {
                "symbol": symbol, "side": s["side"], "entry": s["entry"], "sl": s["sl"],
                "tp1": s["tp1"], "tp2": s["tp2"], "be_alerted": False, "last_ts": s["candle_ts"]}
            active["_direction_cooldowns"] = cooldowns
            save_state(bot_state, STATE_FILE)
            save_state(active, ACTIVE_TRADES_FILE)

    run_astro_check(price_map, int(time.time()), funding_map)
    log.info("Scan completed. Sent=%d | Skips=%s", sent, skips)
    log.info("Performance -> %s", summarize(history))


if __name__ == "__main__":
    main()
