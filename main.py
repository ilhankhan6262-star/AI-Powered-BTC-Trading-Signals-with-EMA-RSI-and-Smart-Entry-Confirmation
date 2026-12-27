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

# SMC TREND PULLBACK BOT v9.0 | Bitget USDT-M Futures | ALERT ONLY
# 15M close + 1H EMA50/200 filter + EMA21 pullback + structure SL + TP1/TP2/TP3 at liquidity levels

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
CANDLE_LIMIT = 1000
H1_CANDLE_LIMIT = 1000  # EMA200 ko settle hone ke liye zyada data
MAX_WORKERS = max(1, int(os.getenv("MAX_WORKERS", "2")))
API_INTERVAL = float(os.getenv("API_MIN_INTERVAL", "0.35"))
DIRECTION_COOLDOWN_SEC = int(os.getenv("DIRECTION_COOLDOWN_SEC", "5400"))
ASTRO_COOLDOWN_SEC = int(os.getenv("ASTRO_COOLDOWN_SEC", str(24 * 3600)))
MAX_SIGNAL_AGE_SEC = int(os.getenv("MAX_SIGNAL_AGE_SEC", "600"))
REQUIRE_1H_TREND = os.getenv("REQUIRE_1H_TREND", "true").strip().lower() in ("1", "true", "yes")
REQUIRE_SWEEP = os.getenv("REQUIRE_SWEEP", "false").strip().lower() in ("1", "true", "yes")
TIMEOUT = 20
RETRIES = 4

PULLBACK_TOLERANCE_ATR = float(os.getenv("PULLBACK_TOLERANCE_ATR", "0.35"))
MAX_CHASE_ATR = float(os.getenv("MAX_CHASE_ATR", "0.85"))
MIN_EMA_SPREAD_PCT = float(os.getenv("MIN_EMA_SPREAD_PCT", "0.0025"))
SWING_LOOKBACK = max(3, int(os.getenv("SWING_LOOKBACK", "12")))
MIN_BODY_RATIO = float(os.getenv("MIN_BODY_RATIO", "0.42"))
MIN_VOLUME_RATIO = float(os.getenv("MIN_VOLUME_RATIO", "0.95"))
MAX_FUNDING_ABS = float(os.getenv("MAX_FUNDING_ABS", "0.0012"))
MIN_SL_ATR = float(os.getenv("MIN_SL_ATR", "0.8"))
MAX_SL_ATR = float(os.getenv("MAX_SL_ATR", "3.0"))
MIN_SL_PCT = float(os.getenv("MIN_SL_PCT", "0.0030"))
GOLD_MIN_SL_PCT = float(os.getenv("GOLD_MIN_SL_PCT", "0.0015"))
MIN_TP1_R = 0.8       # pehli rukawat is se qareeb ho to trade skip
MIN_FINAL_R = 1.5     # itni jagah na ho to trade skip
MAX_TP_R = 4.0        # is se door ka target nahi
PARTS = (0.4, 0.3, 0.3)  # TP1, TP2, TP3 par position ka hissa

PREFERRED = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "XRPUSDT", "BNBUSDT",
             "ZECUSDT", "DOGEUSDT", "PEPEUSDT"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("smc-bot")
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SMCBot/9.0"})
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
            if response.status_code != 400:
                response.raise_for_status()
                payload = response.json()
                if str(payload.get("code")) != "00000":
                    raise RuntimeError(f"Bitget API error {payload.get('code')}: {payload.get('msg')}")
                return payload.get("data", [])
        except Exception as exc:  # kharab JSON bhi ab retry hota hai
            last_error = exc
            if attempt + 1 < RETRIES:
                time.sleep(min(2 ** (attempt + 1), 30))
            continue
        raise RuntimeError(f"Bitget HTTP 400: {path} | {response.text[:300]}")
    raise RuntimeError(f"Bitget request failed: {path}: {last_error}")


# ---------------- INDICATORS + STRUCTURE ----------------
def add_indicators(df):
    df = df.copy()
    for period in (21, 50, 200):
        df[f"ema{period}"] = df.close.ewm(span=period, adjust=False).mean()
    delta = df.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50)
    prev = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - prev).abs(), (df.low - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    avg_vol = df.volume.shift(1).rolling(20, min_periods=10).mean()  # current candle shamil nahi
    df["volume_ratio"] = (df.volume / avg_vol.replace(0, np.nan)).fillna(0)
    df["body_ratio"] = ((df.close - df.open).abs() / (df.high - df.low).replace(0, np.nan)).fillna(0)
    return df


def fetch_candles(symbol, granularity="15m", limit=CANDLE_LIMIT, min_rows=210):
    step_ms = {"15m": 900_000, "1H": 3_600_000}[granularity]
    data = api_get("/api/v2/mix/market/candles", {
        "symbol": symbol, "productType": PRODUCT_TYPE,
        "granularity": granularity, "limit": str(limit)})
    rows = [[int(r[0]), *map(float, r[1:6])] for r in data or [] if len(r) >= 6]
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df = df[df.timestamp + step_ms <= int(time.time() * 1000)]
    if len(df) < min_rows:
        raise RuntimeError(f"Not enough closed candles for {symbol} {granularity}: {len(df)}")
    return add_indicators(df.reset_index(drop=True))


def liquidity_levels(df, sign, bars=300, wing=3):
    """Untouched swing highs (LONG) / swing lows (SHORT): yahan stops/liquidity hoti hai."""
    d = df.iloc[-bars:]
    values = (d.high if sign == 1 else d.low).to_numpy() * sign
    return [values[i] * sign for i in range(wing, len(values) - wing)
            if values[i] == values[i - wing:i + wing + 1].max()
            and values[i] > values[i + 1:].max()]


def build_targets(levels, entry, risk, sign, atr):
    """Real levels se 3 TP. Jagah na ho to None."""
    rs = []
    for level in sorted(levels, key=lambda x: sign * x):
        r = (sign * (level - entry) - 0.1 * atr) / risk  # level se thora pehle
        if r <= 0:
            continue
        if not rs and r < MIN_TP1_R:
            return None  # saamne resistance/support bohat qareeb
        if r <= MAX_TP_R and (not rs or r - rs[-1] >= 0.4):
            rs.append(r)
    if not rs or rs[-1] < MIN_FINAL_R:
        return None
    if len(rs) >= 3:
        rs = rs[:3]
    else:  # levels kam: aakhri real level TP3, beech mein partial
        final = rs[-1]
        first = rs[0] if len(rs) == 2 else 1.0
        rs = [first, (first + final) / 2, final]
    return [(entry + sign * r * risk, r) for r in rs]


def get_h1_trend(d1h):
    if d1h is None or len(d1h) < 205:
        return "NEUTRAL"
    c = d1h.iloc[-1]
    if c.ema50 > c.ema200:
        return "BULLISH"
    return "BEARISH" if c.ema50 < c.ema200 else "NEUTRAL"


def analyze_symbol(symbol, d15, funding_rate, d1h=None):
    c = d15.iloc[-1]
    swing = d15.iloc[-SWING_LOOKBACK:]
    entry = float(c.close)
    atr = max(float(c.atr), entry * 0.001)
    low, high = float(swing.low.min()), float(swing.high.max())
    healthy = 35.0 <= c.rsi <= 65.0

    if (c.ema50 > c.ema200 and entry > c.ema50 and low <= c.ema21 + PULLBACK_TOLERANCE_ATR * atr
            and entry >= c.ema21 - 0.20 * atr and c.close > c.open and healthy):
        side, sign, want = "LONG", 1, "BULLISH"
    elif (c.ema50 < c.ema200 and entry < c.ema50 and high >= c.ema21 - PULLBACK_TOLERANCE_ATR * atr
            and entry <= c.ema21 + 0.20 * atr and c.close < c.open and healthy):
        side, sign, want = "SHORT", -1, "BEARISH"
    else:
        return [], {"no_trend_or_pullback": 1}

    h1 = get_h1_trend(d1h)
    if REQUIRE_1H_TREND and h1 != want:
        return [], {"h1_trend_skip": 1}
    if abs(c.ema50 - c.ema200) / entry < MIN_EMA_SPREAD_PCT:
        return [], {"flat_trend_chop_skip": 1}
    if sign * (entry - c.ema21) > MAX_CHASE_ATR * atr:
        return [], {"chasing_entry_skip": 1}
    if sign * funding_rate > MAX_FUNDING_ABS:
        return [], {"extreme_funding_skip": 1}
    if c.body_ratio < MIN_BODY_RATIO or c.volume_ratio < MIN_VOLUME_RATIO:
        return [], {"weak_candle_or_volume": 1}

    # Liquidity sweep: recent 6 candles ne purana low/high tora aur price wapas aa gayi
    older, recent = d15.iloc[-30:-6], d15.iloc[-6:]
    if sign == 1:
        sweep = recent.low.min() < older.low.min() < entry
    else:
        sweep = recent.high.max() > older.high.max() > entry
    if REQUIRE_SWEEP and not sweep:
        return [], {"no_sweep_skip": 1}

    # SL: swing low/high ke peeche, jahan setup ghalat sabit ho
    min_pct = GOLD_MIN_SL_PCT if symbol == GOLD else MIN_SL_PCT
    swing_dist = sign * (entry - (low if sign == 1 else high)) + 0.25 * atr
    risk = max(swing_dist, MIN_SL_ATR * atr, entry * min_pct)
    if risk > MAX_SL_ATR * atr:
        return [], {"sl_too_wide_skip": 1}

    levels = liquidity_levels(d15, sign)
    if d1h is not None:
        levels += liquidity_levels(d1h, sign, bars=200)
    targets = build_targets(levels, entry, risk, sign, atr)
    if not targets:
        return [], {"no_room_to_target": 1}

    signal = {"symbol": symbol, "side": side, "entry": entry, "sl": entry - sign * risk,
              "candle_ts": int(c.timestamp), "rsi15": float(c.rsi),
              "volume_ratio15": float(c.volume_ratio), "h1_trend": h1,
              "funding_rate": funding_rate, "sweep": bool(sweep)}
    for n, (price, r) in enumerate(targets, 1):
        signal[f"tp{n}"], signal[f"r{n}"] = float(price), float(r)
    return [signal], {}


# ---------------- ASTRO (observation only, koi scientific saboot nahi) ----------------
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
    if val >= 1000:
        return f"{val:,.2f}"
    if val >= 1:
        return f"{val:.4f}"
    return f"{val:.10f}".rstrip("0")  # PEPE jaisi choti price ke liye


def step(t, high, low):
    """Ek candle: events ki list. SL pehle check hota hai (safe andaza)."""
    sign = 1 if t["side"] == "LONG" else -1
    worst, best = (low, high) if sign == 1 else (high, low)
    hit = t.get("hit", 1 if t.get("be_alerted") else 0)
    if sign * (worst - t["sl"]) <= 0:
        return ["STOP"]
    events = []
    tps = [t[k] for k in ("tp1", "tp2", "tp3") if k in t]
    while hit < len(tps) and sign * (best - tps[hit]) >= 0:
        hit += 1
        events.append(f"TP{hit}")
        if hit < len(tps):
            t["sl"] = t["entry"] if hit == 1 else tps[hit - 2]
    t["hit"] = hit
    if hit == len(tps):
        events.append("DONE")
    return events


def result_r(t):
    """Partial closes ke saath trade ka total R."""
    sign = 1 if t["side"] == "LONG" else -1
    risk = abs(t["entry"] - t.get("init_sl", t["sl"]))
    if not risk:
        return None
    tps = [t[k] for k in ("tp1", "tp2", "tp3") if k in t]
    parts = PARTS if len(tps) == 3 else (0.5, 0.5)
    hit, total, left = t.get("hit", 0), 0.0, 1.0
    for i in range(hit):
        total += parts[i] * sign * (tps[i] - t["entry"]) / risk
        left -= parts[i]
    return round(total + left * sign * (t["sl"] - t["entry"]) / risk, 2)


def track_trades(symbol, df, trades, history):
    alerts, changed, closed = [], False, False
    for key in [k for k, v in trades.items() if isinstance(v, dict) and v.get("symbol") == symbol]:
        t = trades[key]
        if "last_ts" not in t:
            t["last_ts"], changed = int(df.timestamp.iloc[-1]), True
        if "init_sl" not in t and not t.get("be_alerted"):
            t["init_sl"] = t["sl"]
        for c in df[df.timestamp > t["last_ts"]].itertuples():
            t["last_ts"], changed = int(c.timestamp), True
            events = step(t, c.high, c.low)
            head = f"{symbol} {t['side']} | Entry {fmt(t['entry'])}"
            for e in events:
                if e.startswith("TP"):
                    alerts.append(f"🔔 {e} HIT\n{head}\nPartial profit lein. Naya SL: {fmt(t['sl'])}")
            if "STOP" in events or "DONE" in events:
                r = result_r(t)
                history.append({"ts": int(time.time()), "symbol": symbol, "side": t["side"],
                                "entry": t["entry"], "hit": t.get("hit", 0), "r": r})
                del history[:-250]
                alerts.append(f"{'🏆 Final TP' if 'DONE' in events else '🛑 SL hit'}\n{head}\n"
                              f"Trade closed. Result: {r}R")
                del trades[key]
                closed = True
                break
    return alerts, changed, closed


def summarize(history):
    rs = [h["r"] for h in history if h.get("r") is not None]
    if not rs:
        return "No closed trades yet"
    win = 100 * sum(r > 0 for r in rs) / len(rs)
    return f"Trades {len(rs)} | Win rate {win:.1f}% | Total {sum(rs):+.2f}R (fees ke baghair)"


def signal_message(s):
    icon = "🟢 LONG" if s["side"] == "LONG" else "🔴 SHORT"
    tps = "\n".join(f"TP{n}: {fmt(s[f'tp{n}'])} ({s[f'r{n}']:.1f}R) - {int(PARTS[n - 1] * 100)}% close"
                    for n in (1, 2, 3))
    return (f"🎯 SMC PULLBACK SIGNAL (15M CLOSE)\n\nCoin: {s['symbol']} ({icon})\n"
            f"1H: {s['h1_trend']} | Liquidity sweep: {'Yes' if s['sweep'] else 'No'}\n\n"
            f"Entry: {fmt(s['entry'])}\nStop Loss: {fmt(s['sl'])}\n{tps}\n\n"
            f"Volume: x{s['volume_ratio15']:.2f} | RSI: {s['rsi15']:.1f}\n"
            f"Funding: {s['funding_rate'] * 100:.4f}%\n\n"
            f"TP1 ke baad SL entry par, TP2 ke baad SL TP1 par.")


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
    d15 = fetch_candles(symbol, "15m")
    d1h = None
    try:
        d1h = fetch_candles(symbol, "1H", limit=H1_CANDLE_LIMIT, min_rows=205)
    except Exception as exc:
        log.warning("1H fetch failed for %s: %s", symbol, exc)
    return d15, d1h


# ---------------- MAIN ----------------
def main():
    log.info("Running SMC Bot v9.0")
    try:
        tickers = api_get("/api/v2/mix/market/tickers", {"productType": PRODUCT_TYPE})
    except Exception as exc:
        log.error("Initialization failed: %s", exc)
        return
    funding = {}
    for item in tickers:
        try:
            funding[item["symbol"]] = float(item["fundingRate"])
        except (KeyError, TypeError, ValueError):
            continue
    listed = {t.get("symbol") for t in tickers}
    symbols = [s for s in [GOLD] + PREFERRED[:TOP_N] if s in listed]

    bot_state = load_state(STATE_FILE, dict)
    active = load_state(ACTIVE_TRADES_FILE, dict)
    history = load_state(TRADE_HISTORY_FILE, list)
    cooldowns = active.get("_direction_cooldowns", {})
    open_symbols = {v["symbol"] for v in active.values() if isinstance(v, dict) and "symbol" in v}
    symbols += sorted(open_symbols - set(symbols))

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

        signals, reasons = analyze_symbol(symbol, df, funding.get(symbol, 0.0), d1h=d1h)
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
                **{k: s[k] for k in ("symbol", "side", "entry", "sl", "tp1", "tp2", "tp3")},
                "init_sl": s["sl"], "hit": 0, "last_ts": s["candle_ts"]}
            active["_direction_cooldowns"] = cooldowns
            save_state(bot_state, STATE_FILE)
            save_state(active, ACTIVE_TRADES_FILE)

    run_astro_check(price_map, int(time.time()), funding)
    log.info("Scan completed. Sent=%d | Skips=%s", sent, skips)
    log.info("Performance -> %s", summarize(history))


if __name__ == "__main__":
    main()
