import os
import json
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

BOT_VERSION = "9.0.0-shadow"
BASE_URL = "https://api.bitget.com"
PRODUCT_TYPE = "USDT-FUTURES"

SHADOW_MODE = os.getenv("SHADOW_MODE", "true").strip().lower() in ("1", "true", "yes")
FLIP_COOLDOWN_SEC = int(os.getenv("FLIP_COOLDOWN_SEC", "7200"))  # 2h lock after opposite SL
MAX_SIGNALS_PER_RUN = int(os.getenv("MAX_SIGNALS_PER_RUN", "3"))

STATE_FILE = os.getenv("SHADOW_STATE_FILE", "shadow_v9_state.json")
ACTIVE_FILE = os.getenv("SHADOW_ACTIVE_FILE", "shadow_v9_active.json")
HISTORY_FILE = os.getenv("SHADOW_HISTORY_FILE", "shadow_v9_history.json")

TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()

WATCHLIST = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "SOLUSDT", "XAUUSDT"]
TIMEOUT = 20

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("v9-dual-shadow")
SESSION = requests.Session()


def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, type(default)) else default
    except FileNotFoundError:
        return default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def fetch_candles(symbol, granularity, limit=260):
    params = {
        "symbol": symbol,
        "productType": PRODUCT_TYPE,
        "granularity": granularity,
        "limit": str(limit),
    }
    r = SESSION.get(f"{BASE_URL}/api/v2/mix/market/candles", params=params, timeout=TIMEOUT)
    r.raise_for_status()
    payload = r.json()
    if str(payload.get("code")) != "00000":
        raise RuntimeError(payload.get("msg"))
    rows = [[int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])] for x in payload["data"]]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)

    prev_close = df.close.shift(1)
    tr = pd.concat(
        [df.high - df.low, (df.high - prev_close).abs(), (df.low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ema21"] = df.close.ewm(span=21, adjust=False).mean()
    df["ema50"] = df.close.ewm(span=50, adjust=False).mean()
    vol_avg = df.volume.rolling(20, min_periods=10).mean()
    df["vol_ratio"] = (df.volume / vol_avg.replace(0, np.nan)).fillna(0)
    return df


def h1_bias(df_h1):
    c = df_h1.iloc[-1]
    if c.close > c.ema50 and c.ema50 >= df_h1.ema50.iloc[-3]:
        return "BULLISH"
    if c.close < c.ema50 and c.ema50 <= df_h1.ema50.iloc[-3]:
        return "BEARISH"
    return "NEUTRAL"


def detect_setups(symbol, d15, h1_dir):
    if len(d15) < 30:
        return []
    c = d15.iloc[-1]
    prior = d15.iloc[-9:-1]
    entry = float(c.close)
    atr = max(float(c.atr), entry * 0.002)
    signals = []

    # Engine 1: Liquidity Sweep + Reclaim (trap reversal / bounce)
    prior_low = float(prior.low.min())
    prior_high = float(prior.high.max())
    if float(c.low) < prior_low and entry > prior_low and entry > float(c.open) and c.vol_ratio >= 1.1:
        sl = min(float(c.low) - 0.25 * atr, entry - 1.6 * atr)
        risk = entry - sl
        signals.append({
            "engine": "SWEEP_RECLAIM",
            "symbol": symbol,
            "side": "LONG",
            "entry": entry,
            "sl": sl,
            "tp1": entry + 1.2 * risk,
            "tp2": entry + 2.2 * risk,
            "ts": int(c.ts),
            "h1": h1_dir,
        })
    elif float(c.high) > prior_high and entry < prior_high and entry < float(c.open) and c.vol_ratio >= 1.1:
        sl = max(float(c.high) + 0.25 * atr, entry + 1.6 * atr)
        risk = sl - entry
        signals.append({
            "engine": "SWEEP_RECLAIM",
            "symbol": symbol,
            "side": "SHORT",
            "entry": entry,
            "sl": sl,
            "tp1": entry - 1.2 * risk,
            "tp2": entry - 2.2 * risk,
            "ts": int(c.ts),
            "h1": h1_dir,
        })

    # Engine 2: Trend Breakout + Retest (aligned with 1H)
    if h1_dir == "BULLISH" and entry > prior_high and c.vol_ratio >= 1.25:
        sl = entry - 1.8 * atr
        risk = entry - sl
        signals.append({
            "engine": "BREAKOUT_RETEST",
            "symbol": symbol,
            "side": "LONG",
            "entry": entry,
            "sl": sl,
            "tp1": entry + 1.2 * risk,
            "tp2": entry + 2.0 * risk,
            "ts": int(c.ts),
            "h1": h1_dir,
        })
    elif h1_dir == "BEARISH" and entry < prior_low and c.vol_ratio >= 1.25:
        sl = entry + 1.8 * atr
        risk = sl - entry
        signals.append({
            "engine": "BREAKOUT_RETEST",
            "symbol": symbol,
            "side": "SHORT",
            "entry": entry,
            "sl": sl,
            "tp1": entry - 1.2 * risk,
            "tp2": entry - 2.0 * risk,
            "ts": int(c.ts),
            "h1": h1_dir,
        })

    return signals


def send_tg(msg):
    if not TOKEN or not CHAT_ID:
        log.info("[NO-TG]\n%s", msg)
        return
    try:
        SESSION.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            json={"chat_id": CHAT_ID, "text": msg},
            timeout=TIMEOUT,
        ).raise_for_status()
    except Exception as e:
        log.warning("TG send failed: %s", e)


def main():
    state = load_json(STATE_FILE, {"seen": {}, "last_sl": {}})
    active = load_json(ACTIVE_FILE, {})
    history = load_json(HISTORY_FILE, [])
    now = int(time.time())

    data_map = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(fetch_candles, s, "15m"): (s, "15m") for s in WATCHLIST}
        futs.update({pool.submit(fetch_candles, s, "1H"): (s, "1H") for s in WATCHLIST})
        for f in as_completed(futs):
            sym, tf = futs[f]
            try:
                data_map.setdefault(sym, {})[tf] = f.result()
            except Exception as e:
                log.warning("Fetch error %s %s: %s", sym, tf, e)

    # Walk active shadow trades
    for key in list(active.keys()):
        tr = active[key]
        df = data_map.get(tr["symbol"], {}).get("15m")
        if df is None:
            continue
        new_rows = df[df.ts > tr["last_ts"]]
        for r in new_rows.itertuples(index=False):
            side = tr["side"]
            hit_sl = (r.low <= tr["sl"]) if side == "LONG" else (r.high >= tr["sl"])
            hit_tp2 = (r.high >= tr["tp2"]) if side == "LONG" else (r.low <= tr["tp2"])
            hit_tp1 = (r.high >= tr["tp1"]) if side == "LONG" else (r.low <= tr["tp1"])

            if hit_sl:
                outcome = "BE_AFTER_TP1" if tr["tp1_hit"] else "SL"
                r_mult = 0.6 if outcome == "BE_AFTER_TP1" else -1.0
                history.append({**tr, "exit_ts": int(r.ts), "outcome": outcome, "r_gross": r_mult})
                if outcome == "SL":
                    state["last_sl"][tr["symbol"]] = {"side": side, "ts": int(r.ts)}
                del active[key]
                break
            if hit_tp2:
                r_mult = 0.5 * 1.2 + 0.5 * 2.0
                history.append({**tr, "exit_ts": int(r.ts), "outcome": "TP2", "r_gross": round(r_mult, 3)})
                del active[key]
                break
            if not tr["tp1_hit"] and hit_tp1:
                tr["tp1_hit"] = True
                tr["sl"] = tr["entry"]
            tr["last_ts"] = int(r.ts)

    # Scan new shadow signals
    sent = 0
    for sym in WATCHLIST:
        if sent >= MAX_SIGNALS_PER_RUN:
            break
        pair = data_map.get(sym, {})
        if "15m" not in pair or "1H" not in pair:
            continue
        h1_dir = h1_bias(pair["1H"])
        for sig in detect_setups(sym, pair["15m"], h1_dir):
            dedup_key = f"{sig['engine']}:{sym}:{sig['side']}"
            if str(state["seen"].get(dedup_key)) == str(sig["ts"]):
                continue

            # Flip guard: block immediate opposite trade after SL
            last_sl = state["last_sl"].get(sym)
            if last_sl and last_sl["side"] != sig["side"] and (now - last_sl["ts"]) < FLIP_COOLDOWN_SEC:
                log.info("SKIP flip guard %s %s", sym, sig["side"])
                continue

            trade_key = f"{dedup_key}:{sig['ts']}"
            active[trade_key] = {**sig, "tp1_hit": False, "last_ts": sig["ts"]}
            state["seen"][dedup_key] = str(sig["ts"])
            sent += 1

            tag = "[SHADOW]" if SHADOW_MODE else "[LIVE]"
            msg = (
                f"{tag} {sig['engine']} | {sym} {sig['side']} (1H: {h1_dir})\n"
                f"Entry: {sig['entry']:.5f} | SL: {sig['sl']:.5f}\n"
                f"TP1: {sig['tp1']:.5f} | TP2: {sig['tp2']:.5f}"
            )
            send_tg(msg)
            break

    save_json(STATE_FILE, state)
    save_json(ACTIVE_FILE, active)
    save_json(HISTORY_FILE, history[-1000:])

    closed = len(history)
    avg_r = np.mean([x["r_gross"] for x in history]) if history else 0.0
    log.info("v9 shadow done | sent=%d active=%d closed=%d avgR=%.3f", sent, len(active), closed, avg_r)


if __name__ == "__main__":
    main()
