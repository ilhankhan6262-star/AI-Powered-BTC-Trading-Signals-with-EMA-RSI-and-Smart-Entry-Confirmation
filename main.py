"""BTC Combo Bot (ALERT ONLY): 13 strategies ki voting. pip install pandas numpy requests"""
import os, json, time
import numpy as np, pandas as pd, requests

TF = os.getenv("TF", "4H")
MS = {"1H": 3600000, "4H": 14400000}[TF]
MIN_VOTES = int(os.getenv("MIN_VOTES", "3"))     # kitni strategies ek taraf hon
WINDOW = 3                                       # pichli 3 candles ke signals ginti mein
SL_ATR, RR = 2.0, 2.0
STATE = os.getenv("STATE_FILE", "combo_state.json")
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
RISK_USD = float(os.getenv("RISK_USD", "5"))


def signals(df):
    """df: open, high, low, close, volume. Wapas: {naam: (long, short)}, ema200, atr"""
    o, h, l, c, v = df.open, df.high, df.low, df.close, df.volume
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    wild = lambda s, n: s.ewm(alpha=1 / n, adjust=False).mean()
    e21, e50, e200 = ema(c, 21), ema(c, 50), ema(c, 200)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = wild(tr, 14)
    delta = c.diff()
    rsi = 100 - 100 / (1 + wild(delta.clip(lower=0), 14) / wild(-delta.clip(upper=0), 14).replace(0, np.nan))
    up, dn = c > e200, c < e200
    cross = lambda a, b: (a > b) & (a.shift() <= b.shift())
    sma, sd = c.rolling(20).mean(), c.rolling(20).std()
    bu, bl = sma + 2 * sd, sma - 2 * sd
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    hh, ll = h.rolling(20).max().shift(), l.rolling(20).min().shift()
    a10 = wild(tr, 10)
    U = ((h + l) / 2 + 3 * a10).to_numpy().copy()
    D = ((h + l) / 2 - 3 * a10).to_numpy().copy()
    C, st = c.to_numpy(), np.ones(len(df))
    for i in range(1, len(df)):
        if C[i - 1] <= U[i - 1]:
            U[i] = min(U[i], U[i - 1])
        if C[i - 1] >= D[i - 1]:
            D[i] = max(D[i], D[i - 1])
        st[i] = 1 if C[i] > U[i - 1] else -1 if C[i] < D[i - 1] else st[i - 1]
    st = pd.Series(st, index=df.index)
    body = (c - o).abs()
    spike = v > 2 * v.rolling(20).mean()
    inside = (h.shift() < h.shift(2)) & (l.shift() > l.shift(2))
    S = {
        "Donchian breakout": (cross(c, hh) & up, cross(-c, -ll) & dn),
        "EMA 21/50 cross": (cross(e21, e50) & up, cross(-e21, -e50) & dn),
        "EMA21 pullback": (up & (l <= e21) & (c > e21) & (c > o) & (e50 > e200),
                           dn & (h >= e21) & (c < e21) & (c < o) & (e50 < e200)),
        "MACD cross": (cross(macd, sig) & up, cross(-macd, -sig) & dn),
        "Supertrend flip": ((st == 1) & (st.shift() == -1), (st == -1) & (st.shift() == 1)),
        "RSI reversal": ((rsi > 30) & (rsi.shift() <= 30), (rsi < 70) & (rsi.shift() >= 70)),
        "Bollinger reversal": (cross(c, bl), cross(-c, -bu)),
        "Bollinger breakout": (cross(c, bu) & up, cross(-c, -bl) & dn),
        "Liquidity sweep": ((l < ll) & (c > ll) & (c > o), (h > hh) & (c < hh) & (c < o)),
        "Fair value gap": (up & (l > h.shift(2)) & (body.shift() > atr), dn & (h < l.shift(2)) & (body.shift() > atr)),
        "Engulfing": (up & (c > o) & (c.shift() < o.shift()) & (c > o.shift()) & (o <= c.shift()),
                      dn & (c < o) & (c.shift() > o.shift()) & (c < o.shift()) & (o >= c.shift())),
        "Inside bar": (up & inside & (c > h.shift()), dn & inside & (c < l.shift())),
        "Volume spike": (spike & (c > o) & up, spike & (c < o) & dn),
    }
    return S, e200, atr


def votes(df):
    S, e200, atr = signals(df)
    recent = lambda s: s.astype(float).rolling(WINDOW, min_periods=1).max()
    L = pd.DataFrame({k: recent(a) for k, (a, b) in S.items()})
    Sh = pd.DataFrame({k: recent(b) for k, (a, b) in S.items()})
    return L, Sh, e200, atr


def candles():
    r = requests.get("https://api.bitget.com/api/v2/mix/market/candles", timeout=20,
                     params={"symbol": "BTCUSDT", "productType": "USDT-FUTURES",
                             "granularity": TF, "limit": "1000"})
    r.raise_for_status()
    rows = [[int(x[0])] + [float(n) for n in x[1:6]] for x in r.json()["data"]]
    d = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).sort_values("ts")
    d = d[d.ts + MS <= time.time() * 1000].reset_index(drop=True)
    if len(d) < 250:
        raise RuntimeError(f"Candles kam hain: {len(d)}")
    return d


def send(text):
    print(text, flush=True)
    if TOKEN and CHAT_ID:
        requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      json={"chat_id": CHAT_ID, "text": text}, timeout=20).raise_for_status()


def main():
    d = candles()
    L, Sh, e200, atr = votes(d)
    try:
        with open(STATE) as f:
            s = json.load(f)
    except FileNotFoundError:
        s = {"last": int(d.ts.iloc[-2]), "pos": None}
    for i in d.index[d.ts > s["last"]]:
        c, p = d.loc[i], s["pos"]
        if p:
            k = p["k"]
            if k * ((c.low if k == 1 else c.high) - p["sl"]) <= 0:
                send(f"EXIT: STOP LOSS {p['sl']:,.1f} (-1R)")
                s["pos"] = None
            elif k * ((c.high if k == 1 else c.low) - p["tp"]) >= 0:
                send(f"EXIT: TARGET {p['tp']:,.1f} (+{RR:g}R)")
                s["pos"] = None
        if not s["pos"]:
            nl, ns = L.loc[i].sum(), Sh.loc[i].sum()
            k = 1 if nl >= MIN_VOTES and nl > ns and c.close > e200[i] else \
                -1 if ns >= MIN_VOTES and ns > nl and c.close < e200[i] else 0
            if k:
                e, risk = float(c.close), float(SL_ATR * atr[i])
                s["pos"] = {"k": k, "sl": e - k * risk, "tp": e + k * RR * risk}
                row = L.loc[i] if k == 1 else Sh.loc[i]
                send(f"{'LONG' if k == 1 else 'SHORT'} BTCUSDT ({TF})\nEntry: {e:,.1f}\n"
                     f"Stop: {s['pos']['sl']:,.1f}\nTarget: {s['pos']['tp']:,.1f}\n"
                     f"Quantity: {RISK_USD / risk:.4f} BTC (risk ${RISK_USD:g})\n"
                     f"Strategies ({int(row.sum())}): {', '.join(row[row > 0].index)}")
        s["last"] = int(c.ts)
    with open(STATE, "w") as f:
        json.dump(s, f)


if __name__ == "__main__":
    main()          # ek dafa chalta hai; GitHub Actions baar baar chalata hai
