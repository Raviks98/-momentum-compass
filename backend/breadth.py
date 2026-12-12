"""Market breadth from finished daily bars: share of stocks above their 50-day average, fresh highs and lows,
and a per-session read. Uses the same liquid universe as the Leadership Board."""
import pandas as pd

WINDOWS = {"1M": 21, "6M": 126, "52W": 252}


def liquid_matrices(frames, min_cr, bars=300):
    cols = {}
    for s, d in frames.items():
        if len(d) < 60:
            continue
        if (d.close * d.volume).tail(20).median() / 1e7 < min_cr:
            continue
        cols[s] = d.tail(bars)
    close = pd.DataFrame({s: d.close for s, d in cols.items()})
    high = pd.DataFrame({s: d.high for s, d in cols.items()})
    low = pd.DataFrame({s: d.low for s, d in cols.items()})
    return close, high, low


def compute(frames, min_cr, now_text, keep=260):
    close, high, low = liquid_matrices(frames, min_cr)
    if close.empty or len(close) < 60:
        return None
    ema = close.ewm(span=50, adjust=False, min_periods=50).mean()
    valid = close.notna() & ema.notna()
    pct = ((close > ema) & valid).sum(axis=1) / valid.sum(axis=1).replace(0, float("nan")) * 100
    hl = {}
    net_series = {}
    for name, n in WINDOWS.items():
        hi = (high > high.shift(1).rolling(n, min_periods=n).max()).sum(axis=1)
        lo = (low < low.shift(1).rolling(n, min_periods=n).min()).sum(axis=1)
        net_series[name] = hi - lo
        hl[name] = dict(hi=int(hi.iloc[-1]), lo=int(lo.iloc[-1]), net=int(hi.iloc[-1] - lo.iloc[-1]),
                        prev_net=int(hi.iloc[-2] - lo.iloc[-2]))
    p = pct.dropna().tail(keep)
    iso = [str(i)[:10] for i in p.index]
    n1 = net_series["1M"]

    def read(pv, nv):
        if pv >= 55 and nv > 0:
            return "strong"
        if pv <= 40 and nv < 0:
            return "weak"
        return "mixed"
    strip = [dict(d=str(i)[:10], pct=round(float(pct[i]), 1), net=int(n1[i]), read=read(float(pct[i]), int(n1[i])))
             for i in p.index[-20:]]
    now = float(p.iloc[-1])
    return dict(generated=now_text, asof=iso[-1], universe=int(close.shape[1]),
                pct50=dict(now=round(now, 1), prev=round(float(p.iloc[-2]), 1), dates=iso,
                           series=[round(float(v), 1) for v in p]),
                hl=hl, strip=strip, read=read(now, hl["1M"]["net"]))
