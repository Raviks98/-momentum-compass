"""Chart patterns, trend stage, next ceiling and mini price line, from daily bars (our own rules).

Every rule below is written for this project and is deliberately simple, so each one can be explained
and checked by eye. The numbers are all settings (config/settings.yaml, section "patterns").

Patterns:
  BS  Blue Sky          close within a few percent of the highest high of the last 52 weeks
  FB  Flat Base         5-20 weeks moving sideways in a shallow band, close near the top, after an advance
  QW  Quiet Weeks       the last three weekly closes almost identical
  HF  High Flag         a big run (about 90%+ in under 12 weeks) then a small, short pause
  VC  Contractions      pullbacks getting smaller (VCP): at least 3, each shallower than the one before
  MY  Multi-year        close above (or just under) the highest high of the last 3 years, when that high is
                        at least 18 months old

Stage (1 to 4) uses the 30 week average of weekly closes:
  2 = above it and it is rising, 4 = below it and it is falling,
  3 = flat or mixed after a rise, 1 = flat or mixed after a fall.
"""
import numpy as np
import pandas as pd

DEF = dict(
    blue_pct=5.0, blue_window=252,
    flat_min_weeks=5, flat_max_weeks=20, flat_depth=15.0, flat_near=6.0, flat_prior_gain=20.0,
    quiet_pct=1.5,
    flag_gain=90.0, flag_window=60, flag_max_pullback=25.0, flag_min_bars=5, flag_max_bars=40,
    vcp_swing=4.0, vcp_min=3, vcp_last_max=10.0, vcp_first_min=10.0, vcp_first_max=45.0,
    vcp_near=8.0, vcp_span=150,
    multi_years=3, multi_min_age=1.5, multi_recent=10, multi_near=4.0, multi_max_over=20.0,
    spark_bars=30,
)

NAMES = dict(BS="Blue Sky", FB="Flat Base", QW="Quiet Weeks", HF="High Flag", VC="Contractions", MY="Multi-year")


def cfg(c=None):
    o = dict(DEF)
    o.update(c or {})
    return o


def weekly(d):
    return d.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min",
                                    "close": "last", "volume": "sum"}).dropna()


def closed_weeks(d, w):
    """Weekly bars without the week still being built (the last daily bar is before Friday)."""
    if len(w) and d.index[-1].weekday() < 4:
        return w.iloc[:-1]
    return w


def stage(w):
    """Trend stage 1-4 from weekly closes, or 0 when there is not enough history."""
    if len(w) < 45:
        return 0
    sma = w.close.rolling(30).mean()
    now, ago = sma.iloc[-1], sma.iloc[-6]
    if not (now == now and ago == ago and ago > 0):
        return 0
    chg = now / ago - 1
    above = w.close.iloc[-1] > now
    if above and chg >= 0.005:
        return 2
    if not above and chg <= -0.005:
        return 4
    if len(w) >= 62 and sma.iloc[-27] == sma.iloc[-27]:
        return 3 if now > sma.iloc[-27] else 1
    return 3 if above else 1


def next_ceiling(w, close, bars=260):
    """Lowest weekly swing high that is above the price (a high above both neighbours, two weeks each side).
    None means nothing overhead in the history we have."""
    h = w.high.to_numpy()[-bars:]
    if len(h) < 8:
        return None
    best = None
    for i in range(2, len(h) - 2):
        if h[i] >= h[i - 2:i + 3].max() and h[i] > close * 1.01:
            if best is None or h[i] < best:
                best = h[i]
    return None if best is None else float(best)


def spark(close, n=30):
    c = np.asarray(close, dtype=float)[-n:]
    if len(c) < 5:
        return []
    lo, hi = c.min(), c.max()
    if hi <= lo:
        return [50] * len(c)
    return [int(round((x - lo) / (hi - lo) * 99)) for x in c]


def zigzag(c, thr):
    """Turning points of a price series: a move of thr (fraction) from the last extreme flips direction."""
    n = len(c)
    if n < 3:
        return []
    piv, mode, ext, ext_i = [], 0, c[0], 0
    for i in range(1, n):
        x = c[i]
        if mode == 0:
            if x >= ext * (1 + thr):
                piv.append((ext_i, ext, -1))
                mode, ext, ext_i = 1, x, i
            elif x <= ext * (1 - thr):
                piv.append((ext_i, ext, 1))
                mode, ext, ext_i = -1, x, i
        elif mode == 1:
            if x > ext:
                ext, ext_i = x, i
            elif x <= ext * (1 - thr):
                piv.append((ext_i, ext, 1))
                mode, ext, ext_i = -1, x, i
        else:
            if x < ext:
                ext, ext_i = x, i
            elif x >= ext * (1 + thr):
                piv.append((ext_i, ext, -1))
                mode, ext, ext_i = 1, x, i
    piv.append((ext_i, ext, 1 if mode >= 0 else -1))
    return piv


def _blue(d, c):
    n = min(c["blue_window"], len(d))
    top = d.high.iloc[-n:].max()
    close = d.close.iloc[-1]
    if close >= top * (1 - c["blue_pct"] / 100) and close > d.e50.iloc[-1]:
        return dict(ce=float(top), bd=round((1 - close / top) * 100, 1))
    return None


def _flat(d, w, c):
    wk = closed_weeks(d, w)
    close = d.close.iloc[-1]
    if len(wk) < c["flat_max_weeks"] + 30 or not close > d.e50.iloc[-1] > d.e200.iloc[-1]:
        return None
    for n in range(c["flat_max_weeks"], c["flat_min_weeks"] - 1, -1):
        seg = wk.iloc[-n:]
        hi, lo = seg.high.max(), seg.low.min()
        depth = (hi - lo) / hi * 100
        if depth > c["flat_depth"]:
            continue
        if close < hi * (1 - c["flat_near"] / 100):
            continue
        before = wk.close.iloc[-n - 1]
        earlier = wk.close.iloc[-n - 27] if len(wk) >= n + 27 else None
        if earlier is None or before < earlier * (1 + c["flat_prior_gain"] / 100):
            continue
        return dict(ce=float(hi), bw=n, bd=round(depth, 1))
    return None


def _quiet(d, w, c):
    wk = closed_weeks(d, w)
    if len(wk) < 20 or not d.close.iloc[-1] > d.e50.iloc[-1]:
        return None
    cl = wk.close.iloc[-3:]
    rng = (cl.max() - cl.min()) / cl.min() * 100
    if rng <= c["quiet_pct"]:
        return dict(ce=float(wk.high.iloc[-3:].max()), bw=3, bd=round(rng, 2))
    return None


def _flag(d, c):
    n = len(d)
    if n < c["flag_window"] + 20:
        return None
    hi, lo = d.high.to_numpy(), d.low.to_numpy()
    best = None
    for b in range(n - c["flag_max_bars"] - 1, n - c["flag_min_bars"]):
        base = lo[max(0, b - c["flag_window"]):b]
        if len(base) < 10:
            continue
        gain = (hi[b] / base.min() - 1) * 100
        if gain >= c["flag_gain"] and (best is None or hi[b] > hi[best]):
            best = b
    if best is None:
        return None
    flag_bars = n - 1 - best
    peak = hi[best]
    dip = (peak - lo[best + 1:].min()) / peak * 100 if flag_bars > 0 else 0
    close = d.close.iloc[-1]
    if dip <= c["flag_max_pullback"] and close >= peak * 0.8 and hi[best + 1:].max() <= peak * 1.03:
        return dict(ce=float(peak), bw=round(flag_bars / 5, 1), bd=round(dip, 1))
    return None


def _vcp(d, c):
    n = min(len(d), 200)
    if n < 80:
        return None
    close = d.close.iloc[-n:].to_numpy()
    close_now = close[-1]
    if not d.close.iloc[-1] > d.e50.iloc[-1] > d.e200.iloc[-1]:
        return None
    piv = zigzag(close, c["vcp_swing"] / 100)
    pulls = []
    for a, b in zip(piv, piv[1:]):
        if a[2] == 1 and b[2] == -1:
            pulls.append((a[0], a[1], b[0], b[1], (a[1] - b[1]) / a[1] * 100))
    if len(pulls) < c["vcp_min"]:
        return None
    k = 1
    while k < len(pulls) and pulls[-1 - k][4] > pulls[-k][4]:
        k += 1
    run = pulls[-k:]
    if len(run) < c["vcp_min"]:
        return None
    first, last = run[0], run[-1]
    if not (c["vcp_first_min"] <= first[4] <= c["vcp_first_max"]) or last[4] > c["vcp_last_max"]:
        return None
    peak = max(p[1] for p in run)
    if close_now < peak * (1 - c["vcp_near"] / 100) or n - first[0] > c["vcp_span"]:
        return None
    ce = float(d.high.iloc[-n:].iloc[first[0]:].max())
    return dict(ce=ce, bw=round((n - first[0]) / 5, 1), bd=round(first[4], 1), nc=len(run))


def _multi(d, c):
    n_old = int(c["multi_years"] * 252)
    r = c["multi_recent"]
    if len(d) < n_old + r + 5:
        return None
    old = d.high.iloc[-(n_old + r):-r]
    ce = float(old.max())
    age = len(old) - int(np.argmax(old.to_numpy())) + r
    if age < c["multi_min_age"] * 252:
        return None
    close = d.close.iloc[-1]
    broke = (d.close.iloc[-r:] > ce).any()
    if broke and close >= ce and close <= ce * (1 + c["multi_max_over"] / 100):
        state = "broke"
    elif not broke and close >= ce * (1 - c["multi_near"] / 100) and close < ce:
        state = "near"
    else:
        return None
    return dict(ce=ce, my=state, bw=round(age / 252, 1), bd=round((close / ce - 1) * 100, 1))


def scan_one(sym, d, rs, group, c):
    """All pattern tags for one stock, or None when there is too little history."""
    if len(d) < 120:
        return None
    dd = d.copy()
    dd["e50"] = dd.close.ewm(span=50, adjust=False).mean()
    dd["e200"] = dd.close.ewm(span=200, adjust=False).mean()
    w = weekly(dd[["open", "high", "low", "close", "volume"]])
    close = float(dd.close.iloc[-1])
    st = stage(w)
    nx = next_ceiling(w, close)
    found = {}
    for code, fn in (("BS", lambda: _blue(dd, c)), ("FB", lambda: _flat(dd, w, c)), ("QW", lambda: _quiet(dd, w, c)),
                     ("HF", lambda: _flag(dd, c)), ("VC", lambda: _vcp(dd, c)), ("MY", lambda: _multi(dd, c))):
        try:
            x = fn()
        except Exception:
            x = None
        if x:
            found[code] = x
    prev = float(dd.close.iloc[-2]) if len(dd) > 1 else close
    avg = float(dd.volume.iloc[-21:-1].mean()) if len(dd) > 21 else 0
    row = dict(s=sym, g=group, st=st, rs=rs, c=round(close, 2), ch=round((close / prev - 1) * 100, 2),
               vx=round(float(dd.volume.iloc[-1]) / avg, 1) if avg else None,
               nx=None if nx is None else round(nx, 2), sp=spark(dd.close.to_numpy(), c["spark_bars"]))
    return row, found


def meta_of(d, c):
    """Stage, next ceiling and mini line only, for stocks that appear in other tables."""
    if len(d) < 60:
        return None
    w = weekly(d[["open", "high", "low", "close", "volume"]])
    close = float(d.close.iloc[-1])
    nx = next_ceiling(w, close)
    return [stage(w), None if nx is None else round(nx, 2), spark(d.close.to_numpy(), c["spark_bars"])]


def build(frames, liquid, rs_map, grp, extra_syms, conf=None):
    c = cfg(conf)
    rows, counts, meta = [], {k: 0 for k in NAMES}, {}
    for s in sorted(liquid):
        d = frames.get(s)
        if d is None:
            continue
        try:
            out = scan_one(s, d, rs_map.get(s), grp.get(s, "Unclassified"), c)
        except Exception:
            out = None
        if not out:
            continue
        row, found = out
        if found:
            row["p"] = sorted(found)
            ce = None
            for code in ("MY", "FB", "VC", "HF", "QW", "BS"):
                if code in found:
                    ce = found[code]
                    row["pk"] = code
                    row["ce"], row["bw"], row["bd"] = round(ce["ce"], 2), ce.get("bw"), ce.get("bd")
                    row["cd"] = round((row["c"] / ce["ce"] - 1) * 100, 1)
                    break
            if "MY" in found:
                row["my"] = found["MY"]["my"]
            if "VC" in found:
                row["nc"] = found["VC"].get("nc")
            for k in found:
                counts[k] += 1
            rows.append(row)
        elif s in extra_syms:
            meta[s] = [row["st"], row["nx"], row["sp"]]
    have = {r["s"] for r in rows}
    for s in extra_syms:
        if s not in meta and s not in have and s in frames:
            m = meta_of(frames[s], c)
            if m:
                meta[s] = m
    return dict(rows=rows, counts=counts, meta=meta, defaults={k: c[k] for k in DEF}, names=NAMES)
