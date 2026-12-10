"""Momentum Cross: our own implementation of a swing screen, kept separate from the base-breakout scan.

Rules (all must pass on the daily bar, cash stocks only):
  1. Close crosses above the 20-day volume-weighted average price (yesterday at or below, today above).
  2. Close above 100.
  3. Directional movement: +DI(14) above -DI(14) on the daily chart.
  4. Volume above the 10-day average of the closing price (kept exactly as the shared screen states it).
  5. Weekly RSI(14) above 60.
  6. Weekly close above the weekly upper Bollinger band (20, 2).
Weekly values use the week that is still forming, so they match what a screen shows on the day.

Trade plan: stop = low of the trigger day. Targets = 1x, 2x and 3x the stop distance above the entry.
"""
import numpy as np
import pandas as pd

RULES = [
    ("cross", "Close crosses above the 20-day volume-weighted average price"),
    ("price", "Close above 100"),
    ("di", "Daily +DI(14) above -DI(14)"),
    ("vol", "Daily volume above the 10-day average of the close"),
    ("wrsi", "Weekly RSI(14) above 60"),
    ("wbb", "Weekly close above the weekly upper Bollinger band (20, 2)"),
]
KEYS = [k for k, _ in RULES]
MIN_BARS = 260
COST = 0.25
HOLD = 20


def _wilder(s, n=14):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def signals(df):
    """Returns a frame with one boolean column per rule, plus 'sig' (all pass) and helper numbers."""
    c, h, l, v = df.close, df.high, df.low, df.volume
    pv = (c * v).rolling(20).sum()
    vw = pv / v.rolling(20).sum()
    cross = (c > vw) & (c.shift(1) <= vw.shift(1))
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = _wilder(tr)
    dip = 100 * _wilder(pdm) / atr
    dim = 100 * _wilder(mdm) / atr
    volr = v > c.rolling(10).mean()
    # weekly values using the still-forming week
    wk = df.index.to_period("W-FRI")
    wc = c.groupby(wk).last()
    d = wc.diff()
    ag, al = _wilder(d.clip(lower=0)), _wilder((-d).clip(lower=0))
    prev_c = wc.shift(1).reindex(wk).values
    pag = ag.shift(1).reindex(wk).values
    pal = al.shift(1).reindex(wk).values
    ch = c.values - prev_c
    g = (pag * 13 + np.maximum(ch, 0)) / 14
    ls = (pal * 13 + np.maximum(-ch, 0)) / 14
    with np.errstate(divide="ignore", invalid="ignore"):
        wrsi = pd.Series(100 - 100 / (1 + g / ls), index=df.index)
    s19 = wc.rolling(19).sum().shift(1).reindex(wk).values
    q19 = (wc ** 2).rolling(19).sum().shift(1).reindex(wk).values
    mean = (s19 + c.values) / 20
    var = np.maximum((q19 + c.values ** 2) / 20 - mean ** 2, 0)
    bbup = pd.Series(mean + 2 * np.sqrt(var), index=df.index)
    out = pd.DataFrame(index=df.index)
    out["cross"] = cross.fillna(False)
    out["price"] = c > 100
    out["di"] = (dip > dim).fillna(False)
    out["vol"] = volr.fillna(False)
    out["wrsi"] = (wrsi > 60).fillna(False)
    out["wbb"] = (c > bbup).fillna(False)
    out["sig"] = out[KEYS].all(axis=1)
    out["wrsi_v"], out["bb_v"], out["vw"] = wrsi, bbup, vw
    return out


def _track(d, k, entry, stop, risk, end=None):
    """Follow a trade from the bar after k. Stop is checked first when one bar touches both."""
    hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
    last = len(d) - 1 if end is None else min(end, len(d) - 1)
    best = 0
    for j in range(k + 1, last + 1):
        if lo[j] <= stop:
            return "stopped", best, (min(op[j], stop) - entry) / risk, j
        for t in (3, 2, 1):
            if hi[j] >= entry + t * risk:
                best = max(best, t)
                break
    return ("open" if best == 0 else "t%d" % best), best, (cl[last] - entry) / risk, last


def live(frames, grp, strength, today, final):
    """Today's triggers, trades from the last 10 sessions, and stocks missing exactly one rule."""
    rs = strength.get("rs", {})
    now_rows, recent, one_off = [], [], []
    for s, d in frames.items():
        if len(d) < MIN_BARS:
            continue
        try:
            g = signals(d)
        except Exception:
            continue
        n = len(d)
        last = g.iloc[-1]
        row = lambda k: dict(symbol=s, bar=str(d.index[k].date()), close=float(d.close.iloc[k]),
                             stop=float(d.low.iloc[k]), group=grp.get(s, "Unclassified"), rs=rs.get(s),
                             day=float((d.close.iloc[k] / d.close.iloc[k - 1] - 1) * 100),
                             wrsi=float(g.wrsi_v.iloc[k]), vol_x=float(d.volume.iloc[k] / max(d.volume.iloc[max(0, k - 20):k].mean(), 1)))
        for k in range(max(1, n - 10), n):
            if not g.sig.iloc[k]:
                continue
            r = row(k)
            e, st = r["close"], r["stop"]
            risk = e - st
            if risk <= 0:
                continue
            r.update(risk=risk / e * 100, t1=e + risk, t2=e + 2 * risk, t3=e + 3 * risk, age=n - 1 - k)
            if k == n - 1:
                r.update(status="trigger", best=0, now_r=0.0, final=final)
                now_rows.append(r)
            else:
                stt, best, nr, _ = _track(d, k, e, st, risk)
                r.update(status=stt, best=best, now_r=float(nr))
                recent.append(r)
        fails = [k for k in KEYS if not last[k]]
        if len(fails) == 1 and not last.sig:
            r = row(n - 1)
            r["missing"] = dict(RULES)[fails[0]]
            r["wrsi"] = float(last.wrsi_v)
            one_off.append(r)
    now_rows.sort(key=lambda r: -(r["rs"] or 0))
    recent.sort(key=lambda r: (r["age"], -(r["rs"] or 0)))
    one_off.sort(key=lambda r: -(r["rs"] or 0))
    return dict(rules=[dict(key=k, text=t) for k, t in RULES], today=now_rows, recent=recent, one_off=one_off[:40],
                universe=len(frames), final=final)


def collect(frames, cost=COST):
    rows = []
    for s, d in frames.items():
        if len(d) < MIN_BARS + 30:
            continue
        try:
            g = signals(d)
        except Exception:
            continue
        idx = np.flatnonzero(g.sig.values[:-1])  # the last bar has no next day
        for k in idx:
            if k < 250:
                continue
            stop = float(d.low.iloc[k])
            for mode in ("open", "close"):
                entry = float(d.open.iloc[k + 1]) if mode == "open" else float(d.close.iloc[k])
                if entry <= stop:
                    continue
                risk = entry - stop
                cr = cost / 100 * entry / risk
                first = k + 1
                if first + HOLD - 1 > len(d) - 1:
                    continue
                rec = dict(sym=s, date=d.index[k], mode=mode, risk_pct=risk / entry * 100,
                           liq=float(d.close.iloc[k] * d.volume.iloc[k] / 1e7))
                hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
                for t in (1, 2, 3):
                    res = None
                    for j in range(first, first + HOLD):
                        if lo[j] <= stop:
                            res = (min(op[j], stop) - entry) / risk
                            break
                        if hi[j] >= entry + t * risk:
                            res = float(t)
                            break
                    if res is None:
                        res = (cl[first + HOLD - 1] - entry) / risk
                    rec["t%d" % t] = res - cr
                for hold in (10, 20):
                    res = None
                    for j in range(first, first + hold):
                        if lo[j] <= stop:
                            res = (min(op[j], stop) - entry) / risk
                            break
                    if res is None:
                        res = (cl[first + hold - 1] - entry) / risk
                    rec["h%d" % hold] = res - cr
                rows.append(rec)
    return pd.DataFrame(rows)


EXITS = [("t1", "Target 1x the stop size"), ("t2", "Target 2x the stop size"), ("t3", "Target 3x the stop size"),
         ("h10", "No target, sell after 10 days (stop active)"), ("h20", "No target, sell after 20 days (stop active)")]


def _stat(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    w, l = v[v > 0], v[v <= 0]
    return dict(n=int(len(v)), win=round(len(w) / len(v) * 100, 1), exp=round(float(v.mean()), 3),
                med=round(float(np.median(v)), 2), pf=round(float(w.sum() / max(-l.sum(), 1e-9)), 2) if len(l) else None,
                cap3=round(float(np.minimum(v, 3).mean()), 3))


def analyse(t):
    out = {}
    for mode, label in (("open", "Buy at next day's open"), ("close", "Buy at trigger-day close")):
        m = t[t["mode"] == mode].sort_values("date")
        if len(m) < 20:
            continue
        cut = m.date.iloc[int(len(m) * 0.6)]
        sets = [("All signals", m), ("Earlier 60%", m[m.date < cut]), ("Later 40%", m[m.date >= cut])]
        dd = []
        last = {}
        for r in m.itertuples():  # one trade per stock per 10 sessions
            if r.sym in last and (r.date - last[r.sym]).days < 15:
                continue
            last[r.sym] = r.date
            dd.append(r.Index)
        sets.append(("One per stock per 15 days", m.loc[dd]))
        sets.append(("Stop under 10% away", m[m.risk_pct < 10]))
        sets.append(("Traded value over ₹10 cr", m[m.liq >= 10]))
        sets += [("Year " + str(y), m[m.date.dt.year == y]) for y in sorted(m.date.dt.year.unique())]
        sets += [("Stop " + a + "% away", m[(m.risk_pct >= lo) & (m.risk_pct < hi)])
                 for a, lo, hi in (("0-3", 0, 3), ("3-6", 3, 6), ("6-10", 6, 10), ("10+", 10, 999))]
        rows = []
        for name, sub in sets:
            rows.append(dict(name=name, n=int(len(sub)), exits={k: _stat(sub[k]) for k, _ in EXITS}))
        out[mode] = dict(label=label, start=str(m.date.min().date()), end=str(m.date.max().date()),
                         trades=int(len(m)), split=str(cut.date()), rows=rows)
    return out
