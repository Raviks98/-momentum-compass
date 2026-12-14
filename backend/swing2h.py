"""Swing 2H test: replays the Swing Master (2-hour breakout) rules on about two years of hourly data.

Stand-alone: nothing else in the dashboard reads or depends on this file.
Run by the "Swing 2H test" workflow; results go to docs/data/swing2h_bt.json and swing2h_trades.json.
Educational use only. Past results do not promise future results.
"""
import json
import os
import sys
import time
import datetime as dt
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
IST = "Asia/Kolkata"
COST = 0.20  # percent of the trade value, buy plus sell together (taxes, brokerage, slippage guess)

# the numbers in the Pine script
P0 = dict(fast=9, slow=21, vol_len=50, vol_min=1.5, vol_max=15.0, lookback=20, body=50.0,
          space_on=True, space_pct=8.0, space_lb=60, sep_on=True, sep_pct=1.5,
          sustained=True, daily_on=True, mkt_on=True, session=True, skip_first=True, rr=2.0)
P_USER = dict(P0, vol_min=2.0, body=70.0, sep_on=False, daily_on=False, session=False)  # the settings in the TradingView screenshots
WARM = 100  # bars to skip at the start so every average is settled


# ---------------------------------------------------------------- bars
def to_2h(x, merge_last=False):
    """2-hour bars from hourly ones. TradingView style: 9:15, 11:15, 13:15 and a 15-minute bar at 15:15.
    merge_last=True folds the 15:15 piece into the 13:15 bar (13:15-15:30), which is what the dashboard's 2H scan does."""
    ix = x.index
    ix = ix.tz_localize(IST) if ix.tz is None else ix.tz_convert(IST)
    x = x.copy()
    x.index = ix
    hh = np.asarray(ix.hour)
    slot = np.where(hh <= 10, 0, np.where(hh <= 12, 1, np.where(hh <= 14, 2, 3)))
    if merge_last:
        slot = np.minimum(slot, 2)
    day = np.asarray(ix.date)
    agg = x.groupby([day, slot]).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    st = pd.Series(ix, index=x.index).groupby([day, slot]).first()
    agg.index = pd.DatetimeIndex(st.array)
    return agg.sort_index()


def sh(a, k):
    out = np.full(len(a), np.nan)
    if k < len(a):
        out[k:] = a[:-k] if k else a
    return out


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def rma(a, n):
    return pd.Series(a).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def market_gate(idx_hourly, merge_last):
    """True while the Nifty 500 (2-hour closes) is above its 21 EMA."""
    d = to_2h(idx_hourly, merge_last)
    c = d["close"].to_numpy(float)
    return pd.Series(c > ema(c, 21), index=d.index)


def prep(x, mk, merge_last, ctx=None, sym=None):
    """Everything about one stock that does not depend on the rule settings."""
    d = to_2h(x, merge_last)
    d = d[(d["high"] > 0) & (d["volume"] >= 0)].dropna(subset=["close"])
    if len(d) < 300:
        return None
    ix = d.index
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    # daily trend gate: yesterday's finished daily close above yesterday's 21 EMA (built from the same hourly data)
    hx = x.copy()
    hx.index = hx.index.tz_localize(IST) if hx.index.tz is None else hx.index.tz_convert(IST)
    dc = hx["close"].groupby(np.asarray(hx.index.date)).last()
    dok = (dc.shift(1) > pd.Series(ema(dc.to_numpy(float), 21), index=dc.index).shift(1))
    daily = pd.Series(np.asarray(ix.date)).map(dok).fillna(False).astype(bool).to_numpy()
    if mk is None:
        market = np.ones(len(ix), bool)
    else:
        market = mk.reindex(ix, method="ffill").fillna(False).astype(bool).to_numpy()
    minute = np.asarray(ix.hour) * 60 + np.asarray(ix.minute)
    fast, slow = rma(c, P0["fast"]), rma(c, P0["slow"])
    va = pd.Series(v).rolling(P0["vol_len"]).mean().to_numpy()
    with np.errstate(all="ignore"):
        rng = h - l
        body = c - o
        bodypct = np.where(rng > 0, body / rng * 100, 0.0)
        pp = dict(ix=ix, o=o, h=h, l=l, c=c, v=v, daily=daily, market=market, fast=fast, slow=slow, slope=slow > sh(slow, 5),
                  sess=(minute >= 555) & (minute < 840), nofirst=minute != 555,
                  trend=(fast > slow) & (slow > sh(slow, 1)), sep=np.where(slow > 0, (fast - slow) / slow * 100, 0.0),
                  vr0=v / va, vr1=sh(v, 1) / va, vr2=sh(v, 2) / va, body=body, bodypct=bodypct, cache={})
    if ctx is not None:
        dates = np.asarray(ix.date)
        rs_prev, st_prev, start_day = ctx
        pp["rs"] = rs_prev[sym].reindex(dates).to_numpy(float) if sym in rs_prev.columns else np.full(len(ix), np.nan)
        pp["stance"] = st_prev.reindex(dates).fillna(0).to_numpy(float)
        with np.errstate(all="ignore"):
            ar = pd.Series(rng).shift(1).rolling(14).mean().to_numpy()
            pp["rngx"] = rng / ar
            pp["wick"] = np.where(rng > 0, (h - np.maximum(o, c)) / rng * 100, 0.0)
        pp["after"] = dates >= start_day
    dv = pd.Series(c * v, index=ix).groupby(np.asarray(ix.date)).sum()
    pp["val_cr"] = float(dv.median() / 1e7) if len(dv) else 0.0
    return pp


def rollmax(pp, n):
    key = n
    if key not in pp["cache"]:
        pp["cache"][key] = pd.Series(sh(pp["h"], 1)).rolling(n).max().to_numpy()
    return pp["cache"][key]


def signal_index(pp, P):
    c = pp["c"]
    with np.errstate(all="ignore"):
        hh = rollmax(pp, P["lookback"])
        ok = pp["trend"] & (c > hh) & (pp["body"] > 0) & (pp["bodypct"] >= P["body"])
        vm = P["vol_min"]
        if P["sustained"]:
            ok &= ((pp["vr0"] > vm).astype(int) + (pp["vr1"] > vm).astype(int) + (pp["vr2"] > vm * 0.8).astype(int)) >= 2
        else:
            ok &= (pp["vr0"] > vm) & (pp["vr0"] < P["vol_max"])
        if P["space_on"]:
            res = rollmax(pp, P["space_lb"])
            ok &= np.where(res > c, (res - c) / c * 100, 100.0) >= P["space_pct"]
        if P["sep_on"]:
            ok &= pp["sep"] >= P["sep_pct"]
        if P["daily_on"]:
            ok &= pp["daily"]
        if P["mkt_on"]:
            ok &= pp["market"]
        if P["session"]:
            ok &= pp["sess"]
        if P["skip_first"]:
            ok &= pp["nofirst"]
    ok[:WARM] = False
    return np.where(ok)[0]


# ---------------------------------------------------------------- trades
def simulate(pp, sig, rr=2.0, frac=0.5, trail_always=False, stop_bars=2):
    """One stock, one position at a time. Entry at the next bar's open; stop = lower of the signal bar's low and the one before;
    target = signal close + rr x risk. `frac` of the position leaves at the target and the rest trails the candle low
    (from the bar that touched the target, or from the start if trail_always). If one bar touches both stop and target, the stop counts first."""
    o, h, l, c = pp["o"], pp["h"], pp["l"], pp["c"]
    n = len(c)
    rows, free, skipped = [], -1, 0
    for t in sig:
        if t < free or t + 1 >= n or t < stop_bars:
            continue
        k = t + 1
        entry = o[k]
        sl0 = l[t - stop_bars + 1:t + 1].min()
        risk_sig = c[t] - sl0
        if not risk_sig > 0:
            continue
        risk = entry - sl0
        if not risk > 0:  # opened at or below the stop
            skipped += 1
            continue
        tp = c[t] + rr * risk_sig
        sl, hit, r1, R, op = sl0, False, 0.0, 0.0, False
        for j in range(k, n):
            if l[j] <= sl:
                rest = (min(sl, o[j]) - entry) / risk
                R = frac * r1 + (1 - frac) * rest if hit else rest
                e = j
                break
            if not hit and frac > 0 and h[j] >= tp:
                r1 = (max(tp, o[j]) - entry) / risk
                hit = True
                if frac >= 1:
                    R, e = r1, j
                    break
            if (hit or trail_always) and l[j] > sl:
                sl = l[j]
        else:
            e, op = n - 1, True
            rest = (c[n - 1] - entry) / risk
            R = frac * r1 + (1 - frac) * rest if hit else rest
        free = e
        rp = risk / entry * 100
        rows.append(dict(t=int(t), k=int(k), e=int(e), entry=float(entry), sl0=float(sl0), tp=float(tp), R=float(R),
                         Rn=float(R - COST / rp), hit=bool(hit), open=op, bars=int(e - k + 1), rp=float(rp)))
    return rows, skipped


def stats(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    R = np.array([r["R"] for r in rows])
    Rn = np.array([r["Rn"] for r in rows])

    def pf(a):
        neg = -a[a < 0].sum()
        return round(float(a[a > 0].sum() / neg), 2) if neg > 0 else None

    order = sorted(rows, key=lambda r: r.get("ex", 0))
    cum = np.cumsum([r["R"] for r in order])
    dd = float((np.maximum.accumulate(cum) - cum).max()) if n else 0.0
    return dict(n=n, win=round(float((R > 0).mean() * 100), 1), hit=round(float(np.mean([r["hit"] for r in rows]) * 100), 1),
                avg=round(float(R.mean()), 3), pf=pf(R), avg_net=round(float(Rn.mean()), 3), pf_net=pf(Rn),
                med_bars=int(np.median([r["bars"] for r in rows])), total=round(float(R.sum()), 1), dd=round(dd, 1),
                open=int(sum(r["open"] for r in rows)), win_leg2=round(float(np.mean([r["R"] > 0 for r in rows if r["hit"]]) * 100), 1) if any(r["hit"] for r in rows) else None)


def run_all(preps, P, **kw):
    out, skipped = [], 0
    for sym, pp in preps.items():
        sig = signal_index(pp, P)
        if not len(sig):
            continue
        rows, sk = simulate(pp, sig, rr=P["rr"], **kw)
        skipped += sk
        for r in rows:
            t = r["t"]
            r.update(sym=sym, st=pp["ix"][t], ex=pp["ix"][r["e"]].value, hr=int(pp["ix"][t].hour),
                     vr=float(pp["vr0"][t]), sep=float(pp["sep"][t]), bp=float(pp["bodypct"][t]), val=pp["val_cr"])
            res = rollmax(pp, P["space_lb"])[t]
            r["sp"] = float((res - pp["c"][t]) / pp["c"][t] * 100) if res > pp["c"][t] else 100.0
        out += rows
    return out, skipped


# ---------------------------------------------------------------- report
def row(label, rows, **extra):
    s = stats(rows)
    s["label"] = label
    s.update(extra)
    return s


def buckets(rows, key, edges, names):
    out = []
    for i, nm in enumerate(names):
        lo, hi = edges[i], edges[i + 1]
        out.append(row(nm, [r for r in rows if lo <= r[key] < hi]))
    return out


def fmt(s):
    if not s.get("n"):
        return f"{s['label'][:58]:<58} {0:>6}"
    pf = "-" if s["pf"] is None else f"{s['pf']:.2f}"
    pfn = "-" if s["pf_net"] is None else f"{s['pf_net']:.2f}"
    return (f"{s['label'][:58]:<58} {s['n']:>6} {s['win']:>6.1f} {s['hit']:>6.1f} {s['avg']:>7.3f} {pf:>6} {s['avg_net']:>8.3f} {pfn:>6} "
            f"{s['med_bars']:>5} {s['total']:>8.1f} {s['dd']:>6.1f}")


HEAD = f"{'':<58} {'trades':>6} {'win%':>6} {'2R%':>6} {'avgR':>7} {'PF':>6} {'netAvgR':>8} {'netPF':>6} {'bars':>5} {'totR':>8} {'maxDD':>6}"


def jsonable(rows):
    out = []
    for r in rows:
        out.append([r["sym"], r["st"].strftime("%Y-%m-%d %H:%M"), round(r["entry"], 2), round(r["sl0"], 2), round(r["tp"], 2),
                    round(r["R"], 3), int(r["hit"]), r["bars"], int(r["open"]), round(r["rp"], 2), round(r["vr"], 2),
                    round(r["sp"], 1), round(r["sep"], 2), round(r["bp"], 0), round(r["val"], 1),
                    pd.Timestamp(r["ex"], tz="UTC").tz_convert(IST).strftime("%Y-%m-%d %H:%M")])
    return out


def report(preps_tv, preps_merged, P0, name):
    sections = []
    base, skipped = run_all(preps_tv, P0)
    cut = None
    if base:
        ts = sorted(r["st"] for r in base)
        cut = ts[int(len(ts) * 0.6)]
    sections.append(("Headline (TradingView-style 2-hour bars)", [
        row("All trades", base),
        row("Earlier 60% of the period", [r for r in base if cut is not None and r["st"] < cut]),
        row("Later 40% of the period", [r for r in base if cut is not None and r["st"] >= cut]),
        row("Signal bar 11:15 (entered at 13:15)", [r for r in base if r["hr"] == 11]),
        row("Signal bar 13:15 (entered at 15:15)", [r for r in base if r["hr"] == 13]),
        row("Signal bar 15:15 (entered next day at 9:15)", [r for r in base if r["hr"] == 15]),
    ]))
    years = sorted({r["st"].year for r in base})
    sections.append(("By year", [row(str(y), [r for r in base if r["st"].year == y]) for y in years]))
    sections.append(("By how far the stop is (risk % of the entry price)", buckets(base, "rp", [0, 1, 2, 3, 5, 1e9], ["Under 1%", "1% to 2%", "2% to 3%", "3% to 5%", "5% or more"])))
    sections.append(("By volume on the breakout bar (times its 50-bar average)", buckets(base, "vr", [0, 1.5, 2, 3, 5, 1e9], ["Under 1.5x", "1.5x to 2x", "2x to 3x", "3x to 5x", "5x or more"])))
    sections.append(("By room above (distance to the 60-bar high)", buckets(base, "sp", [8, 15, 99.9, 1e9], ["8% to 15%", "15% to 99%", "No resistance above (fresh 60-bar high)"])))
    sections.append(("By gap between the two averages", buckets(base, "sep", [0, 2, 3, 5, 1e9], ["Under 2%", "2% to 3%", "3% to 5%", "5% or more"])))
    sections.append(("By body size of the breakout candle", buckets(base, "bp", [0, 60, 70, 80, 90, 101], ["50% to 60%", "60% to 70%", "70% to 80%", "80% to 90%", "90% or more"])))
    sections.append(("By how liquid the stock is (median traded value per day, crore)", buckets(base, "val", [0, 5, 25, 100, 1e9], ["Under 5 cr", "5 to 25 cr", "25 to 100 cr", "100 cr or more"])))
    if preps_merged:
        m, _ = run_all(preps_merged, P0)
        sections.append(("Bar style: 15:15 piece merged into the 13:15 bar (dashboard 2H style)", [row("All trades", m)]))

    def todo(lst):  # settings that are already the same as the base are left out
        return [x for x in lst if not all(P0.get(k) == v for k, v in x[1].items())]

    ab = [("As set", {}),
          ("Without the daily trend check", dict(daily_on=False)),
          ("With the daily trend check", dict(daily_on=True)),
          ("Without the Nifty 500 check", dict(mkt_on=False)),
          ("Without both market checks", dict(daily_on=False, mkt_on=False)),
          ("Without the room-above check", dict(space_on=False)),
          ("Without the average-gap check", dict(sep_on=False)),
          ("With the average-gap check (1.5%)", dict(sep_on=True)),
          ("Volume: one bar only", dict(sustained=False)),
          ("Only breakout + candle + trend + volume", dict(daily_on=False, mkt_on=False, space_on=False, sep_on=False)),
          ("Only signals from the 11:15 and 13:15 bars (session filter on)", dict(session=True)),
          ("Allow the 9:15 bar too", dict(skip_first=False))]
    ab = [("As set", {})] + todo(ab[1:])
    sections.append(("What each check adds (one change at a time)", [row(n, run_all(preps_tv, {**P0, **o})[0]) for n, o in ab]))
    sw = [("Breakout lookback 10", dict(lookback=10)), ("Breakout lookback 30", dict(lookback=30)), ("Breakout lookback 40", dict(lookback=40)),
          ("Volume multiple 1.0", dict(vol_min=1.0)), ("Volume multiple 2.0", dict(vol_min=2.0)), ("Volume multiple 3.0", dict(vol_min=3.0)),
          ("Body at least 40%", dict(body=40.0)), ("Body at least 60%", dict(body=60.0)), ("Body at least 70%", dict(body=70.0)),
          ("Room above at least 5%", dict(space_pct=5.0)), ("Room above at least 12%", dict(space_pct=12.0)),
          ("Average gap at least 0.5%", dict(sep_pct=0.5)), ("Average gap at least 3%", dict(sep_pct=3.0))]
    sw = todo(sw)
    sections.append(("Settings sweep (one change at a time, everything else as set)", [row(n, run_all(preps_tv, {**P0, **o})[0]) for n, o in sw]))
    ex = [("Half at 2R, runner trails the candle low (script)", {}, dict(frac=0.5)),
          ("All out at 2R", {}, dict(frac=1.0)),
          ("All out at 1.5R", dict(rr=1.5), dict(frac=1.0)),
          ("All out at 3R", dict(rr=3.0), dict(frac=1.0)),
          ("Half at 1.5R, runner trails", dict(rr=1.5), dict(frac=0.5)),
          ("Half at 3R, runner trails", dict(rr=3.0), dict(frac=0.5)),
          ("No target, trail the candle low from the start", {}, dict(frac=0.0, trail_always=True))]
    sections.append(("Exit styles on the same entries", [row(n, run_all(preps_tv, {**P0, **o}, **k)[0]) for n, o, k in ex]))

    # stock and stop filters applied afterwards on two exit styles (an approximation: skipped trades would have freed the position)
    filt = [("No extra filter", lambda r: True), ("Stock trades 5 cr or more a day", lambda r: r["val"] >= 5),
            ("Stop under 5% away", lambda r: r["rp"] < 5), ("Both", lambda r: r["val"] >= 5 and r["rp"] < 5),
            ("Both, and volume under 4x", lambda r: r["val"] >= 5 and r["rp"] < 5 and r["vr"] < 4)]
    for nm, kw in (("script exit", dict(frac=0.5)), ("trail the candle low from the start", dict(frac=0.0, trail_always=True))):
        rr_, _ = run_all(preps_tv, P0, **kw)
        c2 = sorted(r["st"] for r in rr_)
        cut2 = c2[int(len(c2) * 0.6)] if c2 else None
        out = []
        for fn, f in filt:
            x = [r for r in rr_ if f(r)]
            out.append(row(fn, x))
            out.append(row("   later 40% only", [r for r in x if cut2 is not None and r["st"] >= cut2]))
        sections.append(("Stock and stop filters on top, " + nm, out))

    print("\n######## " + name)
    print(HEAD)
    for title, rows in sections:
        print("\n== " + title)
        for r in rows:
            print(fmt(r))
    return base, sections, skipped


# ---------------------------------------------------------------- strategy lab
def ctx_start(rs_prev):
    """First day on which the strength rank exists for most stocks; the lab only uses signals from then on."""
    ok = rs_prev.notna().sum(axis=1)
    good = ok[ok > 0.5 * ok.max()]
    return good.index[0] if len(good) else rs_prev.index[-1]


def build_ctx(hourly):
    """Strength rank of every stock and the market gauge (stocks up 4%+ in 5 days / stocks down 4%+), both as known the day before."""
    cl = {}
    for s, x in hourly.items():
        ix = x.index.tz_localize(IST) if x.index.tz is None else x.index.tz_convert(IST)
        cl[s] = pd.Series(x["close"].to_numpy(float)).groupby(np.asarray(ix.date)).last()
    panel = pd.DataFrame(cl).sort_index()
    ret = lambda k: panel / panel.shift(k) - 1
    blend = 0.5 * ret(63) + 0.5 * ret(126)
    rs = blend.rank(axis=1, pct=True) * 98 + 1
    r5 = ret(5)
    up, dn = (r5 >= 0.04).sum(axis=1), (r5 <= -0.04).sum(axis=1)
    ratio = up / dn.clip(lower=1)
    code = pd.Series(np.where(ratio >= 3.0, 3, np.where(ratio >= 1.5, 2, np.where(ratio >= 0.8, 1, 0))), index=ratio.index)
    rs = rs.shift(1)
    return rs, code.shift(1), ctx_start(rs)


def lab_masks(pp, kind):
    """Signal bars for the two entry styles, before the optional filters."""
    c, o, l = pp["c"], pp["o"], pp["l"]
    with np.errstate(all="ignore"):
        base = pp["trend"] & (pp["body"] > 0) & pp["sess"] & pp["nofirst"] & pp["after"]
        if kind == "breakout":
            base &= (c > rollmax(pp, 20)) & (pp["bodypct"] >= 50) & (pp["vr0"] >= 1.5) & (pp["vr0"] < 15)
        else:  # pullback: strong stock dips to the slow average, then a bar closes back up through the fast one
            slow = pp["slow"]
            dip = pd.Series(l).rolling(3).min().to_numpy() <= slow * 1.005
            base &= pp["slope"] & dip & (c > pp["fast"]) & (c > sh(pp["h"], 1)) & (pp["rs"] >= 80) & (pp["vr0"] >= 1.0)
        base[:WARM] = False
    return base


FILTERS = {
    "liquid": lambda pp, sb: pp["val_cr"] >= 5,
    "stop": lambda pp, sb: (pp["c"] - pd.Series(pp["l"]).rolling(sb).min().to_numpy()) / pp["c"] * 100 < 5,
    "stance": lambda pp, sb: pp["stance"] >= 1,
    "strength": lambda pp, sb: pp["rs"] >= 80,
    "decisive": lambda pp, sb: (pp["wick"] <= 10) & (pp["rngx"] >= 1.5),
    "volume": lambda pp, sb: pp["vr0"] < 4,
}
FNAME = {"liquid": "5 cr+ a day", "stop": "stop under 5%", "stance": "gauge not Stand Aside",
         "strength": "strength 80+", "decisive": "decisive bar", "volume": "volume under 4x"}
EXITS = {"hold": ("hold for days: half at 2R, rest trails", dict(frac=0.5)),
         "quick": ("quick trail from the start", dict(frac=0.0, trail_always=True))}


def run_lab(preps, kind, filters, exit_key):
    sb = 2 if kind == "breakout" else 3
    out = []
    for sym, pp in preps.items():
        m = lab_masks(pp, kind).copy()
        for f in filters:
            with np.errstate(all="ignore"):
                m &= FILTERS[f](pp, sb)
        sig = np.where(m)[0]
        if not len(sig):
            continue
        rows, _ = simulate(pp, sig, rr=2.0, stop_bars=sb, **EXITS[exit_key][1])
        for r in rows:
            t = r["t"]
            r.update(sym=sym, st=pp["ix"][t], ex=pp["ix"][r["e"]].value, hr=int(pp["ix"][t].hour), val=pp["val_cr"])
            r["R3"] = r["R"] - 0.3 / r["rp"]
        out += rows
    return out


def lab_row(label, rows, cuts):
    s = stats(rows)
    s["label"] = label
    if not rows:
        return s

    def pf(a):
        a = np.array(a)
        neg = -a[a < 0].sum()
        return round(float(a[a > 0].sum() / neg), 2) if neg > 0 else None

    s["pf_net3"] = pf([r["R3"] for r in rows])
    th = []
    for lo, hi in zip([None] + cuts, cuts + [None]):
        x = [r["Rn"] for r in rows if (lo is None or r["st"] >= lo) and (hi is None or r["st"] < hi)]
        th.append(pf(x) if len(x) >= 30 else None)
    s["thirds_net"] = th
    qi = pd.DatetimeIndex([r["st"] for r in rows]).tz_localize(None)
    q = pd.Series([r["R"] for r in rows], index=qi).groupby(qi.to_period("Q")).sum()
    s["quarters_up"] = f"{int((q > 0).sum())}/{len(q)}"
    s["pass"] = bool(s["n"] >= 400 and (s["pf_net3"] or 0) >= 1.1 and all((t or 0) >= 1.0 for t in th))
    return s


def lab(preps):
    firsts = [p["ix"][int(np.argmax(p["after"]))] for p in preps.values() if p["after"].any()]
    lastt = max(p["ix"][-1] for p in preps.values())
    start = min(firsts)
    cuts = [start + (lastt - start) * 1 / 3, start + (lastt - start) * 2 / 3]
    secs = []
    stacks = {"breakout": [[], ["liquid", "stop"], ["liquid", "stop", "stance"], ["liquid", "stop", "stance", "strength"],
                           ["liquid", "stop", "stance", "strength", "decisive"], ["liquid", "stop", "stance", "strength", "decisive", "volume"]],
              "pullback": [[], ["liquid", "stop"], ["liquid", "stop", "stance"]]}
    singles = ["liquid", "stop", "stance", "strength", "decisive", "volume"]
    for kind in ("breakout", "pullback"):
        for ex in ("hold", "quick"):
            rows = []
            for f in stacks[kind]:
                nm = "Entry only" if not f else "Entry + " + " + ".join(FNAME[x] for x in f)
                rows.append(lab_row(nm, run_lab(preps, kind, f, ex), cuts))
            if kind == "breakout":
                for f in singles:
                    rows.append(lab_row("Entry + just " + FNAME[f], run_lab(preps, kind, [f], ex), cuts))
            secs.append((f"{kind.capitalize()} entry, {EXITS[ex][0]}", rows))
    print("\n######## STRATEGY LAB: signals from", str(start)[:10], "to", str(lastt)[:10], "| thirds split at", [str(c)[:10] for c in cuts])
    print(f"{'':<76} {'n':>5} {'win%':>5} {'avgR':>6} {'PF':>5} {'net2':>5} {'net3':>5} {'1st':>5} {'2nd':>5} {'3rd':>5} {'qtrs+':>6} {'dd':>6} pass")
    for title, rows in secs:
        print("\n== " + title)
        for r in rows:
            if not r.get("n"):
                print(f"{r['label'][:76]:<76}     0")
                continue
            g = lambda v: "-" if v is None else f"{v:.2f}"
            t3 = r["thirds_net"]
            print(f"{r['label'][:76]:<76} {r['n']:>5} {r['win']:>5.1f} {r['avg']:>6.3f} {g(r['pf']):>5} {g(r['pf_net']):>5} {g(r['pf_net3']):>5} "
                  f"{g(t3[0]):>5} {g(t3[1]):>5} {g(t3[2]):>5} {r['quarters_up']:>6} {r['dd']:>6.1f} {'PASS' if r['pass'] else '-'}")
    return dict(start=str(start)[:10], end=str(lastt)[:10], cuts=[str(c)[:10] for c in cuts],
                notes=["net2 / net3 = profit factor after 0.2% / 0.3% costs; 1st / 2nd / 3rd = profit factor after 0.2% costs in each third of the period.",
                       "PASS needs 400+ trades, profit factor 1.10+ after 0.3% costs, and 1.0+ after 0.2% costs in every third.",
                       "Strength rank here is a 3 to 6 month blend (only two years of data); the dashboard uses a one-year blend."],
                sections=[dict(title=t, rows=r) for t, r in secs])



# ---------------------------------------------------------------- reconcile with TradingView
# Signal bars (start time, IST) where a TradingView trade list and this test disagreed, plus two where they agreed.
RECON = {"SANSERA": [("2025-09-17 15:15", "both"), ("2025-11-26 13:15", "TradingView only"), ("2026-01-01 15:15", "both"),
                     ("2026-04-22 11:15", "this test only"), ("2026-06-24 11:15", "this test only"), ("2026-11-30 11:15", "TradingView only")]}


# 2-hour bar volume and volume ratio read off the TradingView chart (SANSERA, labels added to the script), to check the repaired data against
TV_KNOWN = {"2026-11-27 09:15": (42720, 0.81), "2026-11-27 15:15": (7429, 0.17), "2026-11-30 09:15": (90307, 2.11), "2026-11-30 11:15": (124739, 2.79),
            "2026-11-30 13:15": (125234, 2.77), "2026-11-30 15:15": (30238, 0.69), "2026-06-24 09:15": (117378, 1.45), "2026-06-24 11:15": (142772, 1.71),
            "2026-06-24 13:15": (147738, 1.75), "2026-06-24 15:15": (50325, 0.60), "2026-04-22 09:15": (417573, 6.09), "2026-04-22 11:15": (137388, 1.93),
            "2026-04-22 13:15": (177650, 2.41), "2026-04-22 15:15": (46274, 0.63), "2026-04-21 15:15": (11898, 0.19)}


def recon(hourly, idx, P):
    """For each listed bar: the 2-hour bar, every number the rules look at, which rule fails, and Yahoo's raw hourly bars that day."""
    out = {}
    if idx is None:
        return out
    ic = to_2h(idx, False)["close"].to_numpy(float)
    iser = pd.Series(ic, index=to_2h(idx, False).index)
    iema = pd.Series(ema(ic, 21), index=iser.index)
    mk = market_gate(idx, False)
    for sym, bars in RECON.items():
        if sym not in hourly:
            out[sym] = dict(error="no hourly data for " + sym)
            continue
        pp = prep(hourly[sym], mk, False)
        if pp is None:
            out[sym] = dict(error="too little data")
            continue
        sig = set(signal_index(pp, P).tolist())
        hx = hourly[sym].copy()
        hx.index = hx.index.tz_localize(IST) if hx.index.tz is None else hx.index.tz_convert(IST)
        res = []
        for ts, who in bars:
            t0 = pd.Timestamp(ts, tz=IST)
            where = np.where(pp["ix"] == t0)[0]
            if not len(where):
                res.append(dict(bar=ts, who=who, error="bar not found in Yahoo data"))
                continue
            t = int(where[0])
            with np.errstate(all="ignore"):
                hh, rm = rollmax(pp, P["lookback"])[t], rollmax(pp, P["space_lb"])[t]
                vm = P["vol_min"]
                checks = {
                    "trend (fast above slow, slow rising)": bool(pp["trend"][t]),
                    "close above prior 20-bar high": bool(pp["c"][t] > hh),
                    "bullish, body at least %g%%" % P["body"]: bool(pp["body"][t] > 0 and pp["bodypct"][t] >= P["body"]),
                    "sustained volume (2 of last 3 bars)": bool(int(pp["vr0"][t] > vm) + int(pp["vr1"][t] > vm) + int(pp["vr2"][t] > vm * 0.8) >= 2),
                    "room above (fresh 60-bar high or 8%+ clear)": bool((((rm - pp["c"][t]) / pp["c"][t] * 100) if rm > pp["c"][t] else 100.0) >= P["space_pct"]),
                    "Nifty 500 above its 21 EMA": bool(pp["market"][t]),
                    "bar is not the 9:15 opener": bool(pp["nofirst"][t]),
                }
            day = hx[np.asarray(hx.index.date) == t0.date()]
            raw = [[i.strftime("%H:%M"), round(float(r.open), 2), round(float(r.high), 2), round(float(r.low), 2), round(float(r.close), 2), int(r.volume)] for i, r in day.iterrows()]
            res.append(dict(
                bar=ts, who=who, this_test_signal=t in sig, fails=[k for k, v in checks.items() if not v], checks=checks,
                bar2h=dict(o=round(pp["o"][t], 2), h=round(pp["h"][t], 2), l=round(pp["l"][t], 2), c=round(pp["c"][t], 2), vol=int(pp["v"][t])),
                values=dict(fast=round(float(pp["fast"][t]), 2), slow=round(float(pp["slow"][t]), 2), prior20_high=round(float(hh), 2), prior60_high=round(float(rm), 2),
                            body_pct=round(float(pp["bodypct"][t]), 1), vol_x_this=round(float(pp["vr0"][t]), 2), vol_x_prev=round(float(pp["vr1"][t]), 2),
                            vol_x_prev2=round(float(pp["vr2"][t]), 2), vol_avg50=int(pp["v"][t] / pp["vr0"][t]) if pp["vr0"][t] else None),
                nifty500=dict(close=round(float(iser.get(t0, np.nan)), 1), ema21=round(float(iema.get(t0, np.nan)), 1)),
                yahoo_hourly=raw))
        cmp_ = []
        for ts, (tv_vol, tv_x) in TV_KNOWN.items():
            w = np.where(pp["ix"] == pd.Timestamp(ts, tz=IST))[0]
            if sym == "SANSERA" and len(w):
                t = int(w[0])
                cmp_.append(dict(bar=ts, tv_vol=tv_vol, tv_x=tv_x, our_vol=int(pp["v"][t]), our_x=round(float(pp["vr0"][t]), 2)))
        print("\n######## SANSERA volume: TradingView vs repaired Yahoo data (2-hour bars)")
        print(f"{'bar':<18} {'TV vol':>9} {'our vol':>9} {'TV x':>6} {'our x':>6}")
        for r_ in cmp_:
            print(f"{r_['bar']:<18} {r_['tv_vol']:>9} {r_['our_vol']:>9} {r_['tv_x']:>6} {r_['our_x']:>6}")
        res.append(dict(volume_vs_tradingview=cmp_))
        out[sym] = res
        print("\n######## RECONCILE", sym, "(your settings)")
        for r in res:
            if "volume_vs_tradingview" in r:
                continue
            if "error" in r:
                print(r["bar"], r["error"])
                continue
            print(f"{r['bar']}  TradingView-vs-test: {r['who']:<17} test signal: {r['this_test_signal']}  fails: {r['fails'] or 'nothing'}")
            print("    2H bar", r["bar2h"], "| values", r["values"], "| Nifty500", r["nifty500"])
    return out



# ---------------------------------------------------------------- opening-hour volume repair
def fetch_daily_volume(syms, days=725):
    """Total traded volume per day from Yahoo's daily bars (these are complete even when the 9:15 hourly bar is not)."""
    import yfinance as yf
    now = pd.Timestamp.now(tz=IST)
    end = now.normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=days)
    out = {}
    for i in range(0, len(syms), 40):
        part = syms[i:i + 40]
        d = None
        for _ in range(2):
            try:
                d = yf.download([x + ".NS" for x in part], start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                                interval="1d", auto_adjust=False, group_by="ticker", progress=False, threads=True)
                break
            except Exception:
                time.sleep(3)
        if d is None:
            continue
        for sym in part:
            try:
                v = d[sym + ".NS"]["Volume"].dropna()
                v.index = [pd.Timestamp(t).date() for t in v.index]
                if len(v):
                    out[sym] = v.astype(float)
            except Exception:
                pass
        if (i // 40) % 10 == 0:
            print("daily volume:", len(out), "stocks so far,", min(i + 40, len(syms)), "of", len(syms), "asked", flush=True)
        time.sleep(0.3)
    return out


def fix_open_volume(x, dv):
    """Yahoo often returns 0 volume for the 9:15 hourly bar. The day's real total minus the other hourly bars gives it back.
    Only bars showing exactly 0 are touched. Returns the repaired frame, how many bars were repaired, and the 9:15 bars seen per month."""
    ix = x.index.tz_localize(IST) if x.index.tz is None else x.index.tz_convert(IST)
    day = np.asarray(ix.date)
    v = x["volume"].to_numpy(float).copy()
    first = np.asarray(ix.hour) == 9
    others = pd.Series(v).groupby(day).transform("sum").to_numpy()
    tot = pd.Series(day).map(dv).to_numpy(float) if dv is not None else np.full(len(v), np.nan)
    need = first & (v == 0) & np.isfinite(tot) & (tot > others)
    v[need] = (tot - others)[need]
    months = pd.Series(np.asarray([f"{d.year}-{d.month:02d}" for d in day]))
    seen = {}
    for m, z in zip(months[first], (x["volume"].to_numpy(float) == 0)[first]):
        a = seen.setdefault(m, [0, 0])
        a[0] += int(z)
        a[1] += 1
    y = x.copy()
    y["volume"] = v
    return y, int(need.sum()), seen



# ---------------------------------------------------------------- data
def fetch_hourly(syms, days=725):
    import yfinance as yf
    now = pd.Timestamp.now(tz=IST)
    end = now.normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=days)
    out = {}
    for i in range(0, len(syms), 40):
        part = syms[i:i + 40]
        d = None
        for _ in range(2):
            try:
                d = yf.download([s + ".NS" for s in part], start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                                interval="60m", auto_adjust=False, group_by="ticker", progress=False, threads=True)
                break
            except Exception:
                time.sleep(3)
        if d is None:
            continue
        for s in part:
            try:
                x = d[s + ".NS"].dropna(subset=["Close"])
                x.columns = [str(c).lower() for c in x.columns]
                x = x[["open", "high", "low", "close", "volume"]]
                if len(x) > 400:
                    out[s] = drop_today(x, now)
            except Exception:
                pass
        if (i // 40) % 5 == 0:
            print("hourly data:", len(out), "stocks so far,", min(i + 40, len(syms)), "of", len(syms), "asked", flush=True)
        time.sleep(0.5)
    return out


def drop_today(x, now):
    """Today's bars are dropped while the market is still open, so no half-finished bar is used."""
    ix = x.index.tz_localize(IST) if x.index.tz is None else x.index.tz_convert(IST)
    if now.hour < 16:
        x = x[np.asarray(ix.date) != now.date()]
    return x


def fetch_index():
    import yfinance as yf
    now = pd.Timestamp.now(tz=IST)
    end = now.normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=725)
    for tk in ("^CRSLDX", "^NSEI"):
        try:
            d = yf.download(tk, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), interval="60m",
                            auto_adjust=False, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d.dropna(subset=["Close"])
            d.columns = [str(c).lower() for c in d.columns]
            d = d[["open", "high", "low", "close", "volume"]]
            if len(d) > 800:
                print("market index used:", tk, len(d), "hourly bars")
                return tk, drop_today(d, now)
        except Exception as e:
            print("index", tk, "failed:", e)
    return None, None


def load_dhan(folder):
    """Hourly bars and the index from the files written by dhan_fetch.py (about 5 years)."""
    d = pd.read_parquet(pathlib.Path(folder) / "dhan_60m.parquet")
    hourly = {s: g.drop(columns="sym").astype(float) for s, g in d.groupby("sym")}
    idx, tk = None, None
    f = pathlib.Path(folder) / "dhan_index.parquet"
    if f.exists():
        i = pd.read_parquet(f).set_index("ts")
        if len(i) > 800:
            idx, tk = i[["open", "high", "low", "close", "volume"]].astype(float), "Dhan Nifty 500"
    return hourly, idx, tk


def main():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import run
    dhan = os.environ.get("DHAN_DATA")
    sfx = "_dhan" if dhan else ""
    zero_by_month, fixed_bars = {}, 0
    if dhan:
        hourly, idx, tk = load_dhan(dhan)
        syms = list(hourly)
        z = n_ = 0
        for x in hourly.values():
            f = x[(x.index.hour == 9) & (x.index.minute == 15)]
            z += int((f["volume"] <= 0).sum())
            n_ += len(f)
        print("Dhan data:", len(hourly), "stocks; share of 9:15 hourly bars with no volume:", round(z / max(n_, 1), 3))
        mk_tv = market_gate(idx, False) if idx is not None else None
        mk_mg = market_gate(idx, True) if idx is not None else None
        if idx is None:
            print("WARNING: no index data, the Nifty 500 check is switched off")
        reconres = dict(skipped="Dhan data")
    else:
        syms = run.universe("all")
        hourly = fetch_hourly(syms)
        dvol = fetch_daily_volume(list(hourly))
        zero_by_month, fixed_bars, n_first = {}, 0, 0
        for sy in list(hourly):
            try:
                hourly[sy], nf, seen = fix_open_volume(hourly[sy], dvol.get(sy))
                fixed_bars += nf
                for m, (z, n_) in seen.items():
                    a = zero_by_month.setdefault(m, [0, 0])
                    a[0] += z
                    a[1] += n_
            except Exception as e:
                print("volume repair skipped for", sy, e)
        print("opening-hour volume repaired on", fixed_bars, "bars; share of 9:15 hourly bars with 0 volume by month (before repair):")
        for m in sorted(zero_by_month):
            z, n_ = zero_by_month[m]
            print(" ", m, f"{z}/{n_} = {z / max(n_, 1) * 100:.0f}%")
        tk, idx = fetch_index()
        mk_tv = market_gate(idx, False) if idx is not None else None
        mk_mg = market_gate(idx, True) if idx is not None else None
        if idx is None:
            print("WARNING: no index data, the Nifty 500 check is switched off")
        try:
            reconres = recon(hourly, idx, P_USER)
        except Exception as e:
            import traceback
            traceback.print_exc()
            reconres = dict(error=str(e))

    ctx = build_ctx(hourly)
    preps_tv, preps_mg = {}, {}
    for s, x in hourly.items():
        try:
            a = prep(x, mk_tv, False, ctx, s)
            if a is not None:
                preps_tv[s] = a
            b = prep(x, mk_mg, True)
            if b is not None:
                preps_mg[s] = b
        except Exception as e:
            print("skip", s, e)
    first = min(p["ix"][0] for p in preps_tv.values()) if preps_tv else None
    last = max(p["ix"][-1] for p in preps_tv.values()) if preps_tv else None
    meta = dict(stocks=len(preps_tv), asked=len(syms), first=str(first)[:10], last=str(last)[:10], index=tk, cost_pct=COST,
                open_volume_repaired=fixed_bars, open_hour_zero_share_by_month={m: round(z / max(n_, 1), 3) for m, (z, n_) in sorted(zero_by_month.items())})
    print("data:", meta)
    base, sections, skipped = report(preps_tv, preps_mg, P0, "Script defaults")
    ubase, usections, uskipped = report(preps_tv, preps_mg, P_USER, "Your TradingView settings (volume 2x, body 70%, no gap check, no daily check, no session filter)")
    try:
        labres = lab(preps_tv)
    except Exception as e:
        import traceback
        traceback.print_exc()
        labres = dict(error=str(e))
    OUT.mkdir(parents=True, exist_ok=True)
    gen = dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes")
    (OUT / f"swing2h_bt{sfx}.json").write_text(json.dumps(dict(
        generated=gen, meta=meta, settings=P0, skipped_open_below_stop=skipped,
        notes=["Entry at the next bar's open; stop and target are set from the signal bar's close.",
               "If a bar touches both the stop and the target, the stop counts first.",
               f"'net' columns subtract {COST}% of the trade value for costs and slippage.",
               "avgR / PF are per trade, in units of the risk taken. 2R% = share of trades whose first half reached the target."],
        sections=[dict(title=t, rows=r) for t, r in sections],
        lab=labres, recon=reconres, user=dict(settings=P_USER, skipped_open_below_stop=uskipped, sections=[dict(title=t, rows=r) for t, r in usections])), default=str))
    cols = ["sym", "signal", "entry", "stop", "target", "R", "hit", "bars", "open", "risk_pct", "vol_x", "room_pct", "avg_gap", "body_pct", "value_cr", "exit"]
    (OUT / f"swing2h_trades{sfx}.json").write_text(json.dumps(dict(generated=gen, cols=cols, rows=jsonable(sorted(base, key=lambda r: r["st"])),
                                                       user_rows=jsonable(sorted(ubase, key=lambda r: r["st"])))))
    print("saved", len(base), "trades;", len(ubase), "trades with your settings")
    if dhan:
        try:
            import swing_live
            swing_live.dhan_summary()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("Dhan summary skipped:", e)


if __name__ == "__main__":
    main()
