"""Swing 2H test: replays the Swing Master (2-hour breakout) rules on about two years of hourly data.

Stand-alone: nothing else in the dashboard reads or depends on this file.
Run by the "Swing 2H test" workflow; results go to docs/data/swing2h_bt.json and swing2h_trades.json.
Educational use only. Past results do not promise future results.
"""
import json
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


def prep(x, mk, merge_last):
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
        pp = dict(ix=ix, o=o, h=h, l=l, c=c, v=v, daily=daily, market=market,
                  sess=(minute >= 555) & (minute < 840), nofirst=minute != 555,
                  trend=(fast > slow) & (slow > sh(slow, 1)), sep=np.where(slow > 0, (fast - slow) / slow * 100, 0.0),
                  vr0=v / va, vr1=sh(v, 1) / va, vr2=sh(v, 2) / va, body=body, bodypct=bodypct, cache={})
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
def simulate(pp, sig, rr=2.0, frac=0.5, trail_always=False):
    """One stock, one position at a time. Entry at the next bar's open; stop = lower of the signal bar's low and the one before;
    target = signal close + rr x risk. `frac` of the position leaves at the target and the rest trails the candle low
    (from the bar that touched the target, or from the start if trail_always). If one bar touches both stop and target, the stop counts first."""
    o, h, l, c = pp["o"], pp["h"], pp["l"], pp["c"]
    n = len(c)
    rows, free, skipped = [], -1, 0
    for t in sig:
        if t < free or t + 1 >= n or t < 1:
            continue
        k = t + 1
        entry = o[k]
        sl0 = min(l[t], l[t - 1])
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


def main():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import run
    syms = run.universe("all")
    hourly = fetch_hourly(syms)
    tk, idx = fetch_index()
    mk_tv = market_gate(idx, False) if idx is not None else None
    mk_mg = market_gate(idx, True) if idx is not None else None
    if idx is None:
        print("WARNING: no index data, the Nifty 500 check is switched off")
    preps_tv, preps_mg = {}, {}
    for s, x in hourly.items():
        try:
            a = prep(x, mk_tv, False)
            if a is not None:
                preps_tv[s] = a
            b = prep(x, mk_mg, True)
            if b is not None:
                preps_mg[s] = b
        except Exception as e:
            print("skip", s, e)
    first = min(p["ix"][0] for p in preps_tv.values()) if preps_tv else None
    last = max(p["ix"][-1] for p in preps_tv.values()) if preps_tv else None
    meta = dict(stocks=len(preps_tv), asked=len(syms), first=str(first)[:10], last=str(last)[:10], index=tk, cost_pct=COST)
    print("data:", meta)
    base, sections, skipped = report(preps_tv, preps_mg, P0, "Script defaults")
    ubase, usections, uskipped = report(preps_tv, preps_mg, P_USER, "Your TradingView settings (volume 2x, body 70%, no gap check, no daily check, no session filter)")
    OUT.mkdir(parents=True, exist_ok=True)
    gen = dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes")
    (OUT / "swing2h_bt.json").write_text(json.dumps(dict(
        generated=gen, meta=meta, settings=P0, skipped_open_below_stop=skipped,
        notes=["Entry at the next bar's open; stop and target are set from the signal bar's close.",
               "If a bar touches both the stop and the target, the stop counts first.",
               f"'net' columns subtract {COST}% of the trade value for costs and slippage.",
               "avgR / PF are per trade, in units of the risk taken. 2R% = share of trades whose first half reached the target."],
        sections=[dict(title=t, rows=r) for t, r in sections],
        user=dict(settings=P_USER, skipped_open_below_stop=uskipped, sections=[dict(title=t, rows=r) for t, r in usections])), default=str))
    cols = ["sym", "signal", "entry", "stop", "target", "R", "hit", "bars", "open", "risk_pct", "vol_x", "room_pct", "avg_gap", "body_pct", "value_cr", "exit"]
    (OUT / "swing2h_trades.json").write_text(json.dumps(dict(generated=gen, cols=cols, rows=jsonable(sorted(base, key=lambda r: r["st"])),
                                                       user_rows=jsonable(sorted(ubase, key=lambda r: r["st"])))))
    print("saved", len(base), "trades;", len(ubase), "trades with your settings")


if __name__ == "__main__":
    main()
