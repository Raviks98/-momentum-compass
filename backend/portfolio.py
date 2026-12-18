"""Paper portfolio: ₹2,00,000 in 10 slots of ₹20,000.

Every day the best A-Grade setups fill any free slot. A signal seen after the close is bought at the NEXT day's open.
Each position leaves at its stop, at a 2R target, or after a time limit. One file for both uses:
  replay(trades, frames)  - the rules run over the whole past replay (Results Lab, Portfolio)
  live_update(...)        - the same rules run on every real scan, state kept in docs/data/portfolio.json
Costs, taxes and slippage are not included."""
import datetime as dt
import json
import math

import numpy as np
import pandas as pd

CAP, SLOTS, PER, RR = 200000, 10, 20000, 2.0
MAXB = {"1d": 60, "1w": 130}   # time limit in daily bars (26 weeks for a weekly setup)
WICK = 5.0
GOOD = ("Full Size", "Reduced")


def agrade_daily(stance, risk, ext, wick):
    """Daily A-Grade rule: not Stand Aside, and either a wide stop with a clear close above the trigger, or a close at the high."""
    if stance == "Stand Aside":
        return False
    return bool((risk is not None and risk >= 8 and ext is not None and ext >= 1) or (wick is not None and wick <= WICK))


def agrade_weekly(stance, vol_x):
    return bool(stance in GOOD and vol_x is not None and vol_x >= 1.5)


def step(p, o, h, l, c, entry_day=False):
    """Apply one finished daily bar to an open position. Returns (price, reason) when it leaves, else None.
    If a bar reaches both stop and target the stop is counted first."""
    if not entry_day and o <= p["stop"]:
        return o, "stop"
    if l <= p["stop"]:
        return p["stop"], "stop"
    if not entry_day and o >= p["target"]:
        return o, "target"
    if h >= p["target"]:
        return p["target"], "target"
    p["bars"] += 1
    if p["bars"] >= p["max"]:
        return c, "time"
    return None


def _close(p, price, reason, day):
    pnl = p["qty"] * (price - p["entry"])
    risk = p["entry"] - p["stop"]
    return dict(symbol=p["symbol"], group=p.get("group", ""), tf=p["tf"], signal=p["signal"], entry_date=p["entry_date"],
                entry=round(p["entry"], 2), qty=p["qty"], stop=round(p["stop"], 2), target=round(p["target"], 2),
                exit_date=day, exit=round(float(price), 2), reason=reason, pnl=round(float(pnl), 2),
                pct=round((price / p["entry"] - 1) * 100, 2), r=round((price - p["entry"]) / risk, 2) if risk > 0 else None,
                days=(pd.Timestamp(day) - pd.Timestamp(p["entry_date"])).days)


def _open(sig, o, day):
    """Turn a pending signal into a position at the open price, or None when the setup is already broken."""
    if o is None or not np.isfinite(o) or o <= sig["stop"]:
        return None
    qty = int(PER // o)
    if qty < 1:
        return None
    risk = o - sig["stop"]
    return dict(symbol=sig["symbol"], group=sig.get("group", ""), tf=sig["tf"], signal=sig["signal"], entry_date=day,
                entry=float(o), qty=qty, stop=float(sig["stop"]), target=float(o + RR * risk), max=MAXB[sig["tf"]], bars=0,
                last=float(o), rs=sig.get("rs"), risk=sig.get("risk"))


def metrics(closed, eq, cap=CAP):
    """Win rate, profit factor, return on capital and drawdown from closed trades and the equity curve."""
    n = len(closed)
    pn = np.array([c["pnl"] for c in closed], float)
    wins = int((pn > 0).sum())
    gw, gl = float(pn[pn > 0].sum()) if n else 0.0, float(-pn[pn < 0].sum()) if n else 0.0
    out = dict(trades=n, wins=wins, win_rate=round(wins / n * 100, 1) if n else None,
               pf=round(gw / gl, 2) if gl > 0 else None, realized=round(float(pn.sum()), 0) if n else 0.0,
               avg_win=round(float(pn[pn > 0].mean()), 0) if wins else None,
               avg_loss=round(float(pn[pn < 0].mean()), 0) if (pn < 0).any() else None,
               best=round(float(pn.max()), 0) if n else None, worst=round(float(pn.min()), 0) if n else None,
               target_hits=sum(1 for c in closed if c["reason"] == "target"),
               stops=sum(1 for c in closed if c["reason"] == "stop"), time_exits=sum(1 for c in closed if c["reason"] == "time"),
               avg_days=round(float(np.mean([c["days"] for c in closed])), 0) if n else None)
    if len(eq) > 1:
        v = np.array([e[1] for e in eq], float)
        peak = np.maximum.accumulate(v)
        dd = peak - v
        k = int(dd.argmax())
        out["max_dd"] = round(float(dd[k]), 0)
        out["max_dd_pct"] = round(float(dd[k] / peak[k] * 100), 1)
    return out


def _arrays(frames, syms):
    arr = {}
    for s in syms:
        d = frames.get(s)
        if d is None or not len(d):
            continue
        ix = pd.DatetimeIndex(d.index)
        if ix.tz is not None:
            ix = ix.tz_localize(None)
        arr[s] = (ix.normalize().values.astype("datetime64[D]"), d.open.to_numpy(float), d.high.to_numpy(float),
                  d.low.to_numpy(float), d.close.to_numpy(float))
    return arr


def _at(a, X):
    k = int(np.searchsorted(a[0], X))
    return k if k < len(a[0]) and a[0][k] == X else None


def replay(t, frames, gm=None):
    """Run the portfolio over every past A-Grade signal in the Results Lab trade table."""
    gm = gm or {}
    if t is None or not len(t):
        return None
    d1 = t[(t.tf == "1d") & (t.stance != "Stand Aside") &
           (((t.risk >= 8) & (t.ext >= 1)) | (t.wick <= WICK))]
    w1 = t[(t.tf == "1w") & t.stance.isin(GOOD) & (t.vol_x >= 1.5)]
    sig = pd.concat([d1, w1])
    syms = sorted(set(sig.symbol))
    arr = _arrays(frames, syms)
    sig = sig[sig.symbol.isin(arr)]
    if not len(sig):
        return None
    cal = np.unique(np.concatenate([a[0] for a in arr.values()]))
    cal = cal[cal >= np.datetime64(sig.date.min().date())]
    by = {}
    for r in sig.itertuples():
        day = np.datetime64(r.date.date())
        xi = int(np.searchsorted(cal, day, side="right") - 1) if r.tf == "1w" else int(np.searchsorted(cal, day))
        if xi < 0 or xi >= len(cal):
            continue
        by.setdefault(xi, []).append(dict(
            symbol=r.symbol, tf=r.tf, signal=str(cal[xi]), stop=float(r.stop), group=gm.get(r.symbol, "Unclassified"),
            rs=None if pd.isna(r.rs) else round(float(r.rs), 0), risk=round(float(r.risk), 1),
            pressure=int(r.pressure) if not pd.isna(r.pressure) else 0))
    open_, pending, closed, eq, used = [], [], [], [], []
    realized, skipped = 0.0, 0
    for xi, X in enumerate(cal):
        for s in pending:
            a = arr[s["symbol"]]
            k = _at(a, X)
            p = _open(s, a[1][k], str(X)) if k is not None else None
            if p:
                open_.append(p)
            else:
                skipped += 1
        pending = []
        keep = []
        for p in open_:
            a = arr[p["symbol"]]
            k = _at(a, X)
            if k is None:
                keep.append(p)
                continue
            res = step(p, a[1][k], a[2][k], a[3][k], a[4][k], entry_day=(p["entry_date"] == str(X)))
            if res:
                c = _close(p, res[0], res[1], str(X))
                closed.append(c)
                realized += c["pnl"]
            else:
                p["last"] = float(a[4][k])
                keep.append(p)
        open_ = keep
        eq.append((str(X), round(CAP + realized + sum(p["qty"] * (p["last"] - p["entry"]) for p in open_), 0)))
        used.append(len(open_))
        held = {p["symbol"] for p in open_}
        cand = sorted((c for c in by.get(xi, []) if c["symbol"] not in held), key=lambda c: (-c["pressure"], -(c["rs"] or 0)))
        seen, pick = set(), []
        for c in cand:
            if c["symbol"] in seen:
                continue
            seen.add(c["symbol"])
            pick.append(c)
        pending = pick[:max(0, SLOTS - len(open_))]
    if not closed:
        return None
    m = metrics(closed, eq)
    first, last = pd.Timestamp(closed[0]["entry_date"]), pd.Timestamp(eq[-1][0])
    yrs = max((last - first).days / 365.25, 0.1)
    m.update(start=closed[0]["entry_date"], end=eq[-1][0], years=round(yrs, 1), final_equity=eq[-1][1],
             total_pnl=round(eq[-1][1] - CAP, 0), ret_pct=round((eq[-1][1] / CAP - 1) * 100, 1),
             per_year_pct=round((eq[-1][1] / CAP - 1) * 100 / yrs, 1), open_at_end=len(open_),
             slots_used=round(float(np.mean(used)), 1), skipped=skipped, signals=int(sum(len(v) for v in by.values())))
    ys = {}
    for c in closed:
        y = c["exit_date"][:4]
        ys.setdefault(y, []).append(c["pnl"])
    by_year = [dict(year=y, trades=len(v), win=round(sum(1 for x in v if x > 0) / len(v) * 100, 1), pnl=round(sum(v), 0),
                    ret=round(sum(v) / CAP * 100, 1)) for y, v in sorted(ys.items())]
    step_ = max(1, len(eq) // 600)
    curve = [list(e) for e in eq[::step_]]
    if curve[-1][0] != eq[-1][0]:
        curve.append(list(eq[-1]))
    closed.sort(key=lambda c: c["exit_date"], reverse=True)
    return dict(summary=m, by_year=by_year, curve=curve, trades=closed,
                open=[{k: p[k] for k in ("symbol", "tf", "entry_date", "entry", "qty", "stop", "target", "last", "group")} for p in open_])


# ---------------------------------------------------------------- live portfolio

def _blank(day):
    return dict(capital=CAP, slots=SLOTS, per=PER, started=day, last_date=None, positions=[], pending=[], closed=[], equity=[],
                log=[])


def load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def summarise(st):
    pos = st["positions"]
    inv = sum(p["qty"] * p["entry"] for p in pos)
    unreal = sum(p["qty"] * (p["last"] - p["entry"]) for p in pos)
    m = metrics(st["closed"], [(e["d"], e["eq"]) for e in st["equity"]])
    real = m["realized"]
    m.update(invested=round(inv, 0), cash=round(CAP + real - inv, 0), unrealized=round(unreal, 0),
             total_pnl=round(real + unreal, 0), ret_pct=round((real + unreal) / CAP * 100, 2), open_n=len(pos),
             pending_n=len(st["pending"]), free=max(0, SLOTS - len(pos) - len(st["pending"])), equity_now=round(CAP + real + unreal, 0))
    return m


def _log(st, day, kind, text):
    st["log"].insert(0, dict(d=day, k=kind, t=text))
    del st["log"][80:]


def live_update(path, setups, frames, stance, fin, now):
    """Move the real paper portfolio forward one finished day, using the latest scan."""
    arr = _arrays(frames, list(frames))
    last = max(a[0][-1] for a in arr.values())
    dfin = last if fin else None
    st = load(path)
    day_s = str(last)
    if st is None:
        st = _blank(day_s)
    ref = max(arr.values(), key=lambda a: len(a[0]))[0]
    if dfin is not None:
        lastd = np.datetime64(st["last_date"]) if st["last_date"] else None
        days = [d for d in ref if d <= dfin and (lastd is None or d > lastd)] if lastd is not None else [dfin]
        for X in days:
            pend = []
            for s in st["pending"]:
                a = arr.get(s["symbol"])
                k = _at(a, X) if a is not None else None
                p = _open(s, a[1][k], str(X)) if k is not None else None
                if p:
                    st["positions"].append(p)
                    _log(st, str(X), "buy", f"Bought {p['symbol']} at open, {p['qty']} shares at ₹{p['entry']:,.2f}")
                elif k is not None:
                    _log(st, str(X), "skip", f"Skipped {s['symbol']}: the open was at or below the stop")
                else:
                    pend.append(s)
            st["pending"] = pend
            keep = []
            for p in st["positions"]:
                a = arr.get(p["symbol"])
                k = _at(a, X) if a is not None else None
                if k is None:
                    keep.append(p)
                    continue
                res = step(p, a[1][k], a[2][k], a[3][k], a[4][k], entry_day=(p["entry_date"] == str(X)))
                if res:
                    c = _close(p, res[0], res[1], str(X))
                    st["closed"].append(c)
                    why = {"stop": "stopped out", "target": "hit the 2R target", "time": "time exit"}[res[1]]
                    _log(st, str(X), "sell", f"{c['symbol']} {why} at ₹{c['exit']:,.2f}, {'+' if c['pnl'] >= 0 else '-'}₹{abs(c['pnl']):,.0f}")
                else:
                    p["last"] = float(a[4][k])
                    keep.append(p)
            st["positions"] = keep
            st["last_date"] = str(X)
        # new signals from the latest finished day
        if dfin == last:
            cand = []
            for r in setups.get("1d", {}).get("triggers", []):
                ext = (r["close"] / r["trigger"] - 1) * 100 if r.get("trigger") else None
                if agrade_daily(stance, r.get("risk"), ext, r.get("wick")):
                    cand.append(dict(r, _tf="1d"))
            if pd.Timestamp(str(dfin)).weekday() == 4:
                for r in setups.get("1w", {}).get("triggers", []):
                    if agrade_weekly(stance, r.get("vol_x")):
                        cand.append(dict(r, _tf="1w"))
            held = {p["symbol"] for p in st["positions"]} | {p["symbol"] for p in st["pending"]}
            cand.sort(key=lambda r: (-(r.get("pressure") or 0), -(r.get("rs") or 0)))
            free = SLOTS - len(st["positions"]) - len(st["pending"])
            for r in cand:
                if free <= 0:
                    break
                if r["symbol"] in held:
                    continue
                held.add(r["symbol"])
                free -= 1
                st["pending"].append(dict(symbol=r["symbol"], tf=r["_tf"], signal=str(dfin), stop=float(r["stop"]),
                                          group=r.get("group", ""), rs=r.get("rs"), risk=r.get("risk"),
                                          close=r.get("close"), pressure=r.get("pressure") or 0))
                _log(st, str(dfin), "signal", f"A-Grade setup: {r['symbol']} ({'Weekly' if r['_tf'] == '1w' else 'Daily'}), buy at tomorrow's open")
            if st["equity"] and st["equity"][-1]["d"] == str(dfin):
                st["equity"].pop()
    # a signal bought at today's open is only recorded once today's bar is finished; meanwhile show where it opened and trades now
    for s in st["pending"]:
        for k in ("live_open", "live", "live_day"):
            s.pop(k, None)
        a = arr.get(s["symbol"])
        if a is not None and a[0][-1] > np.datetime64(s["signal"]):
            s["live_open"], s["live"], s["live_day"] = float(a[1][-1]), float(a[4][-1]), str(a[0][-1])
    # stocks that opened above their stop today count as bought for the screen until the day is recorded
    st["today"] = []
    for s in st["pending"]:
        if s.get("live_open"):
            q = _open(s, s["live_open"], s["live_day"])
            if q:
                q["last"], q["prov"] = float(s["live"]), True
                st["today"].append(q)
    # latest prices for the open positions (a half-finished bar still shows the live price)
    for p in st["positions"]:
        a = arr.get(p["symbol"])
        if a is not None:
            p["last"] = float(a[4][-1])
    if dfin is not None:
        eqv = CAP + sum(c["pnl"] for c in st["closed"]) + sum(p["qty"] * (p["last"] - p["entry"]) for p in st["positions"])
        if not st["equity"] or st["equity"][-1]["d"] != str(dfin):
            st["equity"].append(dict(d=str(dfin), eq=round(float(eqv), 0)))
        del st["equity"][:-800]
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    st["summary"] = summarise(st)
    return st


def live_2h(path, entries, now):
    """Separate paper portfolio for Swing Master 2 hour signals: 10 slots of PER, one stock per slot.
    Each signal is bought at the signal bar close price saved in the Live record and leaves exactly as the Live record says
    (half at 2R, the rest trails the candle low). Signals that arrive while all slots are full are skipped. State in portfolio_2h.json."""
    sw = sorted((e for e in entries if e.get("sw")), key=lambda e: (e.get("ts") or 0, e.get("s", "")))
    day = now.strftime("%Y-%m-%d")
    st = load(path)
    if st is None:
        st = _blank(day)
        st["seen"] = []
        st["pending"] = []
    st.setdefault("seen", [])
    st.setdefault("pending", [])
    byid = {e["id"]: e for e in sw}
    seen = set(st["seen"])
    # 1. settle open positions from the Live record
    keep = []
    for p in st["positions"]:
        e = byid.get(p["id"])
        if e is None:
            keep.append(p)
            continue
        if e.get("o") == "skip":
            _log(st, day, "skip", f"Skipped {p['symbol']}: the next bar opened at or below the stop")
            continue
        if e.get("o") != "open" and e.get("r") is not None:
            risk = p["entry"] - p["stop"]
            r = float(e["r"])
            price = p["entry"] + r * risk
            pnl = p["qty"] * r * risk
            why = {"target": "target", "stop": "stop"}.get(e["o"], "time")
            st["closed"].append(dict(symbol=p["symbol"], group=p.get("group", ""), tf="2h", signal=p["signal"], entry_date=p["entry_date"],
                                     entry=round(p["entry"], 2), qty=p["qty"], stop=round(p["stop"], 2), target=round(p["target"], 2),
                                     exit_date=day, exit=round(float(price), 2), reason=why, pnl=round(float(pnl), 2),
                                     pct=round(r * risk / p["entry"] * 100, 2), r=round(r, 2),
                                     days=(pd.Timestamp(day) - pd.Timestamp(p["entry_date"])).days, src=e.get("src")))
            word = {"target": "reached 2R and finished", "stop": "stopped out"}.get(e["o"], "ended on time")
            _log(st, day, "sell", f"{p['symbol']} {word}, {'+' if pnl >= 0 else '-'}₹{abs(pnl):,.0f} ({r:+.2f}R)")
            continue
        if e.get("lp") is not None:
            p["last"] = float(e["lp"])
        if e.get("src"):
            p["src"] = e["src"]
        keep.append(p)
    st["positions"] = keep
    # 2. new signals: fill free slots in order of arrival
    held = {p["symbol"] for p in st["positions"]}
    for e in sw:
        if e["id"] in seen:
            continue
        seen.add(e["id"])
        if e.get("o") != "open":
            continue  # already finished before the portfolio saw it: ignore
        o, stp = float(e["e"]), float(e["st"])
        if len(st["positions"]) >= SLOTS or e["s"] in held:
            _log(st, day, "skip", f"Skipped {e['s']}: {'no free slot' if len(st['positions']) >= SLOTS else 'already held'}")
            continue
        qty = int(PER // o) if o > 0 else 0
        if qty < 1 or o <= stp:
            continue
        held.add(e["s"])
        st["positions"].append(dict(id=e["id"], symbol=e["s"], group=e.get("g", ""), tf="2h", signal=e["b"], entry_date=str(e["b"])[:10],
                                    entry=o, qty=qty, stop=stp, target=float(e["t2"]), max=0, bars=0, last=float(e.get("lp") or o),
                                    rs=e.get("rs"), risk=e.get("rk"), bar=str(e["b"])[11:16]))
        _log(st, day, "buy", f"Bought {e['s']} (2 hour signal), {qty} shares at ₹{o:,.2f}")
    st["seen"] = sorted(seen)[-600:]
    real = sum(c["pnl"] for c in st["closed"])
    unreal = sum(p["qty"] * (p["last"] - p["entry"]) for p in st["positions"])
    if not st["equity"] or st["equity"][-1]["d"] != day:
        st["equity"].append(dict(d=day, eq=0))
    st["equity"][-1]["eq"] = round(float(CAP + real + unreal), 0)
    del st["equity"][:-800]
    st["last_date"] = day
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    st["summary"] = summarise(st)
    return st
