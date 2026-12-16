"""Live results record: logs every new Trigger once, then follows it to its outcome.

A trigger is recorded once per breakout bar. Trades that have not finished stay open.
If one bar touches both the stop and a target, the stop is counted first.
"""
import json
import numpy as np
import pandas as pd


def sim(o, h, l, c, j, entry, stop, tgt, H):
    risk = entry - stop
    last = len(c) - 1
    end = min(j + H, last)
    mfe = mae = 0.0
    for k in range(j + 1, end + 1):
        mfe = max(mfe, (h[k] - entry) / risk)
        mae = min(mae, (l[k] - entry) / risk)
        if l[k] <= stop:
            return "stop", (min(o[k], stop) - entry) / risk, k - j, mfe, mae
        if h[k] >= tgt:
            return "target", (tgt - entry) / risk, k - j, mfe, mae
    if j + H > last:
        return "open", None, last - j, mfe, mae
    return "timeout", (c[end] - entry) / risk, end - j, mfe, mae


def partial(o, h, l, c, tr, j, entry, stop, t2, H):
    """Sell half at 2R, trail the other half: exit when a bar closes below the trail line."""
    risk = entry - stop
    last = len(c) - 1
    end = min(j + H, last)
    hit = False
    for k in range(j + 1, end + 1):
        if l[k] <= stop:
            r = (min(o[k], stop) - entry) / risk
            return "done", (1.0 + 0.5 * r) if hit else r
        if not hit:
            if h[k] >= t2:
                hit = True
            continue
        if c[k] < tr[k]:
            return "done", 1.0 + 0.5 * (c[k] - entry) / risk
    if j + H > last:
        return "open", None
    r = (c[end] - entry) / risk
    return "done", (1.0 + 0.5 * r) if hit else r


def trail(o, h, l, c, tr, j, entry, stop, H):
    """No target: hold until the stop, or a close below the trail line."""
    risk = entry - stop
    last = len(c) - 1
    end = min(j + H, last)
    for k in range(j + 1, end + 1):
        if l[k] <= stop:
            return "done", (min(o[k], stop) - entry) / risk
        if c[k] < tr[k]:
            return "done", (c[k] - entry) / risk
    if j + H > last:
        return "open", None
    return "done", (c[end] - entry) / risk


def breakeven(o, h, l, c, j, entry, stop, t2, H):
    """Fixed 2R target. Once a bar has traded 1R above the entry, the stop moves up to the entry price."""
    risk = entry - stop
    last = len(c) - 1
    end = min(j + H, last)
    cur, armed = stop, False
    for k in range(j + 1, end + 1):
        if l[k] <= cur:
            return "done", (min(o[k], cur) - entry) / risk
        if h[k] >= t2:
            return "done", (t2 - entry) / risk
        if not armed and h[k] >= entry + risk:
            armed, cur = True, entry   # takes effect from the next bar
    if j + H > last:
        return "open", None
    return "done", (c[end] - entry) / risk


def half_at_one(o, h, l, c, j, entry, stop, t3, H):
    """Sell half at 1R and move the stop to the entry price. The other half goes to the 3R target."""
    risk = entry - stop
    last = len(c) - 1
    end = min(j + H, last)
    cur, hit = stop, False
    for k in range(j + 1, end + 1):
        if l[k] <= cur:
            r = (min(o[k], cur) - entry) / risk
            return "done", (0.5 + 0.5 * r) if hit else r
        if hit and h[k] >= t3:
            return "done", 0.5 + 0.5 * (t3 - entry) / risk
        if not hit and h[k] >= entry + risk:
            hit, cur = True, entry
    if j + H > last:
        return "open", None
    r = (c[end] - entry) / risk
    return "done", (0.5 + 0.5 * r) if hit else r


def pine(o, h, l, c, j, stop, tp, H):
    """Swing Master exit: buy at the next bar's open, half leaves at the 2R target, the rest trails the candle low."""
    last = len(c) - 1
    if j + 1 > last:
        return "open", None, "open", 0, 0.0, 0.0
    entry = o[j + 1]
    risk = entry - stop
    if not risk > 0:  # opened at or below the stop
        return "done", None, "skip", 0, 0.0, 0.0
    end = min(j + H, last)
    sl, hit, r1, mfe, mae = stop, False, 0.0, 0.0, 0.0
    for k in range(j + 1, end + 1):
        mfe = max(mfe, (h[k] - entry) / risk)
        mae = min(mae, (l[k] - entry) / risk)
        if l[k] <= sl:
            rest = (min(sl, o[k]) - entry) / risk
            return "done", (0.5 * r1 + 0.5 * rest) if hit else rest, "target" if hit else "stop", k - j, mfe, mae
        if not hit and h[k] >= tp:
            r1 = (max(tp, o[k]) - entry) / risk
            hit = True
        if hit and l[k] > sl:
            sl = l[k]
    if j + H > last:
        return "open", None, "open", last - j, mfe, mae
    rest = (c[end] - entry) / risk
    return "done", (0.5 * r1 + 0.5 * rest) if hit else rest, "timeout", end - j, mfe, mae


def exits(a, j, entry, stop, t2, t3, H):
    """Result in R for each exit model. a = dict of numpy arrays (o,h,l,c,e9,e21)."""
    o, h, l, c = a["o"], a["h"], a["l"], a["c"]
    A = sim(o, h, l, c, j, entry, stop, t2, H)
    B = sim(o, h, l, c, j, entry, stop, t3, H)
    out = dict(A=A, B=("done" if B[0] != "open" else "open", B[1], B[0]))
    out["C"] = partial(o, h, l, c, a["e9"], j, entry, stop, t2, H)
    out["D"] = partial(o, h, l, c, a["e21"], j, entry, stop, t2, H)
    out["E"] = trail(o, h, l, c, a["e21"], j, entry, stop, H)
    out["F"] = breakeven(o, h, l, c, j, entry, stop, t2, H)
    out["G"] = half_at_one(o, h, l, c, j, entry, stop, t3, H)
    return out


def arrays(d):
    return dict(o=d.open.to_numpy(), h=d.high.to_numpy(), l=d.low.to_numpy(), c=d.close.to_numpy(),
                e9=d.e9.to_numpy(), e21=d.e21.to_numpy())


def load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return []


def save(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, separators=(",", ":"),
                               default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def complete(bar, tf, now):
    """Daily and weekly bars count only once they are finished."""
    if tf in ("15m", "2h"):
        return True
    d, today = pd.Timestamp(bar).date(), now.date()
    return d < today or (d == today and now.hour >= 16)


def add(entries, tf, recs, stance, now):
    seen = {e["id"] for e in entries}
    n = 0
    for r in recs:
        if r.get("status") != "trigger" or not r.get("bar") or not r.get("risk"):
            continue
        i = f"{tf}|{r['symbol']}|{r['bar']}"
        if i in seen or not complete(r["bar"], tf, now):
            continue
        entries.append(dict(
            id=i, tf=tf, s=r["symbol"], g=r.get("group"), b=r["bar"], e=r["close"], tr=r["trigger"],
            st=r["stop"], rk=r["risk"], t2=r["t2"], t3=r["t3"], rs=r.get("rs"), fr=bool(r.get("front")),
            gs=r.get("gstatus"), ms=stance, pr=r.get("pressure"), cp=bool(r.get("compressed")),
            qv=bool(r.get("quiet")), vx=r.get("vol_x"), ts=int(now.timestamp()), o="open", done=False))
        if r.get("swing"):
            entries[-1]["sw"] = True  # followed with the Swing Master exit
        n += 1
    return n


def settle(entries, tf, getd, H, now):
    """Follow every unfinished record of this timeframe. getd(symbol) returns prepared data or None."""
    cache = {}
    for e in entries:
        if e["tf"] != tf or e.get("done"):
            continue
        s = e["s"]
        if s not in cache:
            cache[s] = getd(s)
        d = cache[s]
        if d is None:
            continue
        try:
            j = d.index.get_loc(pd.Timestamp(e["b"]))
        except KeyError:
            if now.timestamp() - e["ts"] > 10 * 86400:
                e["done"], e["o"] = True, "lost"
            continue
        if not isinstance(j, (int, np.integer)):
            continue
        if "_a" not in cache:
            cache["_a"] = {}
        a = cache["_a"].setdefault(s, arrays(d))
        net = lambda v: None if v is None else round(v, 2)
        if e.get("sw"):
            x = pine(a["o"], a["h"], a["l"], a["c"], int(j), e["st"], e["t2"], H)
            e["o"], e["r"], e["nb"] = x[2], net(x[1]), x[3]
            e["mf"], e["ma"] = round(x[4], 2), round(x[5], 2)
            e["r3"] = e["rc"] = e["rd"] = e["re"] = None
            e["done"] = x[0] != "open"
            e["lp"], e["lb"] = round(float(a["c"][-1]), 2), str(d.index[-1])  # latest finished price, for the Live record
            continue
        x = exits(a, int(j), e["e"], e["st"], e["t2"], e["t3"], H)
        e["o"] = x["A"][0]
        e["r"] = net(x["A"][1])
        e["nb"], e["mf"], e["ma"] = x["A"][2], round(x["A"][3], 2), round(x["A"][4], 2)
        e["r3"] = net(x["B"][1])
        e["rc"], e["rd"], e["re"] = net(x["C"][1]), net(x["D"][1]), net(x["E"][1])
        e["done"] = all(x[k][0] != "open" for k in "ABCDE")


def prune(entries, now, days=60):
    cut = now.timestamp() - days * 86400
    return [e for e in entries if not (e["tf"] in ("15m", "2h") and e.get("done") and e["ts"] < cut)]
