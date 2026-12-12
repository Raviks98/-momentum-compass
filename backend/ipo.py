"""IPO Watch: stocks listed in the last three months, judged by base structure like the Compressed Bases scan.

Recent listings are skipped by the main scans (too little history), so this is a separate view. For each stock the
backend works out, for every minimum base length from 3 to 15 sessions, the longest compressed or loose base that ends
the session before the last one. The dashboard then picks the base length and the too-fresh limit the user chose, so
both can be changed on the page without a new scan. Gains are measured from the listing-day open (issue prices are not
in any free feed). Unlock dates are typical milestones counted from the listing date; check the prospectus.
"""
import datetime as dt
import pandas as pd

DEF = dict(lookback_days=92, min_sessions=3, skip_first=3, max_base=20, compressed_width=6.0, loose_width=10.0,
           near_high=15.0, extended=20.0, thin_cr=2.0, vol_mult=1.5, quiet_ratio=0.8,
           fresh_sessions=10, min_base=8, fresh_on=True, min_base_on=True,
           fast=9, slow=21, trend_on=True, cross_on=False, ext_on=True, ext_pct=20.0,
           strong_on=True, strong_pct=30.0, dist_on=True, dist_pct=3.0)
LOCKS = [(30, "Anchor 50% unlock"), (90, "Anchor rest unlock")]
MINS = list(range(3, 16))


def listing_dates(rows, today, lookback):
    """{symbol: date} for mainboard (EQ) stocks listed within the lookback window."""
    out = {}
    for r in rows:
        s, d = r.get("SYMBOL", ""), r.get("DATE OF LISTING", "")
        if r.get("SERIES") != "EQ" or not s or not d:
            continue
        t = pd.to_datetime(d, dayfirst=True, errors="coerce")
        if pd.isna(t):
            continue
        if 0 <= (today - t.date()).days <= lookback:
            out[s] = t.date()
    return out


def lock_event(listed, today):
    """Next typical lock-in milestone, or one that passed in the last 5 days."""
    for days, name in LOCKS:
        d = listed + dt.timedelta(days=days)
        gap = (d - today).days
        if gap >= -5:
            return dict(name=name, date=d.isoformat(), days=gap)
    return None


def base_for(df, n_min, c, last, c1, vx, dd, o1, h1):
    """Longest base of at least n_min sessions that ends before the last bar and stays within the loose width."""
    n = len(df)
    best = None
    for L in range(n_min, c["max_base"] + 1):
        start = n - 1 - L
        if start < c["skip_first"]:
            break
        B = df.iloc[start:n - 1]
        bh, bl = float(B.high.max()), float(B.low.min())
        w = (bh - bl) / last * 100
        if w > c["loose_width"]:
            break
        best = (L, bh, bl, w, B)
    if not best:
        return None
    L, bh, bl, w, B = best
    base_vol = df.volume.iloc[c["skip_first"]:n - 1]
    quiet = bool(len(base_vol) >= 5 and df.volume.iloc[-6:-1].mean() < c["quiet_ratio"] * base_vol.mean())
    comp = w <= c["compressed_width"]
    trig = last > bh and (vx or 0) >= c["vol_mult"] and last >= c1
    status = "trigger" if trig else "setting_up"
    entry = last if trig else bh
    stop = float(df.low.iloc[-1]) if trig else bl
    if entry <= stop:
        return None
    risk = (entry - stop) / entry * 100
    near = dd >= -c["near_high"]
    pressure = int(comp) + int(quiet) + int(near) + int(last > h1)
    return dict(L=L, w=round(w, 1), comp=comp, quiet=quiet, status=status, tr=round(entry, 2), st=round(stop, 2),
                risk=round(risk, 1), t2=round(entry + 2 * (entry - stop), 2), t3=round(entry + 3 * (entry - stop), 2),
                to=round((bh / last - 1) * 100, 1), bh=round(bh, 2), near=near, pr=pressure)


def analyse(sym, df, listed, nifty, today, cfg=None):
    c = dict(DEF, **(cfg or {}))
    if df is None or len(df) < c["min_sessions"]:
        return None
    n = len(df)
    first = df.index[0].normalize()
    first = first.tz_localize(None) if first.tzinfo is not None else first
    if (first.date() - listed).days > 5:      # the listing candle is not in the data
        return None
    o1, h1, l1, c1 = (float(df[k].iloc[0]) for k in ("open", "high", "low", "close"))
    last = float(df.close.iloc[-1])
    prev = float(df.close.iloc[-2]) if n > 1 else c1
    sh = float(df.high.max())
    dd = (last / sh - 1) * 100
    avgv = float(df.volume.iloc[max(c["skip_first"], n - 21):n - 1].mean()) if n > c["skip_first"] + 1 else 0
    vx = float(df.volume.iloc[-1] / avgv) if avgv else None
    val = float((df.close * df.volume).iloc[-20:].median() / 1e7)
    e21 = float(df.close.ewm(span=21, adjust=False).mean().iloc[-1])
    ext = (last / e21 - 1) * 100
    bases = {str(m): base_for(df, m, c, last, c1, vx, dd, o1, h1) for m in MINS}
    rng_ = float(df.high.iloc[-1] - df.low.iloc[-1])
    cl = round((last - float(df.low.iloc[-1])) / rng_, 2) if rng_ > 0 else 1.0
    emas = {str(p): round(float(df.close.ewm(span=p, adjust=False).mean().iloc[-1]), 2) for p in range(3, 51)}
    nsince = None
    try:
        n0 = nifty[nifty.index >= df.index[0].normalize().tz_localize(None)] if df.index.tz is not None else nifty[nifty.index >= df.index[0].normalize()]
        nsince = float(n0.iloc[-1] / n0.iloc[0] - 1) * 100 if len(n0) > 1 else None
    except Exception:
        pass
    return dict(sym=sym, listed=listed.isoformat(), n=n, o1=round(o1, 2), h1=round(h1, 2), l1=round(l1, 2), c1=round(c1, 2),
                gain1=round((c1 / o1 - 1) * 100, 1), c=round(last, 2), chg=round((last / prev - 1) * 100, 1),
                since=round((last / c1 - 1) * 100, 1), nifty=None if nsince is None else round(nsince, 1),
                sh=round(sh, 2), dd=round(dd, 1), ext=round(ext, 1), above_h1=bool(last > h1), broken=bool(last < l1),
                vx=None if vx is None else round(vx, 1), val=round(val, 1), thin=bool(val < c["thin_cr"]),
                lock=lock_event(listed, today), bar=str(df.index[-1])[:10], base=bases, cl=cl, ema=emas)


def stage(r, s):
    """Stage under the user's settings. Mirrors the dashboard. Returns (stage name, base or None)."""
    s = dict(DEF, **s)
    if r["broken"]:
        return "Broken", None
    if s["fresh_on"] and r["n"] < s["fresh_sessions"]:
        return "Too fresh", None
    fast, slow = str(int(s["fast"])), str(int(s["slow"]))
    ext = (r["c"] / r["ema"][slow] - 1) * 100 if r["ema"].get(slow) else 0
    extended = s["ext_on"] and ext > s["ext_pct"]
    b = r["base"].get(str(s["min_base"] if s["min_base_on"] else 3))
    if b is None:
        return ("Extended" if extended else "No base"), None
    trend = (not s["trend_on"] or r["c"] > r["ema"][fast]) and (not s["cross_on"] or r["ema"][fast] > r["ema"][slow])
    if not trend:
        return "Weak trend", b
    if extended:
        return "Extended", b
    if b["status"] == "trigger":
        if s["strong_on"] and r["cl"] < 1 - s["strong_pct"] / 100:
            return "Forming", b
        return "Trigger", b
    if s["dist_on"] and b["to"] > s["dist_pct"]:
        return "Forming", b
    return "Setting up", b


def build(frames, dates, nifty, today, cfg=None, ind=None):
    rows = []
    for s, listed in dates.items():
        r = analyse(s, frames.get(s), listed, nifty, today, cfg)
        if r:
            r["grp"] = (ind or {}).get(s, "")
            rows.append(r)
    rows.sort(key=lambda r: r["listed"], reverse=True)
    return rows
