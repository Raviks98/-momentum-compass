"""Every stock with price history, grouped by sector, with price, 52-week range, 1-day move (and 1-week move, last column) and a trigger / stop / targets.

Where the levels come from (shown in the "Basis" column so nothing is hidden):
  D  the stock is on today's Daily base list (setting up or triggered): that scan's trigger, stop and targets
  FB, QW, ... the stock matches a chart pattern: the pattern's trigger, stop and targets
  R  neither: a plain reference level. Trigger = highest high of the previous 60 sessions, stop = lowest low of the
     last 10 sessions, targets = 2 and 3 times the stop distance above the trigger.
Targets are always 2 and 3 times the stop distance above the trigger.
"""
import numpy as np


def reference(d):
    if len(d) < 70:
        return None
    trig = float(d.high.iloc[-61:-1].max())
    stop = float(d.low.iloc[-10:].min())
    if not 0 < stop < trig:
        return None
    risk = trig - stop
    return trig, stop, trig + 2 * risk, trig + 3 * risk


def build(frames, scan_liquid, grp, rs_map, daily_setups, pattern_rows, min_cr=0):
    base = {}
    for k in ("triggers", "setting_up"):
        for r in (daily_setups or {}).get(k, []):
            if r.get("trigger") and r.get("stop") and r.get("t2") and r.get("t3"):
                base.setdefault(r["symbol"], (r["trigger"], r["stop"], r["t2"], r["t3"]))
    pats = {}
    for r in pattern_rows or []:
        if r.get("ce") and r.get("sl") and r.get("t2") and r.get("t3") and r.get("pk"):
            pats[r["s"]] = (r["ce"], r["sl"], r["t2"], r["t3"], r["pk"])
    groups = {}
    for s in sorted(frames):
        d = frames.get(s)
        if d is None or len(d) < 30 or s not in grp:
            continue
        val = float((d.close * d.volume).tail(20).median() / 1e7)
        if not val >= min_cr:
            continue
        w = d.tail(252)
        close = float(d.close.iloc[-1])
        prev = float(d.close.iloc[-2])
        if s in base:
            lv, code = base[s], "D"
        elif s in pats:
            lv, code = pats[s][:4], pats[s][4]
        else:
            lv, code = reference(d), "R"
        trig = sl = t2 = t3 = None
        if lv:
            trig, sl, t2, t3 = (round(float(x), 2) for x in lv)
        rs = rs_map.get(s)
        w1 = round((close / float(d.close.iloc[-6]) - 1) * 100, 2) if len(d) >= 6 and float(d.close.iloc[-6]) > 0 else None
        groups.setdefault(grp[s], []).append(
            [s, round(close, 2), round((close / prev - 1) * 100, 2), round(float(w.high.max()), 2), round(float(w.low.min()), 2),
             trig, sl, t2, t3, code, None if rs is None else int(rs), 1 if s in scan_liquid else 0, round(val, 1), w1])
    return dict(groups=groups)
