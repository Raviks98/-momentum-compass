"""Do the common intraday pattern rules make money on 5-minute NSE bars after costs? About 30 long-only rules are written here from
plain descriptions (opening-range and level breaks, VWAP and moving-average entries, candle patterns, smart-money style rules),
each with its own stop. Signal at the close of a bar, entry at the next bar's open, one trade per stock per day per rule, nothing
entered after 2:30 pm, everything closed at the 3:15 pm open at the latest. Four exits are tried (hold to the close, 1R target, 2R target,
break-even after 1R then 2R target); if a stop and a target fall in the same bar the stop is assumed to hit first. Costs 0.18% per round trip.
Every rule runs with three trend filters. Training = first 60% of days, test = the rest. A rule passes only if both halves are
profitable, profit factor is above 1 in both, the test day-level t-value is above 2 and each half has 150 trades.
Input: dhan_out5/abcd_5m.parquet. Output: docs/data/intraday_rules.json. Educational use only."""
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402

NB, XE, LAST_SIG = 75, 71, 63
COST = 0.0018
MIN_RISK, MAX_RISK = 0.15, 4.0           # stop distance limits, percent of the entry price
EXITS = ("eod", "rr1", "rr2", "be2")
TRENDS = ("none", "I", "DI")
MIN_TRADES = 150


# ----------------------------------------------------------------------------- small array helpers (days x 75 bars)
def sh(x, k=1):
    out = np.full_like(x, np.nan)
    if k > 0:
        out[:, k:] = x[:, :-k]
    else:
        out[:, :k] = x[:, -k:]
    return out


def cross_up(a, b):
    with np.errstate(invalid="ignore"):
        return (a > b) & (sh(a) <= sh(b))


def rmin(x, w):
    m = x.copy()
    for k in range(1, w):
        m = np.fmin(m, sh(x, k))
    return m


def rmax(x, w):
    m = x.copy()
    for k in range(1, w):
        m = np.fmax(m, sh(x, k))
    return m


def ewm(x, span=None, alpha=None):
    s = pd.DataFrame(x.reshape(-1, 1)[:, 0]).ffill()[0]
    e = s.ewm(span=span, adjust=False).mean() if span else s.ewm(alpha=alpha, adjust=False).mean()
    return e.values.reshape(x.shape)


# ----------------------------------------------------------------------------- features for one stock
def features(o, h, l, c, v):
    D = o.shape[0]
    F = dict(o=o, h=h, l=l, c=c, v=v, D=D)
    k = np.broadcast_to(np.arange(NB), o.shape)
    F["k"] = k
    pc = sh(c)
    pc[:, 0] = np.r_[np.nan, c[:-1, -1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    F["atr"] = ewm(tr, alpha=1 / 14)
    for n in (9, 20, 21, 50):
        F[f"ema{n}"] = ewm(c, span=n)
    tp = (h + l + c) / 3
    num, den = np.cumsum(np.nan_to_num(tp * v), 1), np.cumsum(np.nan_to_num(v), 1)
    with np.errstate(all="ignore"):
        F["vwap"] = num / den
        ch = np.diff(c.ravel(), prepend=np.nan).reshape(c.shape)
        up, dn = ewm(np.nan_to_num(np.maximum(ch, 0)), alpha=1 / 14), ewm(np.nan_to_num(np.maximum(-ch, 0)), alpha=1 / 14)
        F["rsi"] = 100 - 100 / (1 + up / np.maximum(dn, 1e-12))
        up2, dn2 = ewm(np.nan_to_num(np.maximum(ch, 0)), alpha=1 / 2), ewm(np.nan_to_num(np.maximum(-ch, 0)), alpha=1 / 2)
        F["rsi2"] = 100 - 100 / (1 + up2 / np.maximum(dn2, 1e-12))
        F["macd"] = ewm(c, span=12) - ewm(c, span=26)
        F["macds"] = ewm(F["macd"], span=9)
        sd = pd.DataFrame(c.reshape(-1, 1)[:, 0]).rolling(20).std()[0].values.reshape(c.shape)
        F["bbm"] = pd.DataFrame(c.reshape(-1, 1)[:, 0]).rolling(20).mean()[0].values.reshape(c.shape)
        F["bbu"] = F["bbm"] + 2 * sd
        F["bbw"] = 4 * sd / F["bbm"]
        F["bbw_min"] = pd.DataFrame(F["bbw"].reshape(-1, 1)[:, 0]).rolling(60).min()[0].values.reshape(c.shape)
        av = pd.DataFrame(v).rolling(20, min_periods=10).mean().shift(1).values
        F["rvol"] = v / av
        F["dh"], F["dl"], F["dc"] = np.nanmax(h, 1), np.nanmin(l, 1), c[:, -1]
    pd_ = lambda x: np.r_[np.nan, x[:-1]]
    F["pdh"], F["pdl"], F["pdc"] = (np.broadcast_to(pd_(x)[:, None], o.shape) for x in (F["dh"], F["dl"], F["dc"]))
    s50 = pd.Series(F["dc"]).rolling(50).mean().values
    F["dup"] = np.broadcast_to(pd_(F["dc"] > s50)[:, None].astype(float) > 0, o.shape)
    rng = F["dh"] - F["dl"]
    nr7 = rng <= pd.Series(rng).rolling(7).min().values
    F["nr7"] = np.broadcast_to(pd_(nr7.astype(float))[:, None] > 0, o.shape)
    with np.errstate(all="ignore"):
        F["gap"] = np.broadcast_to(((o[:, 0] / pd_(F["dc"]) - 1) * 100)[:, None], o.shape)
        for name, n in (("or15", 3), ("or30", 6)):
            F[name + "h"] = np.broadcast_to(np.nanmax(h[:, :n], 1)[:, None], o.shape)
            F[name + "l"] = np.broadcast_to(np.nanmin(l[:, :n], 1)[:, None], o.shape)
    F["first_o"], F["first_h"], F["first_l"], F["first_c"] = (np.broadcast_to(x[:, [0]], o.shape) for x in (o, h, l, c))
    hod = np.fmax.accumulate(np.nan_to_num(h, nan=-np.inf), 1)
    F["hod_prev"] = sh(np.where(np.isfinite(hod), hod, np.nan))
    F["low3"], F["low6"] = rmin(l, 3), rmin(l, 6)
    F["hh20"] = sh(rmax(h, 20))
    F["body"], F["rng"] = np.abs(c - o), h - l
    # confirmed swing points (a pivot is confirmed two bars after it forms)
    ph = (h > sh(h, 1)) & (h > sh(h, 2)) & (h >= sh(h, -1)) & (h >= sh(h, -2))
    pl = (l < sh(l, 1)) & (l < sh(l, 2)) & (l <= sh(l, -1)) & (l <= sh(l, -2))
    swh, swl = np.full(o.shape, np.nan), np.full(o.shape, np.nan)
    for i in range(4, NB):
        j = i - 2
        swh[:, i] = np.where(ph[:, j], h[:, j], swh[:, i - 1])
        swl[:, i] = np.where(pl[:, j], l[:, j], swl[:, i - 1])
    F["swh"], F["swl"] = swh, swl
    return F


# ----------------------------------------------------------------------------- the rules: name -> (signal, stop)
def state_rules(F):
    """Rules that remember a zone: order block, fair-value-gap retest, pullback into the last up-leg."""
    o, h, l, c, atr, swh, swl = F["o"], F["h"], F["l"], F["c"], F["atr"], F["swh"], F["swl"]
    D = F["D"]
    bos = cross_up(c, sh(swh)) & (F["body"] > 0.6 * F["rng"])
    down = c < o
    last_down = np.full(o.shape, -1)
    for i in range(1, NB):
        last_down[:, i] = np.where(down[:, i - 1], i - 1, last_down[:, i - 1])
    rows = np.arange(D)
    out = {}
    # order block
    sig, stop = np.zeros(o.shape, bool), np.full(o.shape, np.nan)
    zh, zl, born, used = np.full(D, np.nan), np.full(D, np.nan), np.full(D, -99), np.ones(D, bool)
    for i in range(1, NB):
        dead = (i - born > 30) | (c[:, i] < zl)
        zh, zl = np.where(dead, np.nan, zh), np.where(dead, np.nan, zl)
        j = last_down[:, i]
        new = bos[:, i] & (j >= 0) & (i - j <= 11)
        jj = np.where(j >= 0, j, 0)
        zh, zl = np.where(new, h[rows, jj], zh), np.where(new, l[rows, jj], zl)
        born, used = np.where(new, i, born), np.where(new, False, used)
        hit = ~new & ~used & (l[:, i] <= zh) & (c[:, i] > zh)
        sig[:, i], stop[:, i] = hit, zl - 0.1 * atr[:, i]
        used = used | hit
    out["Order block"] = (sig, stop)
    # fair-value gap retest
    sig, stop = np.zeros(o.shape, bool), np.full(o.shape, np.nan)
    glo, ghi, born = np.full(D, np.nan), np.full(D, np.nan), np.full(D, -99)
    for i in range(2, NB):
        dead = (i - born > 24) | (c[:, i] < glo)
        glo, ghi = np.where(dead, np.nan, glo), np.where(dead, np.nan, ghi)
        new = (l[:, i] > h[:, i - 2]) & ((c[:, i - 1] - o[:, i - 1]) > 0.8 * atr[:, i])
        glo, ghi, born = np.where(new, h[:, i - 2], glo), np.where(new, l[:, i], ghi), np.where(new, i, born)
        hit = ~new & (i > born + 1) & (l[:, i] <= ghi) & (c[:, i] > ghi) & (c[:, i] > o[:, i])
        sig[:, i], stop[:, i] = hit, glo - 0.1 * atr[:, i]
        glo, ghi = np.where(hit, np.nan, glo), np.where(hit, np.nan, ghi)
    out["FVG retest"] = (sig, stop)
    # break of structure, then a pullback into the 50-62% zone of the leg
    sig, stop = np.zeros(o.shape, bool), np.full(o.shape, np.nan)
    lo, top, born = np.full(D, np.nan), np.full(D, np.nan), np.full(D, -99)
    for i in range(1, NB):
        top = np.fmax(top, h[:, i])
        dead = (i - born > 30) | (l[:, i] < lo)
        lo, top = np.where(dead, np.nan, lo), np.where(dead, np.nan, top)
        new = bos[:, i] & np.isfinite(swl[:, i])
        lo, top, born = np.where(new, swl[:, i], lo), np.where(new, h[:, i], top), np.where(new, i, born)
        mid = top - 0.5 * (top - lo)
        hit = ~new & (l[:, i] <= mid) & (c[:, i] > o[:, i]) & (c[:, i] > top - 0.62 * (top - lo))
        sig[:, i], stop[:, i] = hit, lo - 0.1 * atr[:, i]
        lo, top = np.where(hit, np.nan, lo), np.where(hit, np.nan, top)
    out["Pullback after break"] = (sig, stop)
    sig, stop = bos & (F["k"] > 0), swl - 0.1 * atr
    out["Break of structure"] = (sig, stop)
    return out


def rules(F):
    o, h, l, c, atr, vw = F["o"], F["h"], F["l"], F["c"], F["atr"], F["vwap"]
    k, low3, low6 = F["k"], F["low3"], F["low6"]
    R = {}
    R["ORB 15 min"] = (cross_up(c, F["or15h"]) & (k >= 3), (F["or15h"] + F["or15l"]) / 2)
    R["ORB 30 min"] = (cross_up(c, F["or30h"]) & (k >= 6), (F["or30h"] + F["or30l"]) / 2)
    R["Previous-day high break"] = (cross_up(c, F["pdh"]) & (k > 0), low3 - 0.2 * atr)
    pv = (F["pdh"] + F["pdl"] + F["pdc"]) / 3
    R["Pivot R1 break"] = (cross_up(c, 2 * pv - F["pdl"]) & (k > 0), low3 - 0.2 * atr)
    R["20-bar high break"] = (cross_up(c, F["hh20"]) & (k >= 6), low6 - 0.1 * atr)
    R["Keltner break"] = (cross_up(c, F["ema20"] + 2 * atr), F["ema20"])
    R["Squeeze break"] = ((sh(F["bbw"]) <= sh(F["bbw_min"]) * 1.1) & (c > F["bbu"]), F["bbm"])
    fh_cross = cross_up(c, F["first_h"])
    R["Gap and go"] = (fh_cross & (F["gap"] > 0.4) & (F["first_c"] > F["first_o"]) & (k >= 1) & (k <= 6), F["first_l"])
    R["Opening drive"] = ((k == 0) & (c > o) & (F["body"] > 0.7 * F["rng"]) & (F["gap"] > -0.2) & (F["rng"] > atr), l)
    R["Afternoon high break"] = ((k >= 51) & cross_up(c, F["hod_prev"]), low6 - 0.1 * atr)
    R["Narrow day + ORB"] = (R["ORB 15 min"][0] & F["nr7"], R["ORB 15 min"][1])
    R["Inside bar break"] = ((sh(h) < sh(h, 2)) & (sh(l) > sh(l, 2)) & (c > sh(h)), np.fmin(sh(l), l) - 0.1 * atr)
    R["VWAP pullback"] = ((l <= vw * 1.0008) & (c > vw) & (c > o) & (k >= 3), np.fmin(l, low3) - 0.2 * atr)
    R["VWAP reclaim"] = (cross_up(c, vw) & (k >= 3), low3 - 0.2 * atr)
    R["EMA 9/21 cross"] = (cross_up(F["ema9"], F["ema21"]), low6 - 0.1 * atr)
    R["EMA20 pullback"] = ((l <= F["ema20"]) & (c > F["ema20"]) & (c > o) & (F["ema20"] > F["ema50"]), low3 - 0.2 * atr)
    R["MACD cross"] = (cross_up(F["macd"], F["macds"]) & (c > F["ema50"]), low6 - 0.1 * atr)
    low_rsi = rmin(F["rsi"], 6)
    R["RSI turn up through 50"] = (cross_up(F["rsi"], np.full(o.shape, 50.0)) & (sh(low_rsi) < 40), low6 - 0.1 * atr)
    R["RSI2 dip"] = ((sh(F["rsi2"]) < 10) & (c > o) & (c > F["ema50"]), c - 1.5 * atr)
    R["VWAP + EMA + RSI"] = ((c > vw) & (F["ema9"] > F["ema21"]) & cross_up(F["rsi"], np.full(o.shape, 50.0)), low6 - 0.1 * atr)
    R["ORB + VWAP + volume"] = (R["ORB 15 min"][0] & (c > vw) & (F["rvol"] >= 1.5), R["ORB 15 min"][1])
    be = (c > o) & (sh(c) < sh(o)) & (c >= sh(o)) & (o <= sh(c))
    R["Engulfing near EMA/VWAP"] = (be & (l <= np.fmax(F["ema20"], vw) * 1.002), np.fmin(l, sh(l)) - 0.1 * atr)
    body = F["body"]
    ham = ((np.fmin(o, c) - l) >= 2 * body) & ((h - np.fmax(o, c)) <= 0.3 * np.fmax(F["rng"], 1e-9))
    R["Hammer at VWAP"] = (ham & (l <= vw * 1.001) & (c > vw), l - 0.1 * atr)
    gr = c > o
    R["Three soldiers"] = (gr & sh(gr) & sh(gr, 2) & (c > sh(c)) & (sh(c) > sh(c, 2)) & (c > vw), low3 - 0.1 * atr)
    R["Strong bar at day high"] = (gr & (body > 0.8 * F["rng"]) & (c > F["hod_prev"]), l)
    R["Sweep of previous-day low"] = ((l < F["pdl"]) & (c > F["pdl"]) & (k > 0), l - 0.1 * atr)
    R["Sweep of opening-range low"] = ((k >= 3) & (l < F["or15l"]) & (c > F["or15l"]), l - 0.1 * atr)
    R.update(state_rules(F))
    return R


def trend_masks(F):
    i = (F["c"] > F["vwap"]) & (F["ema21"] > F["ema50"])
    return {"none": np.ones(F["o"].shape, bool), "I": i, "DI": i & F["dup"]}


# ----------------------------------------------------------------------------- trade follow-through for a batch of trades
def first_idx(m):
    i = m.argmax(1)
    i[~m.any(1)] = NB
    return i


def follow(Hm, Lm, ie, e, s, cx):
    """Outcome in gross R for each exit. Hm, Lm: bars of each trade's day. ie: entry bar. e: entry. s: stop. cx: price at the final exit."""
    pos = np.arange(NB)[None, :]
    win = (pos >= ie[:, None]) & (pos <= XE)
    r = e - s
    eod = (cx - e) / r
    ks = first_idx((Lm <= s[:, None]) & win)
    out = {"eod": np.where(ks < NB, -1.0, eod)}
    for name, m in (("rr1", 1.0), ("rr2", 2.0)):
        kt = first_idx((Hm >= (e + m * r)[:, None]) & win)
        out[name] = np.where((ks <= kt) & (ks < NB), -1.0, np.where(kt < NB, m, eod))
    k1 = first_idx((Hm >= (e + r)[:, None]) & win)
    kb = first_idx((Lm <= e[:, None]) & win & (pos > k1[:, None]))
    k2 = first_idx((Hm >= (e + 2 * r)[:, None]) & win & (pos >= k1[:, None]))
    after = np.where((kb <= k2) & (kb < NB), 0.0, np.where(k2 < NB, 2.0, eod))
    out["be2"] = np.where((ks <= k1) & (ks < NB), -1.0, np.where(k1 >= NB, eod, after))
    return out


def stock_trades(F, ok_day):
    """Returns {(rule, trend): (day, risk_pct, {exit: R})} for one stock."""
    o, h, l, c = F["o"], F["h"], F["l"], F["c"]
    E = sh(o, -1)
    complete = ~np.isnan(o[:, :XE + 1]).any(1) & ~np.isnan(h[:, :XE + 1]).any(1) & ~np.isnan(l[:, :XE + 1]).any(1) & np.isfinite(c[:, XE])
    day_ok = ok_day & complete
    tm = trend_masks(F)
    out = {}
    pos_ok = (F["k"] >= 1) & (F["k"] <= LAST_SIG)
    for name, (sig, stop) in rules(F).items():
        with np.errstate(all="ignore"):
            risk = (E - stop) / E * 100
            base = sig & pos_ok & day_ok[:, None] & np.isfinite(stop) & np.isfinite(E) & (risk >= MIN_RISK) & (risk <= MAX_RISK)
        for t, tmask in tm.items():
            m = base & tmask
            has = m.any(1)
            if not has.any():
                continue
            d = np.nonzero(has)[0]
            kk = m[d].argmax(1)
            ie = kk + 1
            e, s = E[d, kk], stop[d, kk]
            res = follow(h[d], l[d], ie, e, s, c[d, XE])
            out[(name, t)] = (d.astype(np.int16), ((e - s) / e * 100).astype(np.float32), {x: res[x].astype(np.float32) for x in EXITS})
    return out


# ----------------------------------------------------------------------------- statistics
def pf(x):
    w, lo = x[x > 0].sum(), -x[x < 0].sum()
    return round(float(w / lo), 2) if lo > 0 else None


def day_t(net, d, ndays):
    s = np.bincount(d.astype(int), weights=net, minlength=ndays)
    n = np.bincount(d.astype(int), minlength=ndays)
    s = s[n > 0]
    return round(float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))), 2) if len(s) > 5 and s.std() > 0 else 0.0


def part_stats(net, d, ndays):
    if len(net) == 0:
        return dict(trades=0)
    return dict(trades=int(len(net)), win_rate=round(float((net > 0).mean() * 100), 1), avg_net_pct=round(float(net.mean()), 3), pf=pf(net), day_t=day_t(net, d, ndays),
                total_pct=round(float(net.sum()), 1))


def combos(store, ndays, cut):
    rows = []
    for (rule, trend), parts in store.items():
        d = np.concatenate([p[0] for p in parts]).astype(int)
        rk = np.concatenate([p[1] for p in parts])
        for x in EXITS:
            g = np.concatenate([p[2][x] for p in parts])
            net = g * rk - COST * 100
            tr, te = d < cut, d >= cut
            a, b = part_stats(net[tr], d[tr], ndays), part_stats(net[te], d[te], ndays)
            passes = bool(a["trades"] >= MIN_TRADES and b["trades"] >= MIN_TRADES and a["avg_net_pct"] > 0 and b["avg_net_pct"] > 0
                          and (a["pf"] or 0) > 1 and (b["pf"] or 0) > 1 and b["day_t"] > 2)
            rows.append(dict(rule=rule, trend=trend, exit=x, avg_risk_pct=round(float(rk.mean()), 2), gross_avg_pct=round(float((g * rk).mean()), 3), train=a, test=b, passes=passes))
    return rows


def main():
    t0 = time.time()
    f = L.DATA / "abcd_5m.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    df = pd.read_parquet(f)
    syms, days, A = L.build(df)
    del df
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    D = len(days)
    cut = int(D * L.TRAIN_SHARE)
    elig = valid & np.isfinite(avgval) & (avgval >= L.MIN_VAL) & (A["o"][:, :, 0] >= L.MIN_PRICE)
    store, ctl = {}, np.zeros(D)
    cn = np.zeros(D)
    for s in range(len(syms)):
        F = features(*(A[x][s].astype(np.float64) for x in "ohlcv"))
        for key, (d, rk, res) in stock_trades(F, elig[s]).items():
            store.setdefault(key, []).append((d, rk, res))
        with np.errstate(all="ignore"):
            r = A["o"][s, :, XE + 1] / A["o"][s, :, 12] - 1 - COST if A["o"].shape[2] > XE + 1 else np.full(D, np.nan)
        m = elig[s] & np.isfinite(r)
        ctl[m] += r[m]
        cn[m] += 1
        if s % 100 == 0:
            print(s, "/", len(syms), int(time.time() - t0), "s", flush=True)
    rows = combos(store, D, cut)
    ctl_tr, ctl_te = ctl[:cut].sum() / max(cn[:cut].sum(), 1) * 100, ctl[cut:].sum() / max(cn[cut:].sum(), 1) * 100
    npass = sum(r["passes"] for r in rows)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(days[0])[:10], last=str(days[-1])[:10],
               train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], cost_pct=COST * 100, rules=len({r["rule"] for r in rows}), combinations=len(rows), passing=npass,
               expected_by_luck=round(len(rows) * 0.023 * 0.5, 1), control_avg_net_pct=dict(train=round(float(ctl_tr), 3), test=round(float(ctl_te), 3)),
               note="Long only, entry at the next bar's open, stop from the rule (risk 0.15% to 4%), one trade per stock per day per rule, no entries after 2:30 pm, closed by the 3:15 pm open. "
                    "'control' is buying every liquid stock at 10:15 and selling at 3:15 pm after the same costs. expected_by_luck = combinations x 2.3% (test t above 2) x 50% (training positive).",
               combos=rows)
    (L.OUT / "intraday_rules.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    best = sorted(rows, key=lambda r: -(r["test"].get("avg_net_pct") or -9))[:12]
    for r in best:
        a, b = r["train"], r["test"]
        print(f"{r['rule'][:26]:<26} {r['trend']:<4} {r['exit']:<4} tr n{a.get('trades')} {a.get('avg_net_pct')} pf{a.get('pf')} | te n{b.get('trades')} {b.get('avg_net_pct')} pf{b.get('pf')} t{b.get('day_t')} {'PASS' if r['passes'] else ''}")
    print("combinations", len(rows), "passing", npass, "luck", res["expected_by_luck"], "control", res["control_avg_net_pct"], int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
