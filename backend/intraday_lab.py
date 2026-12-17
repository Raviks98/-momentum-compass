"""Intraday lab on 5-minute bars: does any simple rule pay after costs when every trade is closed at 15:15?

Stand-alone: nothing else in the dashboard reads it.
Input : dhan_out5/abcd_5m.parquet (from abcd_fetch.py).   Output: docs/data/intraday_lab.json
Every trade: buy or short at the OPEN of decision bar j (9:30, 9:45, 10:15, 11:15 or 12:15), sold at the open of 15:15. Only bars before j are used.
Costs: 0.05% slippage on each of the two fills + 0.08% charges = 0.18% round trip.
Data are cut in time: the first 60% of the days are TRAIN (rules are chosen here), the last 40% are TEST (looked at once, after the choice).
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
DATA = pathlib.Path(os.environ.get("ABCD_DATA", ROOT / "dhan_out5"))
NB = 75
EXIT = 72                       # the bar that opens at 15:15
JS = (3, 6, 12, 24, 36)         # decision bars: 9:30, 9:45, 10:15, 11:15, 12:15
COST = 0.0018                   # round trip: 2 x 0.05% slippage + 0.08% charges
MIN_VAL, MIN_PRICE = 20.0, 50.0  # crore a day (20-day average), rupees
TRAIN_SHARE = 0.6


def build(df):
    """Arrays shaped (stocks, days, 75) from the long table."""
    d = df.copy()
    d["sym"] = d["sym"].astype(str)
    day = d.index.normalize()
    k = ((d.index.hour * 60 + d.index.minute) - 555) // 5
    ok = (k >= 0) & (k < NB)
    d, day, k = d[ok], day[ok], np.asarray(k)[ok]
    syms, si = np.unique(d["sym"].values, return_inverse=True)
    days, di = np.unique(day.values, return_inverse=True)
    S, D = len(syms), len(days)
    A = {}
    for c in "ohlc":
        a = np.full((S, D, NB), np.nan, np.float32)
        a[si, di, k] = d[c].values / 100.0
        A[c] = a
    v = np.zeros((S, D, NB), np.float32)
    v[si, di, k] = d["v"].values
    A["v"] = v
    return syms, days, A


def prepare(syms, days, A):
    S, D, _ = A["c"].shape
    valid = np.isfinite(A["c"]).sum(2) >= 72
    for c in "ohlc":  # fill small holes with the last close so cumulative sums work
        pass
    cl = A["c"]
    val = np.where(valid, np.nansum(np.nan_to_num(cl) * A["v"], axis=2) / 1e7, np.nan)
    cumv = np.cumsum(A["v"], axis=2)
    avgval = np.full((S, D), np.nan)
    prevc = np.full((S, D), np.nan)
    rng = np.where(valid, (np.nanmax(A["h"], axis=2) - np.nanmin(A["l"], axis=2)) / np.nanmean(cl, axis=2), np.nan)
    dvol = np.full((S, D), np.nan)
    for d in range(1, D):
        lo = max(0, d - 20)
        with np.errstate(all="ignore"):
            if d - lo >= 10:
                avgval[:, d] = np.nanmean(val[:, lo:d], axis=1)
                dvol[:, d] = np.nanmean(rng[:, lo:d], axis=1)
        prevc[:, d] = np.where(valid[:, d - 1], cl[:, d - 1, 74], np.nan)
    return valid, avgval, prevc, dvol, cumv


def features(A, valid, avgval, prevc, dvol, cumv, j):
    o, h, l, c, v = A["o"], A["h"], A["l"], A["c"], A["v"]
    S, D, _ = o.shape
    oj, o0, ox = o[:, :, j], o[:, :, 0], o[:, :, EXIT]
    with np.errstate(all="ignore"):
        ret = oj / o0 - 1
        gap = o0 / prevc - 1
        hi = np.nanmax(h[:, :, :j], axis=2)
        lo = np.nanmin(l[:, :, :j], axis=2)
        pos = (oj - lo) / (hi - lo)
        tp = (h[:, :, :j] + l[:, :, :j] + c[:, :, :j]) / 3
        vw = np.nansum(tp * v[:, :, :j], axis=2) / np.nansum(v[:, :, :j], axis=2)
        vwap = oj / vw - 1
        mom = oj / o[:, :, max(0, j - 6)] - 1 if j >= 6 else ret
        cv = cumv[:, :, j - 1]
        avgcv = np.full((S, D), np.nan)
        for d in range(10, D):
            avgcv[:, d] = np.nanmean(cv[:, max(0, d - 20):d], axis=1)
        rvol = cv / avgcv
        z = ret / dvol
        fwd = ox / oj - 1
    elig = valid & np.isfinite(avgval) & (avgval >= MIN_VAL) & (o0 >= MIN_PRICE) & np.isfinite(oj) & np.isfinite(ox) & np.isfinite(ret) & np.isfinite(dvol) & np.isfinite(gap) & np.isfinite(rvol)
    return dict(ret=ret, z=z, gap=gap, pos=pos, vwap=vwap, mom=mom, rvol=rvol, fwd=fwd, elig=elig)


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 5 and x.std() > 0 else 0.0


def pf(x):
    x = np.asarray(x, float)
    w, l = x[x > 0].sum(), -x[x < 0].sum()
    return round(float(w / l), 2) if l > 0 else None


def cross_section(F, tr, te, minn=60):
    """Each day: rank the stocks by a feature, compare the top and the bottom tenth."""
    out = {}
    D = F["fwd"].shape[1]
    for name in ("z", "gap", "pos", "vwap", "mom"):
        top, bot, uni, ok = np.full(D, np.nan), np.full(D, np.nan), np.full(D, np.nan), np.zeros(D, bool)
        for d in range(D):
            m = F["elig"][:, d]
            if m.sum() < minn:
                continue
            x, y = F[name][m, d], F["fwd"][m, d]
            q = max(1, int(len(x) * 0.1))
            idx = np.argsort(x)
            bot[d], top[d], uni[d], ok[d] = y[idx[:q]].mean(), y[idx[-q:]].mean(), y.mean(), True
        r = {}
        for lab, sel in (("train", tr & ok), ("test", te & ok)):
            if sel.sum() < 20:
                continue
            t, b, u = top[sel], bot[sel], uni[sel]
            r[lab] = dict(days=int(sel.sum()), top=round(float(t.mean() * 100), 3), bottom=round(float(b.mean() * 100), 3), all=round(float(u.mean() * 100), 3),
                          long_top_net=round(float((t - COST).mean() * 100), 3), short_bottom_net=round(float((-b - COST).mean() * 100), 3),
                          spread_t=round(tstat(t - b), 2))
        out[name] = r
    return out


def rule_grid(F, tr, te, minn=400):
    """Simple threshold rules: side, move since the open (in units of the stock's usual daily range), volume, gap direction."""
    rows = []
    z, rv, gp, fwd, el = F["z"], F["rvol"], F["gap"], F["fwd"], F["elig"]
    D = z.shape[1]
    trm = np.broadcast_to(tr[None, :], z.shape)
    tem = np.broadcast_to(te[None, :], z.shape)
    for side in ("long", "short"):
        for a in (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0):
            for b in (0.0, 1.5, 3.0):
                for g in ("any", "same", "against"):
                    m = el & ((z >= a) if a > 0 else (z <= a)) & (rv >= b)
                    if g != "any":
                        m = m & ((gp * a > 0) if g == "same" else (gp * a < 0))
                    net = (fwd if side == "long" else -fwd) - COST
                    xt, xe = net[m & trm], net[m & tem]
                    if len(xt) < minn:
                        continue
                    rows.append(dict(side=side, z=a, rvol=b, gap=g, n_train=int(len(xt)), mean_train=round(float(xt.mean() * 100), 3),
                                     t_train=round(tstat(xt), 2), pf_train=pf(xt), win_train=round(float((xt > 0).mean() * 100), 1),
                                     n_test=int(len(xe)), mean_test=round(float(xe.mean() * 100), 3) if len(xe) else None,
                                     t_test=round(tstat(xe), 2) if len(xe) else None, pf_test=pf(xe) if len(xe) else None,
                                     win_test=round(float((xe > 0).mean() * 100), 1) if len(xe) else None))
    return rows


def main():
    t0 = time.time()
    f = DATA / "abcd_5m.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    df = pd.read_parquet(f)
    syms, days, A = build(df)
    del df
    print("stocks", len(syms), "days", len(days), days[0], days[-1], int(time.time() - t0), "s", flush=True)
    valid, avgval, prevc, dvol, cumv = prepare(syms, days, A)
    D = len(days)
    cut = int(D * TRAIN_SHARE)
    tr = np.zeros(D, bool); tr[:cut] = True
    te = ~tr
    te[:cut] = False
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), stocks=len(syms),
               first=str(days[0])[:10], last=str(days[-1])[:10], train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10],
               cost_pct=COST * 100, min_value_cr=MIN_VAL, min_price=MIN_PRICE, exit="15:15 open", decision_bars={str(j): f"{9 + (15 + 5 * j) // 60}:{(15 + 5 * j) % 60:02d}" for j in JS},
               cross={}, rules={},
               note="Net = after 0.18% round-trip costs. Rules are ranked on TRAIN only; TEST is the honest score. Many rules were tried, so a few will look good on TRAIN by chance.")
    for j in JS:
        F = features(A, valid, avgval, prevc, dvol, cumv, j)
        res["cross"][str(j)] = cross_section(F, tr, te)
        rows = rule_grid(F, tr, te)
        allr = rows
        res.setdefault("tested", {})[str(j)] = dict(rules=len(allr), train_positive_net=sum(1 for r in allr if r["mean_train"] > 0),
                                                    both_positive=sum(1 for r in allr if r["mean_train"] > 0 and (r["mean_test"] or 0) > 0))
        rows = sorted((r for r in allr if r["t_train"] > 0), key=lambda r: -r["t_train"])
        res["rules"][str(j)] = rows[:12]
        print("decision bar", j, "done", int(time.time() - t0), "s", flush=True)
    (OUT / "intraday_lab.json").write_text(json.dumps(res, separators=(",", ":")))
    print("saved intraday_lab.json")


if __name__ == "__main__":
    main()
