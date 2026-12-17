"""Market-regime lab on 5-minute bars: does knowing what the market is doing make intraday trades pay? Every trade is closed at the 15:15 open.

Stand-alone: nothing else in the dashboard reads it.
Input : dhan_out5/abcd_5m.parquet (913 stocks), optionally dhan_out5/abcd_index_5m.parquet (Nifty 50, Bank Nifty, Nifty 500 ...).
Output: docs/data/regime_lab.json
The regime is read at the decision bar from bars BEFORE it: the market's move since the open, the opening gap, the last 5 days' trend, or breadth.
Regime limits (top and bottom quarter) are set on the TRAIN days only. Rules and directions are chosen on TRAIN; TEST (the last 40% of days) is the score.
Costs: 0.05% round trip for an index future or ETF; 0.18% for a stock trade (0.05% slippage per fill plus 0.08% charges).
Educational use only. Past results do not promise future results.
"""
import json
import warnings
import os
import sys
import time
import datetime as dt
import pathlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402

ROOT = L.ROOT
OUT = L.OUT
DATA = L.DATA
JM = (3, 6, 12, 24, 36, 48, 60)   # market-timing decision bars: 9:30 ... 14:15
JS = (3, 6, 12, 24, 36)            # stock-level decision bars
IDX_COST = 0.0005
warnings.filterwarnings("ignore")
DRIVERS = ("intraday", "gap", "trend5", "breadth")


def idx_arrays(dfi, days):
    out = {}
    for name, g in dfi.groupby("name"):
        day = g.index.normalize().values
        k = ((g.index.hour * 60 + g.index.minute) - 555) // 5
        di = np.searchsorted(days, day)
        ok = (k >= 0) & (k < L.NB) & (di < len(days)) & (days[np.minimum(di, len(days) - 1)] == day)
        arr = {}
        for c in "ohlc":
            a = np.full((len(days), L.NB), np.nan)
            a[di[ok], np.asarray(k)[ok]] = g[c].values[ok]
            arr[c] = a
        out[str(name)] = arr
    return out


def market_series(F, A, ia, days, j):
    """Everything known at decision bar j, one value per day."""
    el = F["elig"]
    D = el.shape[1]
    with np.errstate(all="ignore"):
        w = np.where(el, 1.0, np.nan)
        s = {"intraday": np.nanmean(F["ret"] * w, axis=0), "gap": np.nanmean(F["gap"] * w, axis=0),
             "breadth": np.nanmean(np.where(el, (F["ret"] > 0).astype(float), np.nan), axis=0), "fwd_basket": np.nanmean(F["fwd"] * w, axis=0)}
        ce = A["c"][:, :, 74]
        t5 = np.full(ce.shape, np.nan)
        t5[:, 6:] = ce[:, 5:-1] / ce[:, :-6] - 1
        s["trend5"] = np.nanmean(t5 * w, axis=0)
    inst = {"basket": s["fwd_basket"]}
    for nm, a in ia.items():
        with np.errstate(all="ignore"):
            inst[nm] = a["o"][:, L.EXIT] / a["o"][:, j] - 1
    return s, inst


def regime_masks(vals, tr):
    """Top and bottom quarter of the TRAIN days set the limits."""
    v = vals[tr & np.isfinite(vals)]
    hi, lo = np.quantile(v, 0.75), np.quantile(v, 0.25)
    up = np.isfinite(vals) & (vals >= hi)
    dn = np.isfinite(vals) & (vals <= lo)
    return up, dn, float(hi), float(lo)


def tcell(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return len(x), (float(x.mean()) if len(x) else np.nan), (L.tstat(x) if len(x) > 5 else 0.0)


def main():
    t0 = time.time()
    f = DATA / "abcd_5m.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    df = pd.read_parquet(f)
    syms, days, A = L.build(df)
    del df
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    D = len(days)
    cut = int(D * L.TRAIN_SHARE)
    tr = np.zeros(D, bool); tr[:cut] = True
    te = ~tr
    ia = {}
    fi = DATA / "abcd_index_5m.parquet"
    if fi.exists():
        ia = idx_arrays(pd.read_parquet(fi), days)
    print("stocks", len(syms), "days", D, "indices", sorted(ia), int(time.time() - t0), "s", flush=True)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), stocks=len(syms),
               first=str(days[0])[:10], last=str(days[-1])[:10], train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10],
               indices=sorted(ia), index_cost_pct=IDX_COST * 100, stock_cost_pct=L.COST * 100, regimes={}, timing=[], cross={}, rules=[], tested={},
               note="Direction (follow or fade) and rules are fixed on TRAIN. TEST is the score. Basket = equal-weight average of the liquid stocks, shown with the index cost as a stand-in for an index future.")
    cells, series = [], {}
    cache = {}
    for j in sorted(set(JM) | set(JS)):
        F = L.features(A, valid, avgval, prevc, dvol, cumv, j)
        s, inst = market_series(F, A, ia, days, j)
        # index drivers too, when real index bars exist (Nifty 50 preferred)
        if "NIFTY 50" in ia:
            a = ia["NIFTY 50"]
            with np.errstate(all="ignore"):
                s["nifty_intraday"] = a["o"][:, j] / a["o"][:, 0] - 1
                prevn = np.r_[np.nan, a["c"][:-1, 74]]
                s["nifty_gap"] = a["o"][:, 0] / prevn - 1
        cache[j] = (F, s, inst)
        drivers = [d for d in list(DRIVERS) + ["nifty_intraday", "nifty_gap"] if d in s]
        for dr in drivers:
            up, dn, hi, lo = regime_masks(s[dr], tr)
            res["regimes"][f"{j}|{dr}"] = dict(up_from=round(hi * 100, 3), down_to=round(lo * 100, 3), up_days=int((up & te).sum()), down_days=int((dn & te).sum()))
            if j not in JM:
                continue
            for nm, y in inst.items():
                for rg, m in (("up", up), ("down", dn)):
                    n_tr, m_tr, t_tr = tcell(y[m & tr])
                    n_te, m_te, t_te = tcell(y[m & te])
                    if n_tr < 25 or n_te < 15:
                        continue
                    sign = 1.0 if m_tr > 0 else -1.0          # direction chosen on TRAIN
                    net_tr = sign * y[m & tr] - IDX_COST
                    net_te = sign * y[m & te] - IDX_COST
                    cells.append(dict(driver=dr, bar=j, time=f"{9 + (15 + 5 * j) // 60}:{(15 + 5 * j) % 60:02d}", instrument=nm, regime=rg, side="long" if sign > 0 else "short",
                                      n_train=n_tr, mean_train=round(float(np.nanmean(net_tr) * 100), 3), t_train=round(L.tstat(net_tr), 2),
                                      n_test=n_te, mean_test=round(float(np.nanmean(net_te) * 100), 3), t_test=round(L.tstat(net_te), 2),
                                      win_test=round(float((net_te[np.isfinite(net_te)] > 0).mean() * 100), 1), raw_mean_test=round(float(m_te * 100), 3)))
                    series[(dr, j, nm, rg)] = (m & te, sign * y - IDX_COST)
        # stock-level work
        if j in JS:
            for dr in [d for d in ("intraday", "trend5") if d in s]:
                up, dn, _, _ = regime_masks(s[dr], tr)
                for rg, m in (("up", up), ("down", dn)):
                    if (m & tr).sum() < 40 or (m & te).sum() < 20:
                        continue
                    res["cross"][f"{j}|{dr}|{rg}"] = L.cross_section(F, tr & m, te & m, minn=60)
                    rows = L.rule_grid(F, tr & m, te & m, minn=250)
                    for r in rows:
                        r.update(bar=j, driver=dr, regime=rg)
                    res["rules"] += rows
        print("bar", j, "done", int(time.time() - t0), "s", flush=True)
    cells.sort(key=lambda r: -abs(r["t_train"]))
    res["timing"] = cells[:25]
    res["tested"]["timing_cells"] = len(cells)
    res["tested"]["timing_positive_both"] = sum(1 for r in cells if r["mean_train"] > 0 and r["mean_test"] > 0)
    res["tested"]["timing_t_test_over_2"] = sum(1 for r in cells if r["mean_train"] > 0 and r["t_test"] > 2)
    # daily test curve of the three best train cells
    curves = []
    for r in cells[:3]:
        m, v = series[(r["driver"], r["bar"], r["instrument"], r["regime"])]
        x = np.where(m, v, np.nan)
        x = x[np.isfinite(x)]
        cum = np.cumsum(x) * 100
        curves.append(dict(cell=f'{r["driver"]} {r["regime"]} {r["time"]} {r["instrument"]} {r["side"]}', days=int(len(x)), total_pct=round(float(cum[-1]), 2) if len(x) else None,
                           max_drawdown_pct=round(float((cum - np.maximum.accumulate(cum)).min()), 2) if len(x) else None))
    res["curves"] = curves
    allr = res["rules"]
    res["tested"]["rules"] = len(allr)
    res["tested"]["rules_train_positive"] = sum(1 for r in allr if r["mean_train"] > 0)
    res["tested"]["rules_both_positive"] = sum(1 for r in allr if r["mean_train"] > 0 and (r["mean_test"] or 0) > 0)
    res["tested"]["rules_test_t_over_2"] = sum(1 for r in allr if r["mean_train"] > 0 and (r["t_test"] or 0) > 2)
    res["rules"] = sorted((r for r in allr if r["t_train"] > 0), key=lambda r: -r["t_train"])[:30]
    (OUT / "regime_lab.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("saved regime_lab.json", int(time.time() - t0), "s")
    for r in res["timing"][:8]:
        print(r["driver"], r["regime"], r["time"], r["instrument"], r["side"], "train", r["mean_train"], r["t_train"], "test", r["mean_test"], r["t_test"])


if __name__ == "__main__":
    main()
