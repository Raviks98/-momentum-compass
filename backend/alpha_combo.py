"""Alpha lab, stage 2: does a plain reversal score, bought only when the market has been weak, make money after costs over holds of 3, 5 and 10 days?
The rule is fixed before the run and nothing is fitted:
  score  = average cross-sectional rank (liquid stocks only, point-in-time) of five reversal measures that were strongest in stage 1:
           gap at the open, 2-day return, 3-day return (all scaled by volatility), distance from the 60-day mean of the spread against the market,
           distance from the Kalman level. The lowest scores (the most stretched downward) are bought.
  market = weak when the equal-weight market's 5-day change is at or below the 33rd, 20th or 10th percentile of the TRAINING days.
  trade  = the N lowest-score stocks (N = 10, 25, 50) bought at the next day's open and sold at the close h days later (h = 3, 5, 10). No stop.
  costs  = 0.3% per round trip.
Each qualifying day starts one cohort. To keep money honest, a cohort only uses one of h slots (day number modulo h), and the portfolio is the average of the slot curves.
The variant 'regime 100%' (every day) is shown for comparison. The last year of data is never loaded (HOLD_START in alpha_lab).
Training = to 2022-12-31. Later period = 2023 to 17 Dec 2025 (stage 1 already looked at it, so it is not clean). The held-out year is for one final test.
Input: dhan_out5/alpha_daily.parquet. Output: docs/data/alpha_combo.json. Educational use only."""
import datetime as dt
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import alpha_lab as AL  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
COST = 0.003
SCORE_MEASURES = ("Gap at the open, scaled by volatility", "Return 2d, scaled by volatility", "Return 3d, scaled by volatility",
                  "Spread against the market: distance from its 60d mean", "Distance from the Kalman level, scaled by volatility")
REGIME_Q = (0.33, 0.20, 0.10, 1.0)
NS = (10, 25, 50)
HS = (3, 5, 10)
PRIMARY = dict(q=0.33, n=25, h=5)
MIN_TRADES = 300


def score_frame(P):
    feats = {k: v for k, v in AL.measures(P) if k in SCORE_MEASURES}
    ranks = []
    for k in SCORE_MEASURES:
        f = feats[k].astype("float32").where(P["elig"])
        ranks.append(f.rank(axis=1, pct=True))
    stack = np.stack([r.values for r in ranks])
    comp = np.where(np.isfinite(stack).all(0), stack.mean(0), np.nan)
    return pd.DataFrame(comp, index=P["c"].index, columns=P["c"].columns)


def select(score, n):
    """Boolean mask of the n lowest scores each day (needs at least 100 scored stocks that day)."""
    s = score.values
    cnt = np.isfinite(s).sum(1)
    rk = pd.DataFrame(s).rank(axis=1, method="first").values
    m = (rk <= n) & (cnt[:, None] >= 100)
    return m


def pf(x):
    w, lo = x[x > 0].sum(), -x[x < 0].sum()
    return round(float(w / lo), 2) if lo > 0 else None


def slot_curve(cohort_ret, h):
    """cohort_ret: array over days (nan when no cohort). Day i uses slot i % h; returns the average equity curve of the h slots (each starts at 1)."""
    T = len(cohort_ret)
    eq = np.ones((h, T))
    cur = np.ones(h)
    for i in range(T):
        r = cohort_ret[i]
        if np.isfinite(r):
            cur[i % h] *= 1 + r
        eq[:, i] = cur
    return eq.mean(0)


def max_dd(curve):
    peak = np.maximum.accumulate(curve)
    return float(((curve - peak) / peak).min() * 100)


def tvals(x, h):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x) / h
    return round(float(x.mean() / (x.std(ddof=1) / np.sqrt(n))), 2) if len(x) > 20 and x.std() > 0 else 0.0


def run_variant(P, score, q, n, h, edges):
    fwd = P["fwd"][h].values.astype(np.float64)
    reg = P["m5"].values
    T = fwd.shape[0]
    days = P["c"].index
    on = np.isfinite(reg) & (reg <= edges[q]) if q < 1 else np.isfinite(reg)
    sel = select(score, n) & on[:, None] & np.isfinite(fwd)
    gross = np.where(sel, fwd, np.nan)
    cnt = sel.sum(1)
    coh = np.where(cnt >= max(5, n // 2), np.nanmean(gross, 1), np.nan)        # cohort gross return per day
    allm = np.nanmean(np.where(P["elig"].values & np.isfinite(fwd), fwd, np.nan), 1)
    out = {}
    train = (days <= AL.TRAIN_END)
    for part, pm in (("train", train), ("later", ~train)):
        dsel = pm & np.isfinite(coh)
        tr = gross[dsel]
        tr = tr[np.isfinite(tr)] - COST
        c = coh[pm]
        net = c - COST
        curve = slot_curve(np.where(np.isfinite(c), net, np.nan), h)
        yrs = pd.Series(net[np.isfinite(net)], index=days[pm][np.isfinite(net)]).groupby(lambda d: d.year).mean()
        ex = (coh - allm)[pm]
        ncoh = int(np.isfinite(c).sum())
        top3 = np.sort(net[np.isfinite(net)])[-3:].sum() if ncoh >= 3 else 0.0
        out[part] = dict(trades=int(len(tr)), cohorts=ncoh, win_rate=round(float((tr > 0).mean() * 100), 1) if len(tr) else None,
                         avg_net_pct=round(float(tr.mean() * 100), 3) if len(tr) else None, pf=pf(tr) if len(tr) else None,
                         cohort_avg_net_pct=round(float(np.nanmean(net) * 100), 3) if ncoh else None, cohort_t=tvals(net, h),
                         cohort_excess_gross_pct=round(float(np.nanmean(ex) * 100), 3) if ncoh else None,
                         years_positive=f"{int((yrs > 0).sum())}/{len(yrs)}", end_equity=round(float(curve[-1]), 3), max_drawdown_pct=round(max_dd(curve), 1),
                         total_without_best3_pct=round(float((np.nansum(net) - top3) * 100), 1))
    return out


def passes(r):
    a, b = r["train"], r["later"]
    ok = all(x["trades"] >= MIN_TRADES for x in (a, b))
    return bool(ok and all((x["avg_net_pct"] or -9) > 0 and (x["pf"] or 0) >= 1.2 for x in (a, b)) and b["cohort_t"] >= 2
                and int(b["years_positive"].split("/")[0]) / max(int(b["years_positive"].split("/")[1]), 1) >= 0.7 and b["total_without_best3_pct"] > 0)


def main():
    t0 = time.time()
    f = AL.DATA / "alpha_daily.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    P = AL.build_panel(pd.read_parquet(f))
    P["m5"] = (1 + P["ew"]).rolling(5).apply(np.prod, raw=True) - 1
    tr_m = P["m5"][P["m5"].index <= AL.TRAIN_END].dropna()
    edges = {q: float(np.quantile(tr_m, q)) for q in REGIME_Q if q < 1}
    score = score_frame(P)
    print("days", len(score), "scored stock-days", int(np.isfinite(score.values).sum()), int(time.time() - t0), "s", flush=True)
    rows = []
    for q in REGIME_Q:
        for n in NS:
            for h in HS:
                r = run_variant(P, score, q, n, h, edges)
                rows.append(dict(regime_q=q, n=n, h=h, primary=(q == PRIMARY["q"] and n == PRIMARY["n"] and h == PRIMARY["h"]), **r))
                rows[-1]["passes"] = passes(rows[-1])
    k = len(rows)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(P["c"].index[0])[:10], last=str(P["c"].index[-1])[:10],
               train_to=str(AL.TRAIN_END)[:10], held_out_from=str(AL.HOLD_START)[:10], cost_pct=COST * 100, variants=k, passing=sum(r["passes"] for r in rows),
               regime_limits_pct={str(q): round(v * 100, 2) for q, v in edges.items()}, primary=PRIMARY, score_measures=list(SCORE_MEASURES), rows=rows,
               note="Regime q is the share of training days used as the weak-market limit (1.0 = every day). 'cohort' = the stocks bought on one day. cohort_t uses non-overlapping equivalent days. "
                    "Net is after 0.3% costs. A variant passes with 300+ trades in both periods, positive average and PF of 1.2+ in both, later-period cohort t of 2+, 70% of later years positive and a positive "
                    "total without the best 3 cohorts. 'later' was already seen in stage 1. Yahoo data lists only today's stocks (survivorship bias).")
    (AL.OUT / "alpha_combo.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for r in rows:
        a, b = r["train"], r["later"]
        tag = "*" if r["primary"] else " "
        print(f"{tag}q{r['regime_q']:<4} n{r['n']:<3} h{r['h']:<2} tr n{a['trades']:<6} {a['avg_net_pct']} pf{a['pf']} | la n{b['trades']:<6} {b['avg_net_pct']} pf{b['pf']} t{b['cohort_t']} yrs{b['years_positive']} dd{b['max_drawdown_pct']} {'PASS' if r['passes'] else ''}")
    print("variants", k, "passing", res["passing"], int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
