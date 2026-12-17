"""Diagnostics for the Intraday Reversal rule: which kinds of morning decline recover best? Experiments F, G and H, at the live limit (25%) and at 15%.
Every number uses only bars finished before the 10:15 entry. Entry = open of the 10:15 bar, exit = open of the 3:15 pm bar, 0.18% costs, every qualifier a trade.
  F  how the fall happened: share of the fall in each part of the morning (9:15-9:35, 9:35-9:55, 9:55-10:15), the last 5, 10 and 15 minutes,
     the number of red candles in a row, and the distance from the morning low
  G  relative volume: volume 9:15-10:15 against the average of the same hours over the previous 20 days
  H  how far the stock fell, in units of its usual daily range, in bands of 0.25 from 0.75 up
Tertile edges are fixed on the training trades only. A group is shown with the same metrics in training and test, plus the share of baseline trades it keeps.
Input: dhan_out5/abcd_5m.parquet. Output: docs/data/reversal_diag.json. Educational use only."""
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402
import reversal_cutoff as RC  # noqa: E402

J, PER = 12, RC.PER
LIMITS = (0.25, 0.15)


def cell2(net, di):
    c = RC.cell(net, di)
    if not c.get("trades"):
        return c
    c["avg_win_pct"] = round(float(net[net > 0].mean() * 100), 2) if (net > 0).any() else None
    c["avg_loss_pct"] = round(float(net[net < 0].mean() * 100), 2) if (net < 0).any() else None
    byday = {}
    for d, x in zip(di, net):
        byday[d] = byday.get(d, 0.0) + x * PER
    cum = np.cumsum([byday[d] for d in sorted(byday)])
    c["max_drawdown"] = round(float((cum - np.maximum.accumulate(np.r_[0.0, cum])[1:]).min()))
    return c


def measures(A, F):
    """Everything below is known at 10:15 (bars 0 to 11 finished)."""
    o, l, c = A["o"], A["l"], A["c"]
    with np.errstate(all="ignore"):
        total = o[:, :, 0] - o[:, :, J]
        sh = {"F1": (o[:, :, 0] - o[:, :, 4]) / total, "F2": (o[:, :, 4] - o[:, :, 8]) / total, "F3": (o[:, :, 8] - o[:, :, J]) / total}
        red = c[:, :, :J] < o[:, :, :J]
        alive = np.ones(red.shape[:2], bool)
        run = np.zeros(red.shape[:2], int)
        for k in range(J - 1, -1, -1):
            alive &= red[:, :, k]
            run += alive
        return dict(sh=sh, run=run, f5=o[:, :, J] / o[:, :, J - 1] - 1, f10=o[:, :, J] / o[:, :, J - 2] - 1, f15=o[:, :, J] / o[:, :, J - 3] - 1,
                    dist=(o[:, :, J] - np.nanmin(l[:, :, :J], axis=2)) / o[:, :, J], rvol=F["rvol"], fall=-F["z"])


def groups(M, base, base_h, trmask_days, cut):
    """List of (family, measure, bucket label, boolean mask) for the baseline set (F, G) or the wider set (H)."""
    out = []
    bins = lambda family, measure, x, edges, labels, b: [out.append((family, measure, lab, b & (x >= lo) & (x < hi))) for lab, lo, hi in zip(labels, edges[:-1], edges[1:])]
    inf = np.inf
    bins("F", "Share of the fall in the last 20 minutes (9:55 to 10:15)", M["sh"]["F3"], [-inf, 0, 0.2, 0.4, 0.6, inf],
         ["Already bouncing (below 0%)", "0% to 20% (calm)", "20% to 40%", "40% to 60%", "60% or more (speeding up)"], base)
    bins("F", "Share of the fall in the first 20 minutes (9:15 to 9:35)", M["sh"]["F1"], [-inf, 0.4, 0.6, 0.8, inf], ["Under 40%", "40% to 60%", "60% to 80%", "80% or more (early selling)"], base)
    bins("F", "Red candles in a row before the entry", M["run"], [0, 1, 2, 3, 99], ["0 (the last candle is green)", "1", "2", "3 or more"], base)
    trb = base & trmask_days[None, :]
    for key, name in (("f5", "Return in the last 5 minutes"), ("f10", "Return in the last 10 minutes"), ("f15", "Return in the last 15 minutes"), ("dist", "Distance above the morning low")):
        x = M[key]
        e1, e2 = np.nanquantile(x[trb], [1 / 3, 2 / 3])
        bins("F", name, x, [-inf, e1, e2, inf], [f"Lowest third (below {e1 * 100:.2f}%)", "Middle third", f"Highest third (above {e2 * 100:.2f}%)"], base)
    bins("G", "Volume 9:15 to 10:15 against its 20-day average", M["rvol"], [0, 0.75, 1.0, 1.5, 2.0, inf], ["Below 0.75x", "0.75x to 1.0x", "1.0x to 1.5x", "1.5x to 2.0x", "Above 2.0x"], base)
    bins("H", "Fall since the open, in units of the daily range", M["fall"], [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, inf], ["0.75 to 1.0", "1.0 to 1.25", "1.25 to 1.5", "1.5 to 1.75", "1.75 to 2.0", "Above 2.0"], base_h)
    return out


def run(F, trend, tr, cut, M, q):
    fin = np.isfinite(trend)
    lim = float(np.quantile(trend[tr & fin], q))
    on = (fin & (trend <= lim))[None, :]
    net_all = F["fwd"] - L.COST
    base = F["elig"] & (F["z"] <= -1.0) & on
    base_h = F["elig"] & (F["z"] <= -0.75) & on
    res = dict(q=q, limit_pct=round(lim * 100, 3), baseline={}, groups=[])
    def split(mask):
        si, di = np.nonzero(mask)
        net = net_all[si, di]
        return {part: cell2(net[sel], di[sel]) for part, sel in (("train", di < cut), ("test", di >= cut))}
    res["baseline"] = split(base)
    wide = split(base_h)                                     # the set the H bands are cut from
    for fam, meas, lab, mk in groups(M, base, base_h, tr, cut):
        g = split(mk)
        for part in ("train", "test"):
            n0 = (wide if fam == "H" else res["baseline"])[part].get("trades", 0)
            if g[part].get("trades") and n0:
                g[part]["retention_pct"] = round(g[part]["trades"] / n0 * 100, 1)
        res["groups"].append(dict(family=fam, measure=meas, bucket=lab, **g))
    b = res["baseline"]
    for g in res["groups"]:      # the acceptance guardrails, applied to "keep only this group"
        t, e = g["train"], g["test"]
        ok = all(x.get("trades") for x in (t, e))
        g["passes"] = bool(ok and (t.get("pf") or 0) > (b["train"].get("pf") or 0) and (e.get("pf") or 0) > (b["test"].get("pf") or 0)
                           and e.get("retention_pct", 0) >= 50 and (e.get("day_t") or 0) > 2 and (e.get("avg_net_pct") or -9) > b["test"]["avg_net_pct"])
    return res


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
    cut = int(len(days) * L.TRAIN_SHARE)
    tr = np.zeros(len(days), bool)
    tr[:cut] = True
    F = L.features(A, valid, avgval, prevc, dvol, cumv, J)
    s, _ = RL.market_series(F, A, {}, days, J)
    M = measures(A, F)
    out = [run(F, s["trend5"], tr, cut, M, q) for q in LIMITS]
    n_groups = sum(len(r["groups"]) for r in out)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(days[0])[:10], last=str(days[-1])[:10],
               train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], cost_pct=L.COST * 100, per_trade=PER, limits=out, groups_tested=n_groups,
               groups_passing=sum(1 for r in out for g in r["groups"] if g["passes"]),
               note="Each group is 'keep only the trades in this bucket'. 'passes' means: profit factor above the baseline in both halves, at least half the baseline trades kept in the test, day-level t above 2 in the test, and a higher test average. Net is after 0.18% costs, every qualifier a trade.")
    (L.OUT / "reversal_diag.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for r in out:
        print("== limit", r["limit_pct"], "baseline", {p: (r["baseline"][p].get("trades"), r["baseline"][p].get("avg_net_pct"), r["baseline"][p].get("pf")) for p in ("train", "test")})
        for g in r["groups"]:
            a, b = g["train"], g["test"]
            print(f" {g['family']} {g['bucket'][:34]:<34} tr n{a.get('trades')} {a.get('avg_net_pct')} pf{a.get('pf')} | te n{b.get('trades')} {b.get('avg_net_pct')} pf{b.get('pf')} ret{b.get('retention_pct')} t{b.get('day_t')} {'PASS' if g['passes'] else ''}")
    print("groups", n_groups, "passing", res["groups_passing"], int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
