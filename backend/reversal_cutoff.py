"""How sensitive is the Intraday Reversal rule to the market limit? The limit is the Q-th share of the TRAIN days with the weakest 5-day market change.
The live rule uses Q = 25%. Here Q runs from 5% to 60%, everything else fixed: long, down at least 1 unit at 10:15, sold at the 3:15 pm open, 0.18% costs.
Every qualifying stock is a trade (no cap). Also shown: the same trades on the days that did NOT pass, so the step between 'on' and 'off' days is visible.
Input: dhan_out5/abcd_5m.parquet. Output: docs/data/reversal_cutoffs.json. Educational use only."""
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

DECISION, PER = 12, 20000
QS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)
ZS = (-0.5, -1.0, -1.5)


def cell(net, day_idx):
    """Stats for a set of trades: net returns (fractions) and the day index of each."""
    n = len(net)
    if n == 0:
        return dict(trades=0)
    w, l = net[net > 0].sum(), -net[net < 0].sum()
    byday = {}
    for d, x in zip(day_idx, net):
        byday[d] = byday.get(d, 0.0) + x * PER
    v = np.array(sorted(byday.values()))
    per_day_avg = np.array([net[day_idx == d].mean() for d in byday])
    se = per_day_avg.std(ddof=1) / np.sqrt(len(per_day_avg)) if len(per_day_avg) > 2 else np.nan
    return dict(trades=n, days=len(byday), win_rate=round(float((net > 0).mean() * 100), 1), pf=round(float(w / l), 2) if l > 0 else None,
                avg_net_pct=round(float(net.mean() * 100), 3), total_pnl=round(float(v.sum())), positive_days_pct=round(float((v > 0).mean() * 100), 1),
                total_without_best3=round(float(v[:-3].sum())) if len(v) > 3 else None,
                day_t=round(float(per_day_avg.mean() / se), 2) if se and np.isfinite(se) and se > 0 else None)


def study(F, trend, tr, cut, z_cut):
    fin = np.isfinite(trend)
    rows = []
    for q in QS:
        lim = float(np.quantile(trend[tr & fin], q))
        on = fin & (trend <= lim)
        m = F["elig"] & (F["z"] <= z_cut)
        net_all = F["fwd"] - L.COST
        e = dict(q=q, limit_pct=round(lim * 100, 3))
        for name, mask in (("on", on), ("off", fin & ~on)):
            si, di = np.nonzero(m & mask[None, :])
            net = net_all[si, di]
            for part, sel in (("train", di < cut), ("test", di >= cut)):
                e[f"{name}_{part}"] = cell(net[sel], di[sel])
        rows.append(e)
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
    cut = int(len(days) * L.TRAIN_SHARE)
    tr = np.zeros(len(days), bool)
    tr[:cut] = True
    F = L.features(A, valid, avgval, prevc, dvol, cumv, DECISION)
    s, _ = RL.market_series(F, A, {}, days, DECISION)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(days[0])[:10], last=str(days[-1])[:10],
               train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], cost_pct=L.COST * 100, per_trade=PER, live_q=0.25,
               by_z={str(z): study(F, s["trend5"], tr, cut, z) for z in ZS},
               note="Q is the share of training days counted as reversal days (the live rule uses 25%). 'On' days are at or below the limit, 'Off' days are all the others. Every qualifying stock is a trade, no cap. Net is after 0.18% costs.")
    (L.OUT / "reversal_cutoffs.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for r in res["by_z"]["-1.0"]:
        a, b, c = r["on_train"], r["on_test"], r["off_test"]
        print(f"Q {int(r['q'] * 100):>2}% limit {r['limit_pct']:>7}% | train n {a.get('trades')} avg {a.get('avg_net_pct')} pf {a.get('pf')} | test n {b.get('trades')} avg {b.get('avg_net_pct')} pf {b.get('pf')} | off-days test avg {c.get('avg_net_pct')}")
    print("done", int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
