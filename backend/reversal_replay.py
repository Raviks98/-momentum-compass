"""Past replay of the Intraday Reversal rule, every trade listed, for the Results Lab.

Same rule as the market regime lab and the live paper test: a reversal day (the liquid stocks' 5-day change is in the bottom quarter of the TRAIN days),
a liquid stock down at least 1 unit since the open at 10:15, bought at the open of the 10:15 bar and sold at the open of the 15:15 bar.
Every qualifying stock is a trade (no cap of 10 here). Costs: 0.18% round trip, as in the lab. Each trade is ₹20,000 for the rupee figures.
Input : dhan_out5/abcd_5m.parquet.   Output: docs/data/reversal_replay.json.   Educational use only.
"""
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

DECISION, Z_CUT, PER = 12, -1.0, 20000
EXPECTED = dict(train=819, test=486)      # counts the lab printed for this rule


def trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut):
    F = L.features(A, valid, avgval, prevc, dvol, cumv, DECISION)
    s, _ = RL.market_series(F, A, {}, days, DECISION)
    tr = np.zeros(len(days), bool)
    tr[:cut] = True
    up, dn, hi, lo = RL.regime_masks(s["trend5"], tr)
    m = F["elig"] & (F["z"] <= Z_CUT) & dn[None, :]
    si, di = np.nonzero(m)
    net = F["fwd"][si, di] - L.COST
    rows = []
    for a, d, n in zip(si, di, net):
        rows.append(dict(date=str(days[d])[:10], symbol=str(syms[a]), part="train" if d < cut else "test", fall=round(float(F["ret"][a, d]) * 100, 2),
                         z=round(float(F["z"][a, d]), 2), entry=round(float(A["o"][a, d, DECISION]), 2), exit=round(float(A["o"][a, d, L.EXIT]), 2),
                         net=round(float(n) * 100, 3), pnl=round(float(n) * PER, 2), trend5=round(float(s["trend5"][d]) * 100, 2)))
    rows.sort(key=lambda r: (r["date"], r["z"]))
    return rows, dict(cut_pct=round(lo * 100, 3))


def stats(rows):
    if not rows:
        return dict(trades=0)
    net = np.array([r["net"] for r in rows]) / 100
    pnl = np.array([r["pnl"] for r in rows])
    byday = {}
    for r in rows:
        byday[r["date"]] = byday.get(r["date"], 0.0) + r["pnl"]
    dd = sorted(byday)
    cum = np.cumsum([byday[d] for d in dd])
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    fall = cum - peak
    k = int(np.argmin(fall)) if len(fall) else 0
    bt = max(rows, key=lambda r: r["net"])
    wt = min(rows, key=lambda r: r["net"])
    w, l = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return dict(trades=len(rows), days=len(dd), win_rate=round(float((net > 0).mean() * 100), 1), pf=round(float(w / l), 2) if l > 0 else None,
                avg_net_pct=round(float(net.mean() * 100), 3), total_pnl=round(float(pnl.sum())),
                best_trade=dict(pct=bt["net"], pnl=bt["pnl"], symbol=bt["symbol"], date=bt["date"]),
                worst_trade=dict(pct=wt["net"], pnl=wt["pnl"], symbol=wt["symbol"], date=wt["date"]),
                best_day=dict(pnl=round(max(byday.values())), date=max(byday, key=byday.get)),
                worst_day=dict(pnl=round(min(byday.values())), date=min(byday, key=byday.get)),
                max_drawdown=round(float(fall.min())) if len(fall) else 0, max_drawdown_end=dd[k] if dd else None,
                avg_trades_per_day=round(len(rows) / len(dd), 1))


def build(rows, meta, first, last, train_to, test_from):
    daily = {}
    for r in rows:
        daily[r["date"]] = daily.get(r["date"], 0.0) + r["pnl"]
    cum, curve = 0.0, []
    for d in sorted(daily):
        cum += daily[d]
        curve.append([d, round(cum)])
    tr = [r for r in rows if r["part"] == "train"]
    te = [r for r in rows if r["part"] == "test"]
    return dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"),
                first=first, last=last, train_to=train_to, test_from=test_from, per_trade=PER, cost_pct=L.COST * 100, regime_cut_pct=meta["cut_pct"], z_cut=Z_CUT,
                matches_lab=bool(len(tr) == EXPECTED["train"] and len(te) == EXPECTED["test"]), expected=EXPECTED,
                summary=dict(train=stats(tr), test=stats(te), all=stats(rows)), curve=curve,
                cols=["date", "symbol", "part", "fall_pct", "units", "entry", "exit", "net_pct", "pnl", "market_5d_pct"],
                trades=[[r["date"], r["symbol"], "T" if r["part"] == "train" else "V", r["fall"], r["z"], r["entry"], r["exit"], r["net"], r["pnl"], r["trend5"]] for r in rows],
                note="Every stock that qualified is a trade, with no cap of 10, so many trades on one day move together. Net is after 0.18% costs. Rupee figures assume 20,000 a trade. The training days chose the regime limit; the test days were not used to choose anything.")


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
    rows, meta = trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut)
    res = build(rows, meta, str(days[0])[:10], str(days[-1])[:10], str(days[cut - 1])[:10], str(days[cut])[:10])
    (L.OUT / "reversal_replay.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    s = res["summary"]
    print("trades train", s["train"].get("trades"), "test", s["test"].get("trades"), "matches lab:", res["matches_lab"], int(time.time() - t0), "s")
    for k in ("train", "test", "all"):
        print(k, s[k])


if __name__ == "__main__":
    main()
