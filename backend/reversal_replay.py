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
VARIANTS = [("none", "No stop", None), ("low", "Stop at the day's low before 10:15", 0.0), ("low3", "Day's low minus 0.3%", 0.003), ("low6", "Day's low minus 0.6%", 0.006)]


def stop_exit(o, l, j, ex, stop):
    """Walk the bars after the entry bar j. Stopped when a bar's low reaches the stop: sold at the stop, or at that bar's open if it opened below it.
    Otherwise sold at the open of bar ex (15:15). Returns (exit price, stopped)."""
    for k in range(j, ex):
        if np.isfinite(l[k]) and l[k] <= stop:
            op = o[k]
            return (float(op) if np.isfinite(op) and op < stop else float(stop)), True
    return float(o[ex]), False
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
        lo = float(np.nanmin(A["l"][a, d, :DECISION]))
        ent = float(A["o"][a, d, DECISION])
        v = {}
        for key, _, buf in VARIANTS:
            if buf is None:
                v[key] = (float(A["o"][a, d, L.EXIT]), False, None)
            else:
                st_ = lo * (1 - buf)
                ex_, hit = stop_exit(A["o"][a, d], A["l"][a, d], DECISION, L.EXIT, st_)
                v[key] = (ex_, hit, st_)
        rows.append(dict(v=v, ent=ent, date=str(days[d])[:10], symbol=str(syms[a]), part="train" if d < cut else "test", fall=round(float(F["ret"][a, d]) * 100, 2),
                         z=round(float(F["z"][a, d]), 2), entry=round(float(A["o"][a, d, DECISION]), 2), exit=round(float(A["o"][a, d, L.EXIT]), 2),
                         net=round(float(n) * 100, 3), pnl=round(float(n) * PER, 2), trend5=round(float(s["trend5"][d]) * 100, 2)))
    rows.sort(key=lambda r: (r["date"], r["z"]))
    by = {}
    for r in rows:
        by.setdefault(r["date"], []).append(r)
    for g in by.values():
        for i, r in enumerate(sorted(g, key=lambda r: (r["z"], r["symbol"])), 1):     # biggest fall in units first
            r["rank"] = i
        for i, r in enumerate(sorted(g, key=lambda r: (r["fall"], r["symbol"])), 1):  # biggest fall in % first
            r["rank_pct"] = i
        for r in g:
            r["nq"] = len(g)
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


def variant_rows(rows, key):
    out = []
    for r in rows:
        ex, hit, st_ = r["v"][key]
        net = ex / r["ent"] - 1 - L.COST
        out.append(dict(date=r["date"], symbol=r["symbol"], part=r["part"], net=round(net * 100, 3), pnl=round(net * PER, 2), hit=hit,
                        risk=None if st_ is None else (r["ent"] - st_) / r["ent"] * 100))
    return out


def stop_study(rows):
    res = dict(variants=[], risk_buckets=[], note="Same trades as above. Stop = the lowest low of the 9:15 to 10:10 bars. A stop is hit when a 5-minute bar's low reaches it; the sale is at the stop, or at the bar's open if it opened lower. Otherwise sold at 3:15 pm. Same 0.18% costs and 20,000 a trade.")
    for key, label, buf in VARIANTS:
        vr = variant_rows(rows, key)
        e = dict(key=key, label=label)
        for part, sel in (("train", [x for x in vr if x["part"] == "train"]), ("test", [x for x in vr if x["part"] == "test"]), ("all", vr)):
            sm = stats(sel)
            if sel:
                sm["stopped_pct"] = round(sum(1 for x in sel if x["hit"]) / len(sel) * 100, 1)
                rk = [x["risk"] for x in sel if x["risk"] is not None]
                sm["avg_risk_pct"] = round(float(np.mean(rk)), 2) if rk else None
            e[part] = sm
        res["variants"].append(e)
    vr = variant_rows(rows, "low")
    for lo_, hi_, lab in ((0, 0.5, "under 0.5%"), (0.5, 1, "0.5% to 1%"), (1, 2, "1% to 2%"), (2, 100, "2% or more")):
        sel = [x for x in vr if lo_ <= x["risk"] < hi_]
        if sel:
            n = np.array([x["net"] for x in sel])
            res["risk_buckets"].append(dict(label=lab, trades=len(sel), win_rate=round(float((n > 0).mean() * 100), 1), avg_net_pct=round(float(n.mean()), 3), stopped_pct=round(sum(1 for x in sel if x["hit"]) / len(sel) * 100, 1)))
    return res


CAP = 10


def cap_study(rows):
    groups = [("all", "Every qualifier (no cap)", rows),
              ("top_units", "Top 10 a day by fall in units (the live rule)", [r for r in rows if r["rank"] <= CAP]),
              ("top_pct", "Top 10 a day by % fall", [r for r in rows if r["rank_pct"] <= CAP]),
              ("rest", "Ranks 11 and lower (not taken by the live rule)", [r for r in rows if r["rank"] > CAP])]
    out = []
    for key, label, sel in groups:
        e = dict(key=key, label=label)
        for part in ("train", "test"):
            e[part] = stats([r for r in sel if r["part"] == part])
        out.append(e)
    return out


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
                cols=["date", "symbol", "part", "fall_pct", "units", "entry", "exit", "net_pct", "pnl", "market_5d_pct", "stop", "net_with_stop_pct", "stopped", "rank_by_units", "qualifiers_that_day", "rank_by_pct_fall"],
                caps=cap_study(rows),
                stops=stop_study(rows),
                trades=[[r["date"], r["symbol"], "T" if r["part"] == "train" else "V", r["fall"], r["z"], r["entry"], r["exit"], r["net"], r["pnl"], r["trend5"],
                         round(r["v"]["low"][2], 2), round((r["v"]["low"][0] / r["ent"] - 1 - L.COST) * 100, 3), 1 if r["v"]["low"][1] else 0, r["rank"], r["nq"], r["rank_pct"]] for r in rows],
                note="The main list has every stock that qualified as a trade, with no cap of 10, so many trades on one day move together. The cap table shows the top 10 a day. Net is after 0.18% costs. Rupee figures assume 20,000 a trade. The training days chose the regime limit; the test days were not used to choose anything.")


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
