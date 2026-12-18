"""Intraday Reversal: does waiting for the market itself to show a low and a bounce help? One test, three variants, two regime limits.
The market is the equal-weight basket of the liquid stocks, each stock measured against its own open, built from the 5-minute bar closes.
The stocks are the same as the live rule: regime day, down at least 1.0 unit at 10:15, sold at the 3:15 pm bar open, 0.18% costs, every qualifier a trade.
  A  Bounce already under way at 10:15: the basket's low so far came at least 15 minutes earlier, and the last finished bar closed above that low and above its close 15 minutes before. Entry stays at the 10:15 open.
  B  A fresh low, then a turn: after 10:15 the basket closes below its morning low, and the next green 5-minute bar (close above its open) is the turn. Buy at the open of the bar after it, no later than 11:30.
     The stocks are the ones chosen at 10:15. No fresh low or no turn by 11:30 means no trade that day.
  C  Like B, and the stock must still be down at least 1.0 unit at its entry bar.
Each variant is shown with the same-day baseline (the 10:15 rule on exactly those days) and the baseline on the days the variant skipped, so the day filter and the later entry can be told apart.
Nothing is tuned: the three rules are fixed above. Input: dhan_out5/abcd_5m.parquet. Output: docs/data/reversal_confirm.json. Educational use only."""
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

J, EXIT, LAST_ENTRY = 12, 72, 27      # decision bar 10:15, exit bar 15:15, last entry bar 11:30
QS = (0.25, 0.40)


def basket(A, el):
    """Equal-weight basket, bars 0 to 74, as a fraction of each stock's own day open: (open, close), each shaped (days, 75)."""
    o0 = A["o"][:, :, :1]
    w = np.where(el[:, :, None], np.float32(1.0), np.float32(np.nan))
    with np.errstate(all="ignore"):
        bo = np.nanmean(A["o"] / o0 * w, axis=0) - 1
        bc = np.nanmean(A["c"] / o0 * w, axis=0) - 1
    return bo, bc


def confirm_days(bo, bc):
    """Per day: variant A true or false, and the entry bar of variants B and C (-1 when there is no trade)."""
    D = bc.shape[0]
    a_ok = np.zeros(D, bool)
    b_bar = np.full(D, -1, int)
    for d in range(D):
        c, o = bc[d], bo[d]
        if not np.isfinite(c[:LAST_ENTRY + 1]).all() or not np.isfinite(o[:LAST_ENTRY + 1]).all():
            continue
        k = int(np.argmin(c[:J]))
        a_ok[d] = bool(k <= J - 4 and c[J - 1] > c[k] and c[J - 1] > c[J - 4])
        ref = c[:J].min()
        j1 = next((b for b in range(J, LAST_ENTRY) if c[b] < ref), None)
        if j1 is None:
            continue
        for b in range(j1 + 1, LAST_ENTRY):
            if c[b] > o[b]:
                b_bar[d] = b + 1
                break
    return a_ok, b_bar


def cells(si, di, net, cut):
    return {part: RC.cell(net[sel], di[sel]) for part, sel in (("train", di < cut), ("test", di >= cut))}


def run(A, F, dvol, trend, tr, cut, a_ok, b_bar, q):
    fin = np.isfinite(trend)
    lim = float(np.quantile(trend[tr & fin], q))
    on = fin & (trend <= lim)
    base = F["elig"] & (F["z"] <= -1.0) & on[None, :]
    net_base = F["fwd"] - L.COST
    si0, di0 = np.nonzero(base)
    n0 = net_base[si0, di0]
    res = dict(q=q, limit_pct=round(lim * 100, 3), regime_days=dict(train=int((on & tr).sum()), test=int((on & ~tr).sum())), baseline=cells(si0, di0, n0, cut), variants=[])
    b = res["baseline"]

    def on_days(sel_day):
        m = sel_day[di0]
        return cells(si0[m], di0[m], n0[m], cut), cells(si0[~m], di0[~m], n0[~m], cut)

    def add(name, desc, kept, same, removed, days_sel, extra=None):
        v = dict(name=name, description=desc, kept=kept, same_days_baseline=same, skipped_days_baseline=removed,
                 days_with_a_trade=dict(train=int((days_sel & on & tr).sum()), test=int((days_sel & on & ~tr).sum())))
        if extra:
            v.update(extra)
        t, e = kept["train"], kept["test"]
        ok = all(x.get("trades") for x in (t, e))
        v["retention_pct"] = {p: round(kept[p].get("trades", 0) / b[p]["trades"] * 100, 1) if b[p].get("trades") else None for p in ("train", "test")}
        v["passes"] = bool(ok and (t.get("pf") or 0) > (b["train"].get("pf") or 0) and (e.get("pf") or 0) > (b["test"].get("pf") or 0)
                           and (v["retention_pct"]["test"] or 0) >= 50 and (e.get("day_t") or 0) > 2 and (e.get("avg_net_pct") or -9) > b["test"]["avg_net_pct"])
        res["variants"].append(v)

    same, rem = on_days(a_ok)
    ma = a_ok[di0]
    add("A", "Bounce under way at 10:15, entry at the 10:15 open", cells(si0[ma], di0[ma], n0[ma], cut), same, rem, a_ok)
    hasb = b_bar >= 0
    same, rem = on_days(hasb)
    m = hasb[di0]
    si, di = si0[m], di0[m]
    e = b_bar[di]
    oe, ox = A["o"][si, di, e], A["o"][si, di, EXIT]
    with np.errstate(all="ignore"):
        net = ox / oe - 1 - L.COST
        ze = (oe / A["o"][si, di, 0] - 1) / dvol[si, di]
    okb = np.isfinite(net)
    entry_mean = float(np.mean(e)) if len(e) else None
    add("B", "Fresh low then a green bar, entry at the next bar open (by 11:30), stocks as chosen at 10:15", cells(si[okb], di[okb], net[okb], cut), same, rem, hasb,
        dict(avg_entry_time=None if entry_mean is None else "%02d:%02d" % divmod(555 + int(round(entry_mean)) * 5, 60)))
    okc = okb & np.isfinite(ze) & (ze <= -1.0)
    add("C", "Like B, and the stock is still down 1.0 unit or more at its entry bar", cells(si[okc], di[okc], net[okc], cut), same, rem, hasb)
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
    bo, bc = basket(A, F["elig"])
    a_ok, b_bar = confirm_days(bo, bc)
    out = [run(A, F, dvol, s["trend5"], tr, cut, a_ok, b_bar, q) for q in QS]
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(days[0])[:10], last=str(days[-1])[:10],
               train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], cost_pct=L.COST * 100, tests=len(QS) * 3, limits=out,
               passing=sum(1 for r in out for v in r["variants"] if v["passes"]),
               note="The market is the equal-weight basket of the liquid stocks from the 5-minute closes. A variant 'passes' only if its profit factor beats the 10:15 baseline in both halves, it keeps at least half the baseline trades in the test, the day-level t is above 2 in the test and the average net return is higher. Few regime days sit behind every number, and the trades on one day move together. Past replay, not a promise.")
    (L.OUT / "reversal_confirm.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for r in out:
        b = r["baseline"]
        print("== limit", r["limit_pct"], "regime days", r["regime_days"], "baseline", {p: (b[p].get("trades"), b[p].get("avg_net_pct"), b[p].get("pf")) for p in ("train", "test")})
        for v in r["variants"]:
            for part in ("train", "test"):
                k, sm, sk = v["kept"][part], v["same_days_baseline"][part], v["skipped_days_baseline"][part]
                print(f" {v['name']} {part:<5} kept n{k.get('trades')} d{k.get('days')} avg{k.get('avg_net_pct')} pf{k.get('pf')} t{k.get('day_t')} | same-day base n{sm.get('trades')} avg{sm.get('avg_net_pct')} pf{sm.get('pf')} | skipped base n{sk.get('trades')} avg{sk.get('avg_net_pct')} pf{sk.get('pf')}")
            print(f"   passes {v['passes']} retention {v['retention_pct']} {v.get('avg_entry_time', '')}")
    print("tests", res["tests"], "passing", res["passing"], int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
