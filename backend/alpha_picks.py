"""Alpha lab, stage 3: a strategy you can trade every day with at most 1 or 2 new trades.
Same fixed reversal score as stage 2 (the average rank of five stretched-downward measures among liquid stocks). Each day the best 1 or 2 stocks are bought at the next
day's open. Holds of 1 day (bought at the open, sold at that day's close: an intraday trade, charged 0.18%), 3 days or 5 days (delivery, charged 0.3%).
Choices that were fixed before the run:
  gate  : every day / only when the market is weak (5-day change in the weakest third of training days) / any day except a strong market (not in the strongest third)
  picks : the best 1 or 2 stocks by score
  skip  : with skipping, a stock must also be extremely stretched (score in the lowest 0.2% of training stock-days, about 2 a day) or the day has no trade; without, the best 1 or 2 are always bought
  control: for every gate and hold, a random pick from the 50 best scores (its expected value is the average of those 50) shows whether ranking helps
Each variant reports trades, trade days, trades a year, win rate, average net, profit factor, day-level t, years positive, max drawdown and the result without the best 3 trades.
Training = to 2022-12-31. Later = 2023 to 17 Dec 2025 (already seen in earlier stages). The last year is never loaded. Input: dhan_out5/alpha_daily.parquet. Output: docs/data/alpha_picks.json. Educational use only."""
import datetime as dt
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import alpha_combo as AC  # noqa: E402
import alpha_lab as AL  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
GATES = ("every day", "weak market", "not a strong market")
KS = (1, 2)
HS = (1, 3, 5)
SKIPS = (True, False)
EXTREME_Q = 0.002
MIN_TRADES = 150


def cost_for(h):
    return 0.0018 if h == 1 else 0.003


def gate_mask(P, edges):
    m5 = P["m5"].values
    fin = np.isfinite(m5)
    return {"every day": fin, "weak market": fin & (m5 <= edges["weak"]), "not a strong market": fin & (m5 < edges["strong"])}


def stats_part(net, di, cohort, days_idx, h, ndays_part, years_part):
    """net: per-trade net returns, di: day index of each trade, cohort: per-day cohort net (nan when no trade)."""
    out = dict(trades=int(len(net)), trade_days=int(np.isfinite(cohort).sum()))
    if len(net) == 0:
        return out
    yrs = pd.Series(net, index=days_idx[di]).groupby(lambda d: d.year).mean()
    curve = AC.slot_curve(cohort, h)
    top3 = np.sort(net)[-3:].sum()
    out.update(trades_per_year=round(len(net) / years_part, 1), win_rate=round(float((net > 0).mean() * 100), 1), avg_net_pct=round(float(net.mean() * 100), 3), pf=AC.pf(net),
               day_t=AC.tvals(cohort, h), years_positive=f"{int((yrs > 0).sum())}/{len(yrs)}", end_equity=round(float(curve[-1]), 3), max_drawdown_pct=round(AC.max_dd(curve), 1),
               total_without_best3_pct=round(float((net.sum() - top3) * 100), 1))
    return out


def variant(P, score, gates, thr, gate, k, h, skip):
    fwd = P["fwd"][h].values.astype(np.float64)
    c = cost_for(h)
    sel = AC.select(score, k) & gates[gate][:, None] & np.isfinite(fwd)
    if skip:
        sel &= score.values <= thr
    net_all = np.where(sel, fwd - c, np.nan)
    cohort = np.where(sel.any(1), np.nanmean(net_all, 1), np.nan)
    days = P["c"].index
    out = {}
    for part, pm in (("train", days <= AL.TRAIN_END), ("later", days > AL.TRAIN_END)):
        s = sel & pm[:, None]
        di, _ = np.nonzero(s)
        net = fwd[s] - c
        coh = np.where(pm, cohort, np.nan)
        years = max((days[pm][-1] - days[pm][0]).days / 365.25, 0.5)
        out[part] = stats_part(net, di, coh, days, h, int(pm.sum()), years)
    return out


def control(P, score, gates, gate, h):
    """Random pick among the 50 best scores: expected net per trade = the average of those 50 (no ranking inside the pool)."""
    fwd = P["fwd"][h].values.astype(np.float64)
    c = cost_for(h)
    sel = AC.select(score, 50) & gates[gate][:, None] & np.isfinite(fwd)
    days = P["c"].index
    out = {}
    for part, pm in (("train", days <= AL.TRAIN_END), ("later", days > AL.TRAIN_END)):
        s = sel & pm[:, None]
        coh = np.where(s.any(1) & pm, np.nanmean(np.where(s, fwd - c, np.nan), 1), np.nan)
        di = np.nonzero(np.isfinite(coh))[0]
        out[part] = dict(trade_days=int(len(di)), avg_net_pct=round(float(np.nanmean(coh) * 100), 3) if len(di) else None)
    return out


def passes(r, ctl):
    a, b = r["train"], r["later"]
    if not all(x.get("trades", 0) >= MIN_TRADES for x in (a, b)):
        return False
    ok = all((x["avg_net_pct"] or -9) > 0 and (x["pf"] or 0) >= 1.2 for x in (a, b))
    yp = b["years_positive"].split("/")
    return bool(ok and b["day_t"] >= 2 and int(yp[0]) / max(int(yp[1]), 1) >= 0.7 and b["total_without_best3_pct"] > 0
                and b["avg_net_pct"] > (ctl["later"]["avg_net_pct"] or 0) and a["avg_net_pct"] > (ctl["train"]["avg_net_pct"] or 0))


def main():
    t0 = time.time()
    f = AL.DATA / "alpha_daily.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    P = AL.build_panel(pd.read_parquet(f))
    P["m5"] = (1 + P["ew"]).rolling(5).apply(np.prod, raw=True) - 1
    tm = P["m5"][P["m5"].index <= AL.TRAIN_END].dropna()
    edges = {"weak": float(np.quantile(tm, 0.33)), "strong": float(np.quantile(tm, 0.67))}
    score = AC.score_frame(P)
    sv = score.values[(score.index <= AL.TRAIN_END)]
    thr = float(np.quantile(sv[np.isfinite(sv)], EXTREME_Q))
    gates = gate_mask(P, edges)
    print("score limit for 'extreme':", round(thr, 4), int(time.time() - t0), "s", flush=True)
    rows, ctls = [], {}
    for gate in GATES:
        for h in HS:
            ctls[(gate, h)] = control(P, score, gates, gate, h)
    for gate in GATES:
        for k in KS:
            for h in HS:
                for skip in SKIPS:
                    r = variant(P, score, gates, thr, gate, k, h, skip)
                    ctl = ctls[(gate, h)]
                    rows.append(dict(gate=gate, picks=k, hold=h, skip=skip, **r, control=ctl, passes=passes(r, ctl)))
    controls = [dict(gate=g, hold=h, **v) for (g, h), v in ctls.items()]
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(P["c"].index[0])[:10], last=str(P["c"].index[-1])[:10],
               train_to=str(AL.TRAIN_END)[:10], held_out_from=str(AL.HOLD_START)[:10], variants=len(rows), passing=sum(r["passes"] for r in rows),
               market_limits_pct=dict(weak=round(edges["weak"] * 100, 2), strong=round(edges["strong"] * 100, 2)), extreme_score_limit=round(thr, 4),
               costs_pct=dict(hold1=cost_for(1) * 100, hold3_5=cost_for(3) * 100), rows=rows, controls=controls,
               note="hold 1 = bought at the open and sold at that day's close (intraday, 0.18% costs). hold 3 and 5 = delivery (0.3%). A variant passes with 150+ trades in both periods, positive average and PF of 1.2+ in both, "
                    "later day-level t of 2+, 70% of later years positive, a positive total without the best 3 trades, and an average net above the random-from-top-50 control in both periods. "
                    "Yahoo data lists only today's stocks (survivorship bias). Open-to-close trades assume a fill at the open price.")
    (AL.OUT / "alpha_picks.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for r in rows:
        a, b = r["train"], r["later"]
        print(f"{r['gate'][:12]:<12} k{r['picks']} h{r['hold']} {'skip' if r['skip'] else 'all '} | tr n{a.get('trades')} {a.get('avg_net_pct')} pf{a.get('pf')} | la n{b.get('trades')} {b.get('avg_net_pct')} pf{b.get('pf')} t{b.get('day_t')} yrs{b.get('years_positive')} /yr{b.get('trades_per_year')} ctl {r['control']['later']['avg_net_pct']} {'PASS' if r['passes'] else ''}")
    print("variants", len(rows), "passing", res["passing"], int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
