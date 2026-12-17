"""Alpha lab, stage 4: out of the stocks that are stretched downward, are the ones that fell 'for no reason' better to buy than the most extreme?
Stage 3 found that buying only the 1 or 2 lowest scores lost badly, while an average pick from the 50 lowest earned more. Here the pool is those 50 lowest scores of the day
(same fixed score as stages 2 and 3), and 1 or 2 stocks are chosen from the pool in one of four fixed ways (plus the stage 3 way, for reference):
  best score   the 1 or 2 lowest scores (stage 3)
  quiet        the lowest volume that day against its 20-day average (a fall on little volume is more likely noise than news)
  band         the pool's 11th (and 12th) lowest score, skipping the 10 most extreme
  group-driven the stock fell no more than its own group over 3 days (group = the dashboard's stock groups); least stock-specific
  quiet+group  the best average rank of quiet and group-driven
Gates: every day, or only a weak market (5-day change in the weakest third of training days). Holds: 1 day (open to close, 0.18%), 3 or 5 days (delivery, 0.3%).
Control: a random pick from the pool (its expected value is the pool average). Pass rule: as stage 3, and the variant must also beat 'best score'.
Sixty variants are tested, so about 0.5 to 1 will look good by luck. The last year is never loaded. Input: dhan_out5/alpha_daily.parquet and docs/data/sectors.json. Output: docs/data/alpha_quality.json. Educational use only."""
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
import alpha_picks as AP  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
GATES = ("every day", "weak market")
PICKERS = ("best score", "quiet", "band", "group-driven", "quiet+group")
KS, HS, POOL = (1, 2), (1, 3, 5), 50


def group_map():
    p = AL.OUT / "sectors.json"
    g = json.loads(p.read_text())["groups"] if p.exists() else {}
    return {a[0]: name for name, rows in g.items() for a in rows}


def metrics(P, gmap):
    """Lower = a better pick, for each picker that needs a metric."""
    C, V = P["c"], P["v"]
    quiet = V / V.rolling(20, min_periods=15).mean().shift(1)
    r3 = C / C.shift(3) - 1
    cols = [gmap.get(s) for s in C.columns]
    med = pd.DataFrame(index=C.index, columns=C.columns, dtype="float32")
    ser = pd.Series(cols, index=C.columns)
    for g in ser.dropna().unique():
        mem = list(ser.index[ser == g])
        if len(mem) < 5:
            continue
        m = r3[mem].where(P["elig"][mem]).median(axis=1)
        med[mem] = np.repeat(m.values[:, None], len(mem), axis=1)
    idio = r3 - med.astype("float32")                         # negative = fell more than its group
    group = -idio                                             # lower = fell no more than its group
    rq, rg = quiet.rank(axis=1, pct=True), group.rank(axis=1, pct=True)
    return dict(quiet=quiet, group=group, both=(rq + rg) / 2)


def pick_mask(P, score, M, pool_mask, picker, k):
    """Boolean (days x stocks) mask of the stocks bought."""
    s = score.values
    if picker == "best score":
        return AC.select(score, k) & pool_mask
    if picker == "band":
        rk = pd.DataFrame(np.where(pool_mask, s, np.nan)).rank(axis=1, method="first").values
        return (rk >= 11) & (rk <= 10 + k) & pool_mask
    m = {"quiet": M["quiet"], "group-driven": M["group"], "quiet+group": M["both"]}[picker].values.astype(np.float64)
    m = np.where(pool_mask & np.isfinite(m), m, np.nan)
    rk = pd.DataFrame(m).rank(axis=1, method="first").values
    return (rk <= k) & np.isfinite(m)


def variant(P, score, M, gates, gate, picker, k, h):
    fwd = P["fwd"][h].values.astype(np.float64)
    c = AP.cost_for(h)
    pool = AC.select(score, POOL) & gates[gate][:, None] & np.isfinite(fwd)
    sel = pick_mask(P, score, M, pool, picker, k) & np.isfinite(fwd)
    net_all = np.where(sel, fwd - c, np.nan)
    cohort = np.where(sel.any(1), np.nanmean(net_all, 1), np.nan)
    days = P["c"].index
    out = {}
    for part, pm in (("train", days <= AL.TRAIN_END), ("later", days > AL.TRAIN_END)):
        s = sel & pm[:, None]
        di, _ = np.nonzero(s)
        years = max((days[pm][-1] - days[pm][0]).days / 365.25, 0.5)
        out[part] = AP.stats_part(fwd[s] - c, di, np.where(pm, cohort, np.nan), days, h, int(pm.sum()), years)
    return out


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
    gm = group_map()
    M = metrics(P, gm)
    gates = AP.gate_mask(P, edges)
    print("groups mapped", len(gm), "of", P["c"].shape[1], int(time.time() - t0), "s", flush=True)
    ctls = {(g, h): AP.control(P, score, gates, g, h) for g in GATES for h in HS}
    rows = []
    for gate in GATES:
        for h in HS:
            for k in KS:
                base = None
                for picker in PICKERS:
                    r = variant(P, score, M, gates, gate, picker, k, h)
                    if picker == "best score":
                        base = r
                    ctl = ctls[(gate, h)]
                    ok = AP.passes(r, ctl) and (picker == "best score" or (r["later"].get("avg_net_pct") or -9) > (base["later"].get("avg_net_pct") or 9))
                    rows.append(dict(gate=gate, picker=picker, picks=k, hold=h, **r, control=ctl, passes=bool(ok and picker != "best score")))
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(P["c"].index[0])[:10], last=str(P["c"].index[-1])[:10],
               train_to=str(AL.TRAIN_END)[:10], held_out_from=str(AL.HOLD_START)[:10], variants=len(rows), passing=sum(r["passes"] for r in rows), groups_mapped=len(gm),
               market_weak_limit_pct=round(edges["weak"] * 100, 2), pool=POOL, rows=rows,
               note="Pool = the 50 lowest scores of the day. hold 1 = bought at the open, sold at the close (0.18%); hold 3 and 5 = delivery (0.3%). Pass = the stage 3 rule, and the later-period average beats 'best score'. "
                    "Yahoo data lists only today's stocks (survivorship bias).")
    (AL.OUT / "alpha_quality.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for r in rows:
        a, b = r["train"], r["later"]
        print(f"{r['gate'][:6]:<6} {r['picker']:<12} k{r['picks']} h{r['hold']} | tr n{a.get('trades')} {a.get('avg_net_pct')} pf{a.get('pf')} | la n{b.get('trades')} {b.get('avg_net_pct')} pf{b.get('pf')} t{b.get('day_t')} y{b.get('years_positive')} ctl{r['control']['later']['avg_net_pct']} {'PASS' if r['passes'] else ''}")
    print("variants", len(rows), "passing", res["passing"], int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
