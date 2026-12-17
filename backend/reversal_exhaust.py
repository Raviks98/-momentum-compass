"""Selling-pressure exhaustion filters for the Intraday Reversal rule, tested at every market limit (5% to 60% of training days; the live rule is 25%).
Each filter is tested on its own, using only bars finished before the 10:15 entry (up to the 10:10 bar):
  A  the last finished candle (10:10) closes above its open
  B  that candle closes above the day's VWAP so far
  C  that candle's low is higher than the one before it
  D  RSI(14) on 5-minute bars was below 30 earlier this morning and is back above 30
Everything else is as in the replay: long, down at least 1 unit at 10:15, sold at the 3:15 pm open, 0.18% costs, every qualifier a trade.
Input: dhan_out5/abcd_5m.parquet. Output: docs/data/reversal_exhaust.json. Educational use only."""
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

J = 12
FILTERS = [("none", "No filter (the baseline)"), ("A", "Last candle closes above its open"), ("B", "Last candle closes above VWAP"),
           ("C", "Last candle has a higher low"), ("D", "RSI(14) back above 30 after being below")]


def rsi_series(close, period=14):
    """close: (S, D, 75). RSI(14) on the 5-minute closes, running through the days, holes filled with the last close."""
    S, D, NB = close.shape
    out = np.full((S, D, NB), np.nan, np.float32)
    for a in range(0, S, 100):
        c = pd.DataFrame(close[a:a + 100].reshape(-1, D * NB).T).ffill()
        d = c.diff()
        up, dn = d.clip(lower=0).fillna(0), (-d).clip(lower=0).fillna(0)
        au, ad = up.ewm(alpha=1 / period, adjust=False).mean(), dn.ewm(alpha=1 / period, adjust=False).mean()
        with np.errstate(all="ignore"):
            r = 100 - 100 / (1 + au / ad)
        r = r.where(ad > 0, 100.0)
        out[a:a + 100] = r.values.T.reshape(-1, D, NB)
    return out


def filter_masks(A):
    o, h, l, c, v = A["o"], A["h"], A["l"], A["c"], A["v"]
    with np.errstate(all="ignore"):
        tp = np.nan_to_num((h + l + c) / 3)
        vwap = (tp[:, :, :J] * v[:, :, :J]).sum(2) / np.maximum(v[:, :, :J].sum(2), 1)
        rsi = rsi_series(c)
        m = {"A": c[:, :, J - 1] > o[:, :, J - 1], "B": c[:, :, J - 1] > vwap, "C": l[:, :, J - 1] > l[:, :, J - 2],
             "D": (rsi[:, :, J - 1] > 30) & (np.nanmin(rsi[:, :, :J - 1], axis=2) < 30)}
    for k in m:
        m[k] = np.asarray(m[k], bool)
    m["none"] = np.ones_like(m["A"], bool)
    return m


def study(F, trend, tr, cut, masks, z_cut=-1.0):
    fin = np.isfinite(trend)
    net_all = F["fwd"] - L.COST
    out = []
    for q in RC.QS:
        lim = float(np.quantile(trend[tr & fin], q))
        on = fin & (trend <= lim)
        base = F["elig"] & (F["z"] <= z_cut) & on[None, :]
        e = dict(q=q, limit_pct=round(lim * 100, 3), filters={})
        for key, _ in FILTERS:
            fe = {}
            for tag, mm in (("kept", base & masks[key]), ("dropped", base & ~masks[key])):
                si, di = np.nonzero(mm)
                net = net_all[si, di]
                for part, sel in (("train", di < cut), ("test", di >= cut)):
                    fe[f"{tag}_{part}"] = RC.cell(net[sel], di[sel])
            e["filters"][key] = fe
        out.append(e)
    return out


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
    masks = filter_masks(A)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(days[0])[:10], last=str(days[-1])[:10],
               train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], cost_pct=L.COST * 100, per_trade=RC.PER, live_q=0.25, filters=[[k, n] for k, n in FILTERS],
               rows=study(F, s["trend5"], tr, cut, masks),
               note="Each filter is tested alone. 'Kept' trades passed the filter; 'dropped' trades did not. Net is after 0.18% costs, every qualifying stock is a trade, no cap.")
    (L.OUT / "reversal_exhaust.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for r in res["rows"]:
        if r["q"] in (0.15, 0.25):
            print("Q", int(r["q"] * 100), "limit", r["limit_pct"])
            for k, fe in r["filters"].items():
                a, b, c = fe["kept_train"], fe["kept_test"], fe["dropped_test"]
                print(f"  {k:>4} train n {a.get('trades')} avg {a.get('avg_net_pct')} pf {a.get('pf')} | test n {b.get('trades')} avg {b.get('avg_net_pct')} pf {b.get('pf')} | dropped test avg {c.get('avg_net_pct')}")
    print("done", int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
