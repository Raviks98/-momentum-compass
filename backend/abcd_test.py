"""ABCD pattern test on 5-minute bars, long and short. Stand-alone: nothing else in the dashboard reads it.

Input : dhan_out5/abcd_5m.parquet (from abcd_fetch.py), or ABCD_DATA=<folder>.
Output: docs/data/abcd_bt.json (summary tables) and dhan_out5/abcd_trades.csv.gz (every trade).
Rules (long; short is the mirror image):
  A  lowest low of the day before the high B.   B  highest high of the morning move; (B-A)/A must be at least the surge size.
  C  lowest low after B (known before the entry bar); the pullback must stay inside 62% of the A-to-B move and last at least 3 bars.
  Entry "break": buy when price breaks above the highest high of the 3 bars before it (after C held for 2 bars).
  Entry "hold" : buy the next bar open after a green bar that holds above C in the lower half of the pullback.
  Stop just under C. Risk must be 0.3% to 2.5% of price and room to B at least 1R.
  Half sold at B, stop to entry, the rest follows the 3-bar low until 15:20. New trades only 9:30 to 14:30. One trade per stock per day.
Fills: entries and stop exits lose 0.05% to slippage, the half sold at B is a limit fill. Charges: 0.08% of the price for buy plus sell. "Gross" is before the 0.08% charges (slippage is already in it); "net" is after.
Educational use only. Past results do not promise future results.
"""
import json
import os
import sys
import time
import datetime as dt
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
DATA = pathlib.Path(os.environ.get("ABCD_DATA", ROOT / "dhan_out5"))
NB = 75
COST = 0.0008      # brokerage, STT, exchange and stamp charges for buy plus sell, as a share of the price
SLIP = 0.0005      # slippage on every market-type fill (entries, stop exits, the 15:20 exit), as a share of the price
P = dict(max_pb=0.618, min_bars=3, hold_bars=2, min_risk=0.003, max_risk=0.025, min_room=1.0, last_entry=62, first_entry=3, exit_bar=72, stop_gap=0.0005)
SURGES = (0.02, 0.03, 0.04)
MODES = ("break", "hold")
SIDES = ("long", "short")


def _manage(O, H, L, C, s0, entry, stop, B, mode, p):
    """Walk the trade bar by bar. A bar that touches both the stop and the target counts as stopped. Returns (gross R, half sold)."""
    R = entry - stop
    half, r1, cur, leg2 = False, 0.0, stop, None
    for j in range(s0, p["exit_bar"] + 1):
        if L[j] <= cur:
            leg2 = (cur if (j == s0 and mode == "break") else min(O[j], cur)) - SLIP * abs(cur)
            break
        if not half and H[j] >= B:
            px = B if (j == s0 and mode == "break") else max(O[j], B)
            half, r1, cur = True, (px - entry) / R, max(cur, entry)
        if half:
            cur = max(cur, L[max(s0, j - 2):j + 1].min())
    if leg2 is None:
        leg2 = C[p["exit_bar"]] - SLIP * abs(C[p["exit_bar"]])
    g = (0.5 * r1 + 0.5 * (leg2 - entry) / R) if half else (leg2 - entry) / R
    return g, half


def scan_day(O, H, L, C, cv, cva, sgn, mode, surge, p=P):
    """One day of one stock in 'x space' (x = price for long, -price for short). Returns a dict or None.
    Only bars before the entry decide the setup. In 'break' mode the entry bar gives just the trigger price and its own low can still
    stop the trade out; in 'hold' mode the signal bar is complete and the entry is the next open."""
    pm = np.minimum.accumulate(L)
    st = dict(B=-1e18, iB=-1, C=1e18, iC=-1, dead=False)

    def surged():
        if st["iB"] < 0:
            return False
        A = pm[st["iB"]]
        rng = st["B"] - A
        return rng > 0 and rng / abs(A) >= surge

    def build(entry, s0):
        Cc, B = st["C"], st["B"]
        entry = entry + SLIP * abs(entry)
        stop = Cc - p["stop_gap"] * abs(Cc)
        R = entry - stop
        if R <= 0:
            return None
        rk = R / abs(entry)
        if rk < p["min_risk"] or rk > p["max_risk"] or (B - entry) < p["min_room"] * R:
            return None
        A = pm[st["iB"]]
        rng = B - A
        rv = cv[st["iB"]] / cva[st["iB"]] if cva[st["iB"]] > 0 else np.nan
        g, half = _manage(O, H, L, C, s0, entry, stop, B, mode, p)
        return dict(k=int(s0), entry=float(sgn * entry), stop=float(sgn * stop), t1=float(sgn * B), risk=float(rk * 100), rvol=float(rv),
                    surge=float(rng / abs(A) * 100), pb=float((B - Cc) / rng), R=float(g), half=int(half), ret=float(g * rk * 100), kB=int(st["iB"]))

    for i in range(0, p["last_entry"] + 1):
        if mode == "break" and not st["dead"] and st["iC"] >= 0 and i >= p["first_entry"] and surged() \
                and (i - 1) - st["iB"] >= p["min_bars"] and (i - 1) - st["iC"] >= p["hold_bars"]:
            trig = H[i - 3:i].max()
            if H[i] >= trig:
                t = build(max(O[i], trig), i)
                if t:
                    return t
        # take bar i into the state
        if H[i] > st["B"]:
            st.update(B=H[i], iB=i, C=1e18, iC=-1, dead=False)
            continue
        if L[i] < st["C"]:
            st.update(C=L[i], iC=i)
        if st["dead"] or st["iB"] < 0 or not surged():
            continue
        if (st["B"] - st["C"]) / (st["B"] - pm[st["iB"]]) > p["max_pb"]:
            st["dead"] = True
            continue
        if mode == "hold" and i - st["iB"] >= p["min_bars"] and i - st["iC"] >= p["hold_bars"] and i >= p["first_entry"] \
                and C[i] > O[i] and L[i] > st["C"] and (C[i] - st["C"]) <= 0.5 * (st["B"] - st["C"]) and i + 1 <= p["last_entry"]:
            t = build(O[i + 1], i + 1)
            if t:
                return t
    return None


def xspace(o, h, l, c, sg):
    """Short trades are long trades on the negated prices (the high of the bar becomes minus the low)."""
    return (o, h, l, c) if sg == 1 else (-o, -l, -h, -c)


def prep(df):
    """df: index ts, columns o h l c v (paise ints). Returns per-day arrays or None."""
    d = df.sort_index()
    day = d.index.normalize()
    k = ((d.index.hour * 60 + d.index.minute) - 555) // 5
    ok = (k >= 0) & (k < NB)
    d, day, k = d[ok], day[ok], np.asarray(k)[ok]
    ud, di = np.unique(day.values, return_inverse=True)
    nd = len(ud)
    if nd < 30:
        return None
    arr = {c: np.full((nd, NB), np.nan) for c in "ohlc"}
    vol = np.zeros((nd, NB))
    for c in "ohlc":
        arr[c][di, k] = d[c].values / 100.0
    vol[di, k] = d["v"].values
    cnt = np.isfinite(arr["c"]).sum(1)
    for r in range(nd):  # fill small holes with the last close
        if 72 <= cnt[r] < NB:
            cl = pd.Series(arr["c"][r]).ffill().bfill().values
            for c in "ohl":
                m = ~np.isfinite(arr[c][r])
                arr[c][r][m] = cl[m]
            arr["c"][r] = cl
    good = cnt >= 72
    val = np.where(good, (np.nan_to_num(arr["c"]) * vol).sum(1) / 1e7, np.nan)
    cumv = np.cumsum(vol, axis=1)
    return ud, arr, cumv, val, good


def run_stock(sym, df, variants):
    pr = prep(df)
    if pr is None:
        return []
    ud, a, cumv, val, good = pr
    nd = len(ud)
    out = []
    ser = pd.Series(val)
    avg_val = ser.shift(1).rolling(20, min_periods=10).mean().values
    for r in range(10, nd):
        if not good[r] or not np.isfinite(avg_val[r]):
            continue
        lo = max(0, r - 20)
        cva = np.nanmean(cumv[lo:r][good[lo:r]], axis=0) if good[lo:r].sum() >= 10 else None
        if cva is None:
            continue
        o, h, l, c = a["o"][r], a["h"][r], a["l"][r], a["c"][r]
        rng = (h.max() - l.min()) / max(l.min(), 1e-9)
        if rng < SURGES[0]:
            continue
        prev = a["c"][r - 1][-1] if good[r - 1] else np.nan
        gap = (o[0] / prev - 1) * 100 if np.isfinite(prev) and prev > 0 else np.nan
        for side in SIDES:
            sg = 1 if side == "long" else -1
            O, H, L, C = xspace(o, h, l, c, sg)
            for mode in MODES:
                for sv in SURGES:
                    t = scan_day(O, H, L, C, cumv[r], cva, sg, mode, sv)
                    if t:
                        t.update(sym=sym, day=str(ud[r])[:10], side=side, mode=mode, sv=sv, gap=gap, avgval=float(avg_val[r]), price=float(c[0]))
                        out.append(t)
    return out


def stats(t):
    if len(t) == 0:
        return dict(n=0)
    net = t["R"] - COST * t["entry"].abs() / (t["entry"] - t["stop"]).abs()
    w = net[net > 0].sum()
    ls = -net[net < 0].sum()
    ret_net = t["ret"] - COST * 100
    return dict(n=int(len(t)), win=round(float((net > 0).mean() * 100), 1), pf_gross=round(float(t["R"][t["R"] > 0].sum() / max(-t["R"][t["R"] < 0].sum(), 1e-9)), 2),
                pf=round(float(w / ls), 2) if ls > 0 else None, r_gross=round(float(t["R"].mean()), 3), r_net=round(float(net.mean()), 3),
                ret_net=round(float(ret_net.mean()), 3), half=round(float(t["half"].mean() * 100), 0))


def hours(k):
    return pd.cut(k, [0, 12, 24, 36, 48, 70], right=False, labels=["9:15-10:15", "10:15-11:15", "11:15-12:15", "12:15-13:15", "13:15-14:30"])


def summarise(T):
    res = []
    for (side, mode, sv), g in T.groupby(["side", "mode", "sv"]):
        row = dict(side=side, mode=mode, surge=int(sv * 100), liq={})
        for L in (10, 20, 50):
            x = g[(g.avgval >= L) & (g.price >= 20)]
            row["liq"][str(L)] = stats(x)
        x = g[(g.avgval >= 20) & (g.price >= 20)].copy()
        if len(x):
            x["year"] = x["day"].str[:4]
            row["years"] = {y: stats(z) for y, z in x.groupby("year")}
            row["hours"] = {str(h): stats(z) for h, z in x.groupby(hours(x["k"].values), observed=True)}
            rb = pd.cut(x["rvol"], [0, 1, 2, 4, 1e9], labels=["under 1x", "1-2x", "2-4x", "over 4x"])
            row["rvol"] = {str(b): stats(z) for b, z in x.groupby(rb, observed=True)}
            mid = x["day"].sort_values().iloc[len(x) // 2]
            row["halves"] = {"earlier": stats(x[x.day < mid]), "later": stats(x[x.day >= mid]), "split": mid}
            row["per_month"] = round(len(x) / max(1, x["day"].str[:7].nunique()), 1)
        res.append(row)
    return res


def main():
    t0 = time.time()
    f = DATA / "abcd_5m.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    df = pd.read_parquet(f)
    df["sym"] = df["sym"].astype(str)
    syms = sorted(df["sym"].unique())
    print("bars", len(df), "stocks", len(syms), "from", df.index.min(), "to", df.index.max(), flush=True)
    rows = []
    for k, (s, g) in enumerate(df.groupby("sym"), 1):
        rows += run_stock(s, g[["o", "h", "l", "c", "v"]], None)
        if k % 100 == 0:
            print(f"{k}/{len(syms)} stocks, {len(rows)} trades, {int(time.time() - t0)} s", flush=True)
    if not rows:
        print("no trades")
        sys.exit(1)
    T = pd.DataFrame(rows)
    T.to_csv(DATA / "abcd_trades.csv.gz", index=False)
    res = summarise(T)
    out = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), stocks=len(syms),
               first=str(df.index.min())[:10], last=str(df.index.max())[:10], cost_pct=COST * 100, slip_pct=SLIP * 100, params={k: v for k, v in P.items()}, variants=res,
               note="R = risk units. Slippage 0.05% per market-type fill is inside every R; net also takes off 0.08% charges. 'liq' keys are the minimum 20-day average traded value in crore. All 12 variants are shown; picking the best one afterwards would flatter it.")
    (OUT / "abcd_bt.json").write_text(json.dumps(out, separators=(",", ":")))
    print("saved abcd_bt.json,", len(T), "trades,", int(time.time() - t0), "s")
    for r in res:
        s = r["liq"]["20"]
        print(f'{r["side"]:5} {r["mode"]:5} surge {r["surge"]}%  liq20: n={s.get("n")} win={s.get("win")} pf={s.get("pf")} R net={s.get("r_net")}')


if __name__ == "__main__":
    main()
