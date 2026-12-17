"""Alpha lab: which plain mathematical measures of a stock's recent behaviour predict its next 1 to 10 days of returns?
Everything is computed point-in-time at each day's close. Entry at the next day's open, exit at the close h days later (h = 1, 3, 5, 10), delivery
costs 0.3% per round trip. For each measure and each market state (all days, weak, middle, strong market over 5 days) it records the daily rank
correlation with the forward return (IC), its t-value (adjusted for overlapping windows), the yearly consistency, and what the best-ranked or
worst-ranked tenth earns after costs. Measures: multi-horizon returns scaled by volatility, distance from highs and lows, volume and range
expansion, close location, gap, a variance ratio (trend versus reversal), the entropy of up/down days, an Ornstein-Uhlenbeck spread against the
equal-weight market, and an alpha-beta (Kalman) trend filter.
The most recent year of data is held out and never touched here (HOLD_START); it is for one final test of whatever survives.
Input: dhan_out5/alpha_daily.parquet. Output: docs/data/alpha_lab.json. Educational use only."""
import datetime as dt
import json
import warnings
import pathlib
import sys
import time

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "dhan_out5", ROOT / "docs" / "data"
HOLD_START = pd.Timestamp("2025-12-18")
TRAIN_END = pd.Timestamp("2022-12-31")
HORIZONS = (1, 3, 5, 10)
COST = 0.003
MIN_VAL_CR, MIN_PRICE = 10.0, 50.0
REGIMES = ("all", "weak", "middle", "strong")


# ----------------------------------------------------------------------------- panel
def build_panel(df):
    """Wide matrices (days x stocks). Everything after HOLD_START is dropped here, so the held-out year is never seen by the lab."""
    df = df[df.index < HOLD_START]
    P = {}
    for k in "ohlcv":
        P[k] = df.pivot_table(index=df.index, columns="sym", values=k, aggfunc="last").sort_index().astype("float32")
    P["r1"] = P["c"].pct_change(fill_method=None)
    P["r1"] = P["r1"].where(P["r1"].abs() < 0.35)             # splits and bad prints
    val = (P["c"] * P["v"] / 1e7).rolling(20, min_periods=15).mean().shift(1)
    P["elig"] = (val >= MIN_VAL_CR) & (P["c"].shift(1) >= MIN_PRICE)
    P["vol60"] = P["r1"].rolling(60, min_periods=40).std()
    P["ew"] = P["r1"].where(P["elig"]).mean(axis=1).fillna(0.0)
    P["fwd"] = {h: (P["c"].shift(-h) / P["o"].shift(-1) - 1) for h in HORIZONS}
    m5 = (1 + P["ew"]).rolling(5).apply(np.prod, raw=True) - 1
    tr = m5[m5.index <= TRAIN_END].dropna()
    lo, hi = np.quantile(tr, [1 / 3, 2 / 3])
    reg = pd.Series("middle", index=m5.index)
    reg[m5 <= lo], reg[m5 >= hi], reg[m5.isna()] = "weak", "strong", "none"
    P["regime"] = reg
    P["reg_edges"] = (float(lo), float(hi))
    return P


# ----------------------------------------------------------------------------- measures (each is a function of the panel -> days x stocks)
def kalman(z, alpha=0.2, beta=0.02):
    z = z.values.astype(np.float64)
    T, N = z.shape
    lvl, slope = np.full(N, np.nan), np.zeros(N)
    L, S = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for t in range(T):
        zt = z[t]
        new = np.isnan(lvl) & np.isfinite(zt)
        lvl = np.where(new, zt, lvl)
        pred = lvl + slope
        res = np.where(np.isfinite(zt), zt - pred, 0.0)
        have = np.isfinite(lvl)
        lvl = np.where(have, pred + alpha * res, lvl)
        slope = np.where(have, slope + beta * res, slope)
        L[t], S[t] = np.where(have, lvl, np.nan), np.where(have, slope, np.nan)
    return L, S


def measures(P):
    """Yields (name, frame). Frames are computed one at a time to keep memory low."""
    C, O, H, L, V, r1, vol = P["c"], P["o"], P["h"], P["l"], P["v"], P["r1"], P["vol60"]
    for k in (1, 2, 3, 5, 10, 21, 63, 126):
        yield f"Return {k}d, scaled by volatility", (C / C.shift(k) - 1) / (vol * np.sqrt(k))
    yield "Momentum 63d skipping the last 5d", C.shift(5) / C.shift(63) - 1
    yield "Momentum 126d skipping the last 21d", C.shift(21) / C.shift(126) - 1
    yield "Momentum 252d skipping the last 21d", C.shift(21) / C.shift(252) - 1
    hi, lo = C.rolling(252, min_periods=200).max(), C.rolling(252, min_periods=200).min()
    yield "Distance below the 252d high", C / hi - 1
    yield "Distance above the 252d low", C / lo - 1
    yield "Distance below the 63d high", C / C.rolling(63, min_periods=50).max() - 1
    av = V.rolling(20, min_periods=15).mean().shift(1)
    yield "Volume against its 20d average", V / av
    atr = (H - L).rolling(20, min_periods=15).mean().shift(1)
    yield "Day range against its 20d average", (H - L) / atr
    yield "Close location in the day's range", (C - L) / (H - L).where(H > L)
    yield "Gap at the open, scaled by volatility", (O / C.shift(1) - 1) / vol
    yield "Open-to-close move, scaled by volatility", (C / O - 1) / vol
    yield "Down days in the last 5", (r1 < 0).astype("float32").where(r1.notna()).rolling(5).sum()
    yield "20d volatility against 60d volatility", r1.rolling(20, min_periods=15).std() / vol
    v1 = r1.rolling(120, min_periods=80).var()
    r5 = C / C.shift(5) - 1
    yield "Variance ratio (5d), 120d window", r5.rolling(120, min_periods=80).var() / (5 * v1)
    p = (r1 > 0).astype("float32").where(r1.notna()).rolling(20, min_periods=15).mean().clip(0.001, 0.999)
    yield "Entropy of up and down days (20d)", -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    idx = np.log1p(P["ew"]).cumsum()
    x = np.log(C).sub(idx, axis=0)
    x1 = x.shift(1)
    cov = (x * x1).rolling(60, min_periods=45).mean() - x.rolling(60, min_periods=45).mean() * x1.rolling(60, min_periods=45).mean()
    phi = cov / x1.rolling(60, min_periods=45).var(ddof=0)
    yield "Spread against the market: distance from its 60d mean", (x - x.rolling(60, min_periods=45).mean()) / x.rolling(60, min_periods=45).std()
    yield "Spread against the market: speed of return to the mean", phi.clip(-1, 1.2)
    Lv, S = kalman(np.log(C))
    lv = pd.DataFrame(Lv, index=C.index, columns=C.columns)
    sl = pd.DataFrame(S, index=C.index, columns=C.columns)
    yield "Kalman trend slope, scaled by volatility", sl / vol
    yield "Distance from the Kalman level, scaled by volatility", (np.log(C) - lv) / vol


# ----------------------------------------------------------------------------- evaluation
def rank_ic(feat, fwd, mask):
    """Daily Pearson correlation of cross-sectional ranks (a Spearman IC), and the per-day mean forward return of the top and bottom tenth."""
    m = mask & feat.notna() & fwd.notna()
    n = m.sum(axis=1)
    X, Y = feat.where(m).rank(axis=1), fwd.where(m).rank(axis=1)
    xv, yv = X.values.astype(np.float64), Y.values.astype(np.float64)
    xc = xv - np.nanmean(xv, 1, keepdims=True)
    yc = yv - np.nanmean(yv, 1, keepdims=True)
    with np.errstate(all="ignore"):
        ic = np.nansum(xc * yc, 1) / np.sqrt(np.nansum(xc ** 2, 1) * np.nansum(yc ** 2, 1))
        q = X.div(n, axis=0).values
        f = fwd.where(m).values.astype(np.float64)
        top = np.nanmean(np.where(q > 0.9, f, np.nan), 1)
        bot = np.nanmean(np.where(q <= 0.1, f, np.nan), 1)
        allm = np.nanmean(f, 1)
    ok = (n >= 100).values
    return pd.Series(np.where(ok, ic, np.nan), index=feat.index), pd.Series(np.where(ok, top - allm, np.nan), index=feat.index), pd.Series(np.where(ok, bot - allm, np.nan), index=feat.index)


def tval(x, h):
    x = x.dropna()
    n = len(x) / h
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(n))) if len(x) > 30 and x.std() > 0 else 0.0


def evaluate(P, name, feat):
    out = []
    reg = P["regime"]
    train_days = feat.index <= TRAIN_END
    for h in HORIZONS:
        ic, top, bot = rank_ic(feat, P["fwd"][h], P["elig"])
        for rg in REGIMES:
            sel = (reg == rg).values if rg != "all" else (reg != "none").values
            a, b = sel & train_days, sel & ~train_days
            ia, ib = ic[a].dropna(), ic[b].dropna()
            if len(ia) < 100 or len(ib) < 60:
                continue
            sign = 1 if ia.mean() >= 0 else -1
            leg = top if sign > 0 else bot
            yrs = ic[sel].dropna().groupby(ic[sel].dropna().index.year).mean()
            out.append(dict(measure=name, h=h, regime=rg, direction="high" if sign > 0 else "low",
                            train_ic=round(float(ia.mean()), 4), train_t=round(tval(ia, h), 2), val_ic=round(float(ib.mean()), 4), val_t=round(tval(ib, h), 2),
                            years_same_sign=round(float((np.sign(yrs) == sign).mean()), 2), years=int(len(yrs)),
                            val_leg_net_pct=round(float((leg[b].dropna().mean() - COST) * 100), 3), train_leg_net_pct=round(float((leg[a].dropna().mean() - COST) * 100), 3),
                            days_train=int(len(ia)), days_val=int(len(ib))))
    return out


def survivors(rows):
    return [r for r in rows if abs(r["train_t"]) >= 3.5 and np.sign(r["train_ic"]) == np.sign(r["val_ic"]) and abs(r["val_t"]) >= 2 and r["years_same_sign"] >= 0.7
            and r["val_leg_net_pct"] > 0 and r["train_leg_net_pct"] > 0]


def main():
    t0 = time.time()
    f = DATA / "alpha_daily.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    P = build_panel(pd.read_parquet(f))
    print("days", len(P["c"]), "stocks", P["c"].shape[1], "to", str(P["c"].index[-1])[:10], flush=True)
    rows = []
    for name, feat in measures(P):
        rows += evaluate(P, name, feat.astype("float32"))
        print(name, int(time.time() - t0), "s", flush=True)
    sv = survivors(rows)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), first=str(P["c"].index[0])[:10], last=str(P["c"].index[-1])[:10],
               train_to=str(TRAIN_END)[:10], held_out_from=str(HOLD_START)[:10], stocks=int(P["c"].shape[1]), cost_pct=COST * 100, tests=len(rows), survivors=len(sv),
               expected_by_luck=round(len(rows) * 0.0005 * 0.5 * 0.05, 3), regime_edges_pct=[round(x * 100, 2) for x in P["reg_edges"]],
               note="IC = daily rank correlation of the measure with the next h days' return. t-values use non-overlapping equivalent days. 'Leg' = the best (or worst) tenth by the measure, "
                    "after 0.3% costs, minus nothing else (excess over the average stock is already taken out). A survivor needs training |t| of 3.5 or more, the same sign and |t| of 2 or more later, "
                    "70% of years with the same sign, and a positive leg in both periods. The last year of data is held out for one final test.",
               survivors_list=sv, tests_list=sorted(rows, key=lambda r: -abs(r["train_t"]))[:150])
    (OUT / "alpha_lab.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("tests", len(rows), "survivors", len(sv))
    for r in sorted(rows, key=lambda r: -abs(r["train_t"]))[:20]:
        print(f"{r['measure'][:48]:<48} h{r['h']:<2} {r['regime']:<6} {r['direction']:<4} tr {r['train_ic']:+.4f} t{r['train_t']:+.1f} | va {r['val_ic']:+.4f} t{r['val_t']:+.1f} yrs{r['years_same_sign']} leg {r['val_leg_net_pct']:+.2f}")
    print(int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
