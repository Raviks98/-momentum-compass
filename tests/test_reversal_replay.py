import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402
import reversal_replay as RR  # noqa: E402


def make(nst=120, nd=200, seed=5):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-01", periods=nd)
    idx = (days.values[:, None] + (np.arange(75) * 5 + 555)[None, :].astype("timedelta64[m]")).ravel()
    mk = rng.normal(0, 0.0007, (nd, 75))
    parts = []
    for s in range(nst):
        noise = rng.normal(0, 0.0012, (nd, 75))
        noise[:, :12] *= 12          # big early moves, so some stocks fall a full unit by 10:15
        r = mk + noise
        c = 300 * np.exp(np.cumsum(r.ravel()))
        o = np.r_[c[0], c[:-1]]
        parts.append(pd.DataFrame({"sym": f"S{s}", "o": o * 100, "h": np.maximum(o, c) * 100.5, "l": np.minimum(o, c) * 99.5, "c": c * 100, "v": rng.integers(100000, 900000, len(c))}, index=pd.DatetimeIndex(idx)))
    df = pd.concat(parts)
    for c in "ohlc":
        df[c] = np.rint(df[c]).astype("int32")
    df["v"] = df["v"].astype("int32")
    return df


def test_trades_match_the_lab_rule_counts_and_stats_are_consistent():
    df = make()
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    rows, meta = RR.trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut)
    assert rows
    # the same rule through the lab's own rule grid
    F = L.features(A, valid, avgval, prevc, dvol, cumv, 12)
    s, _ = RL.market_series(F, A, {}, days, 12)
    tr = np.zeros(len(days), bool); tr[:cut] = True
    up, dn, _, _ = RL.regime_masks(s["trend5"], tr)
    grid = L.rule_grid(F, tr & dn, ~tr & dn, minn=1)
    g = [r for r in grid if r["side"] == "long" and r["z"] == -1.0 and r["rvol"] == 0.0 and r["gap"] == "any"][0]
    assert g["n_train"] == sum(r["part"] == "train" for r in rows) and g["n_test"] == sum(r["part"] == "test" for r in rows)
    tr_rows = [r for r in rows if r["part"] == "train"]
    assert abs(g["mean_train"] - np.mean([r["net"] for r in tr_rows])) < 0.01
    out = RR.build(rows, meta, "a", "b", "c", "d")
    sm = out["summary"]["all"]
    assert sm["trades"] == len(rows) == len(out["trades"]) and out["curve"][-1][1] == round(sm["total_pnl"])
    assert sm["max_drawdown"] <= 0 and sm["best_trade"]["pct"] >= sm["worst_trade"]["pct"]
    assert out["summary"]["train"]["trades"] + out["summary"]["test"]["trades"] == sm["trades"]
