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


def test_stop_exit_cases():
    o = np.full(75, 100.0); l = np.full(75, 99.0)
    assert RR.stop_exit(o, l, 12, 72, 95.0) == (100.0, False)               # never reached: sold at the 15:15 open
    l2 = l.copy(); l2[30] = 94.0
    assert RR.stop_exit(o, l2, 12, 72, 95.0) == (95.0, True)                # reached inside a bar: sold at the stop
    o2 = o.copy(); o2[30] = 93.0
    assert RR.stop_exit(o2, l2, 12, 72, 95.0) == (93.0, True)               # opened below the stop: sold at the open
    l3 = l.copy(); l3[12] = 94.0
    assert RR.stop_exit(o, l3, 12, 72, 95.0)[1] is True                     # hit in the entry bar itself
    l4 = l.copy(); l4[72] = 50.0
    assert RR.stop_exit(o, l4, 12, 72, 95.0)[1] is False                    # the 15:15 bar is the exit, not a stop test


def test_stop_study_is_consistent_with_the_plain_trades():
    df = make()
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    rows, meta = RR.trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut)
    out = RR.build(rows, meta, "a", "b", "c", "d")
    v = {x["key"]: x for x in out["stops"]["variants"]}
    assert v["none"]["all"]["trades"] == len(rows)
    assert abs(v["none"]["all"]["avg_net_pct"] - out["summary"]["all"]["avg_net_pct"]) < 0.002     # no stop = the plain list
    assert all(len(t) == 16 for t in out["trades"])
    assert v["low"]["all"]["stopped_pct"] >= v["low6"]["all"]["stopped_pct"]                        # a wider stop is hit less often
    assert all(r["v"]["low"][2] <= r["ent"] + 1e-6 for r in rows)                                    # the stop is never above the entry


def test_ranks_and_cap_study():
    df = make()
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    rows, meta = RR.trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut)
    byd = {}
    for r in rows:
        byd.setdefault(r["date"], []).append(r)
    for g in byd.values():
        assert sorted(r["rank"] for r in g) == list(range(1, len(g) + 1)) and sorted(r["rank_pct"] for r in g) == list(range(1, len(g) + 1))
        assert all(r["nq"] == len(g) for r in g)
        first = min(g, key=lambda r: r["rank"])
        assert first["z"] == min(r["z"] for r in g)                                   # rank 1 = the biggest fall in units
    out = RR.build(rows, meta, "a", "b", "c", "d")
    c = {x["key"]: x for x in out["caps"]}
    n = lambda k: c[k]["train"].get("trades", 0) + c[k]["test"].get("trades", 0)
    assert n("all") == len(rows) and n("top_units") == sum(min(len(g), 10) for g in byd.values()) and n("top_units") + n("rest") == len(rows)
