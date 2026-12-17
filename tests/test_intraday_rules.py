import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import intraday_rules as IR  # noqa: E402
from test_reversal_replay import make  # noqa: E402


def one(h, l, ie=2, e=100.0, s=98.0, cx=100.0):
    Hm, Lm = np.full((1, 75), 100.5), np.full((1, 75), 99.5)
    for k, v in h.items():
        Hm[0, k] = v
    for k, v in l.items():
        Lm[0, k] = v
    return {x: float(v[0]) for x, v in IR.follow(Hm, Lm, np.array([ie]), np.array([e]), np.array([s]), np.array([cx])).items()}


def test_follow_stop_target_break_even_and_same_bar_conflict():
    r = one({5: 104.5}, {})                      # 2R (r = 2) reached
    assert r["rr1"] == 1.0 and r["rr2"] == 2.0 and r["be2"] == 2.0 and r["eod"] == 0.0
    r = one({}, {5: 97.5})                       # stop hit, nothing else
    assert r["eod"] == -1.0 and r["rr1"] == -1.0 and r["be2"] == -1.0
    r = one({5: 105.0}, {5: 97.0})               # same bar: stop first
    assert r["rr1"] == -1.0 and r["rr2"] == -1.0
    r = one({4: 102.5}, {8: 99.9})               # 1R, then back to the entry price: break-even
    assert r["rr1"] == 1.0 and r["be2"] == 0.0 and r["rr2"] == 0.0
    r = one({}, {}, cx=101.0)                    # nothing hit: closes at the exit price
    assert abs(r["eod"] - 0.5) < 1e-9 and abs(r["rr2"] - 0.5) < 1e-9


def test_signals_do_not_use_bars_after_them():
    df = make(nst=3, nd=120, seed=11)
    syms, days, A = L.build(df)
    arr = [A[x][0].astype(float) for x in "ohlcv"]
    full = IR.rules(IR.features(*arr))
    cut = [a.copy() for a in arr]
    for a in cut[:4]:
        a[-1, 41:] = np.nan
    cut[4][-1, 41:] = 0
    part = IR.rules(IR.features(*cut))
    assert full.keys() == part.keys() and len(full) >= 30
    for name in full:
        a, b = full[name][0][-1, :41], part[name][0][-1, :41]
        assert (a == b).all(), name
        sa, sb = full[name][1][-1, :41][a], part[name][1][-1, :41][b]
        assert np.allclose(sa, sb, equal_nan=True), name


def test_run_counts_are_consistent():
    df = make(nst=40, nd=200, seed=2)
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    elig = valid & np.isfinite(avgval) & (avgval >= L.MIN_VAL) & (A["o"][:, :, 0] >= L.MIN_PRICE)
    F = IR.features(*(A[x][0].astype(float) for x in "ohlcv"))
    tr = IR.stock_trades(F, elig[0])
    assert tr
    for (rule, trend), (d, rk, res) in tr.items():
        assert len(d) == len(np.unique(d))                      # one trade per day
        assert (rk >= IR.MIN_RISK).all() and (rk <= IR.MAX_RISK).all()
        assert all(len(v) == len(d) for v in res.values())
    if ("ORB 15 min", "none") in tr and ("ORB 15 min", "I") in tr:
        assert len(tr[("ORB 15 min", "I")][0]) <= len(tr[("ORB 15 min", "none")][0])
