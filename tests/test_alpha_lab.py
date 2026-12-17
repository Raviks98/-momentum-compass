import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import alpha_lab as AL  # noqa: E402


def make(nst=120, nd=1500, seed=4, rev=0.35):
    """Daily bars where the next day's move partly reverses today's (a planted effect), so the lab must find it."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=nd)
    parts = []
    for s in range(nst):
        e = rng.normal(0, 0.02, nd)
        r = e.copy()
        r[1:] -= rev * e[:-1]
        c = 300 * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]]
        parts.append(pd.DataFrame({"sym": f"S{s}", "o": o, "h": np.maximum(o, c) * 1.002, "l": np.minimum(o, c) * 0.998, "c": c, "v": rng.integers(2_000_000, 4_000_000, nd).astype(float)}, index=days))
    return pd.concat(parts)


def test_lab_finds_the_planted_reversal_and_not_noise():
    P = AL.build_panel(make())
    feats = dict(AL.measures(P))
    rows = AL.evaluate(P, "Return 1d, scaled by volatility", feats["Return 1d, scaled by volatility"].astype("float32"))
    r = [x for x in rows if x["h"] == 1 and x["regime"] == "all"][0]
    assert r["direction"] == "low" and r["train_t"] < -8 and r["val_t"] < -4 and r["years_same_sign"] >= 0.8
    noise = AL.evaluate(P, "Momentum 252d skipping the last 21d", feats["Momentum 252d skipping the last 21d"].astype("float32"))
    assert max(abs(x["train_t"]) for x in noise if x["regime"] == "all") < 4
    assert AL.survivors(rows)          # the planted effect is net-profitable here, so it passes the rule


def test_no_measure_uses_later_days():
    df = make(nst=40, nd=700)
    full = AL.build_panel(df)
    cut = df.index.unique()[500]
    part = AL.build_panel(df[df.index < cut])
    a, b = dict(AL.measures(full)), dict(AL.measures(part))
    assert len(a) == len(b) >= 27
    for name in a:
        x, y = a[name].loc[part["c"].index[:480]], b[name].loc[part["c"].index[:480]]
        assert np.allclose(x.values.astype(float), y.values.astype(float), equal_nan=True, atol=1e-4, rtol=1e-4), name


def test_held_out_year_is_dropped():
    days = pd.bdate_range("2022-01-03", periods=1100)
    df = pd.DataFrame({"sym": "A", "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.0, "v": 1e6}, index=days)
    P = AL.build_panel(df)
    assert P["c"].index.max() < AL.HOLD_START
