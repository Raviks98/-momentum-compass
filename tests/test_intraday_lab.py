import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import intraday_lab as L  # noqa: E402


def make(nst=60, nd=80, seed=0, reversal=0.0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-01", periods=nd)
    idx = (days.values[:, None] + (np.arange(75) * 5 + 555)[None, :].astype("timedelta64[m]")).ravel()
    parts = []
    for s in range(nst):
        r = rng.normal(0, 0.0015, (nd, 75))
        # an early move that partly reverses by the afternoon, so the lab has something real to find
        early = r[:, :12].sum(1)
        r[:, 40:72] -= (reversal * early / 32)[:, None]
        c = 300 * np.exp(np.cumsum(r.ravel()))
        o = np.r_[c[0], c[:-1]]
        parts.append(pd.DataFrame({"sym": f"S{s}", "o": o * 100, "h": np.maximum(o, c) * 100 * 1.0005, "l": np.minimum(o, c) * 100 * 0.9995, "c": c * 100,
                                   "v": rng.integers(100000, 900000, len(c))}, index=pd.DatetimeIndex(idx)))
    return pd.concat(parts)


def test_arrays_and_features():
    df = make()
    syms, days, A = L.build(df)
    assert A["o"].shape == (60, 80, 75)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    assert valid.all() and np.isfinite(avgval[:, 30]).all()
    F = L.features(A, valid, avgval, prevc, dvol, cumv, 12)
    assert F["elig"][:, 30].sum() > 50
    # the exit price is the open of the 15:15 bar
    assert np.allclose(F["fwd"][:, 30], A["o"][:, 30, 72] / A["o"][:, 30, 12] - 1, equal_nan=True)


def test_lab_finds_planted_reversal_in_sample():
    df = make(reversal=1.5)
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    F = L.features(A, valid, avgval, prevc, dvol, cumv, 12)
    D = len(days)
    tr = np.zeros(D, bool); tr[:48] = True
    te = ~tr
    cs = L.cross_section(F, tr, te, minn=30)
    assert cs["ret" if "ret" in cs else "mom"]["train"]["bottom"] > cs["mom"]["train"]["top"] or cs["z"]["train"]["bottom"] > cs["z"]["train"]["top"]
