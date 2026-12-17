import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import alpha_combo as AC  # noqa: E402
import alpha_lab as AL  # noqa: E402
import alpha_picks as AP  # noqa: E402
import alpha_quality as AQ  # noqa: E402
from test_alpha_lab import make  # noqa: E402


def test_pickers_choose_inside_the_pool_as_described():
    D, N = 3, 120
    score = pd.DataFrame(np.tile(np.arange(N) / N, (D, 1)))
    pool = AC.select(score, 50)
    quiet = pd.DataFrame(np.tile(np.arange(N)[::-1].astype(float), (D, 1)))      # the 50th stock is the quietest in the pool
    M = dict(quiet=quiet, group=quiet * 0 + 1, both=quiet)
    P = {}
    m = AQ.pick_mask(P, score, M, pool, "quiet", 2)
    assert m[0].sum() == 2 and m[0, 48] and m[0, 49]
    b = AQ.pick_mask(P, score, M, pool, "band", 2)
    assert b[0].sum() == 2 and b[0, 10] and b[0, 11]                            # ranks 11 and 12
    k1 = AQ.pick_mask(P, score, M, pool, "best score", 1)
    assert k1[0, 0] and k1[0].sum() == 1


def test_group_metric_and_noise_does_not_pass():
    P = AL.build_panel(make(nst=150, nd=1500, seed=7, rev=0.0))
    P["m5"] = (1 + P["ew"]).rolling(5).apply(np.prod, raw=True) - 1
    tm = P["m5"][P["m5"].index <= AL.TRAIN_END].dropna()
    edges = {"weak": float(np.quantile(tm, 0.33)), "strong": float(np.quantile(tm, 0.67))}
    gmap = {s: f"G{i % 6}" for i, s in enumerate(P["c"].columns)}
    M = AQ.metrics(P, gmap)
    r3 = (P["c"] / P["c"].shift(3) - 1)
    d = P["c"].index[700]
    mem = [s for s in P["c"].columns if gmap[s] == "G0" and P["elig"].loc[d, s]]
    expect = -(r3.loc[d, mem] - r3.loc[d, mem].median())
    assert np.allclose(M["group"].loc[d, mem].values.astype(float), expect.values.astype(float), atol=1e-6)
    score = AC.score_frame(P)
    gates = AP.gate_mask(P, edges)
    ctl = AP.control(P, score, gates, "weak market", 5)
    for picker in AQ.PICKERS:
        r = AQ.variant(P, score, M, gates, "weak market", picker, 2, 5)
        assert not AP.passes(r, ctl)
        assert r["train"]["trades"] <= 2 * r["train"]["trade_days"]
