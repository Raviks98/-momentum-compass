import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import alpha_combo as AC  # noqa: E402
import alpha_lab as AL  # noqa: E402
from test_alpha_lab import make  # noqa: E402


def prep(df):
    P = AL.build_panel(df)
    P["m5"] = (1 + P["ew"]).rolling(5).apply(np.prod, raw=True) - 1
    tr = P["m5"][P["m5"].index <= AL.TRAIN_END].dropna()
    edges = {q: float(np.quantile(tr, q)) for q in AC.REGIME_Q if q < 1}
    return P, edges


def test_select_takes_the_lowest_scores_and_slot_curve_is_consistent():
    s = pd.DataFrame(np.tile(np.arange(150.0), (3, 1)))
    s.iloc[1, :60] = np.nan                       # too few scored stocks that day
    m = AC.select(s, 10)
    assert m[0].sum() == 10 and m[0, :10].all() and m[1].sum() == 0 and m[2].sum() == 10
    c = np.array([0.1, np.nan, -0.05, 0.02, np.nan, 0.0])
    curve = AC.slot_curve(c, 3)
    assert abs(curve[0] - (1.1 + 1 + 1) / 3) < 1e-12 and curve[-1] > 0
    assert abs(AC.max_dd(np.array([1.0, 1.2, 0.9, 1.0])) + 25.0) < 1e-9


def test_finds_a_planted_reversal_in_weak_markets_and_nothing_in_noise():
    P, edges = prep(make(nst=150, nd=1500, seed=6, rev=0.5))
    score = AC.score_frame(P)
    r = AC.run_variant(P, score, 1.0, 25, 3, edges)
    assert r["train"]["avg_net_pct"] > 0.3 and r["later"]["avg_net_pct"] > 0.3 and r["later"]["cohort_t"] > 3
    P2, e2 = prep(make(nst=150, nd=1500, seed=7, rev=0.0))
    n = AC.run_variant(P2, AC.score_frame(P2), 0.33, 25, 5, e2)
    assert n["later"]["avg_net_pct"] < 0.1 and not AC.passes(dict(train=n["train"], later=n["later"]))
