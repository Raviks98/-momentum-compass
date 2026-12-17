import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import alpha_combo as AC  # noqa: E402
import alpha_lab as AL  # noqa: E402
import alpha_picks as AP  # noqa: E402
from test_alpha_lab import make  # noqa: E402


def prep(df):
    P = AL.build_panel(df)
    P["m5"] = (1 + P["ew"]).rolling(5).apply(np.prod, raw=True) - 1
    tm = P["m5"][P["m5"].index <= AL.TRAIN_END].dropna()
    edges = {"weak": float(np.quantile(tm, 0.33)), "strong": float(np.quantile(tm, 0.67))}
    score = AC.score_frame(P)
    sv = score.values[score.index <= AL.TRAIN_END]
    thr = float(np.quantile(sv[np.isfinite(sv)], AP.EXTREME_Q))
    return P, score, edges, thr, AP.gate_mask(P, edges)


def test_planted_reversal_found_with_two_picks_and_skipping_cuts_trades():
    P, score, edges, thr, gates = prep(make(nst=150, nd=1500, seed=6, rev=0.5))
    all_ = AP.variant(P, score, gates, thr, "every day", 2, 3, False)
    sk = AP.variant(P, score, gates, thr, "every day", 2, 3, True)
    assert all_["train"]["avg_net_pct"] > 0.3 and all_["later"]["avg_net_pct"] > 0.3 and all_["later"]["day_t"] > 3
    assert all_["train"]["trades"] <= 2 * all_["train"]["trade_days"]                  # never more than 2 trades a day
    assert sk["train"]["trades"] < all_["train"]["trades"]
    ctl = AP.control(P, score, gates, "every day", 3)
    assert ctl["later"]["avg_net_pct"] > 0.3                                              # the whole top 50 carries the planted effect
    assert AP.cost_for(1) < AP.cost_for(3)


def test_noise_does_not_pass_and_gates_nest():
    P, score, edges, thr, gates = prep(make(nst=150, nd=1500, seed=7, rev=0.0))
    ctl = AP.control(P, score, gates, "weak market", 5)
    r = AP.variant(P, score, gates, thr, "weak market", 2, 5, False)
    assert not AP.passes(r, ctl)
    assert gates["weak market"].sum() < gates["not a strong market"].sum() < gates["every day"].sum()
