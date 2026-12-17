import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402
import reversal_cutoff as RC  # noqa: E402
import reversal_replay as RR  # noqa: E402
from test_reversal_replay import make  # noqa: E402


def test_cutoff_study_matches_the_replay_and_nests():
    df = make(nst=200, nd=260)
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    tr = np.zeros(len(days), bool); tr[:cut] = True
    F = L.features(A, valid, avgval, prevc, dvol, cumv, 12)
    s, _ = RL.market_series(F, A, {}, days, 12)
    rows = RC.study(F, s["trend5"], tr, cut, -1.0)
    rep, _ = RR.trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut)
    q25 = [r for r in rows if r["q"] == 0.25][0]
    assert q25["on_train"].get("trades", 0) == sum(r["part"] == "train" for r in rep)
    assert q25["on_test"].get("trades", 0) == sum(r["part"] == "test" for r in rep)
    n = [r["on_train"].get("trades", 0) for r in rows]
    assert n == sorted(n)                                       # a looser limit never has fewer trades
    tot = [(r["on_train"].get("trades", 0) + r["off_train"].get("trades", 0)) for r in rows]
    assert len(set(tot)) == 1                                   # on + off days always make up the same set of trades
