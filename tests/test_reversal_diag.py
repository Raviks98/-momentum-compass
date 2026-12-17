import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402
import reversal_cutoff as RC  # noqa: E402
import reversal_diag as RD  # noqa: E402
from test_reversal_replay import make  # noqa: E402


def setup():
    df = make(nst=200, nd=260)
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    tr = np.zeros(len(days), bool); tr[:cut] = True
    F = L.features(A, valid, avgval, prevc, dvol, cumv, 12)
    s, _ = RL.market_series(F, A, {}, days, 12)
    return A, F, s, tr, cut


def test_fall_shares_add_up_and_buckets_partition_the_trades():
    A, F, s, tr, cut = setup()
    M = RD.measures(A, F)
    ok = F["elig"] & (F["z"] <= -0.75)
    tot = M["sh"]["F1"] + M["sh"]["F2"] + M["sh"]["F3"]
    assert np.allclose(tot[ok], 1.0, atol=1e-4)                 # the three parts of the morning make the whole fall
    r = RD.run(F, s["trend5"], tr, cut, M, 0.25)
    base = r["baseline"]
    ref = RC.study(F, s["trend5"], tr, cut, -1.0)
    q25 = [x for x in ref if x["q"] == 0.25][0]
    assert base["train"]["trades"] == q25["on_train"]["trades"] and base["test"]["trades"] == q25["on_test"]["trades"]
    by = {}
    for g in r["groups"]:
        by.setdefault(g["measure"], []).append(g)
    for meas, gs in by.items():
        if gs[0]["family"] == "H":
            continue
        for part in ("train", "test"):
            assert sum(g[part].get("trades", 0) for g in gs) == base[part]["trades"], meas   # buckets of a measure cover every trade once
    assert all(0 <= g["train"].get("retention_pct", 0) <= 100 for g in r["groups"])
    h = [g for g in r["groups"] if g["family"] == "H"]
    assert sum(g["train"].get("trades", 0) for g in h) >= base["train"]["trades"]        # the bands from 0.75 up contain every baseline trade (z of 1.0 and more)
