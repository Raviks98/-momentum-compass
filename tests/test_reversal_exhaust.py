import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402
import reversal_cutoff as RC  # noqa: E402
import reversal_exhaust as RE  # noqa: E402
from test_reversal_replay import make  # noqa: E402


def test_rsi_low_when_falling_and_high_when_rising():
    n = 3 * 75
    fall = (100 * 0.995 ** np.arange(n)).astype(np.float32).reshape(1, 3, 75)
    rise = (100 * 1.005 ** np.arange(n)).astype(np.float32).reshape(1, 3, 75)
    assert RE.rsi_series(fall)[0, 2, 40] < 10 and RE.rsi_series(rise)[0, 2, 40] > 90


def test_filters_split_the_baseline_trades_exactly():
    df = make(nst=160, nd=240)
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    tr = np.zeros(len(days), bool); tr[:cut] = True
    F = L.features(A, valid, avgval, prevc, dvol, cumv, 12)
    s, _ = RL.market_series(F, A, {}, days, 12)
    masks = RE.filter_masks(A)
    rows = RE.study(F, s["trend5"], tr, cut, masks)
    base = RC.study(F, s["trend5"], tr, cut, -1.0)
    for r, b in zip(rows, base):
        assert r["filters"]["none"]["kept_train"].get("trades", 0) == b["on_train"].get("trades", 0)       # the baseline equals the cut-off study
        for k in "ABCD":
            fe = r["filters"][k]
            for part in ("train", "test"):
                assert fe[f"kept_{part}"].get("trades", 0) + fe[f"dropped_{part}"].get("trades", 0) == r["filters"]["none"][f"kept_{part}"].get("trades", 0)
