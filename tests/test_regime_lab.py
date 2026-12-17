import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import regime_lab as R  # noqa: E402


def test_regime_limits_use_train_days_only():
    v = np.r_[np.linspace(-1, 1, 100), np.full(20, 50.0)]
    tr = np.r_[np.ones(100, bool), np.zeros(20, bool)]
    up, dn, hi, lo = R.regime_masks(v, tr)
    assert 0.4 < hi < 0.6 and -0.6 < lo < -0.4      # the 50s in the test part do not move the limits
    assert up[-1] and not dn[-1]


def test_index_bars_line_up_with_days():
    days = pd.bdate_range("2026-03-02", periods=5).values
    idx = (days[:, None] + (np.arange(75) * 5 + 555)[None, :].astype("timedelta64[m]")).ravel()
    n = len(idx)
    df = pd.DataFrame({"o": np.arange(n, dtype=float), "h": np.arange(n) + 1.0, "l": np.arange(n) - 1.0, "c": np.arange(n) + 0.5, "name": "NIFTY 50"}, index=pd.DatetimeIndex(idx))
    a = R.idx_arrays(df, days)["NIFTY 50"]
    assert a["o"].shape == (5, 75) and a["o"][1, 0] == 75 and a["c"][4, 74] == n - 1 + 0.5
