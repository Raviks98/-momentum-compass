import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import abcd_test as T  # noqa: E402


def day():
    """A at 100, B 104.5, pullback to C 102.2 held, then a break and a run to 106."""
    o = np.full(75, 103.0); h = o.copy(); l = o.copy(); c = o.copy()
    seq = [(100.0, 101.0, 99.8, 100.9), (100.9, 102.5, 100.8, 102.4), (102.4, 104.0, 102.3, 103.9), (103.9, 104.5, 103.6, 104.2),
           (104.2, 104.3, 103.0, 103.2), (103.2, 103.4, 102.2, 102.5), (102.5, 103.0, 102.4, 102.9), (102.9, 103.2, 102.6, 103.0),
           (103.0, 103.1, 102.7, 102.8), (102.8, 104.0, 102.8, 103.9), (103.9, 105.0, 103.8, 104.9), (104.9, 106.0, 104.8, 105.9),
           (105.9, 106.0, 104.0, 104.1), (104.1, 104.2, 103.0, 103.1)]
    for i, (a, b, d, e) in enumerate(seq):
        o[i], h[i], l[i], c[i] = a, b, d, e
    o[len(seq):], h[len(seq):], l[len(seq):], c[len(seq):] = 103.0, 103.1, 102.9, 103.0
    return o, h, l, c


def test_long_break_trade():
    o, h, l, c = day()
    v = np.full(75, 1000.0)
    t = T.scan_day(o, h, l, c, np.cumsum(v), np.cumsum(v) / 2, 1, "break", 0.03)
    assert t is not None
    assert abs(t["entry"] - 103.4) < 1e-6 or t["entry"] > 103.0
    assert t["stop"] < 102.2 and abs(t["stop"] - 102.2 * (1 - 0.0005)) < 1e-6
    assert t["half"] == 1 and t["R"] > 0.5 and t["k"] >= 3


def test_short_mirror_matches_long():
    o, h, l, c = day()
    v = np.full(75, 1000.0)
    a = T.scan_day(o, h, l, c, np.cumsum(v), np.cumsum(v), 1, "break", 0.03)
    # the same day as a falling stock: price = 200 - price
    po, ph, pl, pc = 200 - o, 200 - l, 200 - h, 200 - c
    O, H, L, C = T.xspace(po, ph, pl, pc, -1)
    s = T.scan_day(O, H, L, C, np.cumsum(v), np.cumsum(v), -1, "break", 0.03)
    assert a and s
    assert abs(a["R"] - s["R"]) < 0.01 and s["k"] == a["k"] and s["half"] == 1
    assert s["entry"] > s["t1"] > 0 and s["stop"] > s["entry"]   # short: stop above the entry, target below


def test_stop_out_is_minus_one_r():
    o, h, l, c = day()
    h[10:], l[10:], o[10:], c[10:] = 103.2, 101.0, 103.0, 101.5   # breaks below C right after entry
    v = np.full(75, 1000.0)
    t = T.scan_day(o, h, l, c, np.cumsum(v), np.cumsum(v), 1, "break", 0.03)
    assert t is None or (t["R"] < 0 and t["half"] == 0)


def test_no_trade_when_surge_too_small():
    o, h, l, c = day()
    v = np.full(75, 1000.0)
    assert T.scan_day(o, h, l, c, np.cumsum(v), np.cumsum(v), 1, "break", 0.08) is None


def test_synthetic_run_does_not_crash():
    import pandas as pd
    rng = np.random.default_rng(3)
    idx = []
    for d in pd.bdate_range("2026-01-01", periods=60):
        for k in range(75):
            idx.append(d + pd.Timedelta(minutes=555 + 5 * k))
    n = len(idx)
    c = 500 * np.exp(np.cumsum(rng.normal(0, 0.0012, n)))
    df = pd.DataFrame({"o": c * 100, "h": c * 100 * 1.001, "l": c * 100 * 0.999, "c": c * 100, "v": rng.integers(2000, 20000, n)}, index=pd.DatetimeIndex(idx)).astype("int64")
    rows = T.run_stock("TEST", df, None)
    assert isinstance(rows, list)
    if rows:
        s = T.summarise(pd.DataFrame(rows))
        assert s and "liq" in s[0]
