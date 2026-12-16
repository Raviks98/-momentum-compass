import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import ledger  # noqa: E402


def test_open_swing_trade_keeps_latest_price():
    ix = pd.date_range("2026-12-15 09:15", periods=12, freq="60min", tz="Asia/Kolkata")
    c = np.linspace(100, 104, 12)
    d = pd.DataFrame(dict(open=c - .2, high=c + .5, low=c - .5, close=c, volume=1000.0, e9=c, e21=c - 1), index=ix)
    e = dict(id="x", tf="2h", s="AAA", b=str(ix[3]), e=float(c[3]), st=float(c[3] - 3), t2=float(c[3] + 6),
             t3=float(c[3] + 9), ts=0, o="open", done=False, sw=True)
    entries = [e]
    ledger.settle(entries, "2h", lambda s: d, 20, pd.Timestamp("2026-12-16 11:00", tz="Asia/Kolkata"))
    assert e["o"] == "open"
    assert e["lp"] == round(float(c[-1]), 2)
    assert e["lb"].startswith("2026-12-15")
