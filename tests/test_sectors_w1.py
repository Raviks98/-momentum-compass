import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import numpy as np
import pandas as pd
import sectors


def frame(n=80, step=1.0):
    c = 100 + np.arange(n) * step
    return pd.DataFrame(dict(open=c, high=c + 1, low=c - 1, close=c, volume=np.full(n, 1e6)))


def test_one_week_move_is_last_column():
    out = sectors.build({"AAA": frame()}, {"AAA"}, {"AAA": "Steel"}, {"AAA": 90}, {}, [], 0)
    row = out["groups"]["Steel"][0]
    assert len(row) == 14
    c = frame().close
    assert row[13] == round((c.iloc[-1] / c.iloc[-6] - 1) * 100, 2)
    assert row[10] == 90 and row[0] == "AAA"
