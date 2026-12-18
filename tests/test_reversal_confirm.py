import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reversal_confirm as RV  # noqa: E402
import reversal_cutoff as RC  # noqa: E402
from test_reversal_diag import setup  # noqa: E402


def test_confirmation_splits_the_baseline_and_enters_late():
    A, F, s, tr, cut = setup()
    dvol = None
    import intraday_lab as L
    from test_reversal_replay import make
    syms, days, A = L.build(make(nst=200, nd=260))
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    bo, bc = RV.basket(A, F["elig"])
    assert bo.shape == (len(days), 75) and bc.shape == bo.shape
    a_ok, b_bar = RV.confirm_days(bo, bc)
    assert ((b_bar == -1) | ((b_bar > RV.J) & (b_bar <= RV.LAST_ENTRY))).all()          # a later entry is after 10:15 and by 11:30
    r = RV.run(A, F, dvol, s["trend5"], tr, cut, a_ok, b_bar, 0.25)
    ref = [x for x in RC.study(F, s["trend5"], tr, cut, -1.0) if x["q"] == 0.25][0]
    assert r["baseline"]["train"]["trades"] == ref["on_train"]["trades"] and r["baseline"]["test"]["trades"] == ref["on_test"]["trades"]
    for v in r["variants"]:
        for p in ("train", "test"):
            same, skip = v["same_days_baseline"][p].get("trades", 0), v["skipped_days_baseline"][p].get("trades", 0)
            assert same + skip == r["baseline"][p]["trades"]                              # kept days and skipped days cover the baseline once
            assert v["kept"][p].get("trades", 0) <= same or v["name"] == "B"           # A keeps a subset of the baseline trades
    c, b = [v for v in r["variants"] if v["name"] == "C"][0], [v for v in r["variants"] if v["name"] == "B"][0]
    for p in ("train", "test"):
        assert c["kept"][p].get("trades", 0) <= b["kept"][p].get("trades", 0)


def test_turn_rule_on_a_made_up_day():
    c = np.full((1, 75), 0.0)
    o = np.full((1, 75), 0.0)
    c[0, :12] = np.linspace(0, -1.0, 12)            # fall to a morning low of -1.0
    c[0, 12:] = -0.5                                 # bounce, no fresh low
    o[0] = c[0]
    a, b = RV.confirm_days(o, c)
    assert b[0] == -1                                # no fresh low, so B and C do not trade
    c[0, 14] = -1.2                                  # fresh low at bar 14
    o[0, 15] = -1.3; c[0, 15] = -1.1                 # a green bar right after
    o[0, 16:] = c[0, 15:-1]
    a, b = RV.confirm_days(o, c)
    assert b[0] == 16
