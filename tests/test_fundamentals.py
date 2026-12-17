import datetime as dt
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import fundamentals as F  # noqa: E402

TODAY = dt.date(2026, 12, 18)


def test_clean_converts_units_and_leaves_gaps_empty():
    r = F.clean(dict(marketCap=4.44495e12, trailingPE=14.0, priceToBook=4.5, bookValue=244, trailingEps=75.8, dividendRate=48, currentPrice=1095,
                     returnOnEquity=0.319, debtToEquity=9.0, revenueGrowth=0.05, industry="IT Services"))
    assert r["m"] == 444495 and r["roe"] == 31.9 and r["de"] == 0.09 and r["dy"] == 4.38 and r["eg"] is None and r["ok"]
    e = F.clean({})
    assert e["ok"] is False and e["pe"] is None
    assert F.clean(dict(trailingPE=-5))["pe"] is None             # a loss-making stock has no usable P/E


def test_order_puts_missing_and_oldest_first_and_skips_fresh():
    cur = {"A": dict(t="2026-12-17"), "B": dict(t="2026-12-01"), "C": dict(t="2026-12-10")}
    assert F.order(["A", "B", "C", "D"], cur, TODAY) == ["D", "B", "C"]


def test_run_respects_budget_and_survives_errors_then_stops_when_blocked():
    cur, calls = {}, []
    def good(s):
        calls.append(s); return dict(trailingPE=10)
    t = [0.0]
    def clock():
        t[0] += 1; return t[0]
    d, e = F.run(good, list("ABCDEFGH"), cur, TODAY, budget=4.5, pause=0, clock=clock)
    assert 0 < d < 8 and set(cur) == set(calls) and all(r["t"] == "2026-12-18" for r in cur.values())
    def bad(s):
        raise RuntimeError("limited")
    cur2 = {}
    F.time.sleep = lambda x: None
    d2, e2 = F.run(bad, [str(i) for i in range(100)], cur2, TODAY, budget=999, pause=0)
    assert d2 == 0 and e2 == F.STOP_AFTER_ERRORS and not cur2
