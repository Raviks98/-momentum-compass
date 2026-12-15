import pathlib
import sys
import types

import numpy as np
import pandas as pd

try:
    import yfinance  # noqa: F401
except ImportError:
    sys.modules["yfinance"] = types.ModuleType("yfinance")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import swing_live as sl  # noqa: E402

DAYS = pd.bdate_range(end="2026-12-14", periods=260)


def hourly(seed):
    r = np.random.default_rng(seed)
    rows, p = [], 100.0
    for d in DAYS:
        for k in range(7):
            t = pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=60 * k)
            o = p
            c = o * (1 + r.normal(0.0004, 0.004))
            rows.append((t, o, max(o, c) * 1.001, min(o, c) * 0.999, c, 1e5 * (1 + abs(r.normal(0, .3)))))
            p = c
    return pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume"]).set_index("t")


def test_forming_bar_is_dropped_and_last_bar_ends_at_1530():
    x = hourly(1)
    assert sl.drop_forming(x, pd.Timestamp("2026-12-14 11:30", tz="Asia/Kolkata")).index[-1].hour == 10
    assert sl.drop_forming(x, pd.Timestamp("2026-12-14 15:35", tz="Asia/Kolkata")).index[-1].hour == 15


def test_list_is_the_79_plus_104_stocks_without_repeats():
    lst = sl.load_list()["symbols"]
    names = [x["symbol"] for x in lst]
    assert len(names) == len(set(names)) == 164 and all("symbol" in x for x in lst)
    sets = [x["set"] for x in lst]
    assert sets.count("yahoo79") + sets.count("both") == 79 and sets.count("dhan104") + sets.count("both") == 104


def test_signal_record_follows_the_pine_levels():
    b = hourly(2)
    last = b.index[-1].date()
    d = np.asarray(b.index.date)
    h = np.asarray(b.index.hour)
    prior = b.high.iloc[:-7].tail(200).max()
    for hrs, last_bar in (([11, 12], False), ([13, 14], True)):
        m = (d == last) & np.isin(h, hrs)
        b.loc[m, "volume"] *= 6
        if last_bar:
            b.loc[m, ["open", "low"]] = prior
            b.loc[m, "close"] = prior * 1.12
            b.loc[m, "high"] = prior * 1.125
        else:
            b.loc[m, "close"] = b.loc[m, "open"] * 1.001
    m = (d == last) & (h == 15)  # the short closing bar carries on from the breakout
    b.loc[m, ["open", "close", "high", "low"]] = [prior * 1.12, prior * 1.13, prior * 1.135, prior * 1.115]
    idx = hourly(9)
    idx["close"] = idx["close"] * np.linspace(0.5, 1.5, len(idx))
    now = pd.Timestamp("2026-12-14 15:20", tz="Asia/Kolkata")  # the 13:15 bar has just finished
    trig, live, frames = sl.scan({"BBB": b}, idx, now, {"BBB": {"symbol": "BBB", "trades": 4}})
    assert len(trig) == 1 and not live and "BBB" in frames
    r = trig[0]
    assert r["swing"] and r["tf"] == "2h" and r["status"] == "trigger"
    risk = r["close"] - r["stop"]
    assert abs(r["t2"] - (r["close"] + 2 * risk)) < 0.02  # target = signal close + 2 x risk
    assert abs(r["t3"] - (r["close"] + 3 * risk)) < 0.02
    # one bar later it is no longer a new trigger but is still running
    later = pd.Timestamp("2026-12-14 16:05", tz="Asia/Kolkata")
    trig2, live2, _ = sl.scan({"BBB": b}, idx, later, {})
    assert not trig2 and len(live2) == 1 and live2[0]["age"] >= 1


def test_swing_exit_half_at_target_rest_trails():
    import ledger
    n = 10
    o = np.full(n, 100.0); c = o.copy(); h = np.full(n, 101.0); l = np.full(n, 99.0)
    # signal bar 0, stop 95, target 110 (signal close 100, risk 5). Entry is bar 1's open (100).
    h[2] = 111.0; l[2] = 100.5       # target reached; the trail moves to this bar's low, 100.5
    l[3] = 100.6; h[3] = 112.0       # trail rises to 100.6
    l[4] = 100.0                      # stopped at the trail 100.6
    st, r, how, bars, *_ = ledger.pine(o, h, l, c, 0, 95.0, 110.0, 20)
    assert st == "done" and how == "target" and bars == 4
    assert abs(r - 1.0) < 1e-9  # the bar opens at 100, under the 100.6 trail, so the runner fills at the open: 0.5 x 2R + 0.5 x 0R
    # straight to the stop
    l2 = np.full(n, 99.0); l2[1] = 94.0
    assert ledger.pine(o, h, l2, c, 0, 95.0, 110.0, 20)[:3] == ("done", -1.0, "stop")
    # opens at or below the stop: skipped
    o3 = o.copy(); o3[1] = 94.0
    assert ledger.pine(o3, h, l, c, 0, 95.0, 110.0, 20)[2] == "skip"


def test_lab_summary_matches_the_trade_file(tmp_path):
    import json
    rows = []
    for k in range(12):
        rows.append(["AAA", f"2025-0{1 + k % 9}-1{k % 9} 13:15", 100, 95, 110, 2.0 if k % 2 else -1.0, 1, 3, 0, 5, 3, 100, 0.5, 80, 10, "x"])
    cols = ["sym", "signal", "entry", "stop", "target", "R", "hit", "bars", "open", "risk_pct", "vol_x", "room_pct", "avg_gap", "body_pct", "value_cr", "exit"]
    tp = tmp_path / "t.json"; tp.write_text(json.dumps(dict(cols=cols, user_rows=rows)))
    out = sl.lab_summary(tp, None, tmp_path / "o.json")
    assert out["rows"][0]["all"]["n"] == 12 and (tmp_path / "o.json").exists()
