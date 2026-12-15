import datetime as dt
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import portfolio as pf  # noqa: E402


def bars(days, o, h, l, c):
    ix = pd.bdate_range("2024-01-01", periods=days)
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c), index=ix)


def flat(days, px):
    return bars(days, [px] * days, [px * 1.001] * days, [px * 0.999] * days, [px] * days)


def test_step_rules():
    p = dict(stop=95.0, target=110.0, bars=0, max=3)
    assert pf.step(dict(p), 100, 101, 99, 100) is None
    assert pf.step(dict(p), 100, 111, 94, 100) == (95.0, "stop")           # both touched: stop first
    assert pf.step(dict(p), 90, 92, 88, 91) == (90, "stop")                 # gaps below the stop
    assert pf.step(dict(p), 112, 113, 111, 112) == (112, "target")          # gaps above the target
    q = dict(p)
    q["bars"] = 2
    assert pf.step(q, 100, 101, 99, 100.5) == (100.5, "time")


def test_rules():
    assert pf.agrade_daily("Full Size", 9, 1.5, 20) and not pf.agrade_daily("Stand Aside", 9, 1.5, 1)
    assert pf.agrade_daily("Reduced", 3, 0, 4.0) and not pf.agrade_daily("Reduced", 3, 0, 9.0)
    assert pf.agrade_weekly("Reduced", 1.6) and not pf.agrade_weekly("Defensive", 2.0) and not pf.agrade_weekly("Full Size", 1.2)


def make(n_sig):
    frames, rows = {}, []
    ix = pd.bdate_range("2024-01-01", periods=80)
    for k in range(n_sig):
        px = 100.0
        o = np.full(80, px); h = o * 1.002; l = o * 0.998; c = o.copy()
        if k % 2 == 0:                       # winner: runs +3% a day after the signal, so the 2R target is hit
            for j in range(11, 80):
                o[j] = px * (1 + 0.03 * (j - 10)); c[j] = o[j]; h[j] = o[j] * 1.01; l[j] = o[j] * 0.995
        else:                                # loser: falls through the stop
            for j in range(11, 80):
                o[j] = px * (1.0 if j == 11 else 0.9); c[j] = px * 0.9; h[j] = o[j]; l[j] = px * 0.89
        frames[f"S{k}"] = pd.DataFrame(dict(open=o, high=h, low=l, close=c), index=ix)
        rows.append(dict(tf="1d", date=ix[10], symbol=f"S{k}", stop=92.0, risk=9.0, ext=2.0, wick=30.0, vol_x=2.0,
                         stance="Full Size", rs=90 - k, pressure=3, R=1.0, outcome="stop"))
    return pd.DataFrame(rows), frames


def test_replay_ten_slots_and_numbers():
    t, frames = make(15)
    rep = pf.replay(t, frames)
    s = rep["summary"]
    assert s["trades"] + s["open_at_end"] == 10, s          # 15 signals, only 10 slots on that day
    assert s["wins"] > 0 and s["win_rate"] is not None
    entered = {c["symbol"] for c in rep["trades"]} | {o["symbol"] for o in rep["open"]}
    assert entered == {f"S{k}" for k in range(10)}           # best rank (highest RS) first
    for c in rep["trades"]:
        assert c["qty"] == int(20000 // c["entry"])
        assert abs(c["pnl"] - c["qty"] * (c["exit"] - c["entry"])) < 0.02
    assert s["total_pnl"] == round(rep["curve"][-1][1] - pf.CAP, 0)


def test_live_two_days(tmp_path):
    ix = pd.bdate_range("2024-01-01", periods=6)
    px = [100, 100, 100, 101, 120, 121]
    d = pd.DataFrame(dict(open=px, high=[x * 1.01 for x in px], low=[x * 0.99 for x in px], close=px), index=ix)
    day1 = d.iloc[:4]
    trig = dict(symbol="ABC", close=101.0, trigger=99.0, stop=90.0, risk=10.0, wick=2.0, pressure=3, rs=95, group="G", vol_x=2)
    now = dt.datetime(2024, 1, 4, 19, 0)
    st = pf.live_update(tmp_path / "p.json", {"1d": {"triggers": [trig]}}, {"ABC": day1}, "Full Size", True, now)
    assert len(st["pending"]) == 1 and not st["positions"]
    import json
    (tmp_path / "p.json").write_text(json.dumps(st))
    again = pf.live_update(tmp_path / "p.json", {"1d": {"triggers": [trig]}}, {"ABC": day1}, "Full Size", True, now)
    assert len(again["pending"]) == 1                          # same day twice changes nothing
    st2 = pf.live_update(tmp_path / "p.json", {"1d": {"triggers": []}}, {"ABC": d.iloc[:5]}, "Full Size", True, now)
    assert len(st2["positions"]) + len(st2["closed"]) == 1 and not st2["pending"]
    p = (st2["positions"] or st2["closed"])[0]
    assert p["entry"] == 120.0 or p["entry_date"] == str(ix[4].date())


def test_pending_signal_shows_todays_open_and_price_before_the_day_ends():
    import numpy as np
    import pandas as pd
    import portfolio as pf
    days = pd.bdate_range("2026-12-10", "2026-12-15")
    d = pd.DataFrame(dict(open=100.0, high=103.0, low=99.0, close=101.0, volume=1e6), index=days)
    d.iloc[-1, d.columns.get_loc("open")] = 104.0
    d.iloc[-1, d.columns.get_loc("close")] = 106.0
    st = pf._blank("2026-12-14")
    st["last_date"] = "2026-12-14"
    st["pending"] = [dict(symbol="AAA", tf="1d", signal="2026-12-14", stop=95.0, group="", rs=80, risk=4.0, close=101.0, pressure=3)]
    import json, tempfile, pathlib
    p = pathlib.Path(tempfile.mkdtemp()) / "pf.json"
    p.write_text(json.dumps(st))
    out = pf.live_update(p, {"1d": {"triggers": []}}, {"AAA": d}, "Full Size", False, pd.Timestamp("2026-12-15 09:30", tz="Asia/Kolkata"))
    s = out["pending"][0]
    assert s["live_open"] == 104.0 and s["live"] == 106.0 and out["positions"] == []


def test_stock_that_opened_above_its_stop_counts_as_bought_today_on_screen():
    import json, tempfile, pathlib
    import pandas as pd
    import portfolio as pf
    days = pd.bdate_range("2026-12-10", "2026-12-15")
    mk = lambda o, c: pd.DataFrame(dict(open=[100.0] * 3 + [o], high=103.0, low=90.0, close=[101.0] * 3 + [c], volume=1e6), index=days)
    st = pf._blank("2026-12-14")
    st["last_date"] = "2026-12-14"
    st["pending"] = [dict(symbol=n, tf="1d", signal="2026-12-14", stop=95.0, group="", rs=80, risk=4.0, close=101.0, pressure=3) for n in ("AAA", "BBB")]
    p = pathlib.Path(tempfile.mkdtemp()) / "pf.json"
    p.write_text(json.dumps(st))
    out = pf.live_update(p, {"1d": {"triggers": []}}, {"AAA": mk(104.0, 106.0), "BBB": mk(94.0, 94.5)}, "Full Size", False, pd.Timestamp("2026-12-15 09:30", tz="Asia/Kolkata"))
    assert [t["symbol"] for t in out["today"]] == ["AAA"] and out["today"][0]["qty"] == 192 and out["positions"] == []
