import datetime as dt
import pathlib
import sys
import types

import numpy as np
import pandas as pd

try:
    import yfinance  # noqa: F401
except ImportError:  # these tests never touch the network
    sys.modules["yfinance"] = types.ModuleType("yfinance")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import run  # noqa: E402

IST = run.IST


def hourly(days=20):
    ds = pd.bdate_range("2026-11-02", periods=days)
    ix = [pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=60 * m) for d in ds for m in range(7)]
    v = np.random.default_rng(1).integers(1000, 9000, len(ix)).astype(float)
    return pd.DataFrame(dict(open=1.0, high=1.0, low=1.0, close=1.0, volume=v), index=pd.DatetimeIndex(ix)), ds


def test_opening_hour_volume_is_restored():
    x, ds = hourly()
    dv = x.volume.groupby(np.asarray(x.index.date)).sum()
    bad = x.copy()
    bad.loc[np.asarray(bad.index.hour) == 9, "volume"] = 0
    fixed, n = run.repair_open_volume(bad, dv)
    assert n == len(ds)
    assert float(np.abs(fixed.volume - x.volume).max()) == 0.0
    _, n2 = run.repair_open_volume(bad, dv, today=ds[-1].date())  # today's bar is left alone while the day is open
    assert n2 == len(ds) - 1
    _, n3 = run.repair_open_volume(x, dv)  # good data is never touched
    assert n3 == 0


def test_same_time_of_day_baseline():
    x, _ = hourly(30)
    d = pd.DataFrame(dict(volume=[1000.0 * (1 + k % 7) for k in range(len(x))]), index=x.index)
    i = len(d) - 1
    assert run.slot_avg(d, i) == 1000.0 * (1 + i % 7)
    assert run.slot_avg(d.iloc[:30], 29) is None


def test_pace_of_a_forming_bar():
    daily = pd.DataFrame(dict(volume=1.0), index=pd.bdate_range(end="2026-12-14", periods=30))
    noon = dt.datetime(2026, 12, 14, 12, 0, tzinfo=IST)
    assert 0.4 < run.forming_frac("1d", daily, noon) < 0.5
    assert run.forming_frac("1w", daily, noon) is None  # Monday: too little of the week has passed
    assert run.forming_frac("1d", daily, dt.datetime(2026, 12, 14, 16, 5, tzinfo=IST)) is None  # day finished
    assert run.forming_frac("1d", daily, dt.datetime(2026, 12, 13, 12, 0, tzinfo=IST)) is None  # weekend
    assert run.forming_frac("1d", daily, dt.datetime(2026, 12, 14, 9, 40, tzinfo=IST)) is None  # too early
    wed = pd.DataFrame(dict(volume=1.0), index=pd.bdate_range(end="2026-12-16", periods=30))
    assert 0.45 < run.forming_frac("1w", wed, dt.datetime(2026, 12, 16, 12, 0, tzinfo=IST)) < 0.55


def test_profile_is_measured_from_complete_days():
    ds = pd.bdate_range("2026-11-02", periods=12)
    ix = [pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=15 * m) for d in ds for m in range(25)]
    inc = np.diff(np.r_[0, run.PROFILE0])
    frames = {f"s{k}": pd.DataFrame(dict(volume=np.tile(inc, len(ds)) * 1e6 * (1 + 0.1 * k)), index=pd.DatetimeIndex(ix)) for k in range(25)}
    pr = run.build_profile(frames)
    assert pr is not None and len(pr) == 25 and abs(pr[-1] - 1) < 1e-6
    assert float(np.abs(np.array(pr) - np.array(run.PROFILE0)).max()) < 0.01


def test_breakeven_exits():
    import ledger
    n = 12
    o = np.full(n, 100.0); c = o.copy(); l = np.full(n, 99.0); h = np.full(n, 101.0)
    # entry 100, stop 95 (risk 5). Bar 1 reaches +1R, bar 2 dips back to entry: breakeven saves the trade.
    h[1] = 105.5; l[2] = 99.9
    res = ledger.breakeven(o, h, l, c, 0, 100.0, 95.0, 110.0, 8)
    assert res == ("done", 0.0)
    # half off at 1R: 0.5R banked, the rest is stopped at the entry price
    res2 = ledger.half_at_one(o, h, l, c, 0, 100.0, 95.0, 115.0, 8)
    assert res2[0] == "done" and abs(res2[1] - 0.5) < 1e-9  # half banked at +1R gives 0.5R, the other half stops at entry for 0


def test_broad_sector_names():
    from sectormap import broad_name
    assert broad_name("Banks - Regional") == "Financial Services"
    assert broad_name("Drug Manufacturers - General") == "Healthcare"
    assert broad_name("Information Technology Services") == "Information Technology"
    assert broad_name("Auto Parts") == "Automobile and Auto Components"
    assert broad_name("Healthcare") == "Healthcare"
    assert broad_name("Some Unknown Thing") == "Some Unknown Thing"
    assert broad_name("") == ""
