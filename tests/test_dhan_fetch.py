import datetime as dt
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
import dhan_fetch as df  # noqa: E402


def test_windows_stay_under_90_days_and_cover_the_range():
    w = df.windows(dt.date(2026, 12, 15))
    assert all((b - a).days <= 90 for a, b in w) and w[-1][1] == dt.date(2026, 12, 15)
    assert (w[-1][1] - w[0][0]).days >= 1800


def test_epoch_reading_finds_the_9_15_bars():
    t = pd.date_range("2026-12-07 09:15", periods=7, freq="60min", tz="Asia/Kolkata")
    s = pd.Series([int(x.timestamp()) for x in t])
    for shift in (0, 19800):
        r, add, ok = df.fix_epoch(s + shift)
        assert ok == 1.0 and str(r[0])[11:16] == "09:15"


def test_unadjusted_split_is_scaled_to_the_daily_close():
    days = pd.bdate_range("2026-01-05", periods=10)
    ix = [pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=60 * k) for d in days for k in range(7)]
    raw = np.r_[np.full(35, 200.0), np.full(35, 100.0)]  # price halves after a 2:1 split and the intraday data is not adjusted
    x = pd.DataFrame(dict(open=raw, high=raw, low=raw, close=raw, volume=1000.0), index=pd.DatetimeIndex(ix))
    dly = pd.DataFrame(dict(close=np.r_[np.full(5, 100.0), np.full(5, 100.0)], volume=1.0), index=pd.DatetimeIndex([d.date() for d in days]))
    y, n = df.adjust_to_daily(x, dly)
    assert n == 5 and abs(y["close"].iloc[0] - 100.0) < 1e-6 and abs(y["volume"].iloc[0] - 2000.0) < 1e-6
    assert abs(y["close"].iloc[-1] - 100.0) < 1e-6


def test_small_daily_noise_is_not_treated_as_a_split():
    days = pd.bdate_range("2026-01-05", periods=40)
    ix = [pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=60 * k) for d in days for k in range(7)]
    px = np.full(len(ix), 100.0)
    x = pd.DataFrame(dict(open=px, high=px, low=px, close=px, volume=1000.0), index=pd.DatetimeIndex(ix))
    noise = 100.0 * (1 + np.random.default_rng(0).normal(0, 0.03, len(days)))  # the daily close differs from the last hourly close by about 3%
    dly = pd.DataFrame(dict(close=noise, volume=1.0), index=pd.DatetimeIndex([d.date() for d in days]))
    y, n = df.adjust_to_daily(x, dly)
    assert n == 0 and float((y["close"] - x["close"]).abs().max()) == 0.0


def test_repeated_daily_dates_do_not_break_the_adjustment():
    days = pd.bdate_range("2026-01-05", periods=12)
    ix = [pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=60 * k) for d in days for k in range(7)]
    px = np.full(len(ix), 100.0)
    x = pd.DataFrame(dict(open=px, high=px, low=px, close=px, volume=1000.0), index=pd.DatetimeIndex(ix))
    idx = [d.date() for d in days] + [days[3].date()]
    dly = pd.DataFrame(dict(close=np.full(len(idx), 100.0), volume=1.0), index=pd.DatetimeIndex(idx))
    y, n = df.adjust_to_daily(x, dly)
    assert n == 0 and len(y) == len(x)


def test_fno_reply_parsing_and_strike_names():
    import dhan_fno_fetch as fn
    assert [fn.offset_name(k) for k in (-3, 0, 2)] == ["ATM-3", "ATM", "ATM+2"]
    j = {"data": {"ce": {"timestamp": [1, 2], "open": [1, 2], "high": [1, 2], "low": [1, 2], "close": [1, 2], "strike": [100, 100]}, "pe": None}}
    f = fn.parse_rolling(j, "CALL")
    assert len(f) == 2 and f["strike"].tolist() == [100, 100] and f["oi"].isna().all()
    assert fn.parse_rolling(j, "PUT") is None
    t = pd.date_range("2026-12-07 09:15", periods=376, freq="1min", tz="Asia/Kolkata")
    for shift in (0, 19800):
        r, ok = fn.session_times(pd.Series([int(x.timestamp()) for x in t]) + shift)
        assert ok == 1.0 and str(r[0])[11:16] == "09:15"
    assert fn.failed({"status": "failure"}) and fn.failed(None) and not fn.failed({"data": {}})


def test_option_date_windows():
    import dhan_fno_fetch as fn
    w = fn.opt_windows(dt.date(2026, 12, 15), 10, 1, 1)
    assert all(a.weekday() < 5 and (b - a).days == 1 for a, b in w)
    w = fn.opt_windows(dt.date(2026, 12, 15), 70, 30, 0)
    assert all((b - a).days <= 30 for a, b in w) and w[-1][0] <= dt.date(2026, 12, 15)
