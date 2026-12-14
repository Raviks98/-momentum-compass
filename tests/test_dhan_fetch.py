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
