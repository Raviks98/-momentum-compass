import datetime as dt
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import angel_data as A

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def candles(day, base, hi_extra=0.0):
    """Seven hourly candles 9:15 .. 15:15 for one day, shaped like Angel One's answer."""
    out = []
    for k, h in enumerate((9, 10, 11, 12, 13, 14, 15)):
        o = base + k
        out.append([f"{day}T{h:02d}:15:00+0530", o, o + 2 + (hi_extra if k == 0 else 0), o - 1, o + 1, 1000.0])
    return out


NOW = dt.datetime(2026, 12, 18, 16, 5, tzinfo=IST)


def yahoo_frame(base=100.0):
    rows = []
    for d in ("2026-12-16", "2026-12-17", "2026-12-18"):
        for h in (9, 11, 13):
            i = len(rows)
            b = base + i * 0.5
            rows.append((pd.Timestamp(f"{d} {h:02d}:15", tz=IST), b, b + 2, b - 1, b + 1, 10.0))
    return pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume"]).set_index("t")


def test_two_hour_folds_hours_like_the_scan():
    a = A.two_hour(candles("2026-12-18", 100), NOW)
    assert [t.strftime("%H:%M") for t in a.index] == ["09:15", "11:15", "13:15"]
    assert a.iloc[0].high == 103 and a.iloc[0].open == 100        # 9:15 + 10:15 hours
    assert a.iloc[2].close == 107                                  # 13:15 bar runs to 15:30 and includes the 15:15 hour


def test_forming_hour_is_dropped():
    now = dt.datetime(2026, 12, 18, 10, 30, tzinfo=IST)
    a = A.two_hour(candles("2026-12-18", 100)[:2], now)           # the 10:15 hour is still forming
    assert len(a) == 1 and a.iloc[0].high == 102


def test_merge_writes_angel_over_yahoo_and_keeps_history():
    y = yahoo_frame(100)
    a = A.two_hour(candles("2026-12-18", 100, 5.0), NOW)           # same day as Yahoo's last three bars
    m = A.merge(y, a)
    assert len(m) == len(y)
    assert m.index.tz is not None and m.index.is_monotonic_increasing
    assert m.loc[pd.Timestamp("2026-12-18 09:15", tz=IST), "high"] == 107   # Angel's higher high wins on the overlap
    assert m.iloc[0].equals(y.iloc[0][m.columns])                  # older bars stay Yahoo's


def test_merge_refuses_a_price_mismatch():
    y = yahoo_frame(100)
    a = A.two_hour(candles("2026-12-18", 300), NOW)                # a different price scale
    assert A.merge(y, a) is None


def test_overlay_uses_fakes_and_falls_back(monkeypatch, tmp_path):
    for k in A.SECRET_KEYS:
        monkeypatch.setenv(k, "secretvalue")
    y = {"AAA": yahoo_frame(100), "BBB": yahoo_frame(100)}
    fake_api = type("F", (), {"terminateSession": lambda self, c: None})()

    def fetcher(api, tok, frm, to):
        if tok == "2":
            raise RuntimeError("no candles (AB1021)")
        return candles("2026-12-18", 100, 5.0)

    out, ok = A.overlay(y, ["AAA", "BBB"], NOW, api_factory=lambda: fake_api, fetcher=fetcher, sleep=lambda x: None,
                        tokens_path=tmp_path / "t.json", token_getter=lambda: [dict(exch_seg="NSE", symbol="AAA-EQ", token="1"), dict(exch_seg="NSE", symbol="BBB-EQ", token="2")])
    assert ok == {"AAA"} and "BBB" not in out                      # BBB failed and keeps Yahoo
    again = A.load_tokens(tmp_path / "t.json")
    assert again == {"AAA": "1", "BBB": "2"}


def test_overlay_without_secrets_or_with_login_error_does_nothing(monkeypatch):
    for k in A.SECRET_KEYS:
        monkeypatch.delenv(k, raising=False)
    assert A.overlay({"AAA": yahoo_frame()}, ["AAA"], NOW) == ({}, set())
    for k in A.SECRET_KEYS:
        monkeypatch.setenv(k, "secretvalue")

    def boom():
        raise RuntimeError("Angel One login was refused")
    assert A.overlay({"AAA": yahoo_frame()}, ["AAA"], NOW, api_factory=boom) == ({}, set())


def test_hourly_retries_then_gives_up():
    calls = []

    class Api:
        def getCandleData(self, p):
            calls.append(1)
            if len(calls) < 3:
                raise Exception("Access denied because of exceeding access rate")
            return dict(status=True, data=[["x"]])
    assert A.hourly(Api(), "1", "a", "b", sleep=lambda x: None) == [["x"]]

    class Bad:
        def getCandleData(self, p):
            return dict(status=False, errorcode="AB1021", data=None)
    try:
        A.hourly(Bad(), "1", "a", "b", sleep=lambda x: None)
        assert False
    except RuntimeError as e:
        assert "AB1021" in str(e)


def test_want_symbols_and_marking():
    led = [dict(id="a", tf="2h", s="AAA", done=False), dict(id="b", tf="2h", s="BBB", done=True), dict(id="c", tf="1d", s="CCC", done=False), dict(id="d", tf="2h", s="DDD", done=False)]
    assert A.want_symbols(led) == ["AAA", "DDD"]
    A.mark_sources(led, {"a", "d"}, {"AAA"})
    assert led[0]["src"] == "Angel One" and led[3]["src"] == "Yahoo" and "src" not in led[1]


def test_scrub_hides_secret(monkeypatch):
    monkeypatch.setenv("ANGEL_PIN", "987654")
    assert "987654" not in A.scrub("bad 987654")
