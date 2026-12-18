import os
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import angel_test as A


def test_scrub_hides_secrets(monkeypatch):
    monkeypatch.setenv("ANGEL_PIN", "123456")
    assert "123456" not in A.scrub("bad pin 123456 here")


def test_find_tokens_and_summary():
    rows = [dict(exch_seg="NSE", symbol="MENONBE-EQ", token="111"), dict(exch_seg="BSE", symbol="MENONBE-EQ", token="9"), dict(exch_seg="NSE", symbol="X-EQ", token="5")]
    assert A.find_tokens(rows, ["MENONBE"]) == {"MENONBE": "111"}
    d = A.hourly_summary([["2026-12-18T09:15:00+05:30", 1, 3, 0.5, 2, 10], ["2026-12-18T10:15:00+05:30", 2, 4, 1, 3, 10]])
    assert d["2026-12-18"][1]["h"] == 4


def test_missing_secrets_is_clean(monkeypatch):
    for k in A.SECRET_KEYS:
        monkeypatch.delenv(k, raising=False)
    r = A.main()
    assert r["ok"] is False and r["step"] == "secrets"
