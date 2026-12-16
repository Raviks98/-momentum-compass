import datetime as dt
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import portfolio  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def ent(s, i, o="open", r=None, e=100.0, st=96.0, lp=None):
    return dict(id=f"2h|{s}|{i}", s=s, g="G", b=f"2026-12-15 1{i}:15:00+05:30", e=e, st=st, t2=e + 2 * (e - st), rs=80, rk=4.0,
                ts=1000 + int(s[1:]), sw=True, o=o, r=r, lp=lp)


def test_fill_skip_close(tmp_path):
    now = dt.datetime(2026, 12, 15, 15, 30, tzinfo=IST)
    p = tmp_path / "p.json"
    es = [ent(f"S{i}", i % 10) for i in range(12)]
    st = portfolio.live_2h(p, es, now)
    p.write_text(json.dumps(st))
    assert len(st["positions"]) == 10 and st["positions"][0]["qty"] == 200
    assert any("no free slot" in x["t"] for x in st["log"])
    es[0].update(o="stop", r=-1.0)
    es[1].update(o="target", r=1.5, lp=None)
    es[2].update(lp=104.0)
    st = portfolio.live_2h(p, es, now)
    p.write_text(json.dumps(st))
    assert len(st["positions"]) == 8 and len(st["closed"]) == 2
    c = {x["symbol"]: x for x in st["closed"]}
    assert c["S0"]["pnl"] == -800.0 and c["S1"]["pnl"] == 1200.0
    assert st["summary"]["trades"] == 2 and st["summary"]["realized"] == 400.0
    assert [x for x in st["positions"] if x["symbol"] == "S2"][0]["last"] == 104.0
    st = portfolio.live_2h(p, es, now)   # run again: nothing doubles
    assert len(st["closed"]) == 2 and len(st["positions"]) == 8
