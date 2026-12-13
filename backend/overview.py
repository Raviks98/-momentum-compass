"""Extra numbers for the Overview page: index levels and the Nifty trend line, advances and declines, top movers,
sector returns over 1 day, 1 week and 1 month, and a small history of the headline counts (for the little trend lines).
Everything is optional: if a piece cannot be built the dashboard simply hides that card."""
import json
import numpy as np

INDICES = [
    ("Nifty 50", ["^NSEI"]),
    ("Bank Nifty", ["^NSEBANK"]),
    ("Nifty IT", ["^CNXIT"]),
    ("Midcap 100", ["^CNXMIDCAP", "NIFTY_MIDCAP_100.NS", "^NSEMDCP50"]),
    ("Smallcap 250", ["NIFTYSMLCAP250.NS"]),
    ("Nifty 500", ["^CRSLDX"]),
    ("Sensex", ["^BSESN"]),
]


def _r(x, n=2):
    try:
        x = float(x)
        return round(x, n) if np.isfinite(x) else None
    except Exception:
        return None


def indices(yf):
    out, log = [], {}
    for name, cands in INDICES:
        for sym in cands:
            try:
                h = yf.Ticker(sym).history(period="1y", interval="1d", auto_adjust=False)
                c = h["Close"].dropna()
                if len(c) < 5:
                    continue
                last, prev = float(c.iloc[-1]), float(c.iloc[-2])
                out.append(dict(name=name, sym=sym, last=_r(last), chg=_r(last - prev), pct=_r((last / prev - 1) * 100),
                                d=[str(i.date()) for i in c.index], c=[_r(v) for v in c.values]))
                log[name] = len(c)
                break
            except Exception:
                continue
        else:
            log[name] = 0
    print("index levels (rows):", log)
    return out


def _ret(c, n):
    return (c.iloc[-1] / c.iloc[-1 - n] - 1) * 100 if len(c) > n else None


def build(frames, liquid, grp, board, now_text):
    rows, up, dn, flat = [], 0, 0, 0
    cache = {}
    for s in liquid:
        d = frames.get(s)
        if d is None or len(d) < 25:
            continue
        c = d["close"]
        p = c.iloc[-1] / c.iloc[-2] - 1
        if p > 0.0005:
            up += 1
        elif p < -0.0005:
            dn += 1
        else:
            flat += 1
        cache[s] = c
        rows.append((s, float(c.iloc[-1]), float(c.iloc[-1] - c.iloc[-2]), p * 100, c.tail(15).round(2).tolist()))
    rows.sort(key=lambda r: -r[3])
    mv = lambda r: dict(sym=r[0], ltp=_r(r[1]), chg=_r(r[2]), pct=_r(r[3]), sp=r[4])
    summary = dict(up=up, down=dn, flat=flat, total=up + dn + flat)
    movers = dict(gainers=[mv(r) for r in rows[:8]], losers=[mv(r) for r in rows[::-1][:8]])
    sectors = []
    members = {}
    for s in cache:
        g = grp.get(s)
        if g:
            members.setdefault(g, []).append(s)
    for g in board:
        if g.get("rank") is None:
            continue
        m = members.get(g["group"], [])
        if len(m) < 2:
            continue
        r = {k: [] for k in (1, 5, 21)}
        for s in m:
            c = cache[s]
            for k in r:
                v = _ret(c, k)
                if v is not None:
                    r[k].append(v)
        line = None
        try:
            import pandas as pd
            idx = pd.concat([cache[s].tail(22) / cache[s].tail(22).iloc[0] for s in m], axis=1).mean(axis=1)
            line = [_r(v, 3) for v in idx.values]
        except Exception:
            pass
        med = lambda k: _r(np.median(r[k])) if r[k] else None
        sectors.append(dict(group=g["group"], rank=g["rank"], rank_chg=g.get("rank_chg"), score=g.get("score"),
                            status=g.get("status"), front=g.get("front"), n=len(m), d1=med(1), w1=med(5), m1=med(21), sp=line))
    return dict(generated=now_text, summary=summary, movers=movers, sectors=sectors)


def history(path, now, counts, keep=60):
    try:
        h = json.loads(path.read_text()) if path.exists() else []
    except Exception:
        h = []
    day = now.strftime("%Y-%m-%d")
    h = [x for x in h if x.get("d") != day]
    h.append(dict(d=day, **counts))
    h = h[-keep:]
    path.write_text(json.dumps(h))
    return h
