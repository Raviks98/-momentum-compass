"""Nightly company figures (market value, P/E, book value, ROE, debt, growth) for the stock popup.
Source: Yahoo Finance through yfinance (free, unofficial, sometimes late or empty). Missing figures stay empty, nothing is invented.
Each run refreshes the oldest or missing stocks first, within a time budget, so the whole list fills in over a few nights.
Input: docs/data/sectors.json (stock list). Output: docs/data/fundamentals.json. Educational use only."""
import datetime as dt
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
BUDGET_SECONDS = 24 * 60
PAUSE = 0.35
STOP_AFTER_ERRORS = 25
REFRESH_DAYS = 6


def num(x, nd=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v or v in (float("inf"), float("-inf")) else round(v, nd)


def clean(info, price=None):
    """Turn Yahoo's info dict into one small record. Units: market value in crore rupees, ROE and growth in percent, debt as a ratio."""
    mc = num(info.get("marketCap"), 0)
    de = num(info.get("debtToEquity"))
    roe, rg, eg = num(info.get("returnOnEquity"), 4), num(info.get("revenueGrowth"), 4), num(info.get("earningsGrowth"), 4)
    last = num(info.get("currentPrice")) or num(info.get("regularMarketPrice")) or price
    dr = num(info.get("dividendRate"))
    pe = num(info.get("trailingPE"))
    eps = num(info.get("trailingEps"))
    rec = dict(
        m=round(mc / 1e7) if mc else None,
        pe=pe if pe and pe > 0 else None,
        pb=num(info.get("priceToBook")),
        bv=num(info.get("bookValue")),
        eps=eps,
        dy=round(dr / last * 100, 2) if dr is not None and last else None,
        roe=round(roe * 100, 1) if roe is not None else None,
        de=round(de / 100, 2) if de is not None else None,
        rg=round(rg * 100, 1) if rg is not None else None,
        eg=round(eg * 100, 1) if eg is not None else None,
        ind=(info.get("industry") or None),
    )
    rec["ok"] = any(rec[k] is not None for k in ("m", "pe", "pb", "bv", "eps", "roe", "de"))
    return rec


def order(symbols, cur, today):
    """Missing stocks first, then the oldest records, skipping any refreshed within REFRESH_DAYS."""
    def age(s):
        r = cur.get(s)
        if not r:
            return 10 ** 6
        try:
            return (today - dt.date.fromisoformat(r.get("t", "2000-01-01"))).days
        except ValueError:
            return 10 ** 5
    return [s for s in sorted(symbols, key=lambda s: -age(s)) if age(s) >= REFRESH_DAYS]


def run(get_info, symbols, cur, today, budget=BUDGET_SECONDS, pause=PAUSE, clock=time.time):
    start, done, errs, streak = clock(), 0, 0, 0
    for s in order(symbols, cur, today):
        if clock() - start > budget:
            break
        try:
            info = get_info(s) or {}
            rec = clean(info)
            streak = 0
        except Exception:
            errs += 1
            streak += 1
            if streak >= STOP_AFTER_ERRORS:
                print("too many errors in a row, stopping (Yahoo may be limiting requests)")
                break
            time.sleep(pause * 4)
            continue
        rec["t"] = today.isoformat()
        cur[s] = rec
        done += 1
        time.sleep(pause)
    return done, errs


def main():
    import yfinance as yf
    secs = json.loads((OUT / "sectors.json").read_text())
    symbols = sorted({a[0] for g in secs["groups"].values() for a in g})
    path = OUT / "fundamentals.json"
    cur = json.loads(path.read_text()).get("d", {}) if path.exists() else {}
    today = dt.datetime.now(IST).date()
    done, errs = run(lambda s: yf.Ticker(s + ".NS").info, symbols, cur, today)
    cur = {s: r for s, r in cur.items() if s in set(symbols)}
    have = sum(1 for r in cur.values() if r.get("ok"))
    res = dict(generated=dt.datetime.now(IST).strftime("%d %b %Y, %H:%M IST"), stocks=len(symbols), fetched_this_run=done, errors=errs,
               with_figures=have, source="Yahoo Finance (unofficial, can be late or empty)", d=cur)
    path.write_text(json.dumps(res, separators=(",", ":")))
    print("symbols", len(symbols), "fetched", done, "errors", errs, "with figures", have)
    if done == 0 and errs > 0 and not cur:
        sys.exit(1)


if __name__ == "__main__":
    main()
