"""Download about 5 years of 60-minute bars for every NSE stock from the Dhan Data API.

The access token is read from the environment (a GitHub secret). It is never printed or written anywhere.
  DHAN_ACCESS_TOKEN  (required)      DHAN_CLIENT_ID (optional)
  DHAN_LIMIT=20  runs only the first 20 stocks (a quick check)      DHAN_CHECK=1  one stock, one request, prints what came back
Output: docs/data/.. is NOT touched. Files go to dhan_out/ (dhan_60m.parquet, dhan_index.parquet) for the next step.
Educational use only.
"""
import io
import json
import os
import sys
import threading
import time
import datetime as dt
import pathlib

import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "dhan_out"
IST = "Asia/Kolkata"
BASE = "https://api.dhan.co/v2"
MASTER = "https://images.dhan.co/api-data/api-scrip-master.csv"
CHUNK_DAYS = 85          # the API allows 90 days per request
YEARS_DAYS = 1820        # a little under 5 years
RATE = 0.22              # seconds between requests (limit is 5 a second)
_lock = threading.Lock()
_last = [0.0]


class TokenError(Exception):
    pass


def _wait():
    with _lock:
        d = RATE - (time.time() - _last[0])
        if d > 0:
            time.sleep(d)
        _last[0] = time.time()


def headers():
    h = {"Content-Type": "application/json", "Accept": "application/json", "access-token": os.environ["DHAN_ACCESS_TOKEN"]}
    if os.environ.get("DHAN_CLIENT_ID"):
        h["client-id"] = os.environ["DHAN_CLIENT_ID"]
    return h


def post(path, body, tries=5):
    """One API call. Returns parsed JSON, or None for 'no data'. Stops the whole run if the token is rejected."""
    for k in range(tries):
        _wait()
        try:
            r = requests.post(BASE + path, headers=headers(), json=body, timeout=40)
        except requests.RequestException as ex:
            time.sleep(2 + 3 * k)
            continue
        if r.status_code in (401, 403):
            raise TokenError(f"HTTP {r.status_code}: token or Data API subscription not accepted ({r.text[:120]})")
        if r.status_code == 429:
            time.sleep(5 + 5 * k)
            continue
        if r.status_code >= 500:
            time.sleep(2 + 3 * k)
            continue
        try:
            j = r.json()
        except ValueError:
            return None
        if isinstance(j, dict) and j.get("errorCode") in ("DH-901", "DH-902", "DH-903"):
            raise TokenError(f"{j.get('errorCode')}: {j.get('errorMessage')}")
        if isinstance(j, dict) and j.get("errorCode") == "DH-904":  # rate limit
            time.sleep(5 + 5 * k)
            continue
        return j
    return None


def to_frame(j):
    if not isinstance(j, dict) or not j.get("timestamp"):
        return None
    try:
        return pd.DataFrame({k: j[k] for k in ("timestamp", "open", "high", "low", "close", "volume")})
    except KeyError:
        return None


def fix_epoch(ts):
    """Turn the epoch seconds into IST times. Checks which reading puts the 60-minute bars on 9:15, 10:15 ... 15:15."""
    ts = np.asarray(ts, float)
    best = None
    for add in (0, 19800, -19800, 315532800, 315532800 - 19800):
        t = pd.to_datetime(ts + add, unit="s", utc=True).tz_convert(IST)
        ok = float(((t.minute == 15) & (t.hour >= 9) & (t.hour <= 15)).mean())
        if best is None or ok > best[0]:
            best = (ok, add, t)
    return best[2], best[1], best[0]


def windows(end, days=YEARS_DAYS, step=CHUNK_DAYS):
    out, a = [], end - dt.timedelta(days=days)
    while a < end:
        b = min(a + dt.timedelta(days=step), end)
        out.append((a, b))
        a = b
    return out


def intraday(sec_id, segment="NSE_EQ", instrument="EQUITY", end=None):
    end = end or dt.date.today() + dt.timedelta(days=1)
    parts = []
    for a, b in windows(end):
        j = post("/charts/intraday", dict(securityId=str(sec_id), exchangeSegment=segment, instrument=instrument, interval="60",
                                          oi=False, fromDate=a.isoformat(), toDate=b.isoformat()))
        f = to_frame(j)
        if f is not None and len(f):
            parts.append(f)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    t, add, ok = fix_epoch(d["timestamp"])
    if ok < 0.5:
        return None  # the bar times do not look like 60-minute bars from 9:15
    d.index = t
    d = d[["open", "high", "low", "close", "volume"]].astype(float)
    m = np.asarray(d.index.hour) * 60 + np.asarray(d.index.minute)
    return d[(m >= 555) & (m <= 915)]


def daily(sec_id, segment="NSE_EQ", instrument="EQUITY", end=None):
    end = end or dt.date.today() + dt.timedelta(days=1)
    j = post("/charts/historical", dict(securityId=str(sec_id), exchangeSegment=segment, instrument=instrument, expiryCode=0,
                                        oi=False, fromDate=(end - dt.timedelta(days=YEARS_DAYS + 10)).isoformat(), toDate=end.isoformat()))
    f = to_frame(j)
    if f is None:
        return None
    ts = np.asarray(f["timestamp"], float)
    day = None
    for add in (0, 19800, 315532800, 315532800 + 19800):
        t = pd.to_datetime(ts + add, unit="s", utc=True).tz_convert(IST)
        if (t.year >= 2015).all() and (t.year <= 2100).all():
            day = pd.DatetimeIndex(t.date)
            break
    if day is None:
        return None
    f.index = day
    f = f[["close", "volume"]].astype(float)
    return f[~f.index.duplicated(keep="last")].sort_index()


def adjust_to_daily(x, dly, tol=0.05):
    """If the intraday prices are not adjusted for splits and bonuses, scale the days before a corporate action.
    The factor is the adjusted daily close divided by the last hourly close, smoothed over 9 days so that normal
    small gaps between those two closes are ignored. Only lasting differences above 5% are corrected.
    Returns (bars, number of days changed); the smallest and largest factor are kept in adjust_to_daily.last."""
    adjust_to_daily.last = (1.0, 1.0)
    if dly is None or not len(x):
        return x, 0
    day = pd.DatetimeIndex(np.asarray(x.index.date))
    last = x["close"].groupby(day).last()
    dly = dly[~dly.index.duplicated(keep="last")]
    dc = dly["close"].reindex(last.index)
    r = (dc / last).replace([np.inf, -np.inf], np.nan)
    r = r.where((r > 0.05) & (r < 20))
    sm = r.rolling(9, center=True, min_periods=3).median()
    f = sm.where((sm - 1).abs() > tol, 1.0).fillna(1.0)
    n = int((f != 1.0).sum())
    if n:
        g = f[f != 1.0]
        adjust_to_daily.last = (float(g.min()), float(g.max()))
        m = f.reindex(day).to_numpy()
        x = x.copy()
        for c in ("open", "high", "low", "close"):
            x[c] = x[c].to_numpy() * m
        x["volume"] = x["volume"].to_numpy() / m
    return x, n


def load_master():
    r = requests.get(MASTER, timeout=90)
    r.raise_for_status()
    m = pd.read_csv(io.StringIO(r.text), low_memory=False)
    return m


def equity_ids(m, wanted=None):
    e = m[(m["SEM_EXM_EXCH_ID"] == "NSE") & (m["SEM_SEGMENT"] == "E") & (m["SEM_INSTRUMENT_NAME"] == "EQUITY")]
    if "SEM_SERIES" in e.columns:
        e = e[e["SEM_SERIES"].isin(["EQ", "BE", "SM", "ST"])]
    e = e.drop_duplicates("SEM_TRADING_SYMBOL", keep="first")
    ids = dict(zip(e["SEM_TRADING_SYMBOL"].astype(str), e["SEM_SMST_SECURITY_ID"].astype(int)))
    if wanted is not None:
        ids = {s: ids[s] for s in wanted if s in ids}
    return ids


def index_id(m):
    i = m[(m["SEM_EXM_EXCH_ID"] == "NSE") & (m["SEM_INSTRUMENT_NAME"] == "INDEX")]
    for name in ("NIFTY 500", "NIFTY500", "NIFTY"):
        k = i[i["SEM_TRADING_SYMBOL"].astype(str).str.upper().str.strip() == name]
        if len(k):
            return name, int(k.iloc[0]["SEM_SMST_SECURITY_ID"])
    return None, None


def check(ids):
    """One stock, a few requests: shows whether the token, the subscription and the bar format all work."""
    sym = "RELIANCE" if "RELIANCE" in ids else next(iter(ids))
    end = dt.date.today() + dt.timedelta(days=1)
    j = post("/charts/intraday", dict(securityId=str(ids[sym]), exchangeSegment="NSE_EQ", instrument="EQUITY", interval="60", oi=False,
                                      fromDate=(end - dt.timedelta(days=10)).isoformat(), toDate=end.isoformat()))
    f = to_frame(j)
    print("check stock:", sym, "id", ids[sym])
    if f is None:
        print("check: no candles came back. Reply:", str(j)[:300])
        return False
    t, add, ok = fix_epoch(f["timestamp"])
    print("check: bars", len(f), "| share of bars starting at :15 past the hour:", round(ok, 2), "| epoch shift used:", add)
    print("check: first bars (IST):", [str(x)[:16] for x in t[:4]])
    print("check: volume sample:", [int(v) for v in f["volume"][:4]])
    return ok >= 0.5


def main():
    if not os.environ.get("DHAN_ACCESS_TOKEN"):
        print("DHAN_ACCESS_TOKEN is not set. Add it as a repository secret first.")
        sys.exit(2)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import run
    wanted = run.universe("all")
    m = load_master()
    ids = equity_ids(m, wanted)
    print("stocks in the dashboard list:", len(wanted), "| found at Dhan:", len(ids))
    try:
        if os.environ.get("DHAN_CHECK"):
            sys.exit(0 if check(ids) else 1)
        lim = int(os.environ.get("DHAN_LIMIT", "0") or 0)
        items = sorted(ids.items())
        if lim:
            items = items[:lim]
        OUTDIR.mkdir(exist_ok=True)
        # the index first, for the market check
        nm, iid = index_id(m)
        idx = None
        if iid:
            idx = intraday(iid, "IDX_I", "INDEX")
            print("index:", nm, "bars:", 0 if idx is None else len(idx))
        if idx is not None:
            idx.reset_index(names="ts").assign(ts=lambda d: d["ts"].dt.tz_localize(None)).to_parquet(OUTDIR / "dhan_index.parquet", compression="zstd")
        frames, adj_days, adj_stocks, miss = [], 0, 0, 0
        t0 = time.time()
        from concurrent.futures import ThreadPoolExecutor

        def work(it):
            s, i = it
            try:
                x = intraday(i)
                if x is None or len(x) < 300:
                    return s, None, 0
                try:
                    x, n = adjust_to_daily(x, daily(i))
                except TokenError:
                    raise
                except Exception as ex2:  # a problem in the price adjustment must not lose the stock
                    print(f"  adjustment skipped for {s}: {ex2}", flush=True)
                    n = 0
                if n:
                    print(f"  adjusted {s}: {n} days, factors {adjust_to_daily.last[0]:.2f} to {adjust_to_daily.last[1]:.2f}", flush=True)
                return s, x, n
            except TokenError:
                raise
            except Exception as ex:
                print(f"  skipped {s}: {ex}", flush=True)
                return s, None, 0

        with ThreadPoolExecutor(4) as ex:
            for k, (s, x, n) in enumerate(ex.map(work, items), 1):
                if x is None:
                    miss += 1
                else:
                    adj_days += n
                    adj_stocks += 1 if n else 0
                    y = x.copy()
                    y.index = y.index.tz_localize(None)
                    y.insert(0, "sym", s)
                    frames.append(y.astype({c: "float32" for c in ("open", "high", "low", "close", "volume")}))
                if k % 100 == 0:
                    print(f"{k}/{len(items)} stocks, {int(time.time() - t0)} s, no data for {miss}", flush=True)
        if not frames:
            print("no data came back")
            sys.exit(1)
        out = pd.concat(frames)
        out.index.name = "ts"
        out.to_parquet(OUTDIR / "dhan_60m.parquet", compression="zstd")
        print("saved", len(out), "bars,", out["sym"].nunique(), "stocks, from", out.index.min(), "to", out.index.max())
        print("prices re-scaled to adjusted daily closes on", adj_days, "stock-days in", adj_stocks, "stocks")
    except TokenError as ex:
        print("STOPPED:", ex)
        print("Generate a new access token on Dhan Web (they last 24 hours), update the secret, and run again.")
        sys.exit(3)


if __name__ == "__main__":
    main()
