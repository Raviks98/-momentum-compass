"""Download 5-minute bars from the Dhan Data API for the liquid stock list (config/abcd_list.json).

Needs DHAN_ACCESS_TOKEN (GitHub secret, never printed). Optional: DHAN_CLIENT_ID, ABCD_DAYS (default 730), DHAN_LIMIT (first N stocks), DHAN_CHECK=1.
Output: dhan_out5/abcd_5m.parquet (prices in paise as integers, volume as integer). docs/data is not touched.
Educational use only.
"""
import json
import os
import sys
import time
import datetime as dt
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import dhan_fetch as DF  # noqa: E402

OUT = ROOT / "dhan_out5"
DAYS = int(os.environ.get("ABCD_DAYS", "730") or 730)
IST = "Asia/Kolkata"


def fix_epoch5(ts):
    """Pick the epoch reading that puts the 5-minute bars inside 9:15 to 15:30."""
    ts = np.asarray(ts, float)
    best = None
    for add in (0, 19800, -19800, 315532800, 315532800 - 19800):
        t = pd.to_datetime(ts + add, unit="s", utc=True).tz_convert(IST)
        m = np.asarray(t.hour) * 60 + np.asarray(t.minute)
        ok = float(((m >= 555) & (m <= 925) & (m % 5 == 0)).mean())
        first = float((m == 555).mean())
        sc = ok + first
        if best is None or sc > best[0]:
            best = (sc, add, t, ok)
    return best[2], best[1], best[3]


def bars5(sec_id, days=DAYS):
    end = dt.date.today() + dt.timedelta(days=1)
    parts = []
    for a, b in DF.windows(end, days=days, step=DF.CHUNK_DAYS):
        j = DF.post("/charts/intraday", dict(securityId=str(sec_id), exchangeSegment="NSE_EQ", instrument="EQUITY", interval="5",
                                             oi=False, fromDate=a.isoformat(), toDate=b.isoformat()))
        f = DF.to_frame(j)
        if f is not None and len(f):
            parts.append(f)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    t, add, ok = fix_epoch5(d["timestamp"])
    if ok < 0.9:
        return None
    d.index = t
    d = d[["open", "high", "low", "close", "volume"]].astype(float)
    m = np.asarray(d.index.hour) * 60 + np.asarray(d.index.minute)
    return d[(m >= 555) & (m <= 925)]


def check(ids):
    sym = "RELIANCE" if "RELIANCE" in ids else next(iter(ids))
    end = dt.date.today() + dt.timedelta(days=1)
    j = DF.post("/charts/intraday", dict(securityId=str(ids[sym]), exchangeSegment="NSE_EQ", instrument="EQUITY", interval="5", oi=False,
                                         fromDate=(end - dt.timedelta(days=8)).isoformat(), toDate=end.isoformat()))
    f = DF.to_frame(j)
    print("check stock:", sym, "id", ids[sym])
    if f is None:
        print("check: no candles came back. Reply:", str(j)[:300])
        return False
    t, add, ok = fix_epoch5(f["timestamp"])
    d = pd.Series(1, index=t).groupby(t.date).sum()
    print("check: bars", len(f), "| share inside 9:15-15:30:", round(ok, 3), "| epoch shift:", add)
    print("check: bars per day (a full day is 75):", dict(zip([str(x) for x in d.index], [int(x) for x in d.values])))
    print("check: first bars (IST):", [str(x)[:16] for x in t[:4]])
    return ok >= 0.9


def main():
    if not os.environ.get("DHAN_ACCESS_TOKEN"):
        print("DHAN_ACCESS_TOKEN is not set. Add it as a repository secret first.")
        sys.exit(2)
    wanted = json.load(open(ROOT / "config" / "abcd_list.json"))["symbols"]
    m = DF.load_master()
    ids = DF.equity_ids(m, wanted)
    print("stocks in the list:", len(wanted), "| found at Dhan:", len(ids), "| days:", DAYS)
    try:
        if os.environ.get("DHAN_CHECK"):
            sys.exit(0 if check(ids) else 1)
        lim = int(os.environ.get("DHAN_LIMIT", "0") or 0)
        items = sorted(ids.items())
        if lim:
            items = items[:lim]
        OUT.mkdir(exist_ok=True)
        frames, miss, t0 = [], 0, time.time()

        def work(it):
            s, i = it
            try:
                x = bars5(i)
                return s, (x if x is not None and len(x) >= 2000 else None)
            except DF.TokenError:
                raise
            except Exception as ex:
                print(f"  skipped {s}: {ex}", flush=True)
                return s, None

        with ThreadPoolExecutor(4) as ex:
            for k, (s, x) in enumerate(ex.map(work, items), 1):
                if x is None:
                    miss += 1
                else:
                    y = pd.DataFrame({"sym": s,
                                      "o": np.rint(x["open"].values * 100).astype("int32"), "h": np.rint(x["high"].values * 100).astype("int32"),
                                      "l": np.rint(x["low"].values * 100).astype("int32"), "c": np.rint(x["close"].values * 100).astype("int32"),
                                      "v": np.clip(x["volume"].values, 0, 2**31 - 1).astype("int32")}, index=x.index.tz_localize(None))
                    frames.append(y)
                if k % 50 == 0:
                    print(f"{k}/{len(items)} stocks, {int(time.time() - t0)} s, no data for {miss}", flush=True)
        if not frames:
            print("no data came back")
            sys.exit(1)
        out = pd.concat(frames)
        out["sym"] = out["sym"].astype("category")
        out.index.name = "ts"
        out.to_parquet(OUT / "abcd_5m.parquet", compression="zstd", compression_level=9)
        print("saved", len(out), "bars,", out["sym"].nunique(), "stocks, from", out.index.min(), "to", out.index.max())
    except DF.TokenError as ex:
        print("STOPPED:", ex)
        print("Generate a new access token on Dhan Web (they last 24 hours), update the secret, and run again.")
        sys.exit(3)


if __name__ == "__main__":
    main()
