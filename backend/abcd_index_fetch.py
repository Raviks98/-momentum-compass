"""Download 5-minute bars of the main NSE indices from the Dhan Data API (needs DHAN_ACCESS_TOKEN, never printed).
Output: dhan_out5/abcd_index_5m.parquet with columns name, o, h, l, c (index points). Educational use only."""
import os
import sys
import pathlib
import datetime as dt

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dhan_fetch as DF  # noqa: E402
import abcd_fetch as AF  # noqa: E402

OUT = HERE.parent / "dhan_out5"
WANT = {"NIFTY": "NIFTY 50", "NIFTY 50": "NIFTY 50", "BANKNIFTY": "NIFTY BANK", "NIFTY BANK": "NIFTY BANK", "NIFTY 500": "NIFTY 500", "NIFTY500": "NIFTY 500",
        "NIFTY MIDCAP 100": "NIFTY MIDCAP 100", "NIFTY IT": "NIFTY IT"}


def bars(sec_id, days):
    end = dt.date.today() + dt.timedelta(days=1)
    parts = []
    for a, b in DF.windows(end, days=days, step=DF.CHUNK_DAYS):
        j = DF.post("/charts/intraday", dict(securityId=str(sec_id), exchangeSegment="IDX_I", instrument="INDEX", interval="5", oi=False,
                                             fromDate=a.isoformat(), toDate=b.isoformat()))
        f = DF.to_frame(j)
        if f is not None and len(f):
            parts.append(f)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    t, add, ok = AF.fix_epoch5(d["timestamp"])
    if ok < 0.9:
        return None
    d.index = t.tz_localize(None)
    m = d.index.hour * 60 + d.index.minute
    return d[["open", "high", "low", "close"]][(m >= 555) & (m <= 925)]


def main():
    if not os.environ.get("DHAN_ACCESS_TOKEN"):
        print("DHAN_ACCESS_TOKEN is not set")
        sys.exit(2)
    days = int(os.environ.get("ABCD_DAYS", "730") or 730)
    m = DF.load_master()
    i = m[(m["SEM_EXM_EXCH_ID"] == "NSE") & (m["SEM_INSTRUMENT_NAME"] == "INDEX")]
    i = i.assign(nm=i["SEM_TRADING_SYMBOL"].astype(str).str.upper().str.strip())
    frames, seen = [], set()
    try:
        for key, label in WANT.items():
            if label in seen:
                continue
            k = i[i["nm"] == key]
            if not len(k):
                continue
            sid = int(k.iloc[0]["SEM_SMST_SECURITY_ID"])
            b = bars(sid, days)
            print(label, "(symbol", key, "id", sid, "):", 0 if b is None else len(b), "bars")
            if b is not None and len(b):
                seen.add(label)
                frames.append(b.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c"}).assign(name=label))
    except DF.TokenError as ex:
        print("STOPPED:", ex)
        sys.exit(3)
    if not frames:
        print("no index bars came back")
        sys.exit(1)
    OUT.mkdir(exist_ok=True)
    out = pd.concat(frames)
    out.index.name = "ts"
    out.to_parquet(OUT / "abcd_index_5m.parquet", compression="zstd")
    print("saved", len(out), "bars for", sorted(seen))


if __name__ == "__main__":
    main()
