"""Downloads about ten years of daily bars for every stock in the universe from Yahoo Finance and saves them for the alpha lab.
Run once and reuse the saved file (workflow artifact 'alpha-daily'). Output: dhan_out5/alpha_daily.parquet (long table: sym, o, h, l, c, v).
Survivorship note: only stocks listed today are fetched, so stocks that vanished are missing. Educational use only."""
import pathlib
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "dhan_out5"


def main():
    t0 = time.time()
    syms = run.universe("all")
    print("symbols", len(syms))
    frames = run.fetch(syms, interval="1d", period="10y", min_len=250)
    parts = []
    for s, x in frames.items():
        x = x[x.volume > 0]
        x = x[~x.index.duplicated(keep="last")]
        x.index = pd.DatetimeIndex(x.index).tz_localize(None).normalize() if x.index.tz is None else x.index.tz_convert(None).normalize()
        y = x[["open", "high", "low", "close", "volume"]].astype("float32")
        y.columns = ["o", "h", "l", "c", "v"]
        y.insert(0, "sym", s)
        parts.append(y)
    df = pd.concat(parts)
    OUT.mkdir(exist_ok=True)
    df.to_parquet(OUT / "alpha_daily.parquet")
    print("stocks", len(frames), "rows", len(df), "from", df.index.min(), "to", df.index.max(), int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
