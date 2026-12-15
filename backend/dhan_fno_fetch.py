"""Download 1-minute index bars and expired index-option bars from the Dhan Data API.

Needs the same secrets as the stock download: DHAN_ACCESS_TOKEN (required), DHAN_CLIENT_ID (optional). Never printed or saved.
Environment:
  DHAN_FNO_MODE   check | quick | full        (check = a few small test requests that print what the API returns)
  DHAN_UNDER      NIFTY (default) | BANKNIFTY | SENSEX | MIDCPNIFTY | FINNIFTY
  DHAN_EXPIRY     expiry code for the options (default 2 = the week after the nearest one; the check run prints a sanity test)
  DHAN_REACH      how many strikes each side of the money to download (default 3)
Output: dhan_fno_out/<UNDER>/index_1m.parquet and one options file per option type and strike offset.
The options are "rolling": ATM-2 means the strike two steps below the spot at that minute, so the strike changes through the day.
Educational use only.
"""
import os
import sys
import json
import datetime as dt
import pathlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dhan_fetch as dfe  # noqa: E402  (reuses the rate limit, token handling and retries)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "dhan_fno_out"
IST = "Asia/Kolkata"
UNDER = {  # name: (security id, index segment, options segment, strike step)
    "NIFTY": (13, "IDX_I", "NSE_FNO", 50),
    "BANKNIFTY": (25, "IDX_I", "NSE_FNO", 100),
    "FINNIFTY": (27, "IDX_I", "NSE_FNO", 50),
    "MIDCPNIFTY": (442, "IDX_I", "NSE_FNO", 25),
    "SENSEX": (51, "IDX_I", "BSE_FNO", 100),
}
FIELDS = ["open", "high", "low", "close", "volume", "oi", "iv", "strike", "spot"]


def offset_name(k):
    return "ATM" if k == 0 else (f"ATM+{k}" if k > 0 else f"ATM{k}")


def session_times(ts):
    """Epoch seconds -> IST. Picks the reading that puts the most 1-minute bars inside 9:15 to 15:30."""
    ts = np.asarray(ts, float)
    best = None
    for add in (0, 19800, -19800, 315532800, 315532800 - 19800):
        t = pd.to_datetime(ts + add, unit="s", utc=True).tz_convert(IST)
        m = np.asarray(t.hour) * 60 + np.asarray(t.minute)
        ok = float(((m >= 555) & (m <= 930)).mean())
        if best is None or ok > best[0]:
            best = (ok, t)
    return best[1], best[0]


def windows(end, days, step):
    out, a = [], end - dt.timedelta(days=days)
    while a < end:
        b = min(a + dt.timedelta(days=step), end)
        out.append((a, b))
        a = b
    return out


def failed(j):
    return j is None or (isinstance(j, dict) and (j.get("status") == "failure" or j.get("errorCode")))


def parse_rolling(j, typ):
    """The reply holds the call side and the put side; take the one that was asked for. Returns a DataFrame or None."""
    if not isinstance(j, dict):
        return None
    d = j.get("data", j)
    if isinstance(d, dict) and not d.get("timestamp"):
        d = d.get("ce" if typ == "CALL" else "pe")
    if not isinstance(d, dict) or not d.get("timestamp"):
        return None
    n = len(d["timestamp"])
    cols = {"timestamp": d["timestamp"]}
    for k in FIELDS:
        v = d.get(k)
        cols[k] = v if isinstance(v, list) and len(v) == n else [np.nan] * n
    return pd.DataFrame(cols)


def finish(parts, keep):
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    t, ok = session_times(d["timestamp"])
    if ok < 0.9:
        return None
    d.index = t
    d = d[keep].astype("float32")
    m = np.asarray(d.index.hour) * 60 + np.asarray(d.index.minute)
    return d[(m >= 555) & (m <= 930)]


def get_windows(path, body_fn, end, days, step):
    """Ask window by window. A window the API refuses is cut once into 7-day pieces."""
    for a, b in windows(end, days, step):
        j = dfe.post(path, body_fn(a, b))
        if failed(j) and (b - a).days > 7:
            for a2, b2 in windows(b, (b - a).days, 7):
                yield dfe.post(path, body_fn(a2, b2))
        else:
            yield j


def index_bars(u, end, days=1820):
    sec, seg, _, _ = UNDER[u]
    parts = []
    for j in get_windows("/charts/intraday", lambda a, b: dict(securityId=str(sec), exchangeSegment=seg, instrument="INDEX", interval="1",
                                                                  oi=False, fromDate=a.isoformat(), toDate=b.isoformat()), end, days, 30):
        if isinstance(j, dict) and j.get("timestamp"):
            parts.append(pd.DataFrame({k: j[k] for k in ("timestamp", "open", "high", "low", "close", "volume") if k in j}))
    return finish(parts, ["open", "high", "low", "close"])


def option_bars(u, typ, off, code, end, days=1820):
    end = min(end, dt.date.today())  # the options endpoint refuses a future date
    parts, tried = [], 0
    for a, b in opt_windows(end, days, STYLE[0], STYLE[1]):
        tried += 1
        f = parse_rolling(dfe.post("/charts/rollingoption", opt_body(u, typ, off, code, a, min(b, dt.date.today()))), typ)
        if f is not None and len(f):
            parts.append(f)
    option_bars.last = (tried, len(parts))
    return finish(parts, FIELDS)


STYLE = [30, 0]  # [days per request, extra days added to the end date]; detect_style() may change it
CANDIDATES = [(30, 0), (10, 0), (5, 0), (3, 0), (2, 0), (1, 0), (1, 1)]


def opt_body(u, typ, off, code, a, b, fields=None):
    sec, _, seg, _ = UNDER[u]
    return dict(exchangeSegment=seg, interval="1", securityId=sec, instrument="OPTIDX", expiryFlag="WEEK", expiryCode=code,
                strike=offset_name(off), drvOptionType=typ, requiredData=fields or FIELDS, fromDate=a.isoformat(), toDate=b.isoformat())


def opt_windows(end, days, step, extra):
    """Windows of `step` days; the request's end date is the last day plus `extra`. One-day windows skip weekends."""
    out, a = [], end - dt.timedelta(days=days)
    while a <= end:
        last = min(a + dt.timedelta(days=step - 1), end)
        if not (step == 1 and a.weekday() >= 5):
            out.append((a, last + dt.timedelta(days=extra)))
        a = last + dt.timedelta(days=1)
    return out


def detect_style(u, code, verbose=True):
    """Finds the longest date range Dhan accepts for expired options. Each style is tried on a full range in the past,
    never cut short by today's date, so a style only passes if the whole range comes back."""
    today = dt.date.today()
    base = today - dt.timedelta(days=45)
    while base.weekday() != 0:  # a Monday, so ranges of 1 to 30 days start on a trading day
        base -= dt.timedelta(days=1)
    for step, extra in CANDIDATES:
        a = base
        b = a + dt.timedelta(days=step - 1 + extra)
        j = dfe.post("/charts/rollingoption", opt_body(u, "CALL", 0, code, a, b))
        f = parse_rolling(j, "CALL")
        ok = f is not None and len(f) > 0
        if ok:
            ok = (f["timestamp"].astype(float).max() - f["timestamp"].astype(float).min()) > 86400 * (step - 1) * 0.5 if step > 3 else True
        if verbose:
            print(f"  style {step} day(s) per request, end date +{extra}: {a} to {b}: " + (f"OK {len(f)} bars" if ok else "FAIL " + (str(j)[:90] if not (f is not None and len(f)) else "only part of the range came back")))
        if ok:
            STYLE[0], STYLE[1] = step, extra
            return True
    return False


def check(u, code):
    """A few small requests: shows whether the token works, how far from the money the strikes go, and what the expiry code means."""
    end = dt.date.today() + dt.timedelta(days=1)
    a = dt.date.today() - dt.timedelta(days=6)
    sec, seg, oseg, step = UNDER[u]
    print("underlying", u, "| security id", sec)
    ix = index_bars(u, end, days=6)
    print("index 1-minute bars (last 6 days):", None if ix is None else len(ix))
    if ix is not None and len(ix):
        print("  first bar", str(ix.index[0])[:16], "last bar", str(ix.index[-1])[:16], "last close", float(ix["close"].iloc[-1]))
    print("--- how must the dates look? (expiry code 1, ATM, CALL) ---")
    if not detect_style(u, 1):
        print("Dhan refused every date style. This usually means expired options data is not enabled for this account:")
        print("  ask Dhan API support (or the MadeForTrade forum) to enable 'Expired Options Data' for your client ID.")
        return ix is not None
    print(f"Date style that works: {STYLE[0]} day(s) per request, end date +{STYLE[1]}")
    print("--- expiry codes and strike reach, weekly expiry, one recent day (CALL side) ---")
    day = None
    for k in range(1, 9):
        d0 = dt.date.today() - dt.timedelta(days=k)
        if d0.weekday() < 5:
            day = d0
            break
    tests = [(c, k) for c in (1, 2, 3) for k in (0, -3)] + [(code, k) for k in (-5, -10, 10)]
    seen = set()
    for c, k in tests:
        if (c, k) in seen:
            continue
        seen.add((c, k))
        j = dfe.post("/charts/rollingoption", opt_body(u, "CALL", k, c, day, min(day + dt.timedelta(days=STYLE[0] - 1 + STYLE[1]), dt.date.today())))
        f = parse_rolling(j, "CALL")
        if f is None or not len(f):
            print(f"expiry code {c}, {offset_name(k)}: NO DATA | reply: {str(j)[:200]}")
            continue
        x = finish([f], FIELDS)
        s_ = f["strike"].dropna()
        mid = x[(x.index.hour == 12)] if x is not None else []
        print(f"expiry code {c}, {offset_name(k)}: {len(f)} bars | median close around noon {float(mid['close'].median()) if len(mid) else float('nan'):.1f} | strike seen {s_.min() if len(s_) else None} to {s_.max() if len(s_) else None} | has oi {bool(f['oi'].notna().any())} iv {bool(f['iv'].notna().any())}")
    print("Read this: a higher expiry code should show a larger noon premium. The last three lines say how deep in the money the data can go.")
    return ix is not None


def main():
    if not os.environ.get("DHAN_ACCESS_TOKEN"):
        print("DHAN_ACCESS_TOKEN is not set. Add it as a repository secret first.")
        sys.exit(1)
    u = os.environ.get("DHAN_UNDER", "NIFTY").upper()
    mode = os.environ.get("DHAN_FNO_MODE", "check")
    code = int(os.environ.get("DHAN_EXPIRY", "2") or 2)
    reach = max(1, int(os.environ.get("DHAN_REACH", "3") or 3))
    end = dt.date.today() + dt.timedelta(days=1)
    try:
        if mode == "check":
            ok = check(u, code)
            sys.exit(0 if ok else 1)
        days = 60 if mode == "quick" else 1820
        if not detect_style(u, code):
            print("Dhan refused every date style for expired options; stopping. Ask Dhan API support to enable Expired Options Data for your client ID.")
            sys.exit(1)
        print(f"date style: {STYLE[0]} day(s) per request, end date +{STYLE[1]}", flush=True)
        out = OUT / u
        out.mkdir(parents=True, exist_ok=True)
        ix = index_bars(u, end, days)
        if ix is None:
            print("no index bars came back; stopping")
            sys.exit(1)
        ix.to_parquet(out / "index_1m.parquet")
        print(f"index: {len(ix)} bars, {ix.index[0].date()} to {ix.index[-1].date()}", flush=True)
        offs = list(range(-reach, reach + 1))
        done = 0
        for typ in ("CALL", "PUT"):
            for k in offs:
                d = option_bars(u, typ, k, code, end, days)
                done += 1
                if d is None or not len(d):
                    print(f"{typ} {offset_name(k)}: no data", flush=True)
                    continue
                d.to_parquet(out / f"opt_{typ[0]}_{k:+d}_e{code}.parquet")
                t_, g_ = option_bars.last
                print(f"{typ} {offset_name(k)}: {len(d)} bars, {d.index[0].date()} to {d.index[-1].date()} | {g_} of {t_} requests had data ({done}/{2 * len(offs)})", flush=True)
        (out / "info.json").write_text(json.dumps(dict(under=u, expiry_code=code, reach=reach, step=UNDER[u][3], made=str(dt.date.today()), days=days)))
    except dfe.TokenError as ex:
        print("The token or the Data API subscription was not accepted:", ex)
        sys.exit(1)


if __name__ == "__main__":
    main()
