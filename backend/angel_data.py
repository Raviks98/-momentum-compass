"""Angel One hourly candles for the stocks that have an open 2-hour trade, so their target and stop are judged on NSE highs and lows.
Read-only: it logs in, looks up the NSE stock tokens and asks for hourly candles. It never places, changes or cancels an order.
Only the few stocks with an unfinished 2-hour Live record entry are asked for (at most MAX_SYMS per scan). Yahoo still finds every signal.
Anything that goes wrong (no secrets, login refused, too many requests, odd prices, time budget) means that stock keeps its Yahoo candles for this scan.
The hourly candles are folded into 2-hour bars the same way as the dashboard's 2-hour scan (9:15, 11:15 and 13:15 to 15:30).
Secrets come only from the environment (GitHub Actions secrets ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET) and are never saved or printed.
Educational use only."""
import datetime as dt
import json
import os
import pathlib
import time

import pandas as pd

import swing2h as sw
import swing_live

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
TOKENS = OUT / "angel_tokens.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SCRIP = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
SECRET_KEYS = ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")
MAX_SYMS = 12      # stocks per scan
BUDGET = 150       # seconds for the whole Angel One step
PAUSE = 2.5        # seconds between stocks: Angel One refuses fast requests
MAX_GAP = 0.03     # skip a stock when Angel One and Yahoo closes differ by more than 3% on average (a data or split mismatch)


def scrub(x):
    t = str(x)
    for k in SECRET_KEYS:
        v = os.environ.get(k)
        if v and len(v) >= 4:
            t = t.replace(v, "***")
    return t[:200]


def enabled():
    return all(os.environ.get(k) for k in SECRET_KEYS)


def want_symbols(entries, tf="2h"):
    """Stocks with a 2-hour Live record entry that has not finished yet."""
    return sorted({e["s"] for e in entries if e.get("tf") == tf and not e.get("done")})[:MAX_SYMS]


def load_tokens(path=None):
    try:
        return json.loads(pathlib.Path(path or TOKENS).read_text())
    except Exception:
        return {}


def tokens_for(symbols, path=None, getter=None):
    """NSE stock tokens, saved after the first lookup so the big instrument list is downloaded only when a new stock appears."""
    path = pathlib.Path(path or TOKENS)
    have = load_tokens(path)
    miss = [s for s in symbols if s not in have]
    if miss:
        rows = (getter or _download)()
        want = {s + "-EQ": s for s in miss}
        for r in rows:
            if r.get("exch_seg") == "NSE" and r.get("symbol") in want:
                have[want[r["symbol"]]] = r.get("token")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(have, sort_keys=True, indent=0))
    return have


def _download():
    import requests
    return requests.get(SCRIP, timeout=90).json()


def login():
    import logging
    import pyotp
    from SmartApi import SmartConnect
    try:  # keep the library quiet: its error lines print request details into the public run log
        import logzero
        logzero.loglevel(logging.CRITICAL)
        logzero.logger.setLevel(logging.CRITICAL)
    except Exception:
        pass
    try:
        api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"], timeout=15)
    except TypeError:
        api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
    s = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now())
    if not (s and s.get("status")):
        raise RuntimeError("Angel One login was refused")
    return api


def hourly(api, token, frm, to, sleep=time.sleep):
    """Hourly candles for one stock. Waits and retries when Angel One says too many requests."""
    last = "no answer"
    for wait in (0, 5, 10):
        sleep(wait)
        try:
            r = api.getCandleData(dict(exchange="NSE", symboltoken=token, interval="ONE_HOUR", fromdate=frm, todate=to))
        except Exception as e:
            last = type(e).__name__
            continue
        if r and r.get("status") and r.get("data"):
            return r["data"]
        last = (r or {}).get("errorcode") or "empty"
    raise RuntimeError(f"no candles ({last})")


def two_hour(candles, now):
    """Angel One hourly candles -> finished 2-hour bars (open, high, low, close, volume), IST index."""
    x = pd.DataFrame(candles, columns=["t", "open", "high", "low", "close", "volume"])
    x.index = pd.DatetimeIndex(pd.to_datetime(x.pop("t"), utc=True)).tz_convert(IST)
    x = x.astype(float)
    x = swing_live.drop_forming(x, now)
    if not len(x):
        return x
    return sw.to_2h(x, merge_last=True)


def merge(y, a):
    """Yahoo's frame with Angel One's bars written over the bars both have; Yahoo keeps the older history. None when the two disagree too much."""
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in y.columns and c in a.columns]
    if y.index.tz is not None:
        a = a.tz_convert(y.index.tz)
    both = y.index.intersection(a.index)
    if len(both):
        gap = ((a.loc[both, "close"] - y.loc[both, "close"]).abs() / y.loc[both, "close"]).mean()
        if not gap <= MAX_GAP:
            return None
    keep = y.loc[~y.index.isin(a.index), cols]
    return pd.concat([keep, a[cols]]).sort_index()


def overlay(frames, symbols, now, api_factory=None, fetcher=None, sleep=time.sleep, tokens_path=None, token_getter=None):
    """Returns (merged_frames, symbols_done). Any problem gives fewer or no symbols, never an error."""
    out, ok = {}, set()
    if not symbols or not enabled():
        return out, ok
    try:
        api = (api_factory or login)()
        toks = tokens_for(symbols, tokens_path, token_getter)
        frm = (now - dt.timedelta(days=8)).strftime("%Y-%m-%d 09:15")
        to = now.strftime("%Y-%m-%d %H:%M")
        t0 = time.time()
        for s in symbols:
            if time.time() - t0 > BUDGET:
                print("Angel One: time budget used, the rest keep Yahoo candles")
                break
            y, tok = frames.get(s), toks.get(s)
            if y is None or not tok:
                continue
            try:
                a = two_hour((fetcher or hourly)(api, tok, frm, to), now)
                m = merge(y, a) if len(a) else None
                if m is None:
                    print("Angel One:", s, "skipped (no bars or prices disagree with Yahoo)")
                else:
                    out[s] = m
                    ok.add(s)
            except Exception as ex:
                print("Angel One:", s, "skipped:", scrub(ex))
            sleep(PAUSE)
        try:
            api.terminateSession(os.environ.get("ANGEL_CLIENT_CODE"))
        except Exception:
            pass
    except Exception as ex:
        print("Angel One skipped, Yahoo candles used:", scrub(ex))
    return out, ok


def mark_sources(entries, before_ids, done_syms, tf="2h"):
    """After the Live record was settled: note which feed judged each entry that was unfinished before this scan."""
    for e in entries:
        if e.get("tf") == tf and e["id"] in before_ids:
            e["src"] = "Angel One" if e["s"] in done_syms else "Yahoo"
