"""Angel One connection test: read-only. Logs in, looks up a few stocks, pulls 1-hour candles, writes a small result file.
It never places or changes orders and never writes a password, key, PIN or code anywhere: only pass/fail, counts and candle highs.
Secrets come from the environment (GitHub Actions secrets ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET).
Output: docs/data/angel_test.json. Educational use only."""
import datetime as dt
import json
import os
import pathlib
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "angel_test.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SCRIP = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
SYMS = ["MENONBE", "ASTERDM", "BETA", "RELIANCE"]
SECRET_KEYS = ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")


def scrub(text):
    """Remove any secret value from a message before it is saved."""
    t = str(text)
    for k in SECRET_KEYS:
        v = os.environ.get(k)
        if v and len(v) >= 4:
            t = t.replace(v, "***")
    return t[:300]


def find_tokens(rows, syms):
    out = {}
    want = {s + "-EQ": s for s in syms}
    for r in rows:
        if r.get("exch_seg") == "NSE" and r.get("symbol") in want:
            out[want[r["symbol"]]] = r.get("token")
    return out


def hourly_summary(candles):
    """candles: [[time, o, h, l, c, v], ...] -> per-day list with each bar's time, high and low."""
    days = {}
    for t, o, h, l, c, v in candles:
        d, tm = str(t)[:10], str(t)[11:16]
        days.setdefault(d, []).append(dict(t=tm, o=o, h=h, l=l, c=c))
    return days


def fetch_one(api, tok, frm, to):
    """One stock's hourly candles, paced: wait and retry when Angel One says too many requests."""
    last = "no answer"
    for wait in (0, 4, 8, 15):
        time.sleep(wait)
        try:
            r = api.getCandleData(dict(exchange="NSE", symboltoken=tok, interval="ONE_HOUR", fromdate=frm, todate=to))
        except Exception as e:
            last = scrub(f"{type(e).__name__}: {e}")
            continue
        if r and r.get("status") and r.get("data"):
            return dict(bars=len(r["data"]), days=hourly_summary(r["data"]))
        last = scrub(str((r or {}).get("message")) + " " + str((r or {}).get("errorcode")))
    return dict(error=last)


def main():
    res = dict(generated=dt.datetime.now(IST).strftime("%d %b %Y, %H:%M IST"), ok=False, step="start", stocks={})
    try:
        miss = [k for k in SECRET_KEYS if not os.environ.get(k)]
        if miss:
            res.update(step="secrets", error="Missing secrets: " + ", ".join(miss))
            return res
        import pyotp
        from SmartApi import SmartConnect
        res["step"] = "login"
        api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
        totp = pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now()
        s = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], totp)
        if not (s and s.get("status")):
            res.update(error="Login refused: " + scrub((s or {}).get("message")), code=scrub((s or {}).get("errorcode")))
            return res
        res["login"] = True
        res["step"] = "scrip master"
        rows = requests.get(SCRIP, timeout=60).json()
        toks = find_tokens(rows, SYMS)
        res["tokens_found"] = sorted(toks)
        res["step"] = "candles"
        now = dt.datetime.now(IST)
        frm = (now - dt.timedelta(days=6)).strftime("%Y-%m-%d 09:15")
        to = now.strftime("%Y-%m-%d %H:%M")
        for sym, tok in toks.items():
            res["stocks"][sym] = fetch_one(api, tok, frm, to)
            time.sleep(1.5)
        res["ok"] = any("bars" in v for v in res["stocks"].values())
        res["step"] = "done"
        try:
            api.terminateSession(os.environ["ANGEL_CLIENT_CODE"])
        except Exception:
            pass
    except Exception as e:
        res["error"] = scrub(f"{type(e).__name__}: {e}")
    return res


if __name__ == "__main__":
    out = main()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("Angel One test:", "PASS" if out.get("ok") else "FAIL at " + str(out.get("step")))
