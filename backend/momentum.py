"""Surge Breakout: our own implementation of a swing screen, shown on the Technical Basis tab.

Rules (all must pass on the daily bar):
  1. The highest close of the last 5 days is more than 5% above the highest close of the 120 days that ended 6 days ago.
  2. Volume is above its 5-day average.
  3. Close is above yesterday's close.
  4. Volume is more than 2 times its 20-day average.
  5. Close is in the top 25% of the day's range.
  6. Market cap is between 100 cr and 1,00,000 cr (shares outstanding times close).
  7. Close is above 100.
  8. The Nifty 50 closed above its 50-day exponential average.

Trade plan: stop = low of the trigger day. Targets = 2x and 3x the stop distance above the entry.
"""
import json
import numpy as np
import pandas as pd

RULES = [
    ("hi", "5-day high close is more than 5% above the highest close of the 120 days that ended 6 days ago"),
    ("vup", "Volume above its 5-day average"),
    ("up", "Close above yesterday's close"),
    ("vol2", "Volume more than 2 times its 20-day average"),
    ("top", "Close in the top 25% of the day's range"),
    ("cap", "Market cap between ₹100 cr and ₹1,00,000 cr"),
    ("price", "Close above ₹100"),
    ("mkt", "Nifty 50 closed above its 50-day exponential average"),
]
KEYS = [k for k, _ in RULES]
MIN_BARS = 150
COST = 0.25
HOLD = 20
CAP_LO, CAP_HI = 100.0, 100000.0


def nifty_filter(period="10y"):
    """True on every date the Nifty 50 closed above its 50-day exponential average. None if it cannot be fetched."""
    try:
        import yfinance as yf
        d = yf.download("^NSEI", period=period, interval="1d", auto_adjust=False, progress=False)
        c = d["Close"]
        if isinstance(c, pd.DataFrame):
            c = c.iloc[:, 0]
        c = c.dropna()
        c.index = pd.DatetimeIndex(c.index).tz_localize(None).normalize()
        if len(c) < 100:
            return None
        return c > c.ewm(span=50, adjust=False).mean()
    except Exception as ex:
        print("nifty filter unavailable:", ex)
        return None


def lookup_shares(syms, cache, limit=300, budget_s=240):
    """Fills shares outstanding for symbols not in the cache yet. Returns how many were looked up."""
    import time
    import yfinance as yf
    t0, n = time.time(), 0
    for s in syms:
        if s in cache:
            continue
        if n >= limit or time.time() - t0 > budget_s:
            break
        n += 1
        try:
            i = yf.Ticker(s + ".NS").info
            sh = i.get("sharesOutstanding")
            if not sh and i.get("marketCap") and i.get("currentPrice"):
                sh = i["marketCap"] / i["currentPrice"]
            if sh:
                cache[s] = float(sh)
        except Exception:
            pass
    return n


def signals(df, mkt=None, shares=None):
    """One boolean column per rule, plus 'sig' (all pass), 'sig_nocap' (all but market cap) and market cap in crore."""
    c, h, l, v = df.close, df.high, df.low, df.volume
    out = pd.DataFrame(index=df.index)
    out["hi"] = (c.rolling(5).max() > c.rolling(120).max().shift(6) * 1.05).fillna(False)
    out["vup"] = (v > v.rolling(5).mean()).fillna(False)
    out["up"] = (c > c.shift(1)).fillna(False)
    out["vol2"] = (v > 2 * v.rolling(20).mean()).fillna(False)
    out["top"] = ((c - l) >= (h - l) * 0.75).fillna(False)
    mcap = (c * shares / 1e7) if shares else pd.Series(np.nan, index=df.index)
    out["cap"] = ((mcap > CAP_LO) & (mcap < CAP_HI)) if shares else True
    out["price"] = c > 100
    if mkt is None:
        out["mkt"] = True
    else:
        out["mkt"] = mkt.reindex(df.index.tz_localize(None).normalize() if df.index.tz is not None else df.index.normalize(),
                                 method="ffill").fillna(False).to_numpy()
    others = [k for k in KEYS if k != "cap"]
    out["sig_nocap"] = out[others].all(axis=1)
    out["sig"] = out[KEYS].all(axis=1)
    out["mcap"] = mcap
    return out


def _track(d, k, entry, stop, risk):
    """Follow a trade from the bar after k. Stop is checked first when one bar touches both."""
    hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
    last = len(d) - 1
    best = 0
    for j in range(k + 1, last + 1):
        if lo[j] <= stop:
            return "stopped", best, (min(op[j], stop) - entry) / risk, j
        for t in (3, 2):
            if hi[j] >= entry + t * risk:
                best = max(best, t)
                break
    return ("open" if best == 0 else "t%d" % best), best, (cl[last] - entry) / risk, last


def live(frames, grp, strength, final, shares, mkt):
    """Today's triggers, trades from the last 10 sessions, and stocks missing exactly one rule."""
    rs = strength.get("rs", {})
    now_rows, recent, one_off, check = [], [], [], {}
    gs = {}
    for s, d in frames.items():
        val = float((d.close * d.volume).tail(20).median() / 1e7) if len(d) else 0.0
        info = dict(v=round(val, 1), n=int(len(d)), d=str(d.index[-1].date()) if len(d) else "")
        check[s] = info
        if len(d) < MIN_BARS:
            continue
        try:
            gs[s] = signals(d, mkt, shares.get(s))
        except Exception:
            continue
    # market cap is only worth looking up for stocks that pass every other rule recently
    need = [s for s, g in gs.items() if g.sig_nocap.iloc[-10:].any() and s not in shares]
    if need:
        try:
            lookup_shares(need, shares)
        except Exception as ex:
            print("shares lookup skipped:", ex)
    for s in need:
        if s in shares:
            gs[s] = signals(frames[s], mkt, shares[s])
    for s, g in gs.items():
        d = frames[s]
        n = len(d)
        last = g.iloc[-1]
        check[s]["m"] = "".join("1" if last[k] else "0" for k in KEYS)
        check[s]["c"] = None if pd.isna(last.mcap) else round(float(last.mcap))
        val = check[s]["v"]
        row = lambda k: dict(symbol=s, thin=val < 2, bar=str(d.index[k].date()), close=float(d.close.iloc[k]),
                             stop=float(d.low.iloc[k]), group=grp.get(s, "Unclassified"), rs=rs.get(s),
                             day=float((d.close.iloc[k] / d.close.iloc[k - 1] - 1) * 100),
                             vol_x=float(d.volume.iloc[k] / max(d.volume.iloc[max(0, k - 20):k].mean(), 1)),
                             mcap=None if pd.isna(g.mcap.iloc[k]) else round(float(g.mcap.iloc[k])))
        for k in range(max(1, n - 10), n):
            if not g.sig.iloc[k]:
                continue
            r = row(k)
            e, st = r["close"], r["stop"]
            risk = e - st
            if risk <= 0:
                continue
            r.update(risk=risk / e * 100, t2=e + 2 * risk, t3=e + 3 * risk, age=n - 1 - k)
            if k == n - 1:
                r.update(status="trigger", best=0, now_r=0.0, final=final)
                now_rows.append(r)
            else:
                stt, best, nr, _ = _track(d, k, e, st, risk)
                r.update(status=stt, best=best, now_r=float(nr))
                recent.append(r)
        fails = [k for k in KEYS if not last[k]]
        if len(fails) == 1 and not last.sig and last.price:
            r = row(n - 1)
            r["missing"] = dict(RULES)[fails[0]]
            one_off.append(r)
    now_rows.sort(key=lambda r: -(r["rs"] or 0))
    recent.sort(key=lambda r: (r["age"], -(r["rs"] or 0)))
    one_off.sort(key=lambda r: -(r["rs"] or 0))
    mk = None
    if mkt is not None and len(mkt):
        mk = bool(mkt.iloc[-1])
    return dict(rules=[dict(key=k, text=t) for k, t in RULES], today=now_rows, recent=recent, one_off=one_off[:40],
                universe=len(frames), final=final, check=check, nifty_above=mk, nifty_known=mkt is not None,
                caps_known=len(shares))


def collect(frames, mkt, shares, cost=COST, lookup=None):
    """Replays the rules over past data. Market cap uses today's share count times the price on the day."""
    sig0 = {}
    for s, d in frames.items():
        if len(d) < MIN_BARS + 60:
            continue
        try:
            g = signals(d, mkt, None)
        except Exception:
            continue
        idx = np.flatnonzero(g.sig_nocap.values[:-1])
        idx = idx[idx >= 140]
        if len(idx):
            sig0[s] = idx
    need = [s for s in sig0 if s not in shares]
    if need:
        try:
            print("looking up shares for", len(need), "stocks")
            lookup_shares(need, shares, limit=1500, budget_s=1500)
        except Exception as ex:
            print("shares lookup skipped:", ex)
    rows = []
    for s, idx in sig0.items():
        d = frames[s]
        sh = shares.get(s)
        hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
        for k in idx:
            if sh:
                mc = cl[k] * sh / 1e7
                if not (CAP_LO < mc < CAP_HI):
                    continue
            stop = float(lo[k])
            for mode in ("open", "close"):
                entry = float(op[k + 1]) if mode == "open" else float(cl[k])
                if entry <= stop:
                    continue
                first = k + 1
                if first + HOLD - 1 > len(d) - 1:
                    continue
                risk = entry - stop
                cr = cost / 100 * entry / risk
                rec = dict(sym=s, date=d.index[k], mode=mode, risk_pct=risk / entry * 100,
                           liq=float(cl[k] * d.volume.iloc[k] / 1e7), cap_known=bool(sh))
                if lookup:
                    rec["rs"], rec["stance"], rec["gstatus"] = lookup(s, d.index[k])
                for t in (2, 3):
                    res = None
                    for j in range(first, first + HOLD):
                        if lo[j] <= stop:
                            res = (min(op[j], stop) - entry) / risk
                            break
                        if hi[j] >= entry + t * risk:
                            res = float(t)
                            break
                    if res is None:
                        res = (cl[first + HOLD - 1] - entry) / risk
                    rec["t%d" % t] = res - cr
                for hold in (10, 20):
                    res = None
                    for j in range(first, first + hold):
                        if lo[j] <= stop:
                            res = (min(op[j], stop) - entry) / risk
                            break
                    if res is None:
                        res = (cl[first + hold - 1] - entry) / risk
                    rec["h%d" % hold] = res - cr
                rows.append(rec)
    return pd.DataFrame(rows)


EXITS = [("t2", "Target 2x the stop size"), ("t3", "Target 3x the stop size"),
         ("h10", "No target, sell after 10 days (stop active)"), ("h20", "No target, sell after 20 days (stop active)")]


def _stat(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    w, l = v[v > 0], v[v <= 0]
    return dict(n=int(len(v)), win=round(len(w) / len(v) * 100, 1), exp=round(float(v.mean()), 3),
                med=round(float(np.median(v)), 2), pf=round(float(w.sum() / max(-l.sum(), 1e-9)), 2) if len(l) else None,
                cap3=round(float(np.minimum(v, 3).mean()), 3))


def analyse(t):
    out = {}
    for mode, label in (("open", "Buy at next day's open"), ("close", "Buy at trigger-day close")):
        m = t[t["mode"] == mode].sort_values("date")
        if len(m) < 20:
            continue
        cut = m.date.iloc[int(len(m) * 0.6)]
        sets = [("All signals", m), ("Earlier 60%", m[m.date < cut]), ("Later 40%", m[m.date >= cut])]
        dd, last = [], {}
        for r in m.itertuples():  # one trade per stock per 15 days
            if r.sym in last and (r.date - last[r.sym]).days < 15:
                continue
            last[r.sym] = r.date
            dd.append(r.Index)
        sets.append(("One per stock per 15 days", m.loc[dd]))
        sets.append(("Stop under 10% away", m[m.risk_pct < 10]))
        sets.append(("Traded value over ₹10 cr", m[m.liq >= 10]))
        sets.append(("Market cap checked (share count known)", m[m.cap_known]))
        sets += [("Year " + str(y), m[m.date.dt.year == y]) for y in sorted(m.date.dt.year.unique())]
        sets += [("Stop " + a + "% away", m[(m.risk_pct >= lo) & (m.risk_pct < hi)])
                 for a, lo, hi in (("0-3", 0, 3), ("3-6", 3, 6), ("6-10", 6, 10), ("10+", 10, 999))]
        if "rs" in m and m.rs.notna().any():
            rs94, surg = m.rs >= 94, m.gstatus == "Surging"
            nost = m.stance != "Stand Aside"
            sets += [("RS 94 and above", m[rs94]), ("Surging group", m[surg]), ("Market not in Stand Aside", m[nost]),
                     ("RS 94+ and Surging group", m[rs94 & surg]),
                     ("A-grade: RS 94+, Surging group, not Stand Aside", m[rs94 & surg & nost]),
                     ("RS 94+ and not Stand Aside", m[rs94 & nost]),
                     ("Neither RS 94+ nor Surging group", m[~rs94 & ~surg])]
        rows = [dict(name=name, n=int(len(sub)), exits={k: _stat(sub[k]) for k, _ in EXITS}) for name, sub in sets]
        out[mode] = dict(label=label, start=str(m.date.min().date()), end=str(m.date.max().date()),
                         trades=int(len(m)), split=str(cut.date()), rows=rows)
    return out


def ledger_update(path, today_rows, frames, final, now_str, today_syms):
    """Keeps every signal the moment it shows up and follows it forward."""
    try:
        led = json.loads(path.read_text())
    except Exception:
        led = []
    have = {e["id"]: e for e in led}
    for r in today_rows:
        i = "%s|%s" % (r["symbol"], r["bar"])
        if i not in have:
            e = dict(id=i, s=r["symbol"], b=r["bar"], e=r["close"], st=r["stop"], rk=r["risk"], t2=r["t2"], t3=r["t3"],
                     rs=r.get("rs"), g=r.get("group"), seen=now_str, prov=not final, held=None,
                     thin=r.get("thin", False), o="open", done=False, r2=None, r3=None, now=0.0, best=0)
            led.append(e)
            have[i] = e
    for e in led:
        d = frames.get(e["s"])
        if d is None or len(d) < 2:
            continue
        bars = [str(x.date()) for x in d.index]
        if e["b"] not in bars:
            continue
        k = bars.index(e["b"])
        if k == len(d) - 1 and final and e["held"] is None:
            e["held"] = e["s"] in today_syms
        if e["done"]:
            continue
        entry, stop = e["e"], e["st"]
        risk = entry - stop
        if risk <= 0:
            continue
        cr = COST / 100 * entry / risk
        hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
        res = {2: None, 3: None}
        stopped, best = False, 0
        end = min(k + HOLD, len(d) - 1)
        for j in range(k + 1, end + 1):
            if lo[j] <= stop:
                x = (min(op[j], stop) - entry) / risk
                for t in (2, 3):
                    if res[t] is None:
                        res[t] = x
                stopped = True
                break
            for t in (2, 3):
                if res[t] is None and hi[j] >= entry + t * risk:
                    res[t] = float(t)
                    best = max(best, t)
        e["best"] = best
        e["now"] = round(float((cl[end] - entry) / risk), 3) if end > k else 0.0
        if stopped or res[3] is not None or end - k >= HOLD:
            x = (cl[end] - entry) / risk
            for t in (2, 3):
                if res[t] is None:
                    res[t] = float(x)
            e["r2"], e["r3"] = [round(res[t] - cr, 3) for t in (2, 3)]
            e["done"] = True
            e["o"] = "t3" if best == 3 else ("stopped" if stopped else "timeout")
        else:
            e["o"] = "t%d" % best if best else "open"
    led.sort(key=lambda e: (e["b"], e["s"]))
    path.write_text(json.dumps(led, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return led
