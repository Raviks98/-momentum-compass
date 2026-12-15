"""Swing Master 2-hour signals for the dashboard.

The rules are the ones in the Swing Master script (the settings used in the test):
  breakout above the highest high of the last 20 bars, bullish body of at least 70% of the bar, fast average above a rising
  slow average, volume 2x or more normal in 2 of the last 3 bars, at least 8% clear space above, Nifty 500 above its
  21 average, the 9:15 bar skipped.
  Entry at the next bar's open. Stop = the lower of the signal bar's low and the one before. Target = signal close + 2 x risk.
Only the stocks in config/swing2h_list.json are scanned.
Educational use only. Past results do not promise future results.
"""
import json
import datetime as dt
import pathlib

import numpy as np
import pandas as pd

import swing2h as sw

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIST = ROOT / "config" / "swing2h_list.json"
IST = "Asia/Kolkata"
P = sw.P_USER
ALIVE_BARS = 12


def load_list(path=None):
    try:
        return json.loads((path or LIST).read_text())
    except Exception:
        return dict(symbols=[])


def drop_forming(x, now):
    """Remove an hourly bar that has not finished yet. The 15:15 bar ends at 15:30, not 16:15."""
    if not len(x):
        return x
    ix = x.index.tz_localize(IST) if x.index.tz is None else x.index.tz_convert(IST)
    start = pd.Series(ix, index=x.index)
    end = start + pd.Timedelta(minutes=60)
    cap = start.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    end = pd.concat([end, cap], axis=1).min(axis=1)
    return x[(end <= now).to_numpy()]


def fix_today_open(x, m15, now):
    """Today's 9:15 hourly bar often shows no volume. While the day is open, rebuild it from the 15-minute bars."""
    if m15 is None or not len(m15) or now.hour >= 16 or not len(x):
        return x
    x = x.copy()
    ix = x.index.tz_localize(IST) if x.index.tz is None else x.index.tz_convert(IST)
    mi = m15.index.tz_localize(IST) if m15.index.tz is None else m15.index.tz_convert(IST)
    today = now.date()
    mins = np.asarray(mi.hour) * 60 + np.asarray(mi.minute)
    sel = (np.asarray(mi.date) == today) & (mins >= 555) & (mins < 615)
    if not sel.any():
        return x
    tot = float(m15.volume.to_numpy(float)[sel].sum())
    hit = (np.asarray(ix.date) == today) & (np.asarray(ix.hour) == 9) & (np.asarray(ix.minute) == 15)
    if hit.any() and float(x.volume.to_numpy(float)[hit][0]) < tot:
        x.iloc[np.flatnonzero(hit)[0], x.columns.get_loc("volume")] = tot
    return x


def market_series(idx_hourly):
    return sw.market_gate(idx_hourly, False) if idx_hourly is not None and len(idx_hourly) > 100 else None


def scan(hourly, idx_hourly, now, listed=None, m15=None, dv=None):
    """hourly: {symbol: hourly bars}. Returns (triggers, alive, frames) where frames are the 2-hour bars used (for charts)."""
    listed = listed or {}
    mk = market_series(idx_hourly)
    trig, live, frames = [], [], {}
    for s, x0 in hourly.items():
        try:
            x = drop_forming(x0, now)
            x = fix_today_open(x, (m15 or {}).get(s), now)
            pp = sw.prep(x, mk, False)
            if pp is None:
                continue
            ix = pp["ix"]
            frames[s] = pd.DataFrame(dict(open=pp["o"], high=pp["h"], low=pp["l"], close=pp["c"], volume=pp["v"]), index=ix)
            n = len(ix)
            sig = sw.signal_index(pp, P)
            sig = sig[sig >= n - 1 - ALIVE_BARS]
            o, h, l, c = pp["o"], pp["h"], pp["l"], pp["c"]
            for t in sig[::-1]:
                if t < 2:
                    continue
                sl0 = float(l[t - 1:t + 1].min())
                risk = float(c[t] - sl0)
                if not risk > 0:
                    continue
                tp = float(c[t] + P["rr"] * risk)
                age = int(n - 1 - t)
                if age and ((l[t + 1:] <= sl0).any() or (h[t + 1:] >= tp).any()):
                    continue  # already stopped out or reached the target
                hh = float(sw.rollmax(pp, P["lookback"])[t])
                res = float(sw.rollmax(pp, P["space_lb"])[t])
                room = (res - c[t]) / c[t] * 100 if res > c[t] else 100.0
                va = float(pd.Series(pp["v"]).rolling(P["vol_len"]).mean().iat[t])
                vx = float(pp["v"][t] / va) if va > 0 else 0.0
                rec = dict(symbol=s, tf="2h", status="trigger", bar=str(ix[t]), close=round(float(c[t]), 2),
                           pct=round(float((c[t] / c[t - 1] - 1) * 100), 2), trigger=round(hh, 2), stop=round(sl0, 2),
                           risk=round(risk / c[t] * 100, 2), t2=round(tp, 2), t3=round(float(c[t] + 3 * risk), 2),
                           dist=0.0, width=None, bars=None, ratio=None, compressed=False, quiet=False, vol_x=round(vx, 2),
                           vol_break=True, vol_pace=False, pressure=0, failed=[], above_hi=None, gap=None, rng_x=None,
                           stop_x=None, wick=None, sb=None, atclose=None, from_high=None, swing=True,
                           body_pct=round(float(pp["bodypct"][t]), 0), room=round(min(room, 100.0), 1),
                           hist=listed.get(s))
                if age == 0:
                    trig.append(rec)
                else:
                    cur = float(c[-1])
                    ts = ix[t]
                    rec.update(age=age, entry=rec["close"], now=round(cur, 2), now_r=round((cur - c[t]) / risk, 2),
                               now_pct=round((cur / c[t] - 1) * 100, 2), when=ts.strftime("%d %b %H:%M"))
                    live.append(rec)
                break  # one record per stock: the newest signal that is still running
        except Exception as ex:
            print("swing scan skipped", s, ex)
    trig.sort(key=lambda r: -r["vol_x"])
    live.sort(key=lambda r: (r["age"], -r["now_r"]))
    return trig, live, frames


def _stats(r):
    r = np.asarray(r, float)
    if not len(r):
        return None
    win, loss = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=int(len(r)), win=round(float((r > 0).mean() * 100), 1), pf=round(float(win / loss), 2) if loss > 0 else None,
                exp=round(float(r.mean()), 2))


def lab_summary(trades_path=None, list_path=None, out_path=None):
    """Results Lab numbers for the 2-hour Swing Master: all stocks, the list, and the list picked from the earlier half only."""
    trades_path = trades_path or ROOT / "docs" / "data" / "swing2h_trades.json"
    out_path = out_path or ROOT / "docs" / "data" / "swing2h_lab.json"
    d = json.loads(pathlib.Path(trades_path).read_text())
    t = pd.DataFrame(d["user_rows"], columns=d["cols"])
    t = t[t["open"] == 0].copy()
    t["when"] = pd.to_datetime(t["signal"])
    cut = t["when"].quantile(0.5)
    lst = {x["symbol"] for x in load_list(list_path).get("symbols", [])}
    early, late = t[t.when <= cut], t[t.when > cut]

    def row(name, note, sub, pick=False):
        return dict(name=name, note=note, all=_stats(sub.R), early=None if pick else _stats(sub[sub.when <= cut].R),
                    late=_stats(sub[sub.when > cut].R))

    def good(g):
        s = _stats(g.R)
        return s["n"] >= 3 and s["win"] > 50 and (s["pf"] is None or s["pf"] > 2)

    pk = {s for s, g in early.groupby("sym") if good(g)}
    rows = [row("All stocks", "Every stock that gave a signal", t),
            row("The list stocks", "Picked after looking at these same trades, so it looks better than it can be", t[t.sym.isin(lst)]),
            row("Walk-forward", f"{len(pk)} stocks picked using only the earlier half, then traded in the later half", late[late.sym.isin(pk)], pick=True)]
    out = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"),
               split=str(cut)[:16], stocks=int(t.sym.nunique()), list_size=len(lst), rows=rows,
               list=load_list(list_path).get("symbols", []),
               note="Results are in R (risk units) before costs. Half leaves at 2R and the rest trails the candle low.")
    pathlib.Path(out_path).write_text(json.dumps(out))
    return out


def dhan_summary(trades_path=None, out_path=None, old_trades=None, min_trades=4):
    """The 2-hour Swing Master on about 5 years of Dhan bars.
    Rows: all stocks; the 11:15 signals; the 11:15 list stocks (win rate above 40%, profit factor above 1.8, picked after seeing the
    trades, so it looks better than it can be); walk-forward (pick on the earlier part, trade the later part); and the first
    list of 79 stocks on the years before it was made (never seen when it was picked)."""
    trades_path = trades_path or ROOT / "docs" / "data" / "swing2h_trades_dhan.json"
    out_path = out_path or ROOT / "docs" / "data" / "swing2h_dhan_lab.json"
    old_trades = old_trades or ROOT / "docs" / "data" / "swing2h_trades.json"
    d = json.loads(pathlib.Path(trades_path).read_text())
    t = pd.DataFrame(d["user_rows"], columns=d["cols"])
    t = t[t["open"] == 0].copy()
    t["when"] = pd.to_datetime(t["signal"])
    t = t[t.when.notna()]
    t11 = t[t.when.dt.strftime("%H:%M") == "11:15"]
    first_old = None
    try:
        o = json.loads(pathlib.Path(old_trades).read_text())
        first_old = pd.to_datetime(pd.DataFrame(o["user_rows"], columns=o["cols"])["signal"]).min()
    except Exception:
        pass
    cut = t11["when"].quantile(0.6)
    old79 = {x["symbol"] for x in load_list().get("symbols", []) if x.get("set") in ("yahoo79", "both")}

    def good(g, m):
        s = _stats(g.R)
        return s["n"] >= m and s["win"] > 40 and (s["pf"] is None or s["pf"] > 1.8)

    def yearly(sub):
        return [dict(year=int(y), **(_stats(g.R) or {})) for y, g in sub.groupby(sub.when.dt.year)]

    pass_all = {s for s, g in t11.groupby("sym") if good(g, min_trades)}
    early, late = t11[t11.when <= cut], t11[t11.when > cut]
    pass_early = {s for s, g in early.groupby("sym") if good(g, min_trades)}
    sub_all = t11[t11.sym.isin(pass_all)]
    wf = late[late.sym.isin(pass_early)]
    rows = [dict(name="All stocks, all signal times", short="All times", note=f"Every stock that gave a signal, {str(t.when.min())[:10]} to {str(t.when.max())[:10]}", all=_stats(t.R), years=yearly(t)),
            dict(name="All stocks, 11:15 signals only", short="11:15", note="Signals on the 11:15 bar only (entered at 13:15)", all=_stats(t11.R), years=yearly(t11)),
            dict(name="The 11:15 list stocks", short="11:15 list", note=f"{len(pass_all)} stocks with at least {min_trades} trades at 11:15, win rate above 40% and profit factor above 1.8. Picked after seeing these trades, so it looks better than it can be",
                 all=_stats(sub_all.R), years=yearly(sub_all)),
            dict(name="Walk-forward", short="Walk-fwd", note=f"{len(pass_early)} stocks picked using only trades up to {str(cut)[:10]}, then traded after that date (11:15 signals)",
                 all=_stats(wf.R), years=yearly(wf))]
    if first_old is not None and old79:
        before = t[(t.when < first_old) & t.sym.isin(old79)]
        base = t[t.when < first_old]
        bs = _stats(base.R) or {}
        rows.append(dict(name="First 79-stock list, years before it was made", short="79 list", note=f"Trades before {str(first_old)[:10]}, a period that list was never picked from. All stocks in the same period: {bs.get('n')} trades, win {bs.get('win')}%, profit factor {bs.get('pf')}",
                         all=_stats(before.R), years=yearly(before)))
    best = []
    for s in sorted(pass_all):
        st = _stats(t11[t11.sym == s].R)
        best.append(dict(symbol=s, trades=st["n"], win=st["win"], pf=st["pf"], avg_r=st["exp"]))
    best.sort(key=lambda r: (-(r["pf"] if r["pf"] is not None else 99), -r["trades"]))
    out = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"), stocks=int(t.sym.nunique()),
               first=str(t.when.min())[:10], last=str(t.when.max())[:10], min_trades=min_trades, rows=rows, list=best,
               note="Results are in R (risk units) before costs. Half leaves at 2R and the rest trails the candle low.")
    pathlib.Path(out_path).write_text(json.dumps(out))
    return out
