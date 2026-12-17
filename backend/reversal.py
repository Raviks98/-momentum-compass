"""Intraday Reversal: a paper-only live test of one rule found in the market regime lab.

Rule (all numbers fixed from the training days; nothing here is tuned on live data):
  1. Regime day: the average 5-day change of the liquid stocks (close of yesterday against the close 6 trading days ago) is -1.469% or lower.
  2. At 10:15, a liquid stock (20-day average traded value >= 20 crore, price >= 50) is down at least 1.0 "unit" since the open.
     One unit = the stock's usual daily high-to-low range (20-day average).
  3. Paper buy at the open of the 10:15 bar, paper sell at the open of the 15:15 bar. Up to 10 stocks a day, the biggest fall first, 20,000 each.
Run from the Market loop every 15 minutes. It does the work that fits the clock: a morning regime reading, the 10:15 entries, the 15:15 exits.
Data: Yahoo 5-minute bars (they can be late or have holes; the log says when an entry or exit used a later bar).
Educational use only. Nothing here places an order. Past results do not promise future results.
"""
import datetime as dt
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "reversal.json"
LIST = ROOT / "config" / "abcd_list.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NB, DECISION, EXIT_BAR = 75, 12, 72
REGIME_CUT = -0.01469      # bottom quarter of the training days (regime lab, 5-day trend at 10:15)
Z_CUT = -1.0
MIN_VAL, MIN_PRICE = 20.0, 50.0
CAPITAL, SLOTS = 200000, 10
PER = CAPITAL // SLOTS
COST = 0.0020              # round trip: charges about 0.10% + slippage 0.05% each way
ENTRY_AFTER, ENTRY_UNTIL, EXIT_AFTER, EXIT_LATE = (10, 19), (11, 30), (15, 16), (15, 30)
BACKTEST = dict(period_train="18 Dec 2024 to 25 Feb 2026", period_test="26 Feb to 17 Dec 2026", cost_pct=0.18,
                train=dict(trades=819, avg=0.67, pf=2.03, win=57), test=dict(trades=486, avg=0.74, pf=2.45, win=66),
                note="Past replay on Dhan 5-minute bars of 913 stocks, every qualifying stock counted (no cap of 10), 0.18% costs. About 34 market days sit behind the 486 test trades, and the trades on one day move together.")


def hm(t):
    return t.hour * 60 + t.minute


def day_tables(frames):
    """Per stock: complete past days (value, range, close) and today's bars as arrays by 5-minute slot."""
    per = {}
    for s, x in frames.items():
        if x is None or not len(x):
            continue
        idx = x.index
        if idx.tz is not None:
            idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
        k = ((idx.hour * 60 + idx.minute) - 555) // 5
        ok = (k >= 0) & (k < NB)
        if not ok.any():
            continue
        d = pd.DataFrame({"o": x["open"].values[ok], "h": x["high"].values[ok], "l": x["low"].values[ok], "c": x["close"].values[ok], "v": x["volume"].values[ok],
                          "day": idx.normalize()[ok], "k": np.asarray(k)[ok]})
        per[s] = d
    return per


def analyse(frames, today):
    """frames: {symbol: DataFrame(open, high, low, close, volume)} with 5-minute bars. today: a date.
    Returns (regime dict, rows), rows = one dict per eligible stock with the 10:15 reading when bars allow."""
    per = day_tables(frames)
    td = pd.Timestamp(today)
    # trading days that most stocks have in full
    cnt = {}
    for d in per.values():
        full = d[d["day"] < td].groupby("day").size()
        for dd in full[full >= 72].index:
            cnt[dd] = cnt.get(dd, 0) + 1
    if not cnt:
        return dict(ok=False, why="no complete past days"), []
    top = max(cnt.values())
    past = sorted(dd for dd, n in cnt.items() if n >= 0.5 * top)
    if len(past) < 8:
        return dict(ok=False, why="too few past days"), []
    d1, d6 = past[-1], past[-6] if len(past) >= 6 else None
    rows, t5 = [], []
    for s, d in per.items():
        pd_ = d[d["day"] < td]
        if pd_.empty:
            continue
        g = pd_.groupby("day")
        n = g.size()
        okd = n[n >= 72].index
        if len(okd) < 10:
            continue
        pdd = pd_[pd_["day"].isin(okd)]
        gg = pdd.groupby("day")
        val = (pdd.assign(x=pdd["c"] * pdd["v"]).groupby("day")["x"].sum() / 1e7)
        rng = (gg["h"].max() - gg["l"].min()) / gg["c"].mean()
        last = val.index[-20:]
        avgval, dvol = float(val.loc[last].mean()), float(rng.loc[last].mean())
        cl = gg["c"].last()
        if d1 not in cl.index or d6 is None or d6 not in cl.index:
            continue
        tc = d[d["day"] == td].set_index("k")
        o0 = float(tc["o"].iloc[0]) if len(tc) and 0 in tc.index else float(cl.loc[d1])
        if avgval < MIN_VAL or o0 < MIN_PRICE or not dvol > 0:
            continue
        tr5 = float(cl.loc[d1] / cl.loc[d6] - 1)
        t5.append(tr5)
        row = dict(symbol=s, avgval=round(avgval, 1), dvol=dvol, prev_close=float(cl.loc[d1]))
        if len(tc) and 0 in tc.index and DECISION in tc.index and len(tc[tc.index < DECISION]) >= 10:
            oj = float(tc.loc[DECISION, "o"])
            ret = oj / o0 - 1
            row.update(open=o0, oj=oj, ret=ret, z=ret / dvol)
            if EXIT_BAR in tc.index:
                row["ox"] = float(tc.loc[EXIT_BAR, "o"])
        rows.append(row)
    if len(t5) < 100:
        return dict(ok=False, why=f"only {len(t5)} stocks had data"), rows
    tr = float(np.mean(t5))
    return dict(ok=True, trend5_pct=round(tr * 100, 3), cut_pct=round(REGIME_CUT * 100, 3), on=bool(tr <= REGIME_CUT), stocks=len(t5)), rows


def load():
    try:
        return json.loads(OUT.read_text())
    except Exception:
        return None


def blank():
    return dict(rule=dict(regime_cut_pct=round(REGIME_CUT * 100, 3), z_cut=Z_CUT, decision="10:15", exit="15:15", min_value_cr=MIN_VAL, min_price=MIN_PRICE,
                          capital=CAPITAL, slots=SLOTS, per=PER, cost_pct=COST * 100), backtest=BACKTEST, today=None, open=[], closed=[], days=[], summary={})


def pf(xs):
    w = sum(x for x in xs if x > 0)
    l = -sum(x for x in xs if x < 0)
    return round(w / l, 2) if l > 0 else None


def summarise(st):
    cl = st["closed"]
    net = [t["net_pct"] for t in cl]
    pnl = [t["pnl"] for t in cl]
    byday = {}
    for t in cl:
        byday[t["date"]] = byday.get(t["date"], 0) + t["pnl"]
    eq, cum = [], CAPITAL
    for d in sorted(byday):
        cum += byday[d]
        eq.append(round(cum))
    peak, dd = CAPITAL, 0
    for v in eq:
        peak = max(peak, v)
        dd = min(dd, v / peak - 1)
    st["summary"] = dict(trade_days=len(byday), trades=len(cl), avg_net_pct=round(float(np.mean(net)) * 100, 3) if net else None,
                         win_rate=round(sum(1 for x in net if x > 0) / len(net) * 100, 1) if net else None, pf=pf(pnl), total_pnl=round(sum(pnl)),
                         ret_pct=round(sum(pnl) / CAPITAL * 100, 2), worst_fall_pct=round(dd * 100, 2), equity=eq,
                         enough=len(byday) >= 30)


def fetch_frames(syms, min_len=300):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import run  # noqa: E402
    return run.fetch(syms, interval="5m", period="1mo" if min_len > 5 else "5d", min_len=min_len)


def bar_open(f, day, k):
    """Open of the 5-minute slot k (0 = 9:15) on a day, or None."""
    if f is None or not len(f):
        return None
    idx = f.index
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    slot = ((idx.hour * 60 + idx.minute) - 555) // 5
    m = (idx.normalize() == pd.Timestamp(day)) & (np.asarray(slot) == k)
    return float(f["open"].values[m][0]) if m.any() else None


def settle(st, now, frames):
    """15:15 exits (also closes older leftovers) and live marks for open trades. Needs data for the open symbols only."""
    iso = now.date().isoformat()
    mins = hm(now)
    keep = []
    for t in st["open"]:
        due = t["date"] < iso or mins >= EXIT_AFTER[0] * 60 + EXIT_AFTER[1]
        if not due:
            keep.append(t)
            continue
        f = frames.get(t["symbol"])
        x = bar_open(f, t["date"], EXIT_BAR) if t["date"] == iso else None
        if x is None and (t["date"] < iso or mins >= EXIT_LATE[0] * 60 + EXIT_LATE[1]):
            x = float(f["close"].iloc[-1]) if f is not None and len(f) else None   # no 15:15 bar came: last known price, flagged
            t["note"] = "closed late"
        if x is None:
            keep.append(t)
            continue
        net = x / t["entry"] - 1 - COST
        st["closed"].append(dict(t, exit=round(float(x), 2), net_pct=round(net, 5), pnl=round(net * t["qty"] * t["entry"], 2)))
    st["open"] = keep
    for t in st["open"]:
        f = frames.get(t["symbol"])
        if f is not None and len(f):
            t["last"] = round(float(f["close"].iloc[-1]), 2)


def step(st, now, frames):
    """Pure bookkeeping given the clock and 5-minute bars. Returns True when the state changed."""
    today = now.date()
    iso = today.isoformat()
    mins = hm(now)
    reg, rows = analyse(frames, today)
    td = st.get("today")
    if not td or td.get("date") != iso:
        td = st["today"] = dict(date=iso, status="waiting", regime=None, qualifiers=[], taken=[])
    td["regime"] = reg
    td["updated"] = now.strftime("%H:%M IST")
    if not reg.get("ok"):
        td["status"] = "no_data"
        td["why"] = reg.get("why")
        return True
    # 10:15 entries
    if mins >= ENTRY_AFTER[0] * 60 + ENTRY_AFTER[1] and td["status"] in ("waiting", "no_data") and not any(d["date"] == iso for d in st["days"]):
        cand = sorted((r for r in rows if "z" in r and r["z"] <= Z_CUT), key=lambda r: r["z"])
        td["qualifiers"] = [dict(symbol=r["symbol"], z=round(r["z"], 2), fall_pct=round(r["ret"] * 100, 2), price=round(r["oj"], 2), taken=False) for r in cand[:40]]
        td["n_qualify"] = len(cand)
        late = mins > ENTRY_UNTIL[0] * 60 + ENTRY_UNTIL[1]
        if late:
            td["status"] = "missed"
        elif not reg["on"]:
            td["status"] = "regime_off"
            st["days"].append(dict(date=iso, regime_on=False, trend5_pct=reg["trend5_pct"], trades=0, n_qualify=len(cand)))
        elif not any("z" in r for r in rows):
            td["status"] = "no_data"
            td["why"] = "no 10:15 bars yet"
        else:
            td["status"] = "entered"
            for r, q in zip(cand[:SLOTS], td["qualifiers"]):
                q["taken"] = True
                qty = int(PER // r["oj"])
                if qty < 1:
                    q["taken"] = False
                    continue
                st["open"].append(dict(symbol=r["symbol"], date=iso, entry=round(r["oj"], 2), qty=qty, z=round(r["z"], 2), fall_pct=round(r["ret"] * 100, 2)))
            td["taken"] = [t["symbol"] for t in st["open"] if t["date"] == iso]
            st["days"].append(dict(date=iso, regime_on=True, trend5_pct=reg["trend5_pct"], trades=len(td["taken"]), n_qualify=len(cand)))
    settle(st, now, frames)
    if st["today"]["date"] == iso and st["today"]["status"] == "entered" and not st["open"]:
        st["today"]["status"] = "closed"
    st["closed"] = st["closed"][-800:]
    st["days"] = st["days"][-400:]
    summarise(st)
    return True


def main():
    now = dt.datetime.now(IST)
    if now.weekday() >= 5:
        print("weekend")
        return
    mins = hm(now)
    st = load() or blank()
    st.setdefault("rule", blank()["rule"])
    st["backtest"] = BACKTEST
    iso = now.date().isoformat()
    td = st.get("today") or {}
    need_signal = mins >= ENTRY_AFTER[0] * 60 + ENTRY_AFTER[1] and not any(d["date"] == iso for d in st["days"]) and td.get("status") != "missed"
    need_exit = bool(st["open"])   # live marks while a trade is open, then the 15:15 exit
    need_morning = 9 * 60 + 16 <= mins < ENTRY_AFTER[0] * 60 + ENTRY_AFTER[1] and td.get("date") != iso
    if not (need_signal or need_exit or need_morning):
        print("reversal: nothing to do at", now.strftime("%H:%M"))
        return
    if not (need_signal or need_morning):
        # only the open trades need data: a quick fetch of a handful of symbols, so this can run every 5 minutes
        frames = fetch_frames(sorted({t["symbol"] for t in st["open"]}), min_len=5)
        print("reversal: marking", len(frames), "open symbols")
        settle(st, now, frames)
        summarise(st)
        if st.get("today", {}).get("date") == iso and st["today"].get("status") == "entered" and not st["open"]:
            st["today"]["status"] = "closed"
        if st.get("today"):
            st["today"]["updated"] = now.strftime("%H:%M IST")
    else:
        syms = json.loads(LIST.read_text())["symbols"]
        frames = fetch_frames(syms)
        print("reversal: stocks with 5-minute data", len(frames))
        if len(frames) < 300:
            print("too little data, leaving the state alone")
            return
        step(st, now, frames)
    st["generated"] = now.strftime("%d %b %Y, %H:%M IST")
    OUT.write_text(json.dumps(st, separators=(",", ":"), default=float))
    print("reversal:", st["today"].get("status"), st["today"].get("regime"), "open", len(st["open"]), "closed", len(st["closed"]))


if __name__ == "__main__":
    main()
