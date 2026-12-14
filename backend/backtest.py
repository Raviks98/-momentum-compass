"""Results Lab: replays the scan rules over past daily and weekly data, bar by bar.

Every decision uses only data available on that day. Output: docs/data/backtest.json.
"""
import json
import datetime as dt
import numpy as np
import pandas as pd
import run
import ledger

CFG, R, L = run.CFG, run.R, run.L
BT = CFG["backtest"]


def sim(o, h, l, c, j, entry, stop, tgt, horizon):
    """Walk forward from bar j. If one bar touches both stop and target, the stop is assumed first."""
    risk = entry - stop
    last = len(c) - 1
    end = min(j + horizon, last)
    mfe = mae = 0.0
    for k in range(j + 1, end + 1):
        mfe = max(mfe, (h[k] - entry) / risk)
        mae = min(mae, (l[k] - entry) / risk)
        if l[k] <= stop:
            return "stop", (min(o[k], stop) - entry) / risk, k - j, mfe, mae
        if h[k] >= tgt:
            return "target", (tgt - entry) / risk, k - j, mfe, mae
    if j + horizon > last:
        return "open", None, last - j, mfe, mae
    return "timeout", (c[end] - entry) / risk, end - j, mfe, mae


def stance_of(ratio):
    for th, name, _ in CFG["gauge"]:
        if ratio >= th:
            return name
    return "Stand Aside"


def context(frames, gmap):
    """Point-in-time strength rating, front-runner flag, market stance and group status for every date."""
    close = pd.DataFrame({s: d.close for s, d in frames.items()}).sort_index()
    high = pd.DataFrame({s: d.high for s, d in frames.items()}).reindex(close.index)
    ret = lambda k: close / close.shift(k) - 1
    blend = .4 * ret(63) + .2 * ret(126) + .2 * ret(189) + .2 * ret(252)
    rs = (blend.rank(axis=1, pct=True) * 98 + 1)
    fh = (close / high.rolling(252, min_periods=200).max() - 1) * 100
    e50, e200 = close.ewm(span=50, adjust=False).mean(), close.ewm(span=200, adjust=False).mean()
    front = (rs >= L["rs_min"]) & (fh >= -L["within_pct"]) & (close > e50) & (e50 > e200)
    r5 = ret(5)
    up, dn = (r5 >= .04).sum(axis=1), (r5 <= -.04).sum(axis=1)
    stance = (up / dn.clip(lower=1)).map(stance_of)
    names = np.array([gmap.get(s, "Unclassified") for s in front.columns])
    gfront = front.T.groupby(names).sum().T
    return rs, front, stance, gfront


def window(d, j, held, before=30, after=6):
    """Candles around one trade: `before` bars ahead of the entry bar up to `after` bars past the exit."""
    lo, hi = max(0, j - before), min(len(d), j + held + after + 1)
    seg = d.iloc[lo:hi]
    days = ((seg.index.normalize().tz_localize(None) - pd.Timestamp("1970-01-01")).days).tolist()
    r = lambda col: [round(float(v), 2) for v in seg[col].tolist()]
    return dict(d0=int(days[0]), g=[int(b - a) for a, b in zip(days[:-1], days[1:])], o=r("open"), h=r("high"),
                l=r("low"), c=r("close"), i=int(j - lo), n=int(held))


def collect(frames, ctx):
    rs, front, stance, gfront = ctx
    idx = rs.index
    rows = []
    arrs = {}
    for s, df in frames.items():
        for tf in ("1d", "1w"):
            d0 = df if tf == "1d" else run.weekly(df)
            c = CFG["tf"][tf]
            if len(d0) < BT["start"][tf] + 20:
                continue
            d = run.prep(d0)
            n = c["lookback"]
            cand = (d.close > d.high.shift(1).rolling(n).max()) & (d.close > d.e50) & (d.e50 > d.e200)
            o, h, l, cl = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
            nxt = 0
            for j in np.flatnonzero(cand.to_numpy()):
                if j < BT["start"][tf] or j < nxt:
                    continue
                x = run.evaluate(s, d, tf, i=int(j), prepared=True)
                if not x or x["status"] != "trigger" or not x["risk"]:
                    continue
                H = BT["horizon"][tf]
                r2 = sim(o, h, l, cl, j, x["close"], x["stop"], x["t2"], H)
                if r2[0] == "open":
                    continue
                r3 = sim(o, h, l, cl, j, x["close"], x["stop"], x["t3"], H)
                nxt = j + r2[2] + 1
                ar = arrs.setdefault((s, tf), ledger.arrays(d))
                ex = ledger.exits(ar, int(j), x["close"], x["stop"], x["t2"], x["t3"], H)
                alt = {k: (None if ex[k][0] == "open" else ex[k][1]) for k in "BCDEFG"}
                date = d.index[j]
                p = idx.searchsorted(date, side="right") - 1
                rows.append(dict(
                    tf=tf, date=date, symbol=s, R=r2[1], outcome=r2[0], bars=r2[2],
                    mfe=r2[3], mae=r2[4], hit3=(r3[0] == "target"),
                    R3=alt["B"], RC=alt["C"], RD=alt["D"], RE=alt["E"], RF=alt["F"], RG=alt["G"],
                    entry=x["close"], stop=x["stop"], t2=x["t2"], t3=x["t3"], cw=window(d, int(j), int(r2[2])),
                    compressed=x["compressed"], quiet=x["quiet"], pressure=x["pressure"],
                    vol_x=x["vol_x"], risk=x["risk"],
                    ext=(x["close"] / x["trigger"] - 1) * 100,
                    above_hi=x["above_hi"], gap=x["gap"], stop_x=x["stop_x"], wick=x["wick"],
                    rs=float(rs.iat[p, rs.columns.get_loc(s)]) if p >= 0 else np.nan,
                    front=bool(front.iat[p, front.columns.get_loc(s)]) if p >= 0 else False,
                    stance=stance.iat[p] if p >= 0 else "n/a",
                    gcount=(float(gfront.iat[p, gfront.columns.get_loc(GM.get(s))])
                            if p >= 0 and GM.get(s, "Unclassified") != "Unclassified" and GM.get(s) in gfront.columns
                            else np.nan)))
    return pd.DataFrame(rows)


GM = {}


def stats(t, cut):
    if not len(t):
        return dict(n=0)
    wins, loss = t.R[t.R > 0].sum(), -t.R[t.R < 0].sum()
    a, b = t[t.date <= cut], t[t.date > cut]
    r = lambda v: None if v is None or pd.isna(v) else round(float(v), 2)
    return dict(n=int(len(t)), win=round(float((t.outcome == "target").mean() * 100), 1),
                exp=r(t.R.mean()), pf=r(wins / loss) if loss > 0 else None,
                r3=round(float(t.hit3.mean() * 100), 1), bars=r(t.bars.median()),
                mfe=r(t.mfe.mean()), mae=r(t.mae.mean()),
                n_in=int(len(a)), exp_in=r(a.R.mean()) if len(a) else None,
                n_out=int(len(b)), exp_out=r(b.R.mean()) if len(b) else None)


MODELS = [("Fixed 2R target (current)", "R"), ("Fixed 3R target", "R3"),
          ("Half at 2R, rest trails the 9-day average", "RC"),
          ("Half at 2R, rest trails the 21-day average", "RD"),
          ("No target, trails the 21-day average", "RE"),
          ("Fixed 2R target, stop moves to entry after +1R", "RF"),
          ("Half at 1R then stop to entry, rest to 3R", "RG")]


def exit_rows(t, cut):
    """Same trades, different exits. Only trades with the full holding period behind them."""
    t = t.dropna(subset=["R", "R3", "RC", "RD", "RE", "RF", "RG"])
    out = []
    for name, col in MODELS:
        if not len(t):
            continue
        v = t[col]
        wins, loss = v[v > 0].sum(), -v[v < 0].sum()
        run_, best = 0, 0
        for x in v.loc[t.sort_values("date").index]:
            run_ = run_ + 1 if x < 0 else 0
            best = max(best, run_)
        a, b = v[t.date <= cut], v[t.date > cut]
        out.append(dict(name=name, n=int(len(v)), win=round(float((v > 0).mean() * 100), 1),
                        exp=round(float(v.mean()), 2), pf=round(float(wins / loss), 2) if loss > 0 else None,
                        avg_win=round(float(v[v > 0].mean()), 2) if (v > 0).any() else None,
                        avg_loss=round(float(v[v < 0].mean()), 2) if (v < 0).any() else None, streak=int(best),
                        n_in=int(len(a)), exp_in=round(float(a.mean()), 2) if len(a) else None,
                        n_out=int(len(b)), exp_out=round(float(b.mean()), 2) if len(b) else None))
    return out


def analyse(t, export=None, tf="1d"):
    cut = t.date.quantile(BT["split"])
    t = t.copy()
    t["gstatus"] = np.where(t.gcount.isna(), "Unclassified",
                            np.where(t.gcount >= L["surging"], "Surging",
                                     np.where(t.gcount >= 1, "Emerging", "Dormant")))
    flt = {
        "Compressed": t.compressed, "Quiet Volume": t.quiet, "Volume breakout (1.5x or more)": t.vol_x >= R.get("vol_break", 1.5),
        "Front-runner": t.front, "3 or more Pressure dots": t.pressure >= 3,
        "Market Full Size": t.stance == "Full Size", "Group Surging or Emerging": t.gstatus.isin(["Surging", "Emerging"]),
        "Risk 5% or less": t.risk <= 5, "Close within 2% of trigger": t.ext <= 2}
    masks = []

    def mid(m):
        masks.append(np.asarray(m, dtype=bool))
        return len(masks) - 1

    row = lambda name, m: dict(name=name, k=mid(m), **stats(t[m], cut))
    sec = []
    steps = [("All triggers", pd.Series(True, index=t.index)), ("Compressed", flt["Compressed"]),
             ("+ Quiet Volume", flt["Compressed"] & flt["Quiet Volume"]),
             ("+ Volume breakout", flt["Compressed"] & flt["Quiet Volume"] & flt["Volume breakout (1.5x or more)"]),
             ("+ Front-runner", flt["Compressed"] & flt["Quiet Volume"] & flt["Volume breakout (1.5x or more)"] & flt["Front-runner"]),
             ("+ 3 or more Pressure dots", flt["Compressed"] & flt["Quiet Volume"] & flt["Volume breakout (1.5x or more)"] & flt["Front-runner"] & flt["3 or more Pressure dots"])]
    sec.append(dict(title="Build-up: each line adds one filter", rows=[row(a, m) for a, m in steps]))
    one = []
    for k, m in flt.items():
        one += [row("With: " + k, m), row("Without: " + k, ~m)]
    sec.append(dict(title="One filter at a time (every trigger, with and without it)", rows=one))
    bk = lambda title, col, edges, labels: sec.append(dict(title=title, rows=[
        row(lab, (col >= lo) & (col < hi)) for lab, (lo, hi) in zip(labels, zip(edges[:-1], edges[1:]))]))
    sec.append(dict(title="Pressure dots", rows=[row(f"{k} dot{'s' if k != 1 else ''}", t.pressure == k) for k in range(5)]))
    bk("Risk to stop", t.risk, [0, 3, 5, 7, 1e9], ["Up to 3%", "3 to 5%", "5 to 7%", "Over 7%"])
    bk("Close above trigger", t.ext, [-1e9, 1, 2, 4, 1e9], ["Up to 1%", "1 to 2%", "2 to 4%", "Over 4%"])
    bk("Strength (RS) rating", t.rs.fillna(-1), [-2, 0, 80, 94, 100], ["Not rated", "Below 80", "80 to 93", "94 and above"])
    bk("Volume on the breakout bar", t.vol_x, [0, 1, 1.5, 2.5, 1e9], ["Below average", "1 to 1.5x", "1.5 to 2.5x", "Over 2.5x"])
    sbx = (t.stop_x >= run.SB["stop_x"]) & (t.above_hi >= run.SB["above_hi"]) & (t.gap >= run.SB["gap"])
    sbx = sbx.fillna(False)
    nostand = t.stance != "Stand Aside"
    sec.append(dict(title="Breakout strength (how decisive the breakout bar was)", rows=[
        row("All triggers", pd.Series(True, index=t.index)),
        row("Stop at least 3 typical bar ranges away", t.stop_x >= run.SB["stop_x"]),
        row("+ Closed 2% or more above the prior 30-bar high", (t.stop_x >= run.SB["stop_x"]) & (t.above_hi >= run.SB["above_hi"])),
        row("+ Opened 0.3% or more above the prior close (Strong breakout)", sbx),
        row("Strong breakout, excluding Stand Aside", sbx & nostand),
        row("Not a Strong breakout", ~sbx),
        row("Closed at the high (upper wick under 5% of the bar)", t.wick <= run.SB["wick"]),
        row("Strong breakout and closed at the high", sbx & (t.wick <= run.SB["wick"]))]))
    if tf == "1d":
        core = nostand & (t.risk >= 8) & (t.ext >= 1)
        atc = nostand & (t.wick <= run.SB["wick"])
        agr = core | atc
        sec.append(dict(title="A-Grade rule (the Best setups list on the A-Grade page)", rows=[
            row("All triggers", pd.Series(True, index=t.index)),
            row("Skip Stand Aside", nostand),
            row("+ Stop 8% or more away", nostand & (t.risk >= 8)),
            row("+ Closed 1% or more above the trigger", core),
            row("Or closed at the high (upper wick under 5%), not Stand Aside", atc),
            row("A-Grade rule: either of the two above", agr),
            row("Everything the A-Grade rule leaves out", ~agr)]))
    else:
        fr_ = t.stance.isin(["Full Size", "Reduced"])
        vb_ = t.vol_x >= 1.5
        wk = fr_ & vb_
        sec.append(dict(title="A-Grade rule, Weekly (the Best setups list on the A-Grade page)", rows=[
            row("All triggers", pd.Series(True, index=t.index)),
            row("Market Full Size or Reduced", fr_),
            row("+ Volume 1.5x or more (the Weekly A-Grade rule)", wk),
            row("+ Opened 0.3% or more above the prior close (stricter)", wk & (t.gap >= 0.3)),
            row("Everything the Weekly A-Grade rule leaves out", ~wk)]))
    bk("Stop distance in typical bar ranges", t.stop_x.fillna(-1), [-2, 0, 2, 3, 4, 1e9], ["Not measured", "Under 2", "2 to 3", "3 to 4", "4 or more"])
    bk("Close above the prior 30-bar high", t.above_hi.fillna(-99), [-100, 0.5, 1, 2, 4, 1e9], ["Not measured or under 0.5%", "0.5 to 1%", "1 to 2%", "2 to 4%", "4% or more"])
    bk("Opening gap vs the prior close", t.gap.fillna(-99), [-100, 0, 0.3, 1, 1e9], ["Gapped down or not measured", "0 to 0.3%", "0.3 to 1%", "Over 1%"])
    sec.append(dict(title="Market stance on the day", rows=[row(k, t.stance == k) for k in ("Full Size", "Reduced", "Defensive", "Stand Aside")]))
    sec.append(dict(title="Group status on the day", rows=[row(k, t.gstatus == k) for k in ("Surging", "Emerging", "Dormant", "Unclassified")]))
    rs94, surg = t.rs >= 94, t.gstatus == "Surging"
    nost = t.stance != "Stand Aside"
    combos = [("All triggers", pd.Series(True, index=t.index)), ("RS 94 and above", rs94), ("Surging group", surg),
              ("RS 94+ and Surging group", rs94 & surg), ("RS 94+ excluding Stand Aside", rs94 & nost),
              ("Surging group excluding Stand Aside", surg & nost),
              ("RS 94+, Surging, excluding Stand Aside", rs94 & surg & nost),
              ("Market Full Size or Reduced", t.stance.isin(["Full Size", "Reduced"])),
              ("Neither RS 94+ nor Surging", ~rs94 & ~surg)]
    sec.append(dict(title="Leadership combinations", rows=[row(a, m) for a, m in combos]))
    for title, m in (("Exit models: all triggers", pd.Series(True, index=t.index)),
                     ("Exit models: RS 94 and above", rs94), ("Exit models: RS 94+ in Surging groups", rs94 & surg)):
        sec.append(dict(title=title, kind="exit", k=mid(m), rows=exit_rows(t[m], cut)))
    for s in sec:
        s["rows"] = [r for r in s["rows"] if r.get("n")]
    if export is not None and masks:
        # every trade, with a bit for each table row it belongs to, so the page can list the trades behind any row
        M = np.vstack(masks)
        width = (len(masks) + 3) // 4
        r2 = lambda v: None if v is None or pd.isna(v) else round(float(v), 2)
        rows = []
        for i, x in enumerate(t.itertuples()):
            bits = 0
            for k in np.flatnonzero(M[:, i]):
                bits |= 1 << int(k)
            rows.append([str(x.date.date()), x.symbol, r2(x.R), x.outcome, int(x.bars), r2(x.mfe), r2(x.mae), r2(x.rs),
                         r2(x.risk), r2(x.ext), r2(x.vol_x), int(x.pressure), x.stance, x.gstatus,
                         r2(x.entry), r2(x.stop), r2(x.t2), r2(x.t3), format(bits, "0%dx" % width)])
        rows.sort(key=lambda r: r[0], reverse=True)
        export.update(cols=["date", "symbol", "R", "outcome", "bars", "mfe", "mae", "rs", "risk", "ext", "vol_x",
                            "pressure", "stance", "group", "entry", "stop", "t2", "t3", "mask"], rows=rows)
    return dict(trades=int(len(t)), start=str(t.date.min().date()), end=str(t.date.max().date()),
                split=str(cut.date()), sections=sec)


def main():
    syms = run.universe("all")
    frames = run.fetch(syms, period=BT["period"])
    liquid = [s for s, d in frames.items() if (d.close * d.volume).tail(20).median() / 1e7 >= L["min_value_cr"]]
    frames = {s: frames[s] for s in liquid}
    cache = run.OUT / "groups_cache.json"
    gm = json.loads(cache.read_text()) if cache.exists() else {}
    for s, v in run.IND.items():
        gm.setdefault(s, v)
    GM.update(gm)
    print("stocks", len(frames))
    ctx = context(frames, GM)
    t = collect(frames, ctx)
    out = {}
    tx = {}
    for tf in ("1d", "1w"):
        sub = t[t.tf == tf] if len(t) else t
        if len(sub) >= 20:
            exp = {}
            out[tf] = analyse(sub, exp, tf)
            if exp:
                tx[tf] = exp
            print(tf, "trades", len(sub))
    now = dt.datetime.now(run.IST)
    try:
        import portfolio
        rep = portfolio.replay(t, frames, GM) if len(t) else None
        if rep:
            rep.update(generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()))
            run.dump("portfolio_replay.json", rep)
            sm = rep["summary"]
            print("portfolio replay: trades", sm["trades"], "win", sm["win_rate"], "pf", sm["pf"], "return %", sm["ret_pct"],
                  "max drawdown %", sm.get("max_dd_pct"))
    except Exception as ex:
        print("portfolio replay skipped:", ex)
    try:
        import momentum
        spath = run.OUT / "shares_cache.json"
        shares = json.loads(spath.read_text()) if spath.exists() else {}
        mkt = momentum.nifty_filter("10y")
        rs_, front_, stance_, gfront_ = ctx
        ridx = rs_.index

        def lookup(sym, date):
            p = ridx.searchsorted(date, side="right") - 1
            if p < 0 or sym not in rs_.columns:
                return np.nan, "n/a", "Unclassified"
            g = GM.get(sym, "Unclassified")
            gc = float(gfront_.iat[p, gfront_.columns.get_loc(g)]) if g != "Unclassified" and g in gfront_.columns else np.nan
            st = "Unclassified" if np.isnan(gc) else "Surging" if gc >= L["surging"] else "Emerging" if gc >= 1 else "Dormant"
            return float(rs_.iat[p, rs_.columns.get_loc(sym)]), stance_.iat[p], st

        mt = momentum.collect(frames, mkt, shares, lookup=lookup)
        try:
            spath.write_text(json.dumps(shares))
        except Exception:
            pass
        mres = momentum.analyse(mt) if len(mt) else {}
        run.dump("momentum_bt.json", dict(
            generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()), stocks=len(frames), modes=mres,
            exits=[dict(key=k, label=v) for k, v in momentum.EXITS],
            notes=["Uses today's stock list, so stocks that were delisted or collapsed are missing. This flatters the results.",
                   "Stop is the low of the trigger day. If a bar touches both the stop and a target, the stop is counted first. A gap below the stop exits at the open.",
                   "Trades last up to 20 days and then end at the close. 'Buy at next day's open' is what you can actually do after an end-of-day scan.",
                   "Market cap uses today's share count times the price on the day. Stocks whose share count could not be found skip the market cap rule.",
                   "The Nifty 50 rule is checked on every past date.",
                   "A few large winners carry the average, so the column 'Average, wins capped at 3R' is the safer guide.",
                   "Past results do not promise future results."]))
        print("surge trades", len(mt), "nifty filter", mkt is not None)
    except Exception as ex:
        print("surge backtest skipped:", ex)
    try:
        import shutil
        base = run.OUT / "tradecandles"
        shutil.rmtree(base, ignore_errors=True)
        base.mkdir(parents=True, exist_ok=True)
        per = {}
        for x in t.itertuples():
            per.setdefault(x.symbol, {}).setdefault(x.tf, {})[str(x.date.date())] = x.cw
        for sym, v in per.items():
            (base / (sym.replace("/", "_").replace("&", "_") + ".json")).write_text(json.dumps(v, separators=(",", ":")))
        print("trade candle files:", len(per), "trades", int(sum(len(z) for v in per.values() for z in v.values())))
    except Exception as ex:
        print("trade candles skipped:", ex)
    try:
        run.dump("backtest_trades.json", dict(generated=now.strftime("%d %b %Y, %H:%M IST"), tf=tx))
        print("trade list written:", {k: len(v["rows"]) for k, v in tx.items()})
    except Exception as ex:
        print("trade list skipped:", ex)
    run.dump("backtest.json", dict(
        generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()), stocks=len(frames), tf=out,
        notes=[f"Uses today's stock list, so stocks that were delisted or collapsed are missing. This flatters the results.",
               "Entry is the close of the breakout bar. The stop is the base low. If one bar touches both the stop and the target, the stop is counted first.",
               "A trade ends at the stop, the 2R target, or after 60 daily bars or 26 weekly bars at the closing price. Trades still open are left out.",
               "Market stance and group status are recomputed for each past date. Group names are today's.",
               "Past results do not promise future results. Small samples (under 30 trades) are not reliable."]))


def swing_lab():
    try:
        import swing_live
        swing_live.lab_summary()
        print("2 hour Swing Master summary written")
    except Exception as ex:
        print("2 hour Swing Master summary skipped:", ex)


if __name__ == "__main__":
    main()
    swing_lab()
