"""SectorPulse backend: leadership board, base-breakout scan, market gauge."""
import json
import time
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yaml
import yfinance as yf
from sectormap import canon, broad_name, NAMES as NSE_NAMES, set_mode

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/settings.yaml").read_text())
OUT = ROOT / "docs/data"
R, L = CFG["rules"], CFG["leadership"]
set_mode(L.get("sector_detail", "fine"))
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
# "Strong breakout": the breakout bar clearly cleared the old high, opened above yesterday's close, and the stop is at
# least this many typical bar ranges away. Defaults come from the Results Lab study; the daily chart only.
SB = dict(stop_x=3.0, above_hi=2.0, gap=0.3, wick=5.0, lookback=30, atr=14)
SB.update(CFG.get("breakout_strength") or {})


HD = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.9"}
IND = {}
YAHOO_DOWN = False  # set once Yahoo refuses sector lookups, so later calls skip them


def _csv(url, ses=None):
    import csv
    import io
    txt = (ses or requests).get(url, headers=HD, timeout=25).text
    rows = list(csv.DictReader(io.StringIO(txt)))
    return [{(k or "").strip().upper(): (v or "").strip() for k, v in r.items()} for r in rows]


def universe(mode="all"):
    """mode 'all' = every NSE equity; 'core' = F&O + Nifty 500 + bundled list."""
    syms, src = [], []
    ses = requests.Session()
    try:
        ses.get("https://www.nseindia.com", headers=HD, timeout=15)
    except Exception:
        pass
    try:
        for r in _csv(CFG["fno_url"], ses):
            v = r.get("SYMBOL", "")
            if v and v != "SYMBOL" and "NIFTY" not in v and r.get("UNDERLYING", "x") != "" and v.isascii():
                syms.append(v)
        src.append("fno")
    except Exception:
        pass
    try:
        for r in _csv(CFG["nifty500_url"]):
            if r.get("SYMBOL"):
                syms.append(r["SYMBOL"])
                if r.get("INDUSTRY"):
                    IND[r["SYMBOL"]] = r["INDUSTRY"]
        src.append("nifty500")
    except Exception:
        pass
    base = "https://niftyindices.com/IndexConstituent/"
    extra_lists = CFG.get("industry_urls") or [base + n for n in (
        "ind_niftytotalmarket_list.csv", "ind_niftymicrocap250_list.csv", "ind_niftysmallcap250list.csv",
        "ind_niftymidcap150list.csv")]
    got = {}
    for u in extra_lists:
        try:
            n = 0
            for r in _csv(u):
                sy, ind = r.get("SYMBOL", ""), r.get("INDUSTRY", "")
                if sy and ind and sy not in IND:
                    IND[sy] = ind
                    n += 1
            got[u.rsplit("/", 1)[-1]] = n
        except Exception:
            got[u.rsplit("/", 1)[-1]] = "unreachable"
    print("NSE industry lists, new stocks given a sector:", got)
    if mode == "all":
        try:
            n0 = len(syms)
            for r in _csv(CFG["equity_url"], ses):
                if r.get("SERIES") == "EQ" and r.get("SYMBOL"):
                    syms.append(r["SYMBOL"])
            src.append("all-listed")
        except Exception:
            pass
    for name in ("universe.txt", "symbols.txt"):
        extra = ROOT / "config" / name
        if extra.exists():
            syms += extra.read_text().split()
    if len(set(syms)) < 50:
        syms += CFG["fallback"]
    out = sorted(set(syms))
    print("universe", mode, len(out), "sources:", src or "bundled only")
    return out


def fetch(syms, interval="1d", period="2y", min_len=130, closed_minutes=0):
    frames = {}
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    for i in range(0, len(syms), 40):
        part = syms[i:i + 40]
        d = None
        for _ in range(2):
            try:
                d = yf.download([s + ".NS" for s in part], period=period, interval=interval,
                                auto_adjust=False, group_by="ticker", progress=False, threads=True)
                break
            except Exception:
                time.sleep(3)
        if d is None:
            continue
        time.sleep(0.5)
        for s in part:
            try:
                x = d[s + ".NS"].dropna(subset=["Close"])
                x.columns = [str(c).lower() for c in x.columns]
                x = x[["open", "high", "low", "close", "volume"]]
                if closed_minutes and len(x):  # drop the bar that is still forming
                    last = x.index[-1]
                    last = last.tz_localize("Asia/Kolkata") if last.tzinfo is None else last
                    if last + pd.Timedelta(minutes=closed_minutes) > now:
                        x = x.iloc[:-1]
                if len(x) > min_len:
                    frames[s] = x
            except Exception:
                pass
    return frames


def two_hour(x):
    """Builds 2-hour bars from hourly bars: 9:15-11:15, 11:15-13:15 and 13:15-15:30. A bar still forming is dropped."""
    x = x.copy()
    day = x.index.date
    pos = pd.Series(range(len(x)), index=x.index).groupby(day).cumcount().to_numpy()
    bin_ = np.minimum(pos // 2, 2)
    key = pd.Series(list(zip(day, bin_)), index=x.index)
    agg = x.groupby(key.to_numpy()).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    first = x.groupby(key.to_numpy()).apply(lambda g: g.index[0])
    cnt = x.groupby(key.to_numpy()).size()
    agg.index = pd.DatetimeIndex(list(first))
    need = pd.Series([3 if k[1] == 2 else 2 for k in cnt.index], index=agg.index)
    agg["n"] = cnt.values
    agg = agg.sort_index()
    last_day = agg.index[-1].date() if len(agg) else None
    if len(agg) and last_day == dt.datetime.now(IST).date() and agg["n"].iloc[-1] < need.reindex(agg.index).iloc[-1]:
        agg = agg.iloc[:-1]
    return agg.drop(columns="n")


# ---- volume helpers ----------------------------------------------------------------------------------------------
# Share of a normal day's volume traded by the end of each 15-minute bar (09:30 ... 15:30). Used until the intraday scan
# has measured the real curve from every stock (it writes volume_profile.json). Started from four days of 15-minute data.
PROFILE0 = [0.057, 0.116, 0.172, 0.218, 0.261, 0.296, 0.338, 0.371, 0.399, 0.432, 0.467, 0.502, 0.534, 0.564, 0.597,
            0.627, 0.665, 0.685, 0.717, 0.75, 0.79, 0.818, 0.86, 0.918, 1.0]
MIN_PACE = 0.35  # before this share of the day (or week) has passed, a projection is too noisy, so the raw volume is shown
PACE_LAG_MIN = 5  # minutes: Yahoo's volume runs slightly behind the clock


def repair_open_volume(x, dv, today=None):
    """Yahoo often returns 0 volume for the 9:15 hourly bar. The day's total volume (from daily bars) minus the other hourly
    bars gives it back. Only bars showing exactly 0 are touched, and today's bar is left alone while the day is still open."""
    ix = x.index.tz_convert(IST) if x.index.tz is not None else x.index
    day = np.asarray(ix.date)
    v = x["volume"].to_numpy(float).copy()
    first = np.asarray(ix.hour) == 9
    others = pd.Series(v).groupby(day).transform("sum").to_numpy()
    tot = pd.Series(day).map(dv[~dv.index.duplicated(keep="last")]).to_numpy(float)
    need = first & (v == 0) & np.isfinite(tot) & (tot > others)
    if today is not None:
        need &= day != today
    v[need] = (tot - others)[need]
    y = x.copy()
    y["volume"] = v
    return y, int(need.sum())


def slot_avg(d, i, n=20, minn=5):
    """Average volume of the same time-of-day bar on the previous days (None when there is too little history)."""
    idx = d.index
    mod = (np.asarray(idx.hour) * 60 + np.asarray(idx.minute))
    same = np.flatnonzero(mod[:i] == mod[i])[-n:]
    if len(same) < minn:
        return None
    return float(d.volume.to_numpy()[same].mean())


def build_profile(frames15):
    """Median share of the day's volume traded by the end of each 15-minute bar, measured on complete days of every stock."""
    cums = []
    for d in frames15.values():
        try:
            ix = d.index.tz_convert(IST) if d.index.tz is not None else d.index
            day = np.asarray(ix.date)
            v = d.volume.to_numpy(float)
            g = pd.Series(v).groupby(day)
            n, tot = g.transform("size").to_numpy(), g.transform("sum").to_numpy()
            ok = (n == 25) & (tot > 0)
            if ok.sum() < 25 * 5:
                continue
            cum = pd.Series(v[ok]).groupby(day[ok]).cumsum().to_numpy() / tot[ok]
            cums.append(cum.reshape(-1, 25))
        except Exception:
            pass
    if len(cums) < 20:
        return None
    return [round(float(v), 4) for v in np.median(np.vstack(cums), axis=0)]


def load_profile(path=None):
    try:
        j = json.loads((path or OUT / "volume_profile.json").read_text())
        pr = j["profile"]
        if len(pr) == 25 and 0.99 <= pr[-1] <= 1.01 and all(b >= a for a, b in zip(pr, pr[1:])):
            return pr
    except Exception:
        pass
    return PROFILE0


def day_fraction(now, profile=None):
    """Share of a normal day's volume that should have traded by now (0 to 1)."""
    pr = profile or PROFILE0
    t = now - dt.timedelta(minutes=PACE_LAG_MIN)
    m = t.hour * 60 + t.minute - (9 * 60 + 15)
    return float(np.interp(m, [0] + [15 * k for k in range(1, 26)], [0.0] + list(pr)))


def forming_frac(tf, df, now, profile=None):
    """For the daily or weekly bar that is still forming: the share of its normal volume that should be in by now.
    None when the bar is finished, today's bar is not in the data yet, or it is too early to project."""
    if now.weekday() >= 5 or now.hour >= 16 or not len(df) or df.index[-1].date() != now.date():
        return None
    f = day_fraction(now, profile)
    if tf == "1w":
        mon = now.date() - dt.timedelta(days=now.weekday())
        done = int(((np.asarray(df.index.date) >= mon) & (np.asarray(df.index.date) < now.date())).sum())
        f = (done + f) / 5.0
    return f if f >= MIN_PACE else None


def fetch2h(syms, c):
    hourly = fetch(syms, interval=c["interval"], period=c["period"], min_len=40, closed_minutes=c["minutes"])
    try:  # fill in the 9:15 hourly volume that Yahoo leaves at 0
        daily = fetch(sorted(hourly), interval="1d", period=c["period"], min_len=10)
        today, fixed = dt.datetime.now(IST).date(), 0
        for s in list(hourly):
            if s in daily:
                dv = daily[s].volume.copy()
                dv.index = [t.date() for t in dv.index]
                hourly[s], k = repair_open_volume(hourly[s], dv, today if dt.datetime.now(IST).hour < 16 else None)
                fixed += k
        print("2h: opening-hour volume repaired on", fixed, "bars")
    except Exception as ex:
        print("2h: opening-hour volume repair skipped:", ex)
    out = {}
    for s, x in hourly.items():
        try:
            y = two_hour(x)
            if len(y) > c["min_bars"]:
                out[s] = y
        except Exception:
            pass
    return out


def groups(syms, priority=()):
    """Sector of each stock. Yahoo's industry wins; NSE's list is only a stop-gap until Yahoo has been asked."""
    path, ypath = OUT / "groups_cache.json", OUT / "groups_yahoo.json"
    raw = json.loads(path.read_text()) if path.exists() else {}
    yc = json.loads(ypath.read_text()) if ypath.exists() else {}
    for s, v in raw.items():
        if v not in NSE_NAMES:
            yc.setdefault(s, v)
    todo = [s for s in priority if s not in yc] + [s for s in syms if s not in yc and s not in priority]
    global YAHOO_DOWN
    tried = failed = got = run = 0
    for s in ([] if YAHOO_DOWN else todo[: L["lookups_per_run"]]):
        tried += 1
        try:
            ind = yf.Ticker(s + ".NS").info.get("industry")
        except Exception:
            ind = None
        if ind:
            yc[s] = ind
            got += 1
            run = 0
        else:
            failed += 1
            run += 1
            if run >= 8:  # Yahoo is refusing these lookups: stop wasting calls this run
                YAHOO_DOWN = True
                break
    try:
        import importlib.util
        print("yahoo sector lookups: tried", tried, "named", got, "failed", failed, "stopped early" if YAHOO_DOWN else "", "| yfinance",
              getattr(yf, "__version__", "?"), "| curl_cffi", "yes" if importlib.util.find_spec("curl_cffi") else "no")
    except Exception:
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    ypath.write_text(json.dumps(yc))
    out = dict(raw)
    out.update(IND)
    out.update(yc)
    return {k: canon(v) for k, v in out.items()}


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def weekly(df):
    return df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min",
                                     "close": "last", "volume": "sum"}).dropna()


def prep(df):
    d = df.copy()
    for k in (9, 21, 50, 200):
        d[f"e{k}"] = ema(d.close, k)
    d["rng"] = d.high - d.low
    return d


def evaluate(sym, df, tf, i=None, prepared=False, frac=None):
    c = CFG["tf"][tf]
    n = c["lookback"]
    if len(df) < max(c["min_bars"], n + R["baseline"] + 2):
        return None
    d = df if prepared else prep(df)
    i = len(d) - 1 if i is None else i
    r = d.iloc[i]
    close = r.close
    trend = (r.e9 > r.e21 > r.e50 > r.e200) if c["stack"] else (close > r.e50 > r.e200)
    rising = r.e21 > d.e21.iloc[i - c["rise"]] and r.e50 > d.e50.iloc[i - c["rise"]]
    level = d.high.iloc[i - n:i].max()
    broke = close > level
    fresh = not any(d.close.iloc[j] > d.high.iloc[j - n:j].max() for j in range(i - R["fresh"], i))
    ext = (close - r.e21) / r.e21 * 100
    strong = r.rng > 0 and (close - r.low) / r.rng >= R["strong_close"]
    base = None
    for kk in range(c["base_bars"], R["min_base"] - 1, -1):
        w = d.iloc[i - kk:i]
        pre = d.iloc[i - kk - R["baseline"]:i - kk]
        cand = dict(bars=kk, low=w.low.min(), width=(w.high.max() - w.low.min()) / close * 100,
                    ratio=w.rng.mean() / pre.rng.mean() if pre.rng.mean() > 0 else 9,
                    quiet=w.volume.mean() < pre.volume.mean(),
                    hug=((w.close - w.e9).abs() / w.e9 * 100 <= 1).mean() >= 0.6)
        base = base or cand
        if cand["width"] <= c["max_width"] and cand["ratio"] < R["compress_max"]:
            base = cand
            break
    compressed = base["width"] <= c["max_width"] and base["ratio"] < R["compress_max"]
    checks = {"trend": trend, "rising": rising, "trigger": broke, "fresh": fresh,
              "not_extended": ext <= c["max_ext"], "strong_close": strong}
    if c["need_base"]:
        checks["base"] = compressed
    failed = [k for k, v in checks.items() if not v]
    dist = (level - close) / close * 100
    if not failed:
        status = "trigger"
    elif (not broke and all(v for k, v in checks.items() if k != "trigger")
          and compressed and 0 <= dist <= R["setup_dist"]):
        status = "setting_up"
    else:
        status = "almost"
    entry = close if broke else level
    stop = base["low"]
    risk = (entry - stop) / entry * 100 if entry > stop > 0 else 0
    # Volume breakout: this bar against its usual volume. On the 15-minute and 2-hour charts "usual" is the same time of day on
    # the previous days (the opening and closing bars are always busier). A daily or weekly bar that is still forming is
    # scaled up to what a full bar would show (frac = share of the bar's normal volume that should be in by now).
    avg_vol = slot_avg(d, i) if tf in ("2h", "15m") else None
    if not avg_vol:
        avg_vol = d.volume.iloc[i - 20:i].mean()
    vol_now = r.volume / frac if frac else r.volume
    vol_x = float(vol_now / avg_vol) if avg_vol > 0 else 0.0
    prev_rng = d.rng.iloc[max(0, i - SB["atr"]):i].mean()
    hi_prior = d.high.iloc[max(0, i - SB["lookback"]):i].max()
    prev_close = d.close.iloc[i - 1]
    above_hi = (close / hi_prior - 1) * 100 if hi_prior > 0 else None
    gap = (r.open / prev_close - 1) * 100 if prev_close > 0 else None
    rng_x = r.rng / prev_rng if prev_rng > 0 else None
    stop_x = risk / (prev_rng / prev_close * 100) if risk and prev_rng > 0 and prev_close > 0 else None
    wick = (r.high - max(r.open, close)) / r.rng * 100 if r.rng > 0 else None
    sb = atclose = None
    if tf == "1d" and status == "trigger" and None not in (above_hi, gap, stop_x, wick):
        sb = bool(stop_x >= SB["stop_x"] and above_hi >= SB["above_hi"] and gap >= SB["gap"])
        atclose = bool(wick <= SB["wick"])
    rd = lambda v, k: None if v is None else round(float(v), k)
    pressure = int(base["ratio"] <= 0.85) + int(base["width"] <= c["max_width"] * 0.8) \
        + int(base["quiet"]) + int(base["hug"])
    return dict(symbol=sym, tf=tf, status=status, bar=str(d.index[i]), close=round(close, 2),
                pct=round((close / d.close.iloc[-2] - 1) * 100, 2), trigger=round(level, 2),
                stop=round(stop, 2), risk=round(risk, 2),
                t2=round(entry + 2 * (entry - stop), 2) if risk else None,
                t3=round(entry + 3 * (entry - stop), 2) if risk else None,
                dist=round(dist, 2), width=round(base["width"], 2), bars=base["bars"],
                ratio=round(base["ratio"], 2), compressed=bool(compressed),
                quiet=bool(base["quiet"]), vol_x=round(vol_x, 2),
                vol_break=bool(vol_x >= R.get("vol_break", 1.5)), vol_pace=bool(frac), pressure=pressure, failed=failed,
                above_hi=rd(above_hi, 2), gap=rd(gap, 2), rng_x=rd(rng_x, 2), stop_x=rd(stop_x, 2), wick=rd(wick, 1),
                sb=sb, atclose=atclose,
                from_high=round((close / d.high.iloc[max(0, i - 251):i + 1].max() - 1) * 100, 1)
                if tf in ("1d", "1w") else None)


def alive(sym, df, tf, frac=None):
    """Most recent fresh breakout whose stop and 2R target have both not been touched since."""
    c = CFG["tf"][tf]
    if len(df) < max(c["min_bars"], c["lookback"] + R["baseline"] + 2):
        return None
    d = prep(df)
    last = len(d) - 1
    for age in range(0, c.get("alive_bars", 10) + 1):
        j = last - age
        if j <= c["lookback"] + R["baseline"]:
            break
        x = evaluate(sym, d, tf, i=j, prepared=True, frac=frac if age == 0 else None)
        if not x or x["status"] != "trigger" or not x["risk"]:
            continue
        path = d.iloc[j + 1:]
        if len(path) and ((path.low <= x["stop"]).any() or (path.high >= x["t2"]).any()):
            continue
        entry, stop, cur = x["close"], x["stop"], float(d.close.iloc[-1])
        ts = d.index[j]
        x.update(age=age, entry=entry, now=round(cur, 2), now_r=round((cur - entry) / (entry - stop), 2),
                 now_pct=round((cur / entry - 1) * 100, 2),
                 when=ts.strftime("%d %b") if tf in ("1d", "1w") else ts.strftime("%d %b %H:%M"))
        return x
    return None


def group_table(frames, grp, tags, lag=0):
    """Stock rows and group table as of `lag` sessions ago (uses only data up to that day)."""
    rows = []
    for s, d in frames.items():
        d = d.iloc[:len(d) - lag] if lag else d
        if len(d) < 130:
            continue
        cl = d.close
        ret = lambda k: cl.iloc[-1] / cl.iloc[-1 - k] - 1
        parts = [(w, ret(k)) for k, w in ((63, .4), (126, .2), (189, .2), (252, .2)) if len(cl) > k]
        e20, e50, e200 = ema(cl, 20).iloc[-1], ema(cl, 50).iloc[-1], ema(cl, 200).iloc[-1]
        rows.append(dict(symbol=s, group=grp.get(s, "Unclassified"), close=cl.iloc[-1],
                         blend=sum(w * x for w, x in parts) / sum(w for w, _ in parts),
                         from_high=(cl.iloc[-1] / d.high.tail(252).max() - 1) * 100,
                         above20=cl.iloc[-1] > e20, above50=cl.iloc[-1] > e50,
                         stack=bool(cl.iloc[-1] > e50 > e200),
                         r1d=ret(1) * 100, r1w=ret(5) * 100, r1m=ret(21) * 100,
                         rising=cl.iloc[-1] > cl.iloc[-11],
                         value=(cl * d.volume).tail(20).median() / 1e7))
    df = pd.DataFrame(rows)
    df = df[df.value >= L["min_value_cr"]].copy()
    df["rs"] = (df.blend.rank(pct=True) * 98 + 1).round().astype(int)
    df["front"] = (df.rs >= L["rs_min"]) & (df.from_high >= -L["within_pct"]) & df["stack"]
    df["near"] = df.from_high >= -L["near_high_pct"]
    df["tag"] = df.symbol.map(tags).fillna("")
    g = df[df.group != "Unclassified"].groupby("group").agg(
        n=("symbol", "size"), front=("front", "sum"), near=("near", "mean"), up=("rising", "mean"),
        above20=("above20", "mean"), above50=("above50", "mean"), rs_med=("rs", "median"),
        r1d=("r1d", "median"), r1w=("r1w", "median"), r1m=("r1m", "median"),
        dist=("from_high", "median"))
    g = g[g.n >= L["min_group"]].copy()
    W = L["weights"]
    pr = lambda col: g[col].rank(pct=True) * 100
    g["score"] = sum(W[k] * pr(k) for k in W).round().astype(int)
    g["rank"] = g.score.rank(ascending=False, method="min").astype(int)
    return df, g


def verdict(rank_chg, pts):
    T = L["trend"]
    if (rank_chg >= T["rank_up"] and pts > -T["pts"]) or (rank_chg >= 1 and pts >= T["pts"]):
        return "Improving"
    if (rank_chg <= -T["rank_up"] and pts < T["pts"]) or (rank_chg <= -1 and pts <= -T["pts"]):
        return "Weakening"
    return "Steady"


def leadership(frames, grp, tags):
    df, g = group_table(frames, grp, tags)
    _, gp = group_table(frames, grp, tags, lag=L["compare_bars"])
    total, prev_total = len(g), len(gp)
    g["status"] = np.where(g.front >= L["surging"], "Surging", np.where(g.front >= 1, "Emerging", "Dormant"))
    g["part"] = np.where(g.above50 >= .6, "broad", np.where(g.above50 >= .35, "partial", "narrow"))
    out = []
    for name, r in g.sort_values("score", ascending=False).iterrows():
        m = df[df.group == name].sort_values(["front", "r1w"], ascending=False).head(12)
        has = name in gp.index
        p = gp.loc[name] if has else None
        rank_chg = int(p["rank"] - r["rank"]) if has else 0
        a50 = round((r.above50 - p.above50) * 100) if has else 0
        nh = round((r.near - p.near) * 100) if has else 0
        stay = "Holding" if (r.above20 >= L["trend"]["hold_above20"] and r.r1w > 0) else "Fading"
        out.append(dict(group=name, score=int(r.score), rank=int(r["rank"]), total=total,
                        prev_rank=int(p["rank"]) if has else None, prev_total=prev_total,
                        rank_chg=rank_chg, above50_chg=a50, near_chg=nh,
                        rs_med=int(r.rs_med), verdict=verdict(rank_chg, a50) if has else "New",
                        staying=stay, status=r.status, participation=r.part,
                        n=int(r.n), front=int(r.front), near=round(r.near * 100),
                        above50=round(r.above50 * 100), r1d=round(r.r1d, 1), r1w=round(r.r1w, 1),
                        r1m=round(r.r1m, 1),
                        standouts=[dict(symbol=x.symbol, close=round(x.close, 2), rs=int(x.rs),
                                        r1d=round(x.r1d, 1), r1w=round(x.r1w, 1), r1m=round(x.r1m, 1),
                                        from_high=round(x.from_high, 1), front=bool(x.front),
                                        tag=x.tag) for x in m.itertuples()]))
    fr = df[df.front].sort_values("rs", ascending=False)
    fronts = [dict(symbol=x.symbol, group=x.group, rs=int(x.rs), from_high=round(x.from_high, 1),
                   r1w=round(x.r1w, 1), tag=x.tag) for x in fr.itertuples()]
    return df, out, fronts


def gauge(df):
    up, dn = int((df.r1w >= 4).sum()), int((df.r1w <= -4).sum())
    ratio = up / max(dn, 1)
    stance, size = "Stand Aside", 0.0
    for th, name, m in CFG["gauge"]:
        if ratio >= th:
            stance, size = name, m
            break
    return dict(stance=stance, size=size, ratio=round(ratio, 2), up=up, down=dn,
                above50=round(df.above50.mean() * 100), near_high=int(df.near.sum()),
                front=int(df.front.sum()), universe=len(df))


def bucket(res):
    return dict(
        triggers=sorted([r for r in res if r["status"] == "trigger"],
                        key=lambda r: (not r["compressed"], -r["pressure"], -r["pct"])),
        setting_up=sorted([r for r in res if r["status"] == "setting_up"],
                          key=lambda r: (not r["compressed"], -r["pressure"], r["dist"])),
        almost=sorted([r for r in res if r["status"] == "almost"],
                      key=lambda r: (len(r["failed"]), -r["pressure"]))[:20])


def dump(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(
        data, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def pack_daily(frames, syms, bars=220):
    """Compact daily candles for the in-page chart: days since 1970, then open/high/low/close/volume columns."""
    out = {}
    for s in syms:
        d = frames.get(s)
        if d is None or len(d) < 20:
            continue
        x = d.tail(bars)
        days = ((x.index.normalize().tz_localize(None) - pd.Timestamp("1970-01-01")).days).tolist()
        out[s] = dict(d=days, o=x.open.round(2).tolist(), h=x.high.round(2).tolist(), l=x.low.round(2).tolist(),
                      c=x.close.round(2).tolist(), v=[int(v) for v in x.volume.fillna(0).tolist()])
    return out


def pack_intraday(frames, syms, bars):
    """Same idea for 15-minute and 2-hour candles: real unix times (seconds)."""
    out = {}
    for s in syms:
        d = frames.get(s)
        if d is None or len(d) < 10:
            continue
        x = d.tail(bars)
        idx = x.index
        idx = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx
        ts = [int(t.timestamp()) for t in idx]
        out[s] = dict(t=ts, o=x.open.round(2).tolist(), h=x.high.round(2).tolist(), l=x.low.round(2).tolist(),
                      c=x.close.round(2).tolist(), v=[int(v) for v in x.volume.fillna(0).tolist()])
    return out


def chart_symbols(setups, fronts, board, mc):
    want = set()
    for tf in setups:
        for k in ("triggers", "setting_up", "almost", "breakouts"):
            want |= {r["symbol"] for r in setups[tf].get(k, [])}
    want |= {r["symbol"] for r in fronts}
    for g in board[:15]:
        want |= {x["symbol"] for x in g.get("standouts", [])}
    for k in ("today", "recent"):
        want |= {r["symbol"] for r in (mc or {}).get(k, [])}
    return want


def enrich(S, strength, gstat):
    """Add strength (RS), front-runner flag and group status to every setup record."""
    rs, fr = strength.get("rs", {}), set(strength.get("front", []))
    for k in ("triggers", "setting_up", "almost", "breakouts"):
        for r in S.get(k, []):
            r["rs"] = rs.get(r["symbol"])
            r["front"] = r["symbol"] in fr
            r["gstatus"] = gstat.get(r.get("group"), "Unclassified")


def swing_two_hour(now):
    """2-hour signals from the Swing Master rules, for the stocks in config/swing2h_list.json only."""
    import swing_live
    lst = swing_live.load_list()
    info = {x["symbol"]: x for x in lst.get("symbols", [])}
    syms = sorted(info)
    hourly = fetch(syms, interval="60m", period="1y", min_len=400)
    try:  # fill in the 9:15 hourly volume that Yahoo leaves at 0
        daily = fetch(sorted(hourly), interval="1d", period="1y", min_len=10)
        for s in list(hourly):
            if s in daily:
                dv = daily[s].volume.copy()
                dv.index = [t.date() for t in dv.index]
                hourly[s], _ = repair_open_volume(hourly[s], dv, now.date() if now.hour < 16 else None)
    except Exception as ex:
        print("2h: opening-hour volume repair skipped:", ex)
    m15 = {}
    try:
        m15 = fetch(sorted(hourly), interval="15m", period="5d", min_len=5)
    except Exception as ex:
        print("2h: 15-minute volume fix skipped:", ex)
    idx = None
    for tk in ("^CRSLDX", "^NSEI"):
        try:
            d = yf.download(tk, period="1y", interval="60m", auto_adjust=False, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d.dropna(subset=["Close"])
            d.columns = [str(c).lower() for c in d.columns]
            d = swing_live.drop_forming(d[["open", "high", "low", "close", "volume"]], now)
            if len(d) > 300:
                idx = d
                break
        except Exception as ex:
            print("2h: index", tk, "failed:", ex)
    if idx is None:
        raise RuntimeError("market index not available")
    return swing_live.scan(hourly, idx, now, info, m15)


def intraday():
    syms = set(universe("core"))
    strength, gstat, stance = {}, {}, "n/a"
    try:
        daily = json.loads((OUT / "data.json").read_text())
        syms |= {x["symbol"] for x in daily["leadership"]["front_runners"]}
        strength = daily.get("strength", {})
        gstat = strength.get("gstatus", {})
        stance = daily["market"]["stance"]
    except Exception:
        pass
    import ledger
    led = ledger.load(OUT / "ledger_intraday.json")
    now = dt.datetime.now(IST)
    syms = sorted(syms)
    grp = json.loads((OUT / "groups_cache.json").read_text()) if (OUT / "groups_cache.json").exists() else {}
    out = {}
    prev = {}
    try:
        prev = json.loads((OUT / "intraday.json").read_text()).get("setups", {})
    except Exception:
        pass
    try:
        charts = json.loads((OUT / "charts_intraday.json").read_text())
    except Exception:
        charts = {}
    for tf in ("2h", "15m"):
        c = CFG["tf"][tf]
        res, live = [], []
        if tf == "2h":
            try:
                res, live, frames = swing_two_hour(now)
            except Exception as ex:
                print("2h swing scan failed:", ex)
                if prev.get("2h"):
                    out["2h"] = prev["2h"]
                continue
            for x in res + live:
                x["group"] = grp.get(x["symbol"], "Unclassified")
        else:
            frames = fetch(syms, interval=c["interval"], period=c["period"], min_len=c["min_bars"], closed_minutes=c["minutes"])
            for s, d in frames.items():
                x = evaluate(s, d, tf)
                if x:
                    x["group"] = grp.get(s, "Unclassified")
                    res.append(x)
                y = alive(s, d, tf)
                if y:
                    y["group"] = grp.get(s, "Unclassified")
                    live.append(y)
        if tf == "15m":
            try:  # measure the usual volume-by-time-of-day curve; the daily and weekly scans use it to judge a bar that is still forming
                pr = build_profile(frames)
                if pr:
                    dump("volume_profile.json", dict(profile=pr, stocks=len(frames), generated=now.strftime("%d %b %Y, %H:%M IST")))
            except Exception as ex:
                print("volume profile skipped:", ex)
        out[tf] = bucket(res)
        out[tf]["breakouts"] = sorted(live, key=lambda r: (r["age"], -r["now_r"]))
        enrich(out[tf], strength, gstat)
        try:
            want = {r["symbol"] for k in (("triggers", "setting_up", "breakouts") if tf == "2h" else ("triggers", "setting_up")) for r in out[tf][k]}
            charts[tf] = pack_intraday(frames, sorted(want), 100 if tf == "15m" else 80)
        except Exception as ex:
            print("intraday charts skipped:", ex)
        try:
            ledger.add(led, tf, out[tf]["triggers"], stance, now)
            over, before, ang_ok = {}, set(), set()
            if tf == "2h":  # Angel One candles for the few stocks with an open 2-hour trade; Yahoo stays the fallback
                try:
                    import angel_data
                    before = {e["id"] for e in led if e["tf"] == "2h" and not e.get("done")}
                    over, ang_ok = angel_data.overlay(frames, angel_data.want_symbols(led), now)
                except Exception as ex:
                    print("Angel One skipped:", ex)
            ledger.settle(led, tf, lambda sym: prep(over[sym] if sym in over else frames[sym]) if (sym in over or sym in frames) else None,
                          CFG["ledger"]["horizon"][tf], now)
            if tf == "2h" and before:
                angel_data.mark_sources(led, before, ang_ok)
        except Exception as ex:
            print("ledger skipped:", ex)
        print(tf, "symbols:", len(frames), "triggers:", len(out[tf]["triggers"]),
              "setting up:", len(out[tf]["setting_up"]))
    ledger.save(OUT / "ledger_intraday.json", ledger.prune(led, now))
    try:
        import portfolio
        dump("portfolio_2h.json", portfolio.live_2h(OUT / "portfolio_2h.json", led, now))
    except Exception as ex:
        print("2h portfolio skipped:", ex)
    now = dt.datetime.now(IST)
    try:
        charts["generated"] = now.strftime("%d %b %Y, %H:%M IST")
        dump("charts_intraday.json", charts)
    except Exception as ex:
        print("intraday charts not saved:", ex)
    dump("intraday.json", dict(generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()), symbols=len(syms), setups=out))


def main():
    syms = universe(CFG.get("scan_universe", "all"))
    frames = fetch(syms, period="5y")
    liquid = {s for s, d in frames.items()
              if (d.close * d.volume).tail(20).median() / 1e7 >= L["min_value_cr"]}
    print("fetched", len(frames), "liquid", len(liquid))
    grp = groups(sorted(liquid))
    setups, tags = {}, {}
    prof, nowp = load_profile(), dt.datetime.now(IST)
    for tf in ("1d", "1w"):
        res, live = [], []
        for s, d in frames.items():
            if s not in liquid:
                continue
            dd = d if tf == "1d" else weekly(d)
            fr = forming_frac(tf, d, nowp, prof)  # the daily or weekly bar still forming: scale its volume up to a full bar
            x = evaluate(s, dd, tf, frac=fr)
            if x:
                x["group"] = grp.get(s, "Unclassified")
                res.append(x)
            y = alive(s, dd, tf, frac=fr)
            if y:
                y["group"] = grp.get(s, "Unclassified")
                live.append(y)
        setups[tf] = bucket(res)
        setups[tf]["breakouts"] = sorted(live, key=lambda r: (r["age"], -r["now_r"]))
    for k, label in (("triggers", "Trigger"), ("setting_up", "Setting Up")):
        for r in setups["1d"][k]:
            tags[r["symbol"]] = label
    now = dt.datetime.now(IST)
    lframes = frames
    if L.get("closed_bars_only", True) and now.weekday() < 5 and now.hour < 16:
        # Leading groups, strength ratings and the Thrust Gauge use finished daily bars only, so the
        # ranking does not wobble with today's half-finished candle. Triggers still use the live bar.
        lframes = {s: (d.iloc[:-1] if d.index[-1].date() == now.date() else d) for s, d in frames.items()}
    df, board, fronts = leadership(lframes, grp, tags)
    BV = {}
    try:
        # The same leadership numbers with sectors folded into NSE's broad list, for the Broad / Fine toggle
        BV["grp"] = {s: broad_name(v) for s, v in grp.items()}
        _, BV["board"], _ = leadership(lframes, BV["grp"], tags)
        print("broad sectors:", len(BV["board"]))
    except Exception as ex:
        BV = {}
        print("broad sectors skipped:", ex)
    try:
        import breadth
        import rotation
        stamp = dt.datetime.now(IST).strftime("%d %b %Y, %H:%M IST")
        bd = breadth.compute(lframes, L["min_value_cr"], stamp)
        if bd:
            dump("breadth.json", bd)
        top = [(g["group"], g["rank"], g["status"]) for g in board[:12]]
        rt = rotation.compute(lframes, grp, top, L["min_value_cr"], stamp)
        if rt:
            dump("rotation.json", rt)
        if rt and BV:
            try:
                topb = [(g["group"], g["rank"], g["status"]) for g in BV["board"][:12]]
                rtb = rotation.compute(lframes, BV["grp"], topb, L["min_value_cr"], stamp)
                if rtb:
                    dump("rotation_broad.json", rtb)
            except Exception as ex:
                print("broad rotation skipped:", ex)
        print("breadth:", bool(bd), "rotation groups:", len(rt["daily"]) if rt else 0)
    except Exception as ex:
        print("breadth/rotation skipped:", ex)
    try:
        res = {}
        for name, sym in (("Nifty 50", "^NSEI"), ("Nifty 500", "^CRSLDX"), ("Smallcap 250", "NIFTYSMLCAP250.NS"),
                          ("Microcap 250", "NIFTY_MICROCAP250.NS")):
            try:
                h = yf.Ticker(sym).history(period="1mo")
                res[name] = len(h)
            except Exception:
                res[name] = 0
        print("benchmark probe (rows of daily data):", res)
    except Exception as ex:
        print("benchmark probe skipped:", ex)
    try:
        import overview
        ov = overview.build(lframes, liquid, grp, board, dt.datetime.now(IST).strftime("%d %b %Y, %H:%M IST"))
        ov["indices"] = overview.indices(yf)
        if BV:
            try:
                ov["sectors_broad"] = overview.build(lframes, liquid, BV["grp"], BV["board"], "")["sectors"]
            except Exception as ex:
                print("broad overview skipped:", ex)
        S1 = setups.get("1d", {})
        cnt = dict(leaders=int(df.front.sum()), triggers=len(S1.get("triggers", [])), setting=len(S1.get("setting_up", [])),
                   compressed=len([r for r in S1.get("triggers", []) + S1.get("setting_up", []) if r.get("compressed")]),
                   above50=int(round(df.above50.mean() * 100)), near=int(df.near.sum()))
        ov["history"] = overview.history(OUT / "kpi_history.json", dt.datetime.now(IST), cnt)
        dump("overview.json", ov)
        print("overview: sectors", len(ov["sectors"]), "indices", len(ov["indices"]), "history", len(ov["history"]))
    except Exception as ex:
        print("overview skipped:", ex)
    strength = dict(rs={r.symbol: int(r.rs) for r in df.itertuples()},
                    front=sorted(df[df.front].symbol), gstatus={g["group"]: g["status"] for g in board})
    for tf in ("1d", "1w"):
        enrich(setups[tf], strength, strength["gstatus"])
    stance = gauge(df)["stance"]
    try:
        import ledger
        led = ledger.load(OUT / "ledger.json")
        for tf in ("1d", "1w"):
            wk = {}
            def getd(sym, tf=tf, wk=wk):
                if sym not in frames:
                    return None
                return prep(frames[sym] if tf == "1d" else weekly(frames[sym]))
            ledger.add(led, tf, setups[tf]["triggers"], stance, now)
            ledger.settle(led, tf, getd, CFG["ledger"]["horizon"][tf], now)
        ledger.save(OUT / "ledger.json", led)
    except Exception as ex:
        print("ledger skipped:", ex)
    try:
        import portfolio
        pfin = (now.date() > max(d.index[-1] for d in frames.values()).date()) or now.hour >= 16
        pst = portfolio.live_update(OUT / "portfolio.json", setups, frames, stance, bool(pfin), now)
        dump("portfolio.json", pst)
        sm = pst["summary"]
        print("portfolio: open", sm["open_n"], "pending", sm["pending_n"], "closed", sm["trades"], "pnl", sm["total_pnl"])
    except Exception as ex:
        print("portfolio skipped:", ex)
    try:
        import momentum
        now = dt.datetime.now(IST)
        fin = (now.date() > max(d.index[-1] for d in frames.values()).date()) or now.hour >= 16
        spath = OUT / "shares_cache.json"
        shares = json.loads(spath.read_text()) if spath.exists() else {}
        mkt = momentum.nifty_filter("5y")
        mc = momentum.live(frames, grp, strength, bool(fin), shares, mkt)
        spath.write_text(json.dumps(shares))
        mc["generated"] = now.strftime("%d %b %Y, %H:%M IST")
        mc["ts"] = int(now.timestamp())
        try:
            ml = momentum.ledger_update(OUT / "surge_ledger.json", mc["today"], frames, bool(fin),
                                        now.strftime("%d %b, %H:%M"), {x["symbol"] for x in mc["today"]})
            mc["captured"] = ml[-400:]
        except Exception as ex:
            print("surge ledger skipped:", ex)
        dump("momentum.json", mc)
        print("surge breakout today:", len(mc["today"]), "recent:", len(mc["recent"]))
    except Exception as ex:
        print("surge breakout skipped:", ex)
    data = dict(strength=strength, 
        status=dict(generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()), symbols=len(liquid),
                    data_date=max(d.index[-1] for d in frames.values()).strftime("%d %b %Y")
                    if frames else "-"),
        market=gauge(df), leadership=dict(board=board[:L["board"]], groups=board, front_runners=fronts),
        setups=setups)
    if BV:
        data["leadership_broad"] = dict(board=BV["board"][:L["board"]], groups=BV["board"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data.json").write_text(json.dumps(
        data, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    ipof, ipo_want = {}, set()
    try:
        import ipo
        ci = CFG.get("ipo", {})
        ses = requests.Session()
        try:
            ses.get("https://www.nseindia.com", headers=HD, timeout=15)
        except Exception:
            pass
        dates = ipo.listing_dates(_csv(CFG["equity_url"], ses), now.date(), ci.get("lookback_days", 600))
        ipof = fetch(sorted(dates), period="2y", min_len=2)
        nd = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=False, progress=False)["Close"]
        nd = nd.iloc[:, 0] if isinstance(nd, pd.DataFrame) else nd
        nd = nd.dropna()
        nd.index = pd.DatetimeIndex(nd.index).tz_localize(None).normalize()
        irows = ipo.build(ipof, dates, nd, now.date(), ci, IND)
        defaults = {k: ci.get(k, ipo.DEF[k]) for k in ("fresh_sessions", "min_base", "fresh_on", "min_base_on", "fast", "slow", "trend_on", "cross_on", "ext_on", "ext_pct", "strong_on", "strong_pct", "dist_on", "dist_pct")}
        dump("ipo.json", dict(generated=now.strftime("%d %b %Y, %H:%M IST"), listed=len(dates), defaults=defaults, rows=irows))
        ipo_want = {r["sym"] for r in irows if not r["broken"]}
        st = [ipo.stage(r, defaults)[0] for r in irows]
        print("ipo listings:", len(dates), "analysed:", len(irows), "trigger:", st.count("Trigger"), "setting up:", st.count("Setting up"))
    except Exception as ex:
        print("ipo watch skipped:", ex)
    pat_want = set()
    try:
        import patterns
        extra = set()
        for tf in setups:
            for k in ("triggers", "setting_up", "almost", "breakouts"):
                extra |= {r["symbol"] for r in setups[tf].get(k, [])}
        for k in ("today", "recent"):
            extra |= {r["symbol"] for r in (locals().get("mc") or {}).get(k, [])}
        pr = patterns.build(lframes, liquid, strength["rs"], grp, extra, CFG.get("patterns"))
        pr["generated"] = now.strftime("%d %b %Y, %H:%M IST")
        ppath = OUT / "patterns.json"
        try:
            old_ver = json.loads(ppath.read_text()).get("ver") if ppath.exists() else None
        except Exception:
            old_ver = None
        if now.hour >= 16 or now.weekday() >= 5 or old_ver != 2:
            dump("patterns.json", pr)
        else:
            # Patterns use finished bars, so during market hours the tags do not change. Only top up the
            # Stage / next ceiling / mini line of stocks that are new in other lists, and keep the file small.
            old = json.loads(ppath.read_text())
            have = {r["s"] for r in old.get("rows", [])} | set(old.get("meta", {}))
            add = {k: v for k, v in pr["meta"].items() if k not in have}
            if add:
                old.setdefault("meta", {}).update(add)
                dump("patterns.json", old)
            pr = old
        pat_want = {r["s"] for r in pr["rows"] if set(r["p"]) - {"BS"}}
        print("patterns:", {k: v for k, v in pr["counts"].items()}, "stocks tagged:", len(pr["rows"]), "meta:", len(pr.get("meta", {})))
    except Exception as ex:
        print("patterns skipped:", ex)
    try:
        import sectors
        sc = CFG.get("sectors") or {}
        sgrp = dict(grp)
        sgrp.update({k: v for k, v in groups(sorted(set(frames) - liquid)).items() if k in frames})
        sec = sectors.build(frames, liquid, sgrp, strength["rs"], setups.get("1d"), (locals().get("pr") or {}).get("rows"), sc.get("min_value_cr", 0))
        sec["generated"] = now.strftime("%d %b %Y, %H:%M IST")
        if BV:
            try:
                sgb = {k: broad_name(v) for k, v in sgrp.items()}
                sec["groups_broad"] = sectors.build(frames, liquid, sgb, strength["rs"], setups.get("1d"), (locals().get("pr") or {}).get("rows"), sc.get("min_value_cr", 0))["groups"]
            except Exception as ex:
                print("broad sector lists skipped:", ex)
        dump("sectors.json", sec)
        print("sectors:", len(sec["groups"]), "groups,", sum(len(v) for v in sec["groups"].values()), "stocks")
    except Exception as ex:
        print("sectors skipped:", ex)
    try:
        want = chart_symbols(setups, fronts, board, locals().get("mc")) | ipo_want | pat_want
        frames_c = {**ipof, **frames}
        cpath = OUT / "charts_1d.json"
        old = json.loads(cpath.read_text()) if cpath.exists() else {}
        after_close = now.hour >= 16
        if after_close or not old:
            new = pack_daily(frames_c, sorted(want))
            new["generated"] = now.strftime("%d %b %Y, %H:%M IST")
            dump("charts_1d.json", new)
            print("daily charts:", len(new) - 1)
        else:
            missing = sorted(s for s in want if s not in old)
            if missing:
                old.update(pack_daily(frames_c, missing))
                dump("charts_1d.json", old)
                print("daily charts added:", len(missing))
    except Exception as ex:
        print("daily charts skipped:", ex)
    print("symbols:", len(frames), "groups:", len(board), "front-runners:", len(fronts))


if __name__ == "__main__":
    import sys
    intraday() if "intraday" in sys.argv[1:] else main()
