"""Sector rotation chart in the style of a relative rotation graph, from our own group indices.

Each leading group is an equal-weight index of its liquid members. Its strength is measured against an equal-weight
index of all liquid stocks. RS-Ratio is that relative strength divided by its own moving average; RS-Momentum is the
RS-Ratio divided by its own moving average. Both are centred on 100. This is an approximation of the usual chart, not
the proprietary formula."""
import pandas as pd
from breadth import liquid_matrices

SETS = {"daily": (30, 10), "weekly": (10, 4)}


def _points(idx, bench, n1, n2, tail=6):
    rs = idx / bench
    ratio = 100 * rs / rs.rolling(n1).mean()
    mom = 100 * ratio / ratio.rolling(n2).mean()
    d = pd.DataFrame({"x": ratio, "y": mom}).dropna().tail(tail)
    return [[round(float(r.x), 2), round(float(r.y), 2), str(i)[:10]] for i, r in d.iterrows()]


def compute(frames, grp, groups, min_cr, now_text):
    close, _, _ = liquid_matrices(frames, min_cr, bars=520)
    if close.empty:
        return None
    ret = close.pct_change(fill_method=None).clip(-0.2, 0.2)
    bench = (1 + ret.mean(axis=1).fillna(0)).cumprod()
    out = dict(generated=now_text, benchmark="Equal-weight index of liquid stocks", daily=[], weekly=[])
    for name, rank, status in groups:
        members = [s for s in close.columns if grp.get(s) == name]
        if len(members) < 3:
            continue
        gi = (1 + ret[members].mean(axis=1).fillna(0)).cumprod()
        for key, (n1, n2) in SETS.items():
            if key == "weekly":
                g, b = gi.resample("W-FRI").last(), bench.resample("W-FRI").last()
            else:
                g, b = gi, bench
            pts = _points(g, b, n1, n2)
            if pts:
                out[key].append(dict(group=name, rank=int(rank), status=status, n=len(members), pts=pts))
    return out if out["daily"] else None
