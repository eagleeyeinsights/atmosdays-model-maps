"""How much model agreement is worth, measured.

The website's "what the models say here" card says in plain words how far apart
the models are at a spot (AtmosDays worker/explain.js). This measures, from the
saved history, what that gap has meant: for each size of gap between the GFS,
the European (IFS) and the HRRR, how far the measured value landed from the
middle of the models, and how often it landed between the lowest and highest.

Input: the stage 2 history in the `ml-data` release (see ml/stage2.py):
  s2-YYYY-MM.npz     A[run, lead, place, COLS]   00Z runs every 3rd day
  truth-YYYY-MM.npz  T[valid hour, place, TRUTH] NOAA's hourly surface analysis (URMA)

Output: one small JSON the site can read. Every number in it is counted from
those files; nothing is assumed. The European columns are ECMWF open data
(CC BY 4.0), so anything shown from this needs the ECMWF credit line.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os

import numpy as np

# What is compared: the history's name, the truth's name, the unit, and the gap sizes
# (upper edges, inclusive; the last bin is everything above).
FIELDS = {
    "temp": ("t", "t", "°F", [1, 2, 3, 4, 5, 6, 8, 10, 15]),
    "dew": ("td", "td", "°F", [1, 2, 3, 4, 5, 6, 8, 10, 15]),
    "wind": ("ws", "ws", "mph", [1, 2, 3, 4, 5, 6, 8, 12]),
}
MODELS = ["gfs", "ifs", "hrrr"]
# The HRRR history stops at 48 hours, so the first two days compare three models and the rest two.
SPANS = {"days1-2": (6, 48), "days3-7": (54, 168)}
MIN_ROWS = 2000   # a gap size with fewer rows than this is reported as too few to say


def load(data_dir, months=None):
    """Yield (A, cols, leads, run hours since 1970, T, tcols, truth hours) for each month that has both files."""
    for path in sorted(glob.glob(os.path.join(data_dir, "s2-*.npz"))):
        month = os.path.basename(path)[3:10]
        if months and month not in months:
            continue
        tp = os.path.join(data_dir, f"truth-{month}.npz")
        if not os.path.exists(tp):
            continue
        a, t = np.load(path), np.load(tp)
        runs = np.array([int(dt.datetime.fromisoformat(str(d)).replace(tzinfo=dt.timezone.utc).timestamp() // 3600) for d in a["days"]])
        yield month, a["A"], [str(c) for c in a["cols"]], a["leads"].astype(int), runs, t["T"], [str(c) for c in t["cols"]], t["hours"].astype(np.int64)


def rows(data_dir, months=None):
    """Every (field, span) -> arrays of gap, miss from the middle, inside-the-range flag, and how many models."""
    out = {(f, s): {"gap": [], "miss": [], "inside": []} for f in FIELDS for s in SPANS}
    truths = {}
    loaded = list(load(data_dir, months))
    for _, _, _, _, _, T, tcols, hours in loaded:
        for i, h in enumerate(hours):
            truths[int(h)] = (T[i], tcols)
    used = []
    for month, A, cols, leads, runs, *_ in loaded:
        used.append(month)
        ci = {c: i for i, c in enumerate(cols)}
        for r, run in enumerate(runs):
            for li, lead in enumerate(leads):
                got = truths.get(int(run + lead))
                if got is None:
                    continue
                Tr, tcols = got
                for f, (col, tcol, _, _) in FIELDS.items():
                    for s, (a, b) in SPANS.items():
                        if not a <= lead <= b:
                            continue
                        want = MODELS if s == "days1-2" else MODELS[:2]
                        vals = np.stack([A[r, li, :, ci[f"{m}_{col}"]] for m in want])
                        truth = Tr[:, tcols.index(tcol)]
                        ok = np.isfinite(vals).all(axis=0) & np.isfinite(truth)
                        if not ok.any():
                            continue
                        v, y = vals[:, ok], truth[ok]
                        lo, hi = v.min(axis=0), v.max(axis=0)
                        o = out[(f, s)]
                        o["gap"].append(hi - lo)
                        o["miss"].append(np.abs(y - np.median(v, axis=0)))
                        # Measured values are compared after rounding, as the card shows whole numbers.
                        o["inside"].append((np.round(y) >= np.round(lo)) & (np.round(y) <= np.round(hi)))
    return {k: {n: np.concatenate(x) if x else np.array([]) for n, x in v.items()} for k, v in out.items()}, used


def table(gap, miss, inside, edges):
    """One row per gap size: rows counted, share inside the models' range, typical miss and the miss not passed 8 times in 10."""
    g = np.round(gap)
    out, lo = [], 0
    for e in [*edges, None]:
        sel = (g >= lo) & (g <= e) if e is not None else g >= lo
        n = int(sel.sum())
        row = {"from": lo, "to": e, "rows": n}
        if n >= MIN_ROWS:
            row.update(inside=round(float(inside[sel].mean()), 3), typical=round(float(np.median(miss[sel])), 2),
                       average=round(float(miss[sel].mean()), 2), p80=round(float(np.quantile(miss[sel], 0.8)), 2))
        out.append(row)
        lo = (e + 1) if e is not None else lo
    return out


def measure(data_dir, months=None):
    data, used = rows(data_dir, months)
    fields = {}
    for f, (_, _, unit, edges) in FIELDS.items():
        fields[f] = {"unit": unit}
        for s in SPANS:
            d = data[(f, s)]
            n = int(d["gap"].size)
            fields[f][s] = {
                "models": MODELS if s == "days1-2" else MODELS[:2], "rows": n,
                "all": None if n < MIN_ROWS else {"inside": round(float(d["inside"].mean()), 3), "typical": round(float(np.median(d["miss"])), 2),
                                                  "average": round(float(d["miss"].mean()), 2), "p80": round(float(np.quantile(d["miss"], 0.8)), 2)},
                "by_gap": table(d["gap"], d["miss"], d["inside"], edges) if n else [],
            }
    return {
        "version": 1, "made": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "months": used, "truth": "NOAA URMA hourly surface analysis at 1,906 places",
        "note": "gap = highest minus lowest model; miss = measured value's distance from the models' middle; inside = measured value between the lowest and highest model (whole numbers)",
        "fields": fields,
    }


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--months", nargs="*")
    a = ap.parse_args(argv)
    res = measure(a.data, set(a.months) if a.months else None)
    with open(a.out, "w") as fh:
        json.dump(res, fh, separators=(",", ":"))
    for f, v in res["fields"].items():
        for s in SPANS:
            print(f, s, v[s]["rows"], v[s]["all"])


if __name__ == "__main__":
    main()
