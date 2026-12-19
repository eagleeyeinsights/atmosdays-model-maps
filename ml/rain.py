"""AtmosDays AI rain: the chance of rain and how much, for each 6 hours, from five forecasts.

Learned from the stage 2 history (ml/stage2.py): what the GFS, ECMWF AIFS, NBM, ECMWF IFS and
HRRR said, next to NOAA's 6-hour rain analysis (radar plus gauges), at 406 airports and 1,500
other places. Two sets of gradient-boosted trees (LightGBM):

  - chance: how likely at least 0.01 inch falls in the 6 hours (the same line NOAA's blend uses
    for its rain chance, which is the forecast to beat);
  - amount: how much falls, in inches.

Three tests. Two-week blocks held back with an 8-day gap either side (the stage 1 test after
its review), where the two straightening lines (chance and amount) are also fitted; a second
model that never sees one place in five, scored only there; and the newest six weeks of runs,
held out of everything (training, tuning and both lines, with an 8-day gap before them) and
scored the way the site shows them: the chance read through its line, the amount to expect,
nothing under a 15% chance, rounded to the hundredth the spot file keeps, and the 6-hour
amounts added up into day and week totals. Rain goes on the site only if the chance beats
NBM's own rain chance at every lead (Brier score: the average squared gap between the chance
given and what happened, lower is better) on the held-back blocks and on the newest weeks, and
the amount as shown has a smaller miss than NBM's at every lead on the newest weeks with week
totals within AMOUNT_BIAS of what fell.

Anything that shows these numbers must show the ECMWF credit line.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import math
import os

import numpy as np

from ml.data import LEADS
from ml.mix import GAP_DAYS, LEAD_BUCKETS, is_test, near_test
from ml.stage2 import C, SRCS, TC

WET_MM = 0.254   # 0.01 inch, the line for "measurable rain"
MM_IN = 25.4
CHANCE_MARGIN = 0.001   # Brier points the chance must beat NBM by at every lead
ECMWF_CREDIT = "Contains ECMWF AIFS and IFS data, © ECMWF, CC BY 4.0 (changed: blended with NOAA forecasts)."
FEATURES = (["lead", "solar_hour", "doy_sin", "doy_cos", "lat", "lon"]
            + [f"{s}_p6" for s in SRCS] + [f"{s}_before" for s in SRCS] + [f"{s}_after" for s in SRCS]
            + [f"{s}_tcc" for s in SRCS] + ["nbm_pop6", "mean_p6", "max_p6", "min_p6", "n_wet", "n_src"])
F = {k: i for i, k in enumerate(FEATURES)}
PARAMS = {"learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 400, "feature_fraction": 0.8,
          "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 0}
MAX_ROUNDS = 600


def features(A, init_h, lats, lons):
    """FEATURES for one month block A[run, lead, place, COLS] -> X[rows, FEATURES] (run, lead, place order).
    Rain amounts go in as square roots (inches would squash the light rain that decides the chance)."""
    nr, nl, npl, _ = A.shape
    lead = np.broadcast_to(np.array(LEADS, dtype=np.float32)[None, :, None], (nr, nl, npl))
    valid = (np.asarray(init_h, dtype=np.int64)[:, None, None] + lead.astype(np.int64)) * 3600
    when = valid.astype("datetime64[s]")
    hour = (when - when.astype("datetime64[D]")).astype(np.int64) / 3600
    doy = (when.astype("datetime64[D]") - when.astype("datetime64[Y]")).astype(np.int64) + 1
    lat = np.broadcast_to(np.asarray(lats, dtype=np.float32)[None, None, :], (nr, nl, npl))
    lon = np.broadcast_to(np.asarray(lons, dtype=np.float32)[None, None, :], (nr, nl, npl))
    X = np.empty((nr, nl, npl, len(FEATURES)), dtype=np.float32)
    X[..., F["lead"]] = lead
    X[..., F["solar_hour"]] = (hour + lon / 15) % 24
    X[..., F["doy_sin"]] = np.sin(2 * math.pi * doy / 365.25)
    X[..., F["doy_cos"]] = np.cos(2 * math.pi * doy / 365.25)
    X[..., F["lat"]], X[..., F["lon"]] = lat, lon
    p = np.stack([np.sqrt(np.maximum(A[..., C[f"{s}_p6"]], 0)) for s in SRCS], axis=-1)
    nan = np.full((nr, 1, npl, len(SRCS)), np.nan, dtype=np.float32)
    before = np.concatenate([nan, p[:, :-1]], axis=1)
    after = np.concatenate([p[:, 1:], nan], axis=1)
    for i, s in enumerate(SRCS):
        X[..., F[f"{s}_p6"]] = p[..., i]
        X[..., F[f"{s}_before"]] = before[..., i]
        X[..., F[f"{s}_after"]] = after[..., i]
        X[..., F[f"{s}_tcc"]] = A[..., C[f"{s}_tcc"]]
    X[..., F["nbm_pop6"]] = A[..., C["nbm_pop6"]]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X[..., F["mean_p6"]] = np.nanmean(p, axis=-1)
            X[..., F["max_p6"]] = np.nanmax(p, axis=-1)
            X[..., F["min_p6"]] = np.nanmin(p, axis=-1)
    X[..., F["n_wet"]] = np.sum(p >= math.sqrt(WET_MM), axis=-1)
    X[..., F["n_src"]] = np.sum(np.isfinite(p), axis=-1)
    return X.reshape(-1, len(FEATURES))


KEEP = 0.4   # the share of rows kept, picked at random: the whole history doesn't fit a free runner's memory


LATER_DAYS = 42   # the newest six weeks of runs: the later, untouched test
AMOUNT_BIAS = 0.10  # week totals as shown must land within 10% of what fell (newest weeks)
CAP_IN = 2.54     # the most one 6-hour amount the spot file holds (one byte of hundredths); more shows as "2.54+"


def later_start(data):
    """The first run hour (unix hours) of the newest LATER_DAYS of runs in the history, or None."""
    last = None
    for p in glob.glob(os.path.join(data, "s2-*.npz")):
        with np.load(p) as z:
            for d in z["days"]:
                d = dt.date.fromisoformat(str(d))
                last = d if last is None or d > last else last
    if last is None:
        return None
    first = last - dt.timedelta(days=LATER_DAYS - 1)
    return int(dt.datetime(first.year, first.month, first.day, tzinfo=dt.timezone.utc).timestamp() // 3600)


def load(data, lats, lons, every=1, log=print, keep=KEEP, full_from=None):
    """X, rain that fell (mm), NBM's amount (mm) and chance (%), run hour, lead, place for a random
    share of the stored rows (the same share every time). Runs from `full_from` (unix hours) on are
    kept whole, so their day and week totals can be added up."""
    rng = np.random.default_rng(20261208)
    truth = {}
    for p in sorted(glob.glob(os.path.join(data, "truth-*.npz"))):
        z = np.load(p)
        rain_mm = np.ascontiguousarray(z["T"][:, :, TC["p6"]])  # a copy of the one column: slices would hold every file whole
        for i, h in enumerate(z["hours"]):
            truth[int(h)] = rain_mm[i]
    Xs, ys, nb, nc, ini, lead, place = [], [], [], [], [], [], []
    for p in sorted(glob.glob(os.path.join(data, "s2-*.npz"))):
        z = np.load(p)
        A = z["A"][::every]
        days = [dt.date.fromisoformat(str(d)) for d in z["days"]][::every]
        init_h = np.array([int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() // 3600) for d in days])
        nr, nl, npl, _ = A.shape
        y = np.full((nr, nl, npl), np.nan, dtype=np.float32)
        for r in range(nr):
            for li, h in enumerate(LEADS):
                t = truth.get(int(init_h[r]) + h)
                if t is not None:
                    y[r, li] = t
        k = rng.random(nr * nl * npl) < keep
        if full_from is not None:
            k |= np.repeat(init_h >= full_from, nl * npl)
        k &= np.isfinite(y.reshape(-1))
        Xs.append(features(A, init_h, lats, lons)[k])
        ys.append(y.reshape(-1)[k])
        nb.append(A[..., C["nbm_p6"]].reshape(-1)[k])
        nc.append(A[..., C["nbm_pop6"]].reshape(-1)[k])
        ini.append(np.repeat(init_h, nl * npl)[k])
        lead.append(np.tile(np.repeat(np.array(LEADS), npl), nr)[k].astype(np.int16))
        place.append(np.tile(np.arange(npl), nr * nl)[k].astype(np.int16))
        del A, z
        log(f"  {os.path.basename(p)}: {nr} runs")
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(nb), np.concatenate(nc),
            np.concatenate(ini), np.concatenate(lead), np.concatenate(place))


def brier(p, wet):
    return round(float(np.mean((p - wet) ** 2)), 4) if len(p) else None


def reliability(p, wet):
    """For each band of chances given, how often it rained: a 30% call should come true about 3 in 10."""
    out = []
    for a, b in ((0, 5), (5, 15), (15, 30), (30, 50), (50, 70), (70, 90), (90, 101)):
        m = (p * 100 >= a) & (p * 100 < b)
        if m.sum() >= 200:
            out.append({"said": f"{a}-{min(b, 100)}%", "n": int(m.sum()), "meanSaid": round(float(p[m].mean() * 100), 1),
                        "happened": round(float(wet[m].mean() * 100), 1)})
    return out


def calibration(p, wet, bins=20):
    """Points (said, happened) that straighten the chances: equal-sized bands of the held-back chances,
    never going down, pinned at 0 and 1. The shipped chance is read through this line."""
    order = np.argsort(p)
    xs, ys = [0.0], [0.0]
    for part in np.array_split(order, bins):
        if len(part) >= 200:
            xs.append(float(p[part].mean()))
            ys.append(float(wet[part].mean()))
    xs.append(1.0)
    ys.append(1.0)
    ys = np.maximum.accumulate(ys)
    keep = [0] + [i for i in range(1, len(xs)) if xs[i] > xs[i - 1]]
    return {"said": [round(xs[i], 4) for i in keep], "happened": [round(float(ys[i]), 4) for i in keep]}


def calibrated(p, cal):
    return np.interp(p, cal["said"], cal["happened"]) if cal else p


SHOW_CHANCE = 0.15  # under this chance no amount is given at all


TAIL = [0.97, 0.985, 0.995, 0.999]


def amount_calibration(shown_mm, y, bins=16):
    """Points (said, happened), in mm, that turn the trees' amount into the amount to expect.

    The amount trees learn the square root of the rain, which keeps single downpours from
    dominating but lands near the typical amount, not the average one: added up, it comes to
    about half of what falls. This line reads each shown amount as the average that fell when
    the trees said that much (equal-sized bands of the held-back rows, never going down), so
    day and week totals, and the snow worked out from them, add up to what is measured."""
    s = shown_mm > 0
    if s.sum() < 200 * bins:
        return None
    # equal-sized bands, plus narrow ones at the heavy end, where the maps need it most
    edges = np.unique(np.quantile(shown_mm[s], np.concatenate([np.linspace(0, 1, bins + 1), TAIL])))
    said, hap = [0.0], [0.0]
    for a, b in zip(edges[:-1], edges[1:]):
        k = s & (shown_mm >= a) & (shown_mm <= b)
        if k.sum() >= 200:
            said.append(float(shown_mm[k].mean()))
            hap.append(float(y[k].mean()))
    hap = np.maximum.accumulate(hap)
    keep = [0] + [i for i in range(1, len(said)) if said[i] > said[i - 1]]
    return {"said": [round(said[i], 4) for i in keep], "happened": [round(float(hap[i]), 4) for i in keep]}


def amount_calibration_by_lead(raw_mm, y, lead):
    """One straightening line per stretch of the forecast. The trees hedge more the further out they
    look, so one line for every lead leaves day 1 too wet and days 6-7 too dry."""
    lines = [amount_calibration(raw_mm[(lead >= a) & (lead <= z)], y[(lead >= a) & (lead <= z)]) for a, z, _ in LEAD_BUCKETS]
    if any(ln is None for ln in lines):
        return amount_calibration(raw_mm, y)
    return {"leads": [[a, z] for a, z, _ in LEAD_BUCKETS], "lines": lines}


def _along(mm, cal):
    said, hap = np.asarray(cal["said"]), np.asarray(cal["happened"])
    out = np.interp(mm, said, hap)
    return np.where(mm > said[-1], mm * hap[-1] / said[-1], out)


def expected_amount(mm, cal, lead=None):
    """The trees' amount -> the amount to expect (mm). Past the last point the last ratio carries on.
    `lead` (hours, one number or one per row) picks the line when the model holds one per stretch."""
    if not cal:
        return mm
    if "lines" not in cal:
        return _along(mm, cal)
    mm = np.asarray(mm, dtype=float)
    lead = np.broadcast_to(np.asarray(168 if lead is None else lead), mm.shape)
    out = np.array(mm, dtype=float)
    for (a, z), line in zip(cal["leads"], cal["lines"]):
        k = (lead >= a) & (lead <= z) if z < cal["leads"][-1][1] else lead >= a
        out[k] = _along(mm[k], line)
    return out


def amount_totals(raw_mm, y, nbm_mm, init, lead):
    """How the amounts add up against what fell (average inches per 6 hours) before and after
    straightening, overall and by lead. The lines are fitted on half of the held-back runs and
    checked on the other half."""
    half = (init // 72) % 2 == 0
    after = np.full(len(y), np.nan)
    for fit_rows, check in ((half, ~half), (~half, half)):
        cal = amount_calibration_by_lead(raw_mm[fit_rows], y[fit_rows], lead[fit_rows])
        if not cal:
            return None
        after[check] = expected_amount(raw_mm[check], cal, lead[check])
    rm = lambda a: round(float(np.sqrt(np.mean(a ** 2))) / MM_IN, 4)  # noqa: E731
    avg = lambda a: round(float(np.mean(a)) / MM_IN, 4)  # noqa: E731
    by = {}
    for a, z, lab in LEAD_BUCKETS:
        m = (lead >= a) & (lead <= z)
        if m.sum():
            by[lab] = {"fellIn": avg(y[m]), "before": avg(raw_mm[m]), "after": avg(after[m]), "nbm": avg(nbm_mm[m])}
    heavy = after >= 12.7  # where we say half an inch or more in 6 hours: said against fell
    big = {"rows": int(heavy.sum()), "saidIn": avg(after[heavy]), "fellIn": avg(y[heavy])} if heavy.sum() else None
    return {"fellIn": avg(y), "before": avg(raw_mm), "after": avg(after), "nbm": avg(nbm_mm), "halfInchOrMore": big,
            "rmseIn": {"before": rm(raw_mm - y), "after": rm(after - y), "nbm": rm(nbm_mm - y)}, "byLead": by}


def mae_in(a):
    return round(float(np.mean(np.abs(a))) / MM_IN, 4) if len(a) else None


def score(chance, amount, y, nbm_mm, nbm_pop, lead):
    """Chance and amount against NBM on the same rows, by lead."""
    wet = (y >= WET_MM).astype(np.float64)
    rep = {"rows": int(len(y)), "wetShare": round(float(wet.mean()), 3), "byLead": {}}
    for a, z, lab in LEAD_BUCKETS:
        m = (lead >= a) & (lead <= z)
        rainy = m & ((y >= WET_MM) | (nbm_mm >= WET_MM) | (amount >= WET_MM))  # hours where an amount matters
        rep["byLead"][lab] = {"n": int(m.sum()), "chance": {"mix": brier(chance[m], wet[m]), "nbm": brier(nbm_pop[m] / 100, wet[m])},
                              "amountIn": {"mix": mae_in(amount[rainy] - y[rainy]), "nbm": mae_in(nbm_mm[rainy] - y[rainy]), "n": int(rainy.sum())}}
    rep["chance"] = {"mix": brier(chance, wet), "nbm": brier(nbm_pop / 100, wet)}
    rep["reliability"] = {"mix": reliability(chance, wet), "nbm": reliability(nbm_pop / 100, wet)}
    return rep


def passes(rep):
    ok_c = all(b["chance"]["mix"] is not None and b["chance"]["nbm"] is not None
               and b["chance"]["mix"] <= b["chance"]["nbm"] - CHANCE_MARGIN for b in rep["byLead"].values() if b["n"] >= 2000)
    ok_a = all(b["amountIn"]["mix"] is not None and b["amountIn"]["nbm"] is not None
               and b["amountIn"]["mix"] <= b["amountIn"]["nbm"] for b in rep["byLead"].values() if b["amountIn"]["n"] >= 500)
    return {"chance": bool(ok_c), "amount": bool(ok_a)}


def fit(X, y, rows, val, rounds=None):
    """(chance trees, amount trees, rounds used). `val` rows pick the size when rounds is None."""
    import lightgbm as lgb
    wet = (y >= WET_MM).astype(np.float32)
    amt = np.sqrt(np.maximum(y, 0))
    out, used = [], []
    for i, (target, params) in enumerate(((wet, {"objective": "binary"}), (amt, {"objective": "regression"}))):
        d = lgb.Dataset(X[rows], target[rows], feature_name=FEATURES, free_raw_data=True)
        if rounds is None:
            b = lgb.train({**PARAMS, **params}, d, MAX_ROUNDS, valid_sets=[lgb.Dataset(X[val], target[val], reference=d)],
                          callbacks=[lgb.early_stopping(40, verbose=False)])
            used.append(max(60, b.best_iteration or MAX_ROUNDS))
        else:
            b = lgb.train({**PARAMS, **params}, d, rounds[i])
            used.append(rounds[i])
        out.append(b)
    return out[0], out[1], used


def predict(chance_b, amount_b, X, rounds=None, raw=False):
    """(chance 0-1, amount mm). No amount where the chance is slim, so light noise doesn't draw as rain
    (`raw` keeps it, for adding up totals)."""
    r = rounds or [None, None]
    c = chance_b.predict(X, num_iteration=r[0])
    a = np.maximum(amount_b.predict(X, num_iteration=r[1]), 0) ** 2
    if not raw:
        a[c < SHOW_CHANCE] = 0
    return c, a


def shown_amount(pop_pct, amount_in):
    """No amount where the chance is under SHOW_CHANCE (the maps' rule; ml/rain_grid.py uses this too)."""
    return np.where(pop_pct < SHOW_CHANCE * 100, 0.0, amount_in)


def delivered(c, raw_mm, cal, amount_cal, lead):
    """What the maps and the forecast card get, row by row, by the same steps as ml/rain_grid.py
    (all but its ~10 km smoothing, which needs the whole grid and keeps area averages): the chance
    (%) read through its line, the amount to expect (inches) from the lead's line, nothing under a
    15% chance, rounded to the hundredth the spot file keeps and topped at CAP_IN."""
    pop = calibrated(c, cal) * 100
    amt = shown_amount(pop, expected_amount(raw_mm, amount_cal, lead) / MM_IN)
    return pop, np.minimum(np.round(amt * 100) / 100, CAP_IN)


def _rmse(a):
    return round(float(np.sqrt(np.mean(a ** 2))), 4) if len(a) else None


def _avg(a):
    return round(float(np.mean(a)), 4) if len(a) else None


def totals(amt_in, fell_in, nbm_in, init, lead, place):
    """Day 1 (6 to 24 hours ahead) and week (6 to 168 hours) totals for each run and place that has
    every 6-hour piece and its measurement, as the card adds them: average inches ours, fell, NBM,
    plus the wettest weeks (2 inches or more fell)."""
    key = (init.astype(np.int64) - int(init.min())) * 100000 + place.astype(np.int64)
    out = {}
    for name, m, need in (("day1", lead <= 24, sum(1 for h in LEADS if h <= 24)), ("week", np.ones(len(lead), bool), len(LEADS))):
        u, inv = np.unique(key[m], return_inverse=True)
        full = np.bincount(inv, minlength=len(u)) == need
        add = lambda v: np.bincount(inv, weights=v[m], minlength=len(u))[full]  # noqa: E731
        a, f, n = add(amt_in), add(fell_in), add(nbm_in)
        rec = {"places": int(full.sum()), "oursIn": _avg(a), "fellIn": _avg(f), "nbmIn": _avg(n),
               "oursVsFell": round(float(a.sum() / f.sum()), 3) if f.sum() else None,
               "nbmVsFell": round(float(n.sum() / f.sum()), 3) if f.sum() else None,
               "missIn": {"ours": _avg(np.abs(a - f)), "nbm": _avg(np.abs(n - f))}}
        if name == "week":
            w = f >= 2.0
            rec["wettest"] = {"places": int(w.sum()), "oursIn": _avg(a[w]), "fellIn": _avg(f[w]), "nbmIn": _avg(n[w])}
        out[name] = rec
    return out


def later_score(pop, amt_in, y_mm, nbm_mm, nbm_pop, init, lead, place):
    """The newest weeks, scored as shown: chance (Brier) and 6-hour amount (root-mean-square miss,
    inches) against NBM on the same rows by lead, what the amounts add up to, the heaviest rain,
    amounts at the spot file's top, and day and week totals."""
    fell, nbm = y_mm / MM_IN, nbm_mm / MM_IN
    wet = (y_mm >= WET_MM).astype(np.float64)
    first = dt.datetime.fromtimestamp(int(init.min()) * 3600, dt.timezone.utc).date()
    last = dt.datetime.fromtimestamp(int(init.max()) * 3600, dt.timezone.utc).date()
    rep = {"runsFrom": first.isoformat(), "runsTo": last.isoformat(), "runs": int(len(np.unique(init))), "rows": int(len(y_mm)),
           "units": "chance: Brier score (lower is better); amounts: inches per 6 hours", "byLead": {}}
    for a, z, lab in LEAD_BUCKETS:
        m = (lead >= a) & (lead <= z)
        if m.sum():
            rep["byLead"][lab] = {"n": int(m.sum()), "chance": {"mix": brier(pop[m] / 100, wet[m]), "nbm": brier(nbm_pop[m] / 100, wet[m])},
                                  "amountRmseIn": {"mix": _rmse(amt_in[m] - fell[m]), "nbm": _rmse(nbm[m] - fell[m])},
                                  "averageIn": {"mix": _avg(amt_in[m]), "fell": _avg(fell[m]), "nbm": _avg(nbm[m])}}
            if z <= 48:
                rep["byLead"][lab]["reliability"] = reliability(pop[m] / 100, wet[m])
    rep["chance"] = {"mix": brier(pop / 100, wet), "nbm": brier(nbm_pop / 100, wet)}
    rep["reliability"] = reliability(pop / 100, wet)
    rep["averageIn"] = {"mix": _avg(amt_in), "fell": _avg(fell), "nbm": _avg(nbm)}
    rep["amountRmseIn"] = {"mix": _rmse(amt_in - fell), "nbm": _rmse(nbm - fell)}
    heavy = fell >= 0.5
    rep["fellHalfInchOrMore"] = {"rows": int(heavy.sum()), "mixIn": _avg(amt_in[heavy]), "fellIn": _avg(fell[heavy]), "nbmIn": _avg(nbm[heavy])}
    said = amt_in >= 0.5
    rep["saidHalfInchOrMore"] = {"rows": int(said.sum()), "mixIn": _avg(amt_in[said]), "fellIn": _avg(fell[said])}
    rep["atSpotFileTop"] = {"rows": int((amt_in >= CAP_IN).sum()), "fellAtLeastThat": int((fell >= CAP_IN).sum())}
    rep["totals"] = totals(amt_in, fell, nbm, init, lead, place)
    return rep


def later_passes(rep):
    rows = [b for b in rep["byLead"].values() if b["n"] >= 2000]
    ok_c = bool(rows) and all(b["chance"]["mix"] <= b["chance"]["nbm"] - CHANCE_MARGIN for b in rows)
    wk = rep["totals"]["week"]["oursVsFell"]
    ok_a = bool(rows) and all(b["amountRmseIn"]["mix"] <= b["amountRmseIn"]["nbm"] for b in rows) \
        and wk is not None and abs(wk - 1) <= AMOUNT_BIAS
    return {"chance": bool(ok_c), "amount": bool(ok_a)}


def train(data, stations, out_path, every=1, log=print):
    from ml.stage2 import load_places
    lats, lons = load_places(stations)
    later_h = later_start(data)
    X, y, nbm_mm, nbm_pop, init, lead, place = load(data, lats, lons, every, log, full_from=later_h)
    ok = np.isfinite(y) & np.isfinite(nbm_mm) & np.isfinite(nbm_pop) & (X[:, F["n_src"]] >= 3)
    later = init >= later_h if later_h is not None else np.zeros(len(y), bool)
    near_later = (init >= later_h - GAP_DAYS * 24) & ~later if later_h is not None else np.zeros(len(y), bool)
    test, gap = is_test(init) & ~later & ~near_later, near_test(init)
    newp = place % 5 == 0
    first = dt.datetime.fromtimestamp(int(init.min()) * 3600, dt.timezone.utc).date()
    last = dt.datetime.fromtimestamp(int(init.max()) * 3600, dt.timezone.utc).date()
    log(f"rain: {int(ok.sum()):,} rows, runs {first} to {last}, {int((ok & test).sum()):,} held back in blocks, "
        f"{int((ok & later).sum()):,} in the newest {LATER_DAYS} days, gap {GAP_DAYS} days")
    tr = ok & ~test & ~gap & ~later & ~near_later
    cut = np.quantile(init[tr], 0.9)  # tuning set: the last tenth of the training runs
    fitr, val = tr & (init < cut), tr & (init >= cut)
    cb, ab, rounds = fit(X, y, fitr, val)
    sel = ok & test
    c, raw = predict(cb, ab, X[sel], rounds, raw=True)
    # Both straightening lines are fitted on the held-back blocks only, never on the newest weeks.
    cal = calibration(c, (y[sel] >= WET_MM).astype(np.float64))
    amount_cal = amount_calibration_by_lead(raw, y[sel], lead[sel])
    # Held-back blocks: amounts as shown, each half straightened by the line fitted on the other half.
    totals_blocks = amount_totals(raw, y[sel], nbm_mm[sel], init[sel], lead[sel])
    pop_b = calibrated(c, cal) * 100
    shown_b = np.zeros(len(raw))
    half = (init[sel] // 72) % 2 == 0
    for fit_rows, check in ((half, ~half), (~half, half)):
        line = amount_calibration_by_lead(raw[fit_rows], y[sel][fit_rows], lead[sel][fit_rows])
        shown_b[check] = expected_amount(raw[check], line, lead[sel][check])
    shown_b = shown_amount(pop_b, shown_b)
    rep = score(c, shown_b, y[sel], nbm_mm[sel], nbm_pop[sel], lead[sel])
    log(f"rain held-back blocks: chance {rep['chance']}, by lead " + json.dumps({k: (v['chance'], v['amountIn']) for k, v in rep['byLead'].items()}))
    # The newest weeks, never touched, scored as the site shows them.
    selL = ok & later
    if selL.sum():
        cL, rawL = predict(cb, ab, X[selL], rounds, raw=True)
        popL, amtL = delivered(cL, rawL, cal, amount_cal, lead[selL])
        laterRep = later_score(popL, amtL, y[selL], nbm_mm[selL], nbm_pop[selL], init[selL], lead[selL], place[selL])
        laterOk = later_passes(laterRep)
        log("rain newest weeks as shown: " + json.dumps({k: laterRep[k] for k in ("runsFrom", "runsTo", "runs", "chance", "averageIn", "amountRmseIn", "fellHalfInchOrMore", "atSpotFileTop")}))
        log("rain newest weeks totals: " + json.dumps(laterRep["totals"]))
    else:
        laterRep, laterOk = None, {"chance": False, "amount": False}
    # Places never learned from.
    cn, an, _ = fit(X, y, fitr & ~newp, None, rounds)
    seln = sel & newp
    c2, r2 = predict(cn, an, X[seln], raw=True)
    _, a2 = delivered(c2, r2, cal, amount_cal, lead[seln])
    new = score(c2, a2 * MM_IN, y[seln], nbm_mm[seln], nbm_pop[seln], lead[seln])
    log(f"rain new places: chance {new['chance']}")
    # The airports alone and the other places alone (same held-back model).
    n_air = len(stations)
    kinds = {}
    for name, m in (("airports", place[sel] < n_air), ("otherPlaces", place[sel] >= n_air)):
        kinds[name] = score(c[m], shown_b[m], y[sel][m], nbm_mm[sel][m], nbm_pop[sel][m], lead[sel][m])["chance"]
    blocks_ok = passes(rep)
    ok_all = {"chance": blocks_ok["chance"] and laterOk["chance"], "amount": laterOk["amount"]}
    # The shipped trees learn from every run, with the tuned size.
    cf_, af_, _ = fit(X, y, ok, None, rounds)
    model = {"version": 2, "kind": "LightGBM trees for 6-hour rain chance and amount from GFS, ECMWF AIFS, NBM, ECMWF IFS and HRRR",
             "trained": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "trainedThrough": last.isoformat(),
             "features": FEATURES, "wetLineIn": 0.01, "credit": ECMWF_CREDIT,
             "amounts": "liquid equivalent: rain plus melted snow and ice, inches per 6 hours",
             "report": {"rows": int(ok.sum()), "from": first.isoformat(), "to": last.isoformat(), "heldBack": rep,
                        "newestWeeks": laterRep, "newPlaces": new, "byKind": kinds, "rounds": rounds,
                        "passes": ok_all, "passesHeldBack": blocks_ok, "passesNewestWeeks": laterOk,
                        "calibration": cal, "amountTotals": totals_blocks, "amountCalibration": amount_cal}}
    native = {"features": FEATURES, "chance": cf_.model_to_string(), "amount": af_.model_to_string(),
              "trainedThrough": model["trainedThrough"], "passes": ok_all, "calibration": cal, "amountCalibration": amount_cal}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(os.path.splitext(out_path)[0] + "-report.json", "w") as f:
        json.dump(model, f, indent=1)
    with open(out_path, "w") as f:
        json.dump(native, f)
    log(f"saved {out_path}; passes: {ok_all}")
    return model
