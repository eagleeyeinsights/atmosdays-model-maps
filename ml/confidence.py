"""AtmosDays AI ranges and confidence (stage 3A): how far the forecast usually lands from what happens.

For temperature, dew point, wind and gusts this learns, from measured misses only, a likely range
around the forecast number: the band meant to hold what happens 80% of the time (10% below it, 10%
above it). The forecast number itself is never changed, so the ranges can be hidden at any time and
the forecast underneath is exactly stage 2.

What it learns from (every run that has NOAA's GEFS ensemble in the stage 3 archive, ml/ensarchive.py):
  - the forecast number and how many hours ahead it is;
  - how far the five single forecasts (GFS, ECMWF AIFS, NBM, ECMWF IFS, HRRR) are from each other;
  - the GEFS ensemble's spread (and its average against our number), rain, cloud, storm fuel.
The calendar date and the map position are left out on purpose: with them the ranges were measured
to be less reliable at places the trees never saw.

What "the forecast" is in the history: the delivered trees have already seen most of the history, so
their misses there would look too small. A stand-in is trained the same way but cross-fitted, so every
forecast it makes is for a two-week block (and, for the "unseen" copy, an airport) it never learned
from. Temperature, dew point and wind are judged against the airports' own readings (as stage 1 is),
gusts against NOAA's URMA analysis (as stage 2 is: airports seldom report gusts).

Two methods are fitted and scored the same way on five held-back sets of two-week blocks:
  - LightGBM quantile regression (the 10% and 90% edges of the miss), and
  - EMOS (a bell curve around the forecast whose width is a fitted mix of the spreads; cut off at
    zero for wind and gusts), fitted per lead by the CRPS.
Each is straightened per lead on blocks neither it nor the test saw. The one with the better
interval score is kept. A field's ranges ship only if (GATES):
  - the range holds what happened 77 to 83% of the time at every lead, as delivered (rounded the way
    the spot file stores it), on forecasts for places the forecast trees never saw;
  - High-rated forecasts miss by less than Moderate, and Moderate by less than Low, at every lead and
    in every season tested (High / Moderate / Low = the narrow, middle and wide third of the ranges);
  - the range holds 77 to 83% in every lead group at airports the range trees never saw;
  - on the newest 90 days of runs alone the range holds 74 to 86% (a wider band: far fewer runs). The
    training is repeated every week with the newest runs added, so ranges that stop holding are taken
    off by the next training, and the forecast goes on without them.

Uses ECMWF IFS and AIFS open data (inside the stage 2 history): "Contains ECMWF data, © ECMWF, CC BY 4.0".
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os

import numpy as np

from ml.data import LEADS
from ml.mix import GAP_DAYS, LEAD_BUCKETS
from ml.stage2 import C, SRCS, TC

FIELDS = ["t", "td", "ws", "gust"]
UNITS = {"t": "F", "td": "F", "ws": "mph", "gust": "mph"}
AIR_FIELDS = ["t", "td", "ws"]          # judged against the airports' own readings
LEVEL = 80                              # the range is meant to hold what happens this % of the time
GATE = (0.77, 0.83)
STEP = 0.2                              # the spot file stores each edge in fifths of a degree / mph
TOP = 254 * STEP                        # ... and no further than this from the forecast
RECENT_DAYS, RECENT_GATE = 90, (0.74, 0.86)   # the newest runs on their own (fewer runs, so a wider band)
MIN_ROWS = 2000                         # a lead/season/tier cell smaller than this is not judged
TIERS = ["high", "moderate", "low"]
SEASONS = ["winter", "spring", "summer", "fall"]
ECMWF_CREDIT = "Contains ECMWF AIFS and IFS data, © ECMWF, CC BY 4.0 (changed: blended with NOAA forecasts)."

# NOAA GEFS ensemble columns read from the archive (ml.ensarchive GEFS_VARS, mean and spread)
GEFS_IN = ["t_mean", "t_sd", "td_mean", "td_sd", "ws_sd", "gust_mean", "gust_sd", "tcc_sd", "p6_mean", "p6_sd",
           "mslp_sd", "cape_mean", "cape_sd", "pwat_mean", "pwat_sd"]
G = {k: i for i, k in enumerate(GEFS_IN)}
SIDE = [f"dis_{v}_{k}" for v in FIELDS for k in ("sd", "rng")] + ["p6_mean", "nbm_pop6", "nbm_tcc"]
S = {k: i for i, k in enumerate(SIDE)}
_GEFS_FEATS = [f"gefs_{k}_minus_f" if k in ("t_mean", "td_mean", "gust_mean") else f"gefs_{k}" for k in GEFS_IN]
FEATURES = ["lead", "solar_hour", "f_t", "f_td", "f_ws", "f_gust", "f_dep"] + SIDE + _GEFS_FEATS + ["far"]
F = {k: i for i, k in enumerate(FEATURES)}
QP = {"objective": "quantile", "learning_rate": 0.08, "num_leaves": 63, "feature_fraction": 0.8, "bagging_fraction": 0.8,
      "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 4, "seed": 5}
ROUNDS = 250
MIN_LEAF = {"air": 300, "all": 600}
GUST_SHARE = 0.4                        # share of the gust rows the range trees learn from (a free runner's memory)
LEADV = np.array(LEADS)
NL = len(LEADS)

# The stand-in for the delivered forecast: the stage 1 recipe (the three-source average plus trees) ...
MIX_SRCS = ("gfs", "aifs", "nbm")
MIX_FEATS = (["lead", "solar_hour", "doy_sin", "doy_cos", "lat", "lon"] + [f"{s}_{v}" for s in MIX_SRCS for v in AIR_FIELDS]
             + ["base_t", "base_td", "base_ws", "n_src"])
MF = {k: i for i, k in enumerate(MIX_FEATS)}
MIX_PARAMS = {"objective": "l1", "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 300, "feature_fraction": 0.85,
              "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 4, "seed": 5}
MIX_ROUNDS = 250
GUST_FIT_SHARE = 0.35                   # ... and the stage 2 gust recipe (ml/gustcloud.py), on this share of the rows
GUST_ROUNDS = 300


# ---- inputs ---------------------------------------------------------------------------

def side(A):
    """[..., SIDE] from a stage 2 block A[..., COLS]: how far the single forecasts are from each other
    (spread and widest gap, for each field), their average 6-hour rain, NBM's rain chance and cloud."""
    import warnings
    out = np.full(A.shape[:-1] + (len(SIDE),), np.nan, dtype=np.float32)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cells where no source has a value: left blank below
        for v in FIELDS:
            st = np.stack([A[..., C[f"{s}_{v}"]] for s in SRCS], -1)
            n = np.isfinite(st).sum(-1)
            out[..., S[f"dis_{v}_sd"]] = np.where(n > 1, np.nanstd(st, -1), np.nan)
            out[..., S[f"dis_{v}_rng"]] = np.where(n > 1, np.nanmax(st, -1) - np.nanmin(st, -1), np.nan)
        out[..., S["p6_mean"]] = np.nanmean(np.stack([A[..., C[f"{s}_p6"]] for s in SRCS], -1), -1)
    out[..., S["nbm_pop6"]] = A[..., C["nbm_pop6"]]
    out[..., S["nbm_tcc"]] = A[..., C["nbm_tcc"]]
    return out


def gefs_inputs(P, cols, leads):
    """[LEADS, place, GEFS_IN] from one run's GEFS average and spread (an archive file or ml.ensarchive.gefs_run)."""
    cols = [str(c) for c in cols]
    leads = [int(h) for h in leads]
    li = [leads.index(h) for h in LEADS]
    Pz = np.asarray(P)[li]
    out = np.empty(Pz.shape[:2] + (len(GEFS_IN),), dtype=np.float32)
    for k in GEFS_IN:
        out[..., G[k]] = np.hypot(Pz[..., cols.index("u_sd")], Pz[..., cols.index("v_sd")]) if k == "ws_sd" else Pz[..., cols.index(k)]
    return out


def features(sd, f, g, lead, init_h, lon, far):
    """X[n, FEATURES]. sd[n, SIDE] (side), f[n, 4] the forecast (t, td, ws, gust), g[n, GEFS_IN],
    lead and run hour (since 1970) and longitude per row, far = 1 where the forecast trees never saw the place."""
    n = len(lead)
    X = np.empty((n, len(FEATURES)), dtype=np.float32)
    valid = np.asarray(init_h, dtype=np.int64) + np.asarray(lead, dtype=np.int64)
    X[:, F["lead"]] = lead
    X[:, F["solar_hour"]] = ((valid % 24) + np.asarray(lon, dtype=np.float64) / 15) % 24
    for i, v in enumerate(FIELDS):
        X[:, F[f"f_{v}"]] = f[:, i]
    X[:, F["f_dep"]] = f[:, 0] - f[:, 1]
    X[:, F[SIDE[0]]:F[SIDE[-1]] + 1] = sd
    for k, name in zip(GEFS_IN, _GEFS_FEATS):
        X[:, F[name]] = g[:, G[k]] - f[:, FIELDS.index(k.split("_")[0])] if name.endswith("_minus_f") else g[:, G[k]]
    X[:, F["far"]] = far
    return X


def mix_inputs(A, init_h, lats, lons):
    """X[run * lead * place, MIX_FEATS] for the stand-in mix, from A[run, lead, place, COLS]."""
    nr, nl, npl, _ = A.shape
    init = np.repeat(np.asarray(init_h, dtype=np.int64), nl * npl)
    lead = np.tile(np.repeat(np.array(LEADS[:nl], dtype=np.float32), npl), nr)
    lat = np.tile(np.asarray(lats, dtype=np.float32), nr * nl)
    lon = np.tile(np.asarray(lons, dtype=np.float32), nr * nl)
    valid = init + lead.astype(np.int64)
    doy = ((valid // 24) % 365.25).astype(np.float32)
    cols = {"lead": lead, "solar_hour": ((valid % 24) + lon / 15) % 24, "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25), "lat": lat, "lon": lon}
    for s in MIX_SRCS:
        for v in AIR_FIELDS:
            cols[f"{s}_{v}"] = A[..., C[f"{s}_{v}"]].reshape(-1)
    for v in AIR_FIELDS:
        st = np.stack([cols[f"{s}_{v}"] for s in MIX_SRCS], -1)
        n = np.isfinite(st).sum(-1)
        with np.errstate(invalid="ignore"):
            cols[f"base_{v}"] = np.where(n > 0, np.nansum(st, -1) / np.maximum(n, 1), np.nan)
    cols["n_src"] = np.isfinite(np.stack([cols[f"{s}_t"] for s in MIX_SRCS], -1)).sum(-1).astype(np.float32)
    return np.column_stack([np.asarray(cols[k], dtype=np.float32) for k in MIX_FEATS])


# ---- scores ---------------------------------------------------------------------------

def interval_score(lo, hi, y, alpha=1 - LEVEL / 100):
    """Width of the range plus a penalty for every miss outside it (lower is better)."""
    return (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def season(valid_h):
    """0 winter (Dec-Feb), 1 spring, 2 summer, 3 fall, by the month of the forecast hour (UTC)."""
    mo = (np.asarray(valid_h, dtype=np.int64) * 3600).astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12 + 1
    return np.select([np.isin(mo, (12, 1, 2)), np.isin(mo, (3, 4, 5)), np.isin(mo, (6, 7, 8))], [0, 1, 2], 3)


def reaches(lo, hi, f, v):
    """(below, above): how far under and over the forecast number the range reaches, as the spot file carries
    them: both >= 0 (the number is always inside), in fifths of a degree / mph, no further than TOP, and for
    wind and gusts never further below than the number itself."""
    below = -np.minimum(np.where(np.isfinite(lo), lo, np.nan), 0.0)
    above = np.maximum(np.where(np.isfinite(hi), hi, np.nan), 0.0)
    below = np.minimum(np.rint(below / STEP) * STEP, TOP)
    above = np.minimum(np.rint(above / STEP) * STEP, TOP)
    if v in ("ws", "gust"):
        below = np.minimum(below, np.maximum(np.rint(f), 0.0))
    return below.astype(np.float32), above.astype(np.float32)


def shown(below, above, f, v):
    """The two edges as the forecast card prints them, relative to the forecast f: the spot file carries the
    number as a whole degree / mph, the website sets the reaches around that and prints whole numbers
    (wind and gusts never below zero)."""
    n = np.rint(f)
    if v in ("ws", "gust"):
        n = np.maximum(n, 0.0)
    lo, hi = np.rint(n - below), np.rint(n + above)
    if v in ("ws", "gust"):
        lo = np.maximum(lo, 0.0)
    return (lo - f).astype(np.float32), (hi - f).astype(np.float32)


def delivered(lo, hi, f, v):
    """Raw edges (relative to the forecast) -> the edges a customer reads (shown(reaches()))."""
    below, above = reaches(lo, hi, f, v)
    return shown(below, above, f, v)


def _crossing(miss, start, rising):
    """Where a stepwise share of misses crosses 10%: bisection, 4 either side of a first guess. Returns the
    side with no more than 10% missed, so a step never leaves the range short."""
    a, b = start - 4.0, start + 4.0
    for _ in range(24):
        mid = (a + b) / 2
        if (miss(mid) > 0.1) == rising:
            b = mid
        else:
            a = mid
    return a if rising else b


def offsets(lo, hi, r, lead, f=None, v=None):
    """Per lead: how far each raw edge has to move so that 10% of the readings fall below the range and 10% above.
    With f and v the range is the one a customer reads (delivered()): whole numbers, where rounding matters
    (one airport wind reading in six is calm, exactly zero). Without them: the raw edges."""
    dlo, dhi = np.zeros(NL, dtype=np.float32), np.zeros(NL, dtype=np.float32)
    ok = np.isfinite(r) & np.isfinite(lo) & np.isfinite(hi)
    if f is not None:
        ok &= np.isfinite(f)
    for i, h in enumerate(LEADV):
        m = ok & (lead == h)
        if m.sum() < 200:
            continue
        a, b, rr = lo[m], hi[m], r[m]
        dlo[i], dhi[i] = np.quantile(rr - a, 0.1), np.quantile(rr - b, 0.9)
        if f is not None:
            ff = f[m]
            dlo[i] = _crossing(lambda d: np.mean(rr < delivered(a + d, b, ff, v)[0]), float(dlo[i]), True)
            dhi[i] = _crossing(lambda d: np.mean(rr > delivered(a, b + d, ff, v)[1]), float(dhi[i]), False)
    return dlo, dhi


def tier_of(half_width, cuts):
    """0 High, 1 Moderate, 2 Low: narrower than the first cut, between the two, wider than the second."""
    return np.digitize(half_width, cuts)


def _ordered(vals):
    vals = [x for x in vals if x is not None]
    return all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))


def score_ranges(lo, hi, r, lead, valid, fold, new_place, far, hw=None):
    """Everything the gates read, for one field and one method, on held-back rows.
    lo/hi are the delivered edges (relative to the forecast), r = what happened minus the forecast,
    hw = the half-width High / Moderate / Low is cut on (the website's: the mean of the two stored reaches)."""
    hw = (hi - lo) / 2 if hw is None else hw
    ok = np.isfinite(r) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(hw)
    lo, hi, r, lead, valid, fold, new_place, far, hw = (a[ok] for a in (lo, hi, r, lead, valid, fold, new_place, far, hw))
    inside = (r >= lo) & (r <= hi)
    main = far == 1                      # what customers get: a forecast for a place the forecast trees never saw
    sea = season(valid)
    rd = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)  # noqa: E731
    cov = lambda m: float(inside[m].mean()) if m.sum() >= MIN_ROWS else None  # noqa: E731
    out = {"rows": int(main.sum()), "covers": cov(main), "width": rd((hi - lo)[main].mean()),
           "score": float(interval_score(lo[main], hi[main], r[main]).mean()), "miss": rd(np.abs(r[main]).mean()),
           "byLead": {str(int(h)): cov(main & (lead == h)) for h in LEADV},
           "bySeason": {SEASONS[s]: cov(main & (sea == s)) for s in range(4)},
           "byFold": [cov(main & (fold == k)) for k in sorted(set(fold.tolist()))],
           "knownPlaces": cov(far == 0),
           "recent": {"days": RECENT_DAYS, "covers": cov(main & (valid - lead >= (valid - lead).max() - RECENT_DAYS * 24)),
                      "runs": int(len(np.unique((valid - lead)[main & (valid - lead >= (valid - lead).max() - RECENT_DAYS * 24)])))},
           "newPlaces": {"covers": cov(main & new_place), "others": cov(main & ~new_place),
                         "byLead": {name: cov(main & new_place & (lead >= a) & (lead <= b)) for a, b, name in LEAD_BUCKETS}}}
    # High / Moderate / Low: thirds of the range width. Each block's cut points come from the other blocks.
    tier = np.zeros(len(r), dtype=np.int8)
    for k in set(fold.tolist()):
        other = main & (fold != k)
        if other.sum() < 3 * MIN_ROWS:
            other = main
        tier[fold == k] = tier_of(hw[fold == k], np.quantile(hw[other], [1 / 3, 2 / 3]))
    cuts = [round(float(x), 2) for x in np.quantile(hw[main], [1 / 3, 2 / 3])]
    miss = lambda m: float(np.abs(r[m]).mean()) if m.sum() >= MIN_ROWS else None  # noqa: E731
    by_lead = {str(int(h)): [miss(main & (lead == h) & (tier == t)) for t in range(3)] for h in LEADV}
    by_sea = {SEASONS[s]: [miss(main & (sea == s) & (tier == t)) for t in range(3)] for s in range(4)}
    out["tiers"] = {"cuts": cuts, "miss": [miss(main & (tier == t)) for t in range(3)],
                    "share": [rd((main & (tier == t)).sum() / max(1, main.sum())) for t in range(3)],
                    "byLead": by_lead, "bySeason": by_sea,
                    "outOfOrderLeads": [h for h, v in by_lead.items() if not _ordered(v)],
                    "outOfOrderSeasons": [s for s, v in by_sea.items() if not _ordered(v)],
                    "cellsTooSmall": sum(x is None for v in by_lead.values() for x in v)}
    return out


LIKE_SLACK = 0.005


def gates(rep, today=None):
    """{check: passed} for one field's report (score_ranges).
    today = {lead group: share held} for the ranges that ship now on exactly the rows the "newPlaces" check reads.
    Given for the stage 3B rows, where that check is one block set at one airport in five (about 17 runs), a slice
    on which even ranges that pass every check over the whole history can sit outside the gate. A lead group then
    also passes when it is no further from the level than today's ranges are on the same rows, plus LIKE_SLACK."""
    inband = lambda x: x is not None and GATE[0] <= x <= GATE[1]  # noqa: E731
    level = LEVEL / 100

    def new_ok(name, x):
        if inband(x) or x is None or today is None or today.get(name) is None:
            return inband(x)
        return abs(x - level) <= abs(today[name] - level) + LIKE_SLACK
    return {"everyLead": all(inband(rep["byLead"].get(str(h))) for h in LEADV),
            "tiersInOrder": not rep["tiers"]["outOfOrderLeads"] and not rep["tiers"]["outOfOrderSeasons"]
            and _ordered(rep["tiers"]["miss"]) and None not in rep["tiers"]["miss"],
            "newPlaces": all(new_ok(name, rep["newPlaces"]["byLead"].get(name)) for _, _, name in LEAD_BUCKETS),
            "recent": rep["recent"]["covers"] is not None and RECENT_GATE[0] <= rep["recent"]["covers"] <= RECENT_GATE[1]}


def day_tiers(hw, r, run_id, place, lead, valid):
    """The day's confidence as the forecast card shows it: the average range width of a day's four
    6-hourly forecasts (hours 6-24 = day 1, ... 150-168 = day 7), cut in thirds; the miss is the
    average of the same four. {cuts, miss per tier, byDay, bySeason, outOfOrder...}"""
    ok = np.isfinite(hw) & np.isfinite(r)
    day = (np.asarray(lead)[ok] - 6) // 24
    key = (run_id[ok].astype(np.int64) * 100000 + place[ok].astype(np.int64)) * 10 + day
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    full = cnt == 4
    w = (np.bincount(inv, hw[ok]) / cnt)[full]
    e = (np.bincount(inv, np.abs(r[ok])) / cnt)[full]
    d = (uniq % 10)[full]
    first = np.full(len(uniq), np.iinfo(np.int64).max)
    np.minimum.at(first, inv, np.asarray(valid, dtype=np.int64)[ok])
    sea = season(first[full])
    if len(w) < 3 * MIN_ROWS:
        return None
    cuts = np.quantile(w, [1 / 3, 2 / 3])
    tier = tier_of(w, cuts)
    miss = lambda m: float(e[m].mean()) if m.sum() >= MIN_ROWS else None  # noqa: E731
    by_day = {str(int(k) + 1): [miss((d == k) & (tier == t)) for t in range(3)] for k in range(7)}
    by_sea = {SEASONS[s]: [miss((sea == s) & (tier == t)) for t in range(3)] for s in range(4)}
    share = {str(int(k) + 1): [round(float(((d == k) & (tier == t)).sum() / max(1, (d == k).sum())), 3) for t in range(3)] for k in range(7)}
    return {"days": int(len(w)), "cuts": [round(float(x), 2) for x in cuts], "miss": [miss(tier == t) for t in range(3)],
            "byDay": by_day, "bySeason": by_sea, "shareByDay": share,
            "outOfOrderDays": [k for k, v in by_day.items() if not _ordered(v)],
            "outOfOrderSeasons": [k for k, v in by_sea.items() if not _ordered(v)]}


# ---- EMOS (the reference method) ----------------------------------------------------------

def _cdf(z):
    from scipy.special import ndtr
    return ndtr(z)


def _pdf(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def crps_normal(mu, sig, y):
    z = (y - mu) / sig
    return sig * (z * (2 * _cdf(z) - 1) + 2 * _pdf(z) - 1 / np.sqrt(np.pi))


def crps_cut_normal(mu, sig, y):
    """CRPS of a normal cut off at zero (wind can't be negative)."""
    z = (y - mu) / sig
    p = _cdf(mu / sig)
    return sig / p ** 2 * (z * p * (2 * _cdf(z) + p - 2) + 2 * _pdf(z) * p - _cdf(np.sqrt(2) * mu / sig) / np.sqrt(np.pi))


def cut_normal_quantile(mu, sig, q):
    from scipy.special import ndtri
    a = _cdf(-mu / sig)
    return mu + sig * ndtri(np.clip(a + q * (1 - a), 1e-9, 1 - 1e-9))


EMOS_IN = {"t": ["gefs_t_sd", "dis_t_sd"], "td": ["gefs_td_sd", "dis_td_sd"], "ws": ["gefs_ws_sd", "dis_ws_sd"],
           "gust": ["gefs_gust_sd", "dis_gust_sd"]}
EMOS_ROWS = 60000


def _emos_parts(v, th, X, f):
    sp = np.nan_to_num(X[:, [F[k] for k in EMOS_IN[v]]].astype(np.float64))
    f = f.astype(np.float64)
    mu = f + th[0] + (th[1] * f if v in ("ws", "gust") else 0)
    sig = np.sqrt(th[2] ** 2 + (sp ** 2) @ (th[3:] ** 2)) + 1e-3
    return mu, sig


def emos_fit(v, X, f, r, lead):
    """{lead: fitted numbers}: centre = forecast + a (+ b x forecast for wind), width^2 = c^2 + sum d_i^2 spread_i^2."""
    from scipy.optimize import minimize
    out = {}
    for h in LEADV:
        m = np.flatnonzero((lead == h) & np.isfinite(r) & np.isfinite(f))
        if len(m) > EMOS_ROWS:
            m = np.random.default_rng(1).choice(m, EMOS_ROWS, replace=False)
        Xm, fm = X[m], f[m]
        y = fm.astype(np.float64) + r[m]

        def loss(th):
            mu, sig = _emos_parts(v, th, Xm, fm)
            return float(np.mean(crps_cut_normal(mu, sig, y) if v in ("ws", "gust") else crps_normal(mu, sig, y)))
        th0 = np.array([0, 0, np.std(r[m]) if len(m) else 1.0] + [0.5] * len(EMOS_IN[v]))
        out[int(h)] = minimize(loss, th0, method="L-BFGS-B").x if len(m) >= 200 else th0
    return out


def emos_range(v, th, X, f, lead):
    """(lo, hi) relative to the forecast: the 10% and 90% points of the fitted curve."""
    from scipy.special import ndtri
    lo = np.full(len(f), np.nan, dtype=np.float32)
    hi = lo.copy()
    for h in LEADV:
        m = lead == h
        if not m.any():
            continue
        mu, sig = _emos_parts(v, th[int(h)], X[m], f[m])
        if v in ("ws", "gust"):
            a, b = cut_normal_quantile(mu, sig, 0.1), cut_normal_quantile(mu, sig, 0.9)
        else:
            a, b = mu + sig * ndtri(0.1), mu + sig * ndtri(0.9)
        lo[m], hi[m] = a - f[m], b - f[m]
    return lo, hi


# ---- the trained model, as the map job uses it ------------------------------------------

class Model:
    """The trained ranges: for each field that passed, the two sets of trees and the per-lead straightening."""

    def __init__(self, native):
        import lightgbm as lgb
        if list(native["features"]) != FEATURES:
            raise RuntimeError("the range trees were trained on different inputs than this code builds; retrain")
        self.passes = {v: bool(native["passes"].get(v)) for v in FIELDS}
        self.cuts = native["cuts"]
        self.day_cuts = native.get("dayCuts") or {}
        self.trained_through = native.get("trainedThrough")
        self.fields = {}
        for v, d in native["fields"].items():
            if self.passes.get(v):
                self.fields[v] = (lgb.Booster(model_str=d["lo"]), lgb.Booster(model_str=d["hi"]),
                                  np.array(d["dlo"], dtype=np.float32), np.array(d["dhi"], dtype=np.float32))
        # Stage 3B (ml/mix3b.py): the same trees straightened around the 3B number, for the fields whose number 3B replaces.
        b3 = native.get("b3") or {}
        self.b3_build = b3.get("buildId")
        self.b3_passes = {v: bool((b3.get("passes") or {}).get(v)) for v in FIELDS}
        self.b3 = {v: {"dlo": np.array(d["dlo"], dtype=np.float32), "dhi": np.array(d["dhi"], dtype=np.float32),
                       "cuts": d.get("cuts"), "dayCuts": d.get("dayCuts")} for v, d in (b3.get("fields") or {}).items()}

    def ranges(self, v, X, f, li, b3=False):
        """(below, above): how far under and over the forecast number the delivered range reaches (both >= 0).
        li = index of the lead in LEADS (one number or one per row). b3: the number is stage 3B's."""
        lo_b, hi_b, dlo, dhi = self.fields[v]
        if b3:
            dlo, dhi = self.b3[v]["dlo"], self.b3[v]["dhi"]
        lo = lo_b.predict(X) + dlo[li]
        hi = hi_b.predict(X) + dhi[li]
        return reaches(np.minimum(lo, hi), np.maximum(lo, hi), f, v)


# ---- the history ------------------------------------------------------------------------

def _hours(day):
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() // 3600)


def load_obs(data, n_air):
    """(first hour, T[hour, airport, (t, td, ws)]) from the airport readings the stage 1 job keeps (obs-YEAR.npz)."""
    parts = [np.load(p)["O"] for p in sorted(glob.glob(os.path.join(data, "obs-*.npz")))]
    if not parts:
        raise FileNotFoundError("no obs-YEAR.npz (airport readings) in " + data)
    O = np.concatenate(parts)
    from ml.station_identity import usable_rows
    O = O[O[:, 0] < n_air]
    inventory = os.path.join(data, "stations.json")
    if os.path.exists(inventory):
        import json
        with open(inventory) as fh:
            O = usable_rows(O, json.load(fh))
    elif n_air >= 406:
        raise FileNotFoundError("Airport observations require matching stations.json")
    h0, h1 = int(O[:, 1].min()), int(O[:, 1].max())
    T = np.full((h1 - h0 + 1, n_air, 3), np.nan, dtype=np.float32)
    T[(O[:, 1] - h0).astype(np.int64), O[:, 0].astype(np.int64)] = O[:, 2:5]
    return h0, T


def load_delivered(data, init, n_air):
    """D[run, lead, airport, (t, td, ws)]: the mix exactly as it was delivered, for the history runs that are
    also in the daily live files (live-YYYY-MM.npz, saved by ml/live.py and never learned from). NaN elsewhere."""
    D = np.full((len(init), NL, n_air, 3), np.nan, dtype=np.float32)
    ri = {int(h): i for i, h in enumerate(init)}
    li = {h: i for i, h in enumerate(LEADS)}
    for p in sorted(glob.glob(os.path.join(data, "live-*.npz"))):
        z = np.load(p)
        c = {str(k): i for i, k in enumerate(z["cols"])}
        if not all(k in c for k in ("station", "valid", "gfs_lead", "mix_t", "mix_td", "mix_ws")):
            continue
        L = z["L"]
        ini = (L[:, c["valid"]] - L[:, c["gfs_lead"]]).astype(np.int64)
        for row, h in zip(L, ini):
            r, l, s = ri.get(int(h)), li.get(int(row[c["gfs_lead"]])), int(row[c["station"]])
            if r is not None and l is not None and s < n_air:
                D[r, l, s] = row[[c["mix_t"], c["mix_td"], c["mix_ws"]]]
    return D


def load_b3(path, init, n_air, *, with_stage1=False):
    """Align the three held-out 60/40 predictions and retain the model build they validate."""
    from ml.mix3b import VERSION, NEW_EVERY
    with np.load(path) as z:
        if int(z["version"]) != VERSION or not str(z["build_id"]) or int(z["new_every"]) != NEW_EVERY:
            raise ValueError("incompatible 3B backtest")
        at = {int(h): i for i, h in enumerate(z["init"])}
        forecasts = z["b3"]
        if forecasts.shape != (len(at), NL, n_air, 3):
            raise ValueError("3B history has different runs, stations or leads")
        D = np.full((len(init), NL, n_air, 3), np.nan, dtype=np.float32)
        if with_stage1:
            reference = z["stage1"]
            if reference.shape != forecasts.shape:
                raise ValueError("incompatible 3B reference")
            baseline = np.full_like(D, np.nan)
        for i, h in enumerate(init):
            if int(h) in at:
                D[i] = forecasts[at[int(h)]]
                if with_stage1:
                    baseline[i] = reference[at[int(h)]]
        result = D, np.arange(n_air) % NEW_EVERY == 0, str(z["build_id"])
        return (*result, baseline) if with_stage1 else result


def b3_table(H, D, new, gust, lons, n_air, mode):
    """The new places with the 3B test's forecast as the number (far = 1): the rows the ranges around a 3B number are
    straightened and judged on. mode "air": temperature, dew point, wind against the airport's readings; "all": gusts
    against NOAA's analysis, with the 3B numbers among the inputs. None when the test and the GEFS runs don't overlap."""
    era = H["era"]
    run_id, lead, place, init, lon = _rows(len(era), n_air, H["init"][era], lons)
    d = D[era].reshape(-1, 3)
    keep = new[place] & np.isfinite(d[:, 0])
    if keep.sum() < 20 * MIN_ROWS:
        return None
    f = np.column_stack([d, gust[:, :, :n_air].reshape(-1)])[keep]
    X = features(side(H["B"][:, :, :n_air]).reshape(-1, len(SIDE))[keep], f, H["GE"][:, :, :n_air].reshape(-1, len(GEFS_IN))[keep],
                 lead[keep], init[keep], lon[keep], 1)
    if mode == "air":
        fc, r = f[:, :3], H["obs"][era].reshape(-1, 3)[keep] - f[:, :3]
    else:
        fc, r = f[:, 3:4], (H["Yg"][:, :, :n_air].reshape(-1)[keep] - f[:, 3])[:, None]
    return {"X": X, "f": fc, "r": r, "run": run_id[keep], "lead": lead[keep], "place": place[keep], "valid": (init + lead)[keep],
            "far": np.ones(int(keep.sum()), dtype=np.int8)}


def selected_table(H, bundle, E, gust, lons, n_air, mode):
    """Same held-out cases with the map's selected values and range sources."""
    from ml.mix3b_policy import replay
    forecast, new, _, baseline = bundle
    selected, used = replay(baseline, forecast, ~new)
    table = b3_table(H, selected, new, gust, lons, n_air, mode)
    if table is None or any(not np.array_equal(E[k], table[k]) for k in ("run", "place", "lead")):
        raise ValueError("3B selection changed the range comparison rows")
    at = H["era"][table["run"]], np.searchsorted(LEADV, table["lead"]), table["place"]
    table["use"] = used[at] if mode == "air" else np.zeros_like(table["f"], dtype=bool)
    return table


def selected_edges(table, tx, vi, lo_b, hi_b, standard, own, v, out):
    """Keep both calibrations frozen. Only the test inputs and choice of offsets change."""
    x = table["X"][tx]
    f = table["f"][tx, vi]
    use = table["use"][tx, vi]
    li = np.searchsorted(LEADV, table["lead"][tx])
    lo, hi = lo_b.predict(x), hi_b.predict(x)
    out["rawlo"][tx] = lo
    lo = lo + np.where(use, own[0][li], standard[0][li])
    hi = hi + np.where(use, own[1][li], standard[1][li])
    below, above = reaches(np.minimum(lo, hi), np.maximum(lo, hi), f, v)
    out["below"][tx], out["above"][tx] = below, above
    out["lo"][tx], out["hi"][tx] = shown(below, above, f, v)


def paired_coverage(T, o, vi, fold, E, ox, fold_x):
    """Coverage on identical (run, place, lead) rows with usable edges and truth in both tests."""
    def usable(t, edges, folds):
        r = t["r"][:, vi]
        valid = (t["far"] == 1) & (t["place"] % 5 == folds)
        valid &= np.isfinite(r) & np.isfinite(edges["lo"]) & np.isfinite(edges["hi"])
        idx = np.flatnonzero(valid)
        inside = (r[idx] >= edges["lo"][idx]) & (r[idx] <= edges["hi"][idx])
        return idx, inside

    i, old = usable(T, o, fold)
    j, new = usable(E, ox, fold_x)
    places = 1 + max(int(T["place"].max()), int(E["place"].max()))
    def key(t, rows):
        return (t["run"][rows].astype(np.int64) * places + t["place"][rows]) * (max(LEADS) + 1) + t["lead"][rows]

    _, left, right = np.intersect1d(key(T, i), key(E, j), return_indices=True)
    lead = E["lead"][j[right]]
    baseline, candidate, counts = {}, {}, {}
    for a, b, name in LEAD_BUCKETS:
        group = (lead >= a) & (lead <= b)
        counts[name] = int(group.sum())
        baseline[name] = float(old[left[group]].mean()) if counts[name] >= MIN_ROWS else None
        candidate[name] = float(new[right[group]].mean()) if counts[name] >= MIN_ROWS else None
    return baseline, candidate, counts


def b3_report(v, vi, E, o, fold, own, paired):
    """Recalibrate each changed field. Check unchanged gusts with their usual offsets."""
    kind = "own" if own else "std"
    r = E["r"][:, vi]
    hw = (o[kind]["below"] + o[kind]["above"]) / 2
    rep = score_ranges(o[kind]["lo"], o[kind]["hi"], r, E["lead"], E["valid"], fold, E["place"] % 5 == fold, E["far"], hw)
    today, candidate, counts = paired
    new = rep["newPlaces"]
    new["unpairedByLead"] = new["byLead"]
    new.update(byLead=candidate, todaySameRows=today, pairedRows=counts,
               rule=f"inside {GATE[0]} to {GATE[1]} or within {LIKE_SLACK} of the baseline distance to {LEVEL / 100}")
    checks = gates(rep, today)
    main = np.isfinite(r) & np.isfinite(o["rawlo"])
    days = day_tiers(hw[main], r[main], E["run"][main], E["place"][main], E["lead"][main], E["valid"][main])
    if days:
        checks["dayTiersInOrder"] = not days["outOfOrderDays"] and not days["outOfOrderSeasons"]
    out = {"straightenedOn": "the 3B test's own rows" if own else "the stand-in forecast's rows (as shipped)", "runs": int(len(np.unique(E["run"][main]))),
           "ranges": rep, "checks": checks, "dayTiers": days, "passes": all(checks.values())}
    if not own:
        return out, None
    dlo, dhi = offsets(o["rawlo"][main], o["rawhi"][main], r[main], E["lead"][main], E["f"][main, vi], v)
    return out, {"dlo": [round(float(x), 3) for x in dlo], "dhi": [round(float(x), 3) for x in dhi], "cuts": rep["tiers"]["cuts"],
                 "dayCuts": days["cuts"] if days else None}


def load(data, ens, lats, lons, n_air, log=print):
    """Read the stage 2 history, what happened, and the GEFS archive.
    Every stored run feeds the stand-in forecast; the runs with a GEFS file (the "era") feed the ranges."""
    from ml import gustcloud as gc
    rng = np.random.default_rng(20261213)
    P = len(lats)
    gust_truth = {}
    for p in sorted(glob.glob(os.path.join(data, "truth-*.npz"))):
        z = np.load(p)
        col = np.ascontiguousarray(z["T"][:, :, TC["gust"]])
        for i, h in enumerate(z["hours"]):
            gust_truth[int(h)] = col[i]
    h0, obsT = load_obs(data, n_air)
    init, Xm, ob, gX, gy, ginit, gplace = [], [], [], [], [], [], []
    era, B, Yg, GE = [], [], [], []
    for p in sorted(glob.glob(os.path.join(data, "s2-*.npz"))):
        z = np.load(p)
        if [str(c) for c in z["cols"]] != list(C) or [int(h) for h in z["leads"]] != LEADS:
            raise RuntimeError(f"{p}: not the stage 2 layout this code reads")
        A = z["A"]
        days = [dt.date.fromisoformat(str(d)) for d in z["days"]]
        ih = np.array([_hours(d) for d in days])
        nr = len(days)
        valid = ih[:, None] + LEADV[None, :]
        okv = (valid >= h0) & (valid < h0 + len(obsT))
        ob.append(np.where(okv[:, :, None, None], obsT[np.clip(valid - h0, 0, len(obsT) - 1)], np.nan))
        Xm.append(mix_inputs(A[:, :, :n_air], ih, lats[:n_air], lons[:n_air]))
        yg = np.full((nr, NL, P), np.nan, dtype=np.float32)
        for r in range(nr):
            for li, h in enumerate(LEADS):
                t = gust_truth.get(int(ih[r]) + h)
                if t is not None:
                    yg[r, li] = t
        keep = (rng.random(nr * NL * P) < GUST_FIT_SHARE) & np.isfinite(yg.reshape(-1))
        gX.append(gc.features(A, ih, lats, lons)[keep])
        gy.append(yg.reshape(-1)[keep])
        ginit.append(np.repeat(ih, NL * P)[keep])
        gplace.append(np.tile(np.arange(P), nr * NL)[keep].astype(np.int16))
        for r, d in enumerate(days):
            path = os.path.join(ens, f"gefs-{d:%Y%m%d}00.npz")
            if not os.path.exists(path):
                continue
            e = np.load(path)
            if "missing" in e.files:
                continue
            if not (np.allclose(e["lats"], lats, atol=1e-3) and np.allclose(e["lons"], lons, atol=1e-3)):
                raise RuntimeError(f"{path}: its places are not the stage 2 places")
            era.append(len(init) + r)
            B.append(A[r].copy())
            Yg.append(yg[r])
            GE.append(gefs_inputs(e["P"], e["cols"], e["leads"]))
        init.extend(ih.tolist())
        del A, z
        log(f"  {os.path.basename(p)}: {nr} runs, {len(era)} with GEFS spread so far")
    if not era:
        raise RuntimeError("no run of the history has a GEFS file in " + ens)
    init = np.array(init, dtype=np.int64)
    return {"init": init, "mixX": np.concatenate(Xm), "obs": np.concatenate(ob), "gX": np.concatenate(gX), "gy": np.concatenate(gy),
            "ginit": np.concatenate(ginit), "gplace": np.concatenate(gplace), "era": np.array(era), "B": np.stack(B),
            "Yg": np.stack(Yg), "GE": np.stack(GE), "D": load_delivered(data, init, n_air)}


def folds(init_h):
    """Two-week blocks in five rotating sets (set 2 is the one the mix and the gust trees hold back)."""
    return ((np.asarray(init_h) // 24) // 14) % 5


def near(init_h, k, days=GAP_DAYS):
    """Runs within `days` of any run of set k (set k's own runs included)."""
    day = np.asarray(init_h) // 24
    out = np.zeros(len(day), dtype=bool)
    for d in np.unique(day[folds(init_h) == k]):
        out |= np.abs(day - d) <= days
    return out


# ---- the stand-in forecast --------------------------------------------------------------

def _mix_predict(boosters, X):
    p = X[:, [MF["base_t"], MF["base_td"], MF["base_ws"]]] + np.column_stack([b.predict(X) for b in boosters])
    p[:, 1] = np.minimum(p[:, 1], p[:, 0])
    p[:, 2] = np.maximum(p[:, 2], 0)
    return p.astype(np.float32)


def stand_in(H, lats, lons, n_air, log=print):
    """Forecasts for the era runs from trees that never saw the run's two-week block (nor 8 days either side).
    (seen[era, lead, airport, 3], unseen[same], other[era, lead, extra place, 3], gust[era, lead, place])
    seen = the trees learned from this airport on other weeks; unseen = they never saw this airport at all."""
    import lightgbm as lgb
    from ml import gustcloud as gc
    init, era = H["init"], H["era"]
    R, P, ne = len(init), len(lats), len(era)
    fold = folds(init)
    pf = np.arange(n_air) % 5
    obs = H["obs"].reshape(-1, 3)
    run_of = np.repeat(np.arange(R), NL * n_air)
    place_of = np.tile(np.arange(n_air), R * NL)
    seen = np.full((ne, NL, n_air, 3), np.nan, dtype=np.float32)
    unseen = seen.copy()
    other = np.full((ne, NL, P - n_air, 3), np.nan, dtype=np.float32)
    gust = np.full((ne, NL, P), np.nan, dtype=np.float32)
    gp = dict(gc.PARAMS, learning_rate=0.1, seed=5)
    for k in range(5):
        te = np.flatnonzero(fold[era] == k)   # positions in the era
        if not len(te):
            continue
        out_runs = near(init, k)
        tr_rows = ~out_runs[run_of]
        Xte = H["mixX"].reshape(R, NL * n_air, -1)[era[te]].reshape(-1, len(MIX_FEATS))
        Xex = mix_inputs(H["B"][te][:, :, n_air:], init[era[te]], lats[n_air:], lons[n_air:]) if P > n_air else None
        for j in range(5):
            bs = []
            for vi, v in enumerate(AIR_FIELDS):
                base = H["mixX"][:, MF[f"base_{v}"]]
                ok = tr_rows & (pf[place_of] != j) & np.isfinite(obs[:, vi]) & np.isfinite(base)
                bs.append(lgb.train(MIX_PARAMS, lgb.Dataset(H["mixX"][ok], obs[ok, vi] - base[ok], feature_name=MIX_FEATS), MIX_ROUNDS))
            p = _mix_predict(bs, Xte).reshape(len(te), NL, n_air, 3)
            unseen[np.ix_(te, np.arange(NL), np.flatnonzero(pf == j))] = p[:, :, pf == j]
            sj = np.flatnonzero(pf == (j + 1) % 5)
            seen[np.ix_(te, np.arange(NL), sj)] = p[:, :, sj]
            if j == 0 and Xex is not None:
                other[te] = _mix_predict(bs, Xex).reshape(len(te), NL, P - n_air, 3)
        gbase = H["gX"][:, gc.F["base_gust"]]
        ok = ~out_runs[np.searchsorted(init, H["ginit"])] & (H["gplace"] % 5 != 0) & np.isfinite(gbase)
        b = lgb.train(gp, lgb.Dataset(H["gX"][ok], H["gy"][ok] - gbase[ok], feature_name=gc.FEATURES), GUST_ROUNDS)
        Xg = gc.features(H["B"][te], init[era[te]], lats, lons)
        gust[te] = np.clip(Xg[:, gc.F["base_gust"]] + b.predict(Xg), 0, 150).reshape(len(te), NL, P)
        del Xg
        log(f"  stand-in forecast, block set {k}: {len(te)} runs predicted from {int((~out_runs).sum())} others")
    return seen, unseen, other, gust


def stand_in_report(H, seen, unseen, gust, n_air):
    """Average miss of the stand-in next to NBM's on the same rows (it should look like the delivered forecast's own report)."""
    era = H["era"]
    lead = np.broadcast_to(LEADV[None, :, None], seen.shape[:3])
    out = {}
    for vi, v in enumerate(AIR_FIELDS):
        y = H["obs"][era][..., vi]
        nbm = H["B"][:, :, :n_air, C[f"nbm_{v}"]]
        out[v] = {}
        for a, b, name in LEAD_BUCKETS:
            m = (lead >= a) & (lead <= b) & np.isfinite(y) & np.isfinite(nbm) & np.isfinite(seen[..., vi]) & np.isfinite(unseen[..., vi])
            out[v][name] = {"knownPlaces": round(float(np.abs(seen[..., vi] - y)[m].mean()), 3),
                            "newPlaces": round(float(np.abs(unseen[..., vi] - y)[m].mean()), 3),
                            "nbm": round(float(np.abs(nbm - y)[m].mean()), 3), "rows": int(m.sum())}
    lead = np.broadcast_to(LEADV[None, :, None], gust.shape)
    nbm = H["B"][..., C["nbm_gust"]]
    out["gust"] = {}
    for a, b, name in LEAD_BUCKETS:
        m = (lead >= a) & (lead <= b) & np.isfinite(H["Yg"]) & np.isfinite(nbm) & np.isfinite(gust)
        out["gust"][name] = {"standIn": round(float(np.abs(gust - H["Yg"])[m].mean()), 3),
                             "nbm": round(float(np.abs(nbm - H["Yg"])[m].mean()), 3), "rows": int(m.sum())}
    return out


# ---- the range tables -------------------------------------------------------------------

def _rows(ne, n_places, init_era, lons):
    run_id = np.repeat(np.arange(ne), NL * n_places)
    lead = np.tile(np.repeat(LEADV, n_places), ne).astype(np.int16)
    place = np.tile(np.arange(n_places), ne * NL).astype(np.int16)
    return run_id, lead, place, init_era[run_id], np.asarray(lons)[place]


def air_table(H, seen, unseen, gust, lons, n_air, forecast=None):
    """The airports, twice: with the forecast that knew the airport (far = 0) and the one that never saw it (far = 1).
    What happened = the airport's own reading. forecast = D[era, lead, airport, 3] scores another forecast (the delivered one)."""
    era = H["era"]
    ne = len(era)
    run_id, lead, place, init, lon = _rows(ne, n_air, H["init"][era], lons)
    sd = side(H["B"][:, :, :n_air]).reshape(-1, len(SIDE))
    g = H["GE"][:, :, :n_air].reshape(-1, len(GEFS_IN))
    y = H["obs"][era].reshape(-1, 3)
    parts = []
    for far, fc in ((0, seen), (1, unseen)) if forecast is None else ((0, forecast),):
        f = np.column_stack([fc.reshape(-1, 3), gust[:, :, :n_air].reshape(-1)])
        parts.append({"X": features(sd, f, g, lead, init, lon, far), "f": f[:, :3], "r": y - f[:, :3], "run": run_id, "lead": lead,
                      "place": place, "valid": init + lead, "far": np.full(len(lead), far, dtype=np.int8)})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def all_table(H, seen, other, gust, lons, n_air):
    """Every place, for gusts against URMA. Temperature, dew point and wind inputs are the forecast as the place gets it."""
    ne = len(H["era"])
    P = gust.shape[2]
    run_id, lead, place, init, lon = _rows(ne, P, H["init"][H["era"]], lons)
    f = np.column_stack([np.concatenate([seen, other], axis=2).reshape(-1, 3), gust.reshape(-1)])
    far = (place >= n_air).astype(np.int8)
    X = features(side(H["B"]).reshape(-1, len(SIDE)), f, H["GE"].reshape(-1, len(GEFS_IN)), lead, init, lon, far)
    return {"X": X, "f": f[:, 3:4], "r": (H["Yg"].reshape(-1) - f[:, 3])[:, None], "run": run_id, "lead": lead, "place": place,
            "valid": init + lead, "far": np.ones(len(lead), dtype=np.int8)}  # scored as one group: every gust row is what a customer gets


def _fit_edges(X, r, rows, mode):
    import lightgbm as lgb
    p = dict(QP, min_data_in_leaf=MIN_LEAF[mode])
    return [lgb.train(dict(p, alpha=q), lgb.Dataset(X[rows], r[rows], feature_name=FEATURES), ROUNDS) for q in (0.1, 0.9)]


def cross_validate(T, fields, mode, init_era, log=print, share=1.0, emos=True, extra=None, selected=None):
    """Held-back ranges for every row of T, five times: trees fitted on three sets of two-week blocks (an 8-day
    gap around the others, and one place in five never shown), straightened on the fourth, scored on the fifth.
    Returns {field: {method: {"lo", "hi" (as a customer reads them, relative to the forecast), "below", "above" (the stored
    reaches), "rawlo", "rawhi" (before straightening)}}} and the fold of each row.
    extra: more rows laid out like T (the stage 3B rows, b3_table) that get the same trees' held-back ranges but are
    never learned from: straightened on their own fourth set ("own") and with T's straightening ("std"). Then a
    third and fourth value come back: {field: {"own": {...}, "std": {...}, "rawlo", "rawhi"}} and their folds."""
    fold_run = folds(init_era)
    fold = fold_run[T["run"]]
    rng = np.random.default_rng(7)
    sample = rng.random(len(fold)) < share
    methods = ("lgbm", "emos") if emos else ("lgbm",)
    out = {v: {m: {k: np.full(len(fold), np.nan, dtype=np.float32) for k in ("lo", "hi", "below", "above", "rawlo", "rawhi")} for m in methods} for v in fields}
    if extra is not None:
        fold_x = fold_run[extra["run"]]
        blank = lambda: np.full(len(fold_x), np.nan, dtype=np.float32)  # noqa: E731
        out_x = {v: {"own": {k: blank() for k in ("lo", "hi", "below", "above")}, "std": {k: blank() for k in ("lo", "hi", "below", "above")},
                     "rawlo": blank(), "rawhi": blank()} for v in fields}
    for k in range(5):
        cal_k = (k + 1) % 5
        te = fold == k
        if not te.any():
            continue
        nk, nc = near(init_era, k)[T["run"]], near(init_era, cal_k)[T["run"]]
        ca = (fold == cal_k) & ~nk
        tr = ~nk & ~nc & sample & (T["place"] % 5 != k)
        main_ca = ca & (T["far"] == 1)
        for vi, v in enumerate(fields):
            r, f = T["r"][:, vi], T["f"][:, vi]
            fit = tr & np.isfinite(r)
            raw = {}
            lo_b, hi_b = _fit_edges(T["X"], r, fit, mode)
            pred = ca | te
            a, b = np.full(len(r), np.nan, dtype=np.float32), np.full(len(r), np.nan, dtype=np.float32)
            a[pred], b[pred] = lo_b.predict(T["X"][pred]), hi_b.predict(T["X"][pred])
            raw["lgbm"] = (a, b)
            if emos:
                th = emos_fit(v, T["X"][fit], f[fit], r[fit], T["lead"][fit])
                a, b = np.full(len(r), np.nan, dtype=np.float32), np.full(len(r), np.nan, dtype=np.float32)
                a[pred], b[pred] = emos_range(v, th, T["X"][pred], f[pred], T["lead"][pred])
                raw["emos"] = (a, b)
            li = np.searchsorted(LEADV, T["lead"][te])
            line = []
            for m in methods:
                a, b = raw[m]
                dlo, dhi = offsets(a[main_ca], b[main_ca], r[main_ca], T["lead"][main_ca], f[main_ca], v)
                if m == "lgbm" and extra is not None:
                    tx, cx = fold_x == k, (fold_x == cal_k) & ~near(init_era, k)[extra["run"]]
                    rx, fx, lx = extra["r"][:, vi], extra["f"][:, vi], extra["lead"]
                    ax, bx = blank(), blank()
                    ax[tx | cx], bx[tx | cx] = lo_b.predict(extra["X"][tx | cx]), hi_b.predict(extra["X"][tx | cx])
                    ox = out_x[v]
                    ox["rawlo"][tx], ox["rawhi"][tx] = ax[tx], bx[tx]
                    lix = np.searchsorted(LEADV, lx[tx])
                    own = offsets(ax[cx], bx[cx], rx[cx], lx[cx], fx[cx], v)
                    if selected is not None:
                        if "selected" not in ox:
                            ox["selected"] = {key: blank() for key in ("lo", "hi", "below", "above", "rawlo")}
                        selected_edges(selected, tx, vi, lo_b, hi_b, (dlo, dhi), own, v, ox["selected"])
                    for kind, (d0, d1) in (("own", own), ("std", (dlo, dhi))):
                        lo, hi = ax[tx] + d0[lix], bx[tx] + d1[lix]
                        below, above = reaches(np.minimum(lo, hi), np.maximum(lo, hi), fx[tx], v)
                        ox[kind]["lo"][tx], ox[kind]["hi"][tx] = shown(below, above, fx[tx], v)
                        ox[kind]["below"][tx], ox[kind]["above"][tx] = below, above
                lo, hi = a[te] + dlo[li], b[te] + dhi[li]
                below, above = reaches(np.minimum(lo, hi), np.maximum(lo, hi), f[te], v)
                lo, hi = shown(below, above, f[te], v)
                o = out[v][m]
                o["lo"][te], o["hi"][te], o["below"][te], o["above"][te], o["rawlo"][te], o["rawhi"][te] = lo, hi, below, above, a[te], b[te]
                okr = np.isfinite(r[te]) & (T["far"][te] == 1)
                line.append(f"{m} holds {np.mean((r[te][okr] >= lo[okr]) & (r[te][okr] <= hi[okr])):.3f}, score {interval_score(lo[okr], hi[okr], r[te][okr]).mean():.3f}")
            log(f"  {v}, block set {k}: " + "; ".join(line))
    if extra is not None:
        return out, fold, out_x, fold_x
    return out, fold


# ---- training ---------------------------------------------------------------------------

B3_OWN = ("t", "td", "ws")       # the fields whose number stage 3B replaces: their ranges are straightened around the 3B number


def train(data, ens, stations, out_path, log=print, keep=None, b3=None):
    """Fit, test and save. out_path gets the trees; the report (public) goes next to it as *-report.json.
    keep = a folder for the held-back ranges of every row (held-air.npz, held-all.npz), to draw or re-score them;
    the stand-in forecasts are saved there too (stand-in.npz) and read back when the same runs are trained again.
    b3 = the stage 3B test's forecasts (mix3b-held.npz): the ranges are then also straightened around the 3B number
    and put through the same checks on those rows (report "b3"); a 3B number goes on the maps only with them."""
    from ml.stage2 import load_places
    lats, lons = load_places(stations)
    n_air = len(stations)
    H = load(data, ens, lats, lons, n_air, log)
    era, init = H["era"], H["init"]
    init_era = init[era]
    first, last = (dt.datetime.fromtimestamp(int(h) * 3600, dt.timezone.utc).date() for h in (init_era.min(), init_era.max()))
    log(f"{len(init)} runs in the history; {len(era)} with GEFS spread ({first} to {last})")
    cache = os.path.join(keep, "stand-in.npz") if keep else None
    if cache and os.path.exists(cache) and np.array_equal(np.load(cache)["init"], init):
        log("stand-in forecasts read from " + cache)
        z = np.load(cache)
        seen, unseen, other, gust = (z[k] for k in ("seen", "unseen", "other", "gust"))
    else:
        seen, unseen, other, gust = stand_in(H, lats, lons, n_air, log)
        if cache:
            os.makedirs(keep, exist_ok=True)
            np.savez(cache, init=init, seen=seen, unseen=unseen, other=other, gust=gust)
    standin = stand_in_report(H, seen, unseen, gust, n_air)
    for v, d in standin.items():
        log(f"stand-in {v}: " + "; ".join(f"{n} {'/'.join(str(x) for k, x in r.items() if k != 'rows')}" for n, r in d.items()))
    report, native = {}, {"features": FEATURES, "fields": {}, "passes": {}, "cuts": {}, "dayCuts": {}, "trainedThrough": last.isoformat()}
    spot = None
    D3 = load_b3(b3, init, n_air, with_stage1=True) if b3 and os.path.exists(b3) else None
    b3_rep, b3_fields = {}, {}
    for mode, fields in (("air", AIR_FIELDS), ("all", ["gust"])):
        T = air_table(H, seen, unseen, gust, lons, n_air) if mode == "air" else all_table(H, seen, other, gust, lons, n_air)
        log(f"{mode}: {len(T['lead']):,} rows")
        E = b3_table(H, D3[0], D3[1], gust, lons, n_air, mode) if D3 else None
        selected = selected_table(H, D3, E, gust, lons, n_air, mode) if E is not None else None
        got = cross_validate(T, fields, mode, init_era, log, share=1.0 if mode == "air" else GUST_SHARE, extra=E, selected=selected)
        cv, fold = got[:2]
        if E is not None:
            for vi, v in enumerate(fields):
                own = v in B3_OWN
                paired = paired_coverage(T, cv[v]["lgbm"], vi, fold, E, got[2][v]["own" if own else "std"], got[3])
                b3_rep[v], keepers = b3_report(v, vi, E, got[2][v], got[3], own, paired)
                edges = got[2][v]["selected"]
                matched = paired_coverage(T, cv[v]["lgbm"], vi, fold, selected, edges, got[3])
                # Score without fitting new offsets on the mixed population.
                actual, _ = b3_report(v, vi, selected, {"std": edges, "rawlo": edges["rawlo"]}, got[3], False, matched)
                actual["straightenedOn"] = "per cell using the selected forecast's calibration"
                b3_rep[v]["selected"] = actual
                b3_rep[v]["passes"] = b3_rep[v]["passes"] and actual["passes"]
                log(f"3B selected {v}: coverage {actual['ranges']['covers']}, checks {actual['checks']}")
                if keepers:
                    b3_fields[v] = keepers
                rr = b3_rep[v]["ranges"]
                log(f"3B rows, {v} ({b3_rep[v]['straightenedOn']}): holds {rr['covers']} over {rr['rows']:,} rows, width {rr['width']}; checks {b3_rep[v]['checks']}")
                log(f"  places the range trees never saw, by lead group: {rr['newPlaces']['byLead']}; today's ranges on the same rows: {rr['newPlaces']['todaySameRows']}")
            if keep:
                os.makedirs(keep, exist_ok=True)
                np.savez_compressed(os.path.join(keep, f"held-b3-{mode}.npz"), init=init_era[E["run"]], fields=np.array(fields), fold=got[3],
                                    **{k: E[k] for k in ("lead", "place", "r", "f")},
                                    **{f"{v}_{kind}_{e}": got[2][v][kind][e] for v in fields for kind in ("own", "std") for e in ("lo", "hi", "below", "above")})
        newp = T["place"] % 5 == fold   # in each block set, the places its range trees never saw
        if mode == "all":
            newp &= True
        for vi, v in enumerate(fields):
            r = T["r"][:, vi]
            reps = {m: score_ranges(o["lo"], o["hi"], r, T["lead"], T["valid"], fold, newp, T["far"], (o["below"] + o["above"]) / 2) for m, o in cv[v].items()}
            winner = min(reps, key=lambda m: reps[m]["score"])
            checks = gates(reps["lgbm"])
            main = (T["far"] == 1) & np.isfinite(r) & np.isfinite(cv[v]["lgbm"]["rawlo"])
            dlo, dhi = offsets(cv[v]["lgbm"]["rawlo"][main], cv[v]["lgbm"]["rawhi"][main], r[main], T["lead"][main], T["f"][main, vi], v)
            hw = (cv[v]["lgbm"]["below"] + cv[v]["lgbm"]["above"]) / 2
            days = day_tiers(hw[main], r[main], T["run"][main], T["place"][main], T["lead"][main], T["valid"][main])
            if days:
                checks["dayTiersInOrder"] = not days["outOfOrderDays"] and not days["outOfOrderSeasons"]
            ok = all(checks.values()) and winner == "lgbm"
            log(f"{v}: LightGBM holds {reps['lgbm']['covers']} (score {reps['lgbm']['score']}), EMOS {reps['emos']['covers']} ({reps['emos']['score']}); "
                f"winner {winner}; checks {checks}; ships {ok}")
            fit = np.isfinite(r) if mode == "air" else np.isfinite(r) & (np.random.default_rng(11).random(len(r)) < GUST_SHARE)
            lo_b, hi_b = _fit_edges(T["X"], r, fit, mode)
            report[v] = {"unit": UNITS[v], "against": "airport readings" if mode == "air" else "NOAA URMA analysis",
                         "runs": int(len(np.unique(T["run"][np.isfinite(r)]))), "lgbm": reps["lgbm"], "emos": reps["emos"], "winner": winner,
                         "checks": checks, "dayTiers": days, "passes": ok}
            native["fields"][v] = {"lo": lo_b.model_to_string(), "hi": hi_b.model_to_string(), "dlo": [round(float(x), 3) for x in dlo],
                                   "dhi": [round(float(x), 3) for x in dhi]}
            native["passes"][v] = ok
            native["cuts"][v] = reps["lgbm"]["tiers"]["cuts"]
            if days:
                native["dayCuts"][v] = days["cuts"]
        if mode == "air":
            spot = spot_check(H, T, cv, fold, gust, lons, n_air, init_era, log)
        if keep:
            os.makedirs(keep, exist_ok=True)
            np.savez_compressed(os.path.join(keep, f"held-{mode}.npz"), init=init_era[T["run"]], fields=np.array(fields), fold=fold,
                                **{k: T[k] for k in ("lead", "place", "far", "r", "f")},
                                **{f"{v}_{m}_{e}": o[e] for v in fields for m, o in cv[v].items() for e in ("lo", "hi", "below", "above")})
        del T, cv
    if b3_rep:
        # The runtime needs both the regular range trees and the candidate-specific offsets.
        gust_ok = native["passes"].get("gust", False) and b3_rep.get("gust", {}).get("passes", False)
        native["b3"] = {"buildId": D3[2], "fields": b3_fields,
                        "passes": {v: bool(gust_ok and native["passes"].get(v) and v in b3_fields and b3_rep[v]["passes"])
                                   for v in B3_OWN}}
        log(f"ranges around the 3B number: {native['b3']['passes']}")
    model = {"version": 1, "kind": "80% ranges and High / Moderate / Low confidence for the AtmosDays AI forecast (LightGBM quantile regression; EMOS as the reference)",
             "trained": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "from": first.isoformat(), "trainedThrough": last.isoformat(),
             "runs": int(len(era)), "level": LEVEL, "gate": list(GATE), "recentGate": list(RECENT_GATE), "gapDays": GAP_DAYS, "features": FEATURES, "credit": ECMWF_CREDIT,
             "standIn": standin, "delivered": spot, "report": report,
             **({"b3": {"what": "The same range trees around the stage 3B number, on the 3B test's forecasts at the airports no trees ever saw "
                                "(ml/mix3b.py): held back the same way, straightened on those rows for the fields whose number 3B replaces. "
                                "On these rows the check on places the range trees never saw is one block set at one airport in five, so each lead group "
                                "is held against today's ranges on the same rows (newPlaces.todaySameRows and newPlaces.rule).",
                        "buildId": D3[2], "report": b3_rep, "passes": native["b3"]["passes"]}} if b3_rep else {}),
             "counted": "A range holds a reading when the reading lies between the two whole numbers the forecast card prints (edges included).",
             "limits": ["The history holds the 00Z run of every third day; 12Z runs are not in it.",
                        "Only the 6-hourly forecasts are scored. A day's high and low on the forecast card fall between them, so their ranges are not scored here.",
                        "Seasons are judged on the dates in 'from' to 'trainedThrough'; a season seen once counts once.",
                        "Temperature, dew point and wind are judged at airports only (no thermometers of our own elsewhere)."]}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(os.path.splitext(out_path)[0] + "-report.json", "w") as fh:
        json.dump(model, fh, indent=1)
    with open(out_path, "w") as fh:
        json.dump(native, fh)
    log(f"saved {out_path}; ships: {native['passes']}")
    return model


def spot_check(H, T, cv, fold, gust, lons, n_air, init_era, log=print):
    """The held-back ranges placed around the forecast exactly as it was delivered (the daily live files), for the
    history runs that have one. A small sample; it shows whether ranges learned on the stand-in fit the real forecast.
    The edges are the stand-in's own held-back edges moved onto the delivered number."""
    D = H["D"][H["era"]]
    runs = np.flatnonzero(np.isfinite(D).any(axis=(1, 2, 3)))
    if not len(runs):
        return None
    out = {"runs": [dt.datetime.fromtimestamp(int(init_era[i]) * 3600, dt.timezone.utc).date().isoformat() for i in runs]}
    known = (T["far"] == 0) & np.isin(T["run"], runs)
    d = D[T["run"][known], np.searchsorted(LEADV, T["lead"][known]), T["place"][known]]
    for vi, v in enumerate(AIR_FIELDS):
        y = T["r"][known, vi] + T["f"][known, vi]
        below, above = cv[v]["lgbm"]["below"][known], cv[v]["lgbm"]["above"][known]
        ok = np.isfinite(y) & np.isfinite(d[:, vi]) & np.isfinite(below)
        rd = y[ok] - d[ok, vi]
        rs = T["r"][known, vi][ok]
        dlo, dhi = shown(below[ok], above[ok], d[ok, vi], v)                 # the same reaches around the delivered number
        lo, hi = shown(below[ok], above[ok], T["f"][known, vi][ok], v)
        out[v] = {"rows": int(ok.sum()), "deliveredCovers": round(float(((rd >= dlo) & (rd <= dhi)).mean()), 4),
                  "standInCovers": round(float(((rs >= lo) & (rs <= hi)).mean()), 4),
                  "deliveredMiss": round(float(np.abs(rd).mean()), 3), "standInMiss": round(float(np.abs(rs).mean()), 3)}
        log(f"as delivered, {v}: {out[v]}")
    return out
