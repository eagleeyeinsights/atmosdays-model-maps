"""AtmosDays AI stage 3B: a mix whose trust follows each model's recent record and the weather.

The stage 1 mix (ml/mix.py) reads four forecasts plus the hour, the date and the map position. It
cannot see which model has been right lately, what kind of weather is coming, or two models we already
collect. Measured on the stage 2 history (ml/stage2.py) at the 406 airports, forward in time through
2026, that left a gain on the table at places the trees never saw. This file is the mix with:

  - each model's recent record at the place: over the 00Z runs of the last 30 days (every third day,
    their first 48 hours), how far off it ran and which way, day and night apart, measured against
    NOAA's hourly surface analysis (URMA), which exists at every spot on the map. The same record
    averaged over the airports goes in too;
  - the weather itself, from the same run: cloud, rain, gusts, pressure change, the 24-hour
    temperature change and how far the five models disagree;
  - ECMWF's main model (IFS) and NOAA's HRRR as two more voices;
  - and without the map position and the calendar date, which let the stage 1 trees memorise their
    airports and particular spells of weather.

Each field combines two independently fitted residual forecasts, weighted 60% with the corrected
GFS and 40% without it. Each starts from its own GFS, AIFS and NBM average and keeps the recent
errors of that average. Neither the corrected GFS nor its record enters the second model.
The test is forward in time: the newest ten months are cut
into two-month windows, and every forecast scored in a window comes from trees that only saw runs
started at least 8 days before that window. One airport in five is never shown to any trees ("new
places"; the GFS correction used in the test never saw them either, nor anything after the test
began). The stage 1 recipe is refitted the same way on the same rows and is the yardstick. A field
replaces the stage 1 number only if it passes every gate in `gates`.

The record on the map is kept by ml/record.py; the map job is ml/mix3b_grid.py.
Uses ECMWF AIFS and IFS open data: the AtmosDays AI credit line covers both.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import warnings
import uuid

import numpy as np

from ml.data import LEADS

VARS = ["t", "td", "ws"]
TARGETS = {"t": "t_f", "td": "td_f", "ws": "ws_mph"}
SRCS = ["gfs", "aifs", "nbm", "ifs", "hrrr"]            # the five forecasts ml/stage2.py reads
VOICES = ["gfs", "ai", "aifs", "nbm", "ifs", "hrrr"]    # ai: the place-learning correction of the GFS
BASE_OF = ["ai", "aifs", "nbm"]                         # the trees predict measured minus the average of these
LEADV = np.array(LEADS)
NL = len(LEADS)
ECMWF_CREDIT = "Contains ECMWF AIFS and IFS data, © ECMWF, CC BY 4.0 (changed: blended with NOAA forecasts)."

# The record: which earlier runs, which of their hours, and what is kept.
REC_DAYS = 30                                           # look back this many days from the run
REC_EVERY = 3                                           # at the 00Z runs 3, 6, ... days back (the history has every third day)
REC_LEADS = [h for h in LEADS if h <= 48]               # their first 48 hours: all measured before the new run starts
REC_SRCS = VOICES + ["base"]
DAY_HOURS = (7, 19)                                     # by the sun: daytime from 7 to 19, night otherwise
STATS = ["night_sum", "night_n", "day_sum", "day_n", "abs_sum"]

WX = ["tcc_mean", "p6_mean", "gust_mean", "mslp_mean", "nbm_pop6", "dis_t_sd", "dis_td_sd", "dis_ws_sd", "dep",
      "dT24", "dTd24", "dP6", "dP24", "dW6"]


def names(voices=VOICES):
    """(PLAIN, REC, NAT) input names for a set of voices."""
    plain = ["lead", "solar_hour"] + [f"{s}_{v}" for s in voices for v in VARS] + [f"base_{v}" for v in VARS] + ["n_src"]
    rec = ([f"rb_{s}_{v}" for v in VARS for s in list(voices) + ["base"]] + [f"rm_{s}_{v}" for v in VARS for s in voices] + ["rn"])
    return plain, rec, ["nat_" + k for k in rec if k != "rn"]


PLAIN, REC, NAT = names()
FEATURES = PLAIN + WX + REC + NAT
RAW_SRCS = SRCS + ["base"]
RAW_PLAIN, RAW_REC, RAW_NAT = names(SRCS)
RAW_FEATURES = RAW_PLAIN + WX + RAW_REC + RAW_NAT
WEIGHTS = {"corrected": 0.6, "raw": 0.4}
VERSION = 2
F = {k: i for i, k in enumerate(FEATURES)}
# The stage 1 recipe (ml/mix.py FEATURES), for the side-by-side test on the same rows.
STAGE1 = (["lead", "solar_hour", "doy_sin", "doy_cos", "lat", "lon"] + [f"{s}_{v}" for s in ("gfs", "ai", "aifs", "nbm") for v in VARS]
          + [f"base_{v}" for v in VARS] + ["n_src"])


# ---- inputs from the run itself -----------------------------------------------------------

def is_day(solar_hour):
    return (solar_hour >= DAY_HOURS[0]) & (solar_hour < DAY_HOURS[1])


def _mean(parts):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(parts, -1), -1)


def inputs(A, init_h, lons, ai=None, lats=None, leads=LEADS):
    """Every input that comes from the run itself, each [run, lead, place] float32.

    A: [run, lead, place, ml.stage2.COLS], all 28 leads. ai: {"t", "td", "ws"}: the corrected GFS in
    the same shape (NaN where there is none). The history and the map job both come through here,
    so the trees are fed on the map exactly what they learned from. `lats` adds the stage 1 recipe's
    date and map-position inputs (only the side-by-side test needs them). With fewer `leads` (the
    record job reads the first 48 hours only) the 6- and 24-hour changes are left out.
    """
    from ml.stage2 import C
    A = np.asarray(A)
    R, nl, P = A.shape[:3]
    leadv = np.array(leads)
    if nl != len(leadv):
        raise ValueError(f"the run carries {nl} leads, not the {len(leadv)} named")
    whole = list(leads) == list(LEADS)
    shape = (R, nl, P)
    init_h = np.asarray(init_h, dtype=np.int64)
    lons = np.asarray(lons, dtype=np.float32)
    valid = init_h[:, None] + leadv[None, :]
    f = {"lead": np.broadcast_to(leadv[None, :, None].astype(np.float32), shape),
         "solar_hour": (((valid % 24)[:, :, None]).astype(np.float32) + lons[None, None, :] / 15) % 24}
    for s in SRCS:
        for v in VARS:
            f[f"{s}_{v}"] = A[..., C[f"{s}_{v}"]]
    base_of = BASE_OF if ai is not None else [s if s != "ai" else "gfs" for s in BASE_OF]
    for v in VARS:
        if ai is not None:
            f[f"ai_{v}"] = np.asarray(ai[v], dtype=np.float32)
        f[f"base_{v}"] = _mean([f[f"{s}_{v}"] for s in base_of])
    f["n_src"] = np.isfinite(np.stack([f[f"{s}_t"] for s in base_of], -1)).sum(-1).astype(np.float32)
    # the weather itself
    for v in ("tcc", "p6", "gust", "mslp"):
        f[f"{v}_mean"] = _mean([A[..., C[f"{s}_{v}"]] for s in SRCS])
    f["nbm_pop6"] = A[..., C["nbm_pop6"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for v in VARS:
            five = np.stack([f[f"{s}_{v}"] for s in SRCS], -1)
            f[f"dis_{v}_sd"] = np.where(np.isfinite(five).sum(-1) > 1, np.nanstd(five, -1), np.nan).astype(np.float32)
    f["dep"] = f["base_t"] - f["base_td"]

    def change(x, steps):
        out = np.full(shape, np.nan, dtype=np.float32)
        out[:, steps:] = x[:, steps:] - x[:, :-steps]
        return out

    if whole:
        f["dT24"], f["dTd24"] = change(f["base_t"], 4), change(f["base_td"], 4)
        f["dP6"], f["dP24"] = change(f["mslp_mean"], 1), change(f["mslp_mean"], 4)
        f["dW6"] = change(f["base_ws"], 1)
    if lats is not None:
        doy = ((valid * 3600).astype("datetime64[s]").astype("datetime64[D]")
               - (valid * 3600).astype("datetime64[s]").astype("datetime64[Y]")).astype(np.int64) + 1
        f["doy_sin"] = np.broadcast_to(np.sin(2 * np.pi * doy / 365.25)[:, :, None].astype(np.float32), shape)
        f["doy_cos"] = np.broadcast_to(np.cos(2 * np.pi * doy / 365.25)[:, :, None].astype(np.float32), shape)
        f["lat"] = np.broadcast_to(np.asarray(lats, dtype=np.float32)[None, None, :], shape)
        f["lon"] = np.broadcast_to(lons[None, None, :], shape)
    return f


def without(A, ai, name):  # ai may be None (no corrected GFS in use)
    """The run with one voice taken away, for `inputs`: (A, ai) copies. "ai" takes the GFS with it
    (the correction is made from it); "gfs" likewise."""
    from ml.stage2 import C, VALS
    A = np.array(A, dtype=np.float32)
    ai = None if ai is None else {v: np.array(ai[v], dtype=np.float32) for v in VARS}
    src = "gfs" if name in ("ai", "gfs") else name
    for v in VALS:
        A[..., C[f"{src}_{v}"]] = np.nan
    if src == "nbm":
        A[..., C["nbm_pop6"]] = np.nan
    if src == "gfs" and ai is not None:
        for v in VARS:
            ai[v][:] = np.nan
    return A, ai


# ---- the record ---------------------------------------------------------------------------

def run_stats(f, truth, srcs=REC_SRCS):
    """One run's part of the record: S[run, place, REC_SRCS, VARS, STATS] float32.

    f: `inputs` of the run(s), whose leads start with REC_LEADS; truth: [run, lead, place, (t, td, ws)]
    for at least those hours (NaN where nothing was measured). Sums, so that any set of runs adds up
    to its record.
    """
    n = len(REC_LEADS)
    day = is_day(f["solar_hour"][:, :n])
    R, _, P = day.shape
    S = np.zeros((R, P, len(srcs), len(VARS), len(STATS)), dtype=np.float32)
    for vi, v in enumerate(VARS):
        for si, s in enumerate(srcs):
            e = f[f"{s}_{v}"][:, :n] - truth[:, :n, :, vi]
            ok = np.isfinite(e)
            e0 = np.where(ok, e, 0).astype(np.float32)
            S[:, :, si, vi, 0] = np.where(day, 0, e0).sum(1)
            S[:, :, si, vi, 1] = (ok & ~day).sum(1)
            S[:, :, si, vi, 2] = np.where(day, e0, 0).sum(1)
            S[:, :, si, vi, 3] = (ok & day).sum(1)
            S[:, :, si, vi, 4] = np.abs(e0).sum(1)
    return S


def window(init_h, r_init):
    """Which runs (indexes into init_h) make up the record of a run starting at r_init."""
    init_h = np.asarray(init_h, dtype=np.int64)
    back = r_init - init_h
    return np.flatnonzero((back >= REC_EVERY * 24) & (back <= REC_DAYS * 24) & (back % (REC_EVERY * 24) == 0))


def diary_record(S, init_h):
    """For every run of the history, the summed stats of its record window: same shape as S."""
    out = np.zeros_like(S)
    for r, h in enumerate(np.asarray(init_h, dtype=np.int64)):
        q = window(init_h, h)
        if len(q):
            out[r] = S[q].sum(0)
    return out


def record_values(W, srcs=REC_SRCS):
    """Summed stats [..., REC_SRCS, VARS, STATS] -> (bias [..., src, var, night/day], miss [..., src, var], count [...]).
    The count is of NOAA NBM temperature hours, the forecast that is nearly always there."""
    with np.errstate(invalid="ignore", divide="ignore"):
        night = np.where(W[..., 1] > 0, W[..., 0] / W[..., 1], np.nan)
        day = np.where(W[..., 3] > 0, W[..., 2] / W[..., 3], np.nan)
        n = W[..., 1] + W[..., 3]
        miss = np.where(n > 0, W[..., 4] / n, np.nan)
    return np.stack([night, day], -1).astype(np.float32), miss.astype(np.float32), n[..., list(srcs).index("nbm"), VARS.index("t")].astype(np.float32)


def record_inputs(values, solar_hour, prefix="", srcs=REC_SRCS):
    """REC inputs [run, lead, place] from `record_values` of the window sums ([run, place, ...]): each row
    gets the bias of its own half of the day. With a prefix ("nat_") and values of sums pooled over the
    airports ([run, ...]) the same for the country-wide record (one value for every place)."""
    day = is_day(solar_hour)
    shape = day.shape
    bias, miss, n = values
    if bias.ndim == 4:                                # country-wide: one value per run
        bias, miss = bias[:, None], miss[:, None]
    f = {}
    for vi, v in enumerate(VARS):
        for si, s in enumerate(srcs):
            b = bias[:, :, si, vi]                    # [run, place or 1, night/day]
            f[f"{prefix}rb_{s}_{v}"] = np.where(day, b[:, None, :, 1], b[:, None, :, 0])
            if s != "base":
                f[f"{prefix}rm_{s}_{v}"] = np.broadcast_to(miss[:, None, :, si, vi], shape)
    if not prefix:
        f["rn"] = np.broadcast_to(n[:, None, :], shape)
    return f


def table(f, names):
    """[rows, names] float32 from named [run, lead, place] inputs (rows run by run, lead by lead, place by place)."""
    n = int(np.prod(next(iter(f.values())).shape))
    X = np.empty((n, len(names)), dtype=np.float32)
    for j, k in enumerate(names):
        X[:, j] = np.asarray(f[k], dtype=np.float32).reshape(-1)
    return X


def finish(base, corr):
    """Mixed values: the average plus the trees' correction; dew point never above temperature, wind never below 0.
    base, corr: {"t", "td", "ws"} arrays. A field with no correction keeps NaN."""
    out = {v: base[v] + corr[v] for v in corr}
    if "td" in out and "t" in out:
        out["td"] = np.minimum(out["td"], out["t"])
    if "ws" in out:
        out["ws"] = np.maximum(out["ws"], 0)
    return out


# ---- the corrected GFS (the "ai" voice) ----------------------------------------------------

def corrected_gfs(boosters, A, init_h, lats, lons, zs, leads=LEADS):
    """{"t", "td", "ws"} [run, lead, place]: the place-learning correction (ml/train.py trees, LightGBM's
    own format) of the run's GFS. zs: the GFS terrain height at each place (m). NaN where the GFS is missing."""
    from ml.data import FEATURES as LOCAL, SOURCES
    from ml.stage2 import C
    R, nl, P = A.shape[:3]
    leadv = np.array(leads)
    shape = (R, nl, P)
    init_h = np.asarray(init_h, dtype=np.int64)
    valid = init_h[:, None] + leadv[None, :]
    when = (valid * 3600).astype("datetime64[s]")
    doy = (when.astype("datetime64[D]") - when.astype("datetime64[Y]")).astype(np.int64) + 1
    lons = np.asarray(lons, dtype=np.float64)
    cols = {"src": np.full(shape, float(SOURCES["gfs"])), "lead": np.broadcast_to(leadv[None, :, None].astype(np.float64), shape),
            "solar_hour": ((valid % 24)[:, :, None] + lons[None, None, :] / 15) % 24,
            "doy_sin": np.broadcast_to(np.sin(2 * np.pi * doy / 365.25)[:, :, None], shape),
            "doy_cos": np.broadcast_to(np.cos(2 * np.pi * doy / 365.25)[:, :, None], shape),
            "lat": np.broadcast_to(np.asarray(lats, dtype=np.float64)[None, None, :], shape), "lon": np.broadcast_to(lons[None, None, :], shape),
            "zs_m": np.broadcast_to(np.asarray(zs, dtype=np.float64)[None, None, :], shape),
            "t_f": A[..., C["gfs_t"]], "td_f": A[..., C["gfs_td"]], "ws_mph": A[..., C["gfs_ws"]]}
    X = np.column_stack([np.asarray(cols[k], dtype=np.float64).reshape(-1) for k in LOCAL])
    ok = np.isfinite(X[:, LOCAL.index("t_f")])
    out = {v: np.full(R * nl * P, np.nan, dtype=np.float32) for v in VARS}
    if ok.any():
        for v, name in TARGETS.items():
            out[v][ok] = X[ok, LOCAL.index(name)] + boosters[name].predict(X[ok])
        out["td"] = np.minimum(out["td"], out["t"])
        out["ws"] = np.maximum(out["ws"], 0)
    return {v: out[v].reshape(shape) for v in VARS}


# ---- training, the forward-in-time test and the gates --------------------------------------

PARAMS = {"objective": "l1", "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 300, "feature_fraction": 0.85,
          "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 4, "seed": 5}
ROUNDS = 250
GAP_DAYS = 8                 # trees for a test window only see runs started this long before it
NEW_EVERY = 5                # airports with index % 5 == 0 are never shown to any trees: the "new places"
WINDOWS = 5                  # the newest five two-month blocks are the test
NEWEST_DAYS = 42             # ... and once more the newest six weeks, held out of all training
MIN_GAIN = 2.0               # % less miss than stage 1 at new places, with the whole 90% range above zero
MODEL_CHANGED = dt.date(2026, 5, 6)   # the first run day after NOAA's NBM v5.0 (5 May 2026): the gain must hold since
COPIES = (("aifs", 0.12), ("nbm", 0.12), ("ai", 0.12), ("ifs", 0.12), ("hrrr", 0.12), ("norec", 0.10))  # share of runs copied with this taken away
STAGE1_COPIES = ("aifs", "nbm", "ai")
LEAD_GROUPS = [(6, 24, "day 1"), (30, 48, "day 2"), (54, 72, "day 3"), (78, 120, "days 4-5"), (126, 168, "days 6-7")]
BOOT = 500
# The website's own tuning at a saved place (contractor-app/worker/aiforecast.js: tuneAmount, LOOK_DAYS), for the
# "no double correction" gate.
SITE_TUNE_K, SITE_MAX_TUNE_F, SITE_LOOK_DAYS = 14, 4, 30


def combine(corrected, raw):
    """Average completed forecasts, never corrections relative to different baselines."""
    return (WEIGHTS["corrected"] * corrected.astype(np.float64) + WEIGHTS["raw"] * raw).astype(np.float32)


def _hours(day):
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() // 3600)


def _date(h):
    return dt.datetime.fromtimestamp(int(h) * 3600, dt.timezone.utc).date()


def load_history(data, n_air, log=print):
    """The stage 2 history at the airports with what was measured:
    {"A" [run, lead, airport, COLS], "init" hours, "obs" and "urma" [run, lead, airport, (t, td, ws)] (airport readings;
    NOAA's analysis), "zs" GFS terrain per airport, "in_mix" (the run is also a stage 1 mix day: the corrected GFS
    never trained on those), "complete" (the run has ECMWF's two models)}."""
    import glob
    from ml import mix
    from ml.confidence import load_obs
    from ml.stage2 import C, COLS, TC
    parts, init = [], []
    for p in sorted(glob.glob(os.path.join(data, "s2-*.npz"))):
        with np.load(p) as z:
            if [str(c) for c in z["cols"]] != COLS or [int(h) for h in z["leads"]] != list(LEADS):
                raise SystemExit(f"{p} was collected for other columns or hours than this code reads")
            parts.append(z["A"][:, :, :n_air].copy())
            init += [_hours(dt.date.fromisoformat(str(d))) for d in z["days"]]
    if not parts:
        raise SystemExit("no stage 2 history (s2-*.npz) in " + data)
    A, init = np.concatenate(parts), np.array(init, dtype=np.int64)
    order = np.argsort(init)
    A, init = A[order], init[order]
    R = len(init)
    valid = init[:, None] + LEADV[None, :]
    h0, T = load_obs(data, n_air)
    inside = (valid >= h0) & (valid < h0 + len(T))
    obs = np.where(inside[:, :, None, None], T[np.clip(valid - h0, 0, len(T) - 1)], np.nan).astype(np.float32)
    del T
    row = {}
    for p in sorted(glob.glob(os.path.join(data, "truth-*.npz"))):
        with np.load(p) as z:
            Tm = z["T"][:, :n_air][:, :, [TC["t"], TC["td"], TC["ws"]]]
            for i, hh in enumerate(z["hours"]):
                row[int(hh)] = Tm[i]
    urma = np.full((R, NL, n_air, 3), np.nan, dtype=np.float32)
    for r in range(R):
        for li in range(NL):
            t = row.get(int(valid[r, li]))
            if t is not None:
                urma[r, li] = t
    rows = mix.load_rows(data)
    st, zcol = rows[:, mix.C["station"]].astype(int), rows[:, mix.C["gfs_zs"]]
    zs = np.full(n_air, np.nan)
    ok = np.isfinite(zcol) & (st < n_air)
    for s_ in np.unique(st[ok]):
        zs[s_] = np.median(zcol[ok & (st == s_)])
    mix_days = set(np.unique(rows[:, mix.C["init"]]).astype(np.int64).tolist())
    in_mix = np.array([int(h) in mix_days for h in init])
    have = lambda s_: np.isfinite(A[..., C[f"{s_}_t"]]).mean(axis=(1, 2))  # noqa: E731
    complete = (have("ifs") > 0.5) & (have("aifs") > 0.5) & (have("nbm") > 0.5)
    log(f"3B: {R} runs {_date(init[0])} to {_date(init[-1])}, {int(in_mix.sum())} also stage 1 mix days, {int((~complete).sum())} incomplete "
        f"({', '.join(_date(h).isoformat() for h in init[~complete][-4:])}); terrain known for {int(np.isfinite(zs).sum())} of {n_air} airports")
    return {"A": A, "init": init, "obs": obs, "urma": urma, "zs": zs, "in_mix": in_mix, "complete": complete}


def test_windows(init, complete):
    """[(first hour, end hour, label)]: the newest WINDOWS two-month blocks (Jan-Feb, Mar-Apr, ...) that hold a complete run."""
    last = _date(np.asarray(init)[np.asarray(complete)].max())
    y, m = last.year, last.month - (last.month - 1) % 2
    out = []
    for _ in range(WINDOWS):
        a = dt.date(y, m, 1)
        b = dt.date(y + (m + 1) // 12, (m + 1) % 12 + 1, 1)
        out.append((_hours(a), _hours(b), f"{a:%Y-%m}"))
        y, m = (y, m - 2) if m > 2 else (y - 1, 11)
    return out[::-1]


def honest_correction(data, cutoff_h, log=print, rounds=None):
    """The place-learning GFS correction (ml/train.py's recipe and settings) refitted without the new places and
    without anything valid from `cutoff_h` on: what the correction knows at a customer's spot, for the test.
    {target: Booster}. The number of trees is ml/train.py's cap, which its own tuning reaches for all three fields."""
    import lightgbm as lgb
    from ml import train as T
    from ml.data import FEATURES as LOCAL
    from ml.data import TARGETS as LOCAL_TARGETS
    X, Y, M = T.load(data)
    keep = (M[:, 0] % NEW_EVERY != 0) & (M[:, 1] < cutoff_h)
    X, Y = X[keep], Y[keep]
    log(f"3B: GFS correction for the test: {len(X):,} rows, nothing valid from {_date(cutoff_h)} on, no new places")
    out = {}
    for j, name in enumerate(LOCAL_TARGETS):
        fc = X[:, T.F[name]]
        ok = np.isfinite(Y[:, j]) & np.isfinite(fc)
        out[name] = lgb.train(dict(T.PARAMS, num_threads=4, seed=3), lgb.Dataset(X[ok], Y[ok, j] - fc[ok], feature_name=list(LOCAL)),
                              rounds or T.MAX_ROUNDS)
    return out


class Tables:
    """The inputs of every history row, for the 3B recipe and the stage 1 recipe side by side, and the copies with
    one voice or the record taken away."""

    def __init__(self, H, ai, lats, lons):
        self.H, self.ai, self.lats, self.lons = H, ai, np.asarray(lats), np.asarray(lons)
        A, init = H["A"], H["init"]
        self.R, _, self.P = A.shape[:3]
        f = inputs(A, init, lons, ai, lats=lats)
        raw = ai is None
        srcs = RAW_SRCS if raw else REC_SRCS
        Wn = diary_record(run_stats(f, H["urma"], srcs), init)
        rec = record_inputs(record_values(Wn, srcs), f["solar_hour"], srcs=srcs)
        nat = record_inputs(record_values(Wn.sum(1), srcs), f["solar_hour"], prefix="nat_", srcs=srcs)
        self.names = RAW_FEATURES if raw else list(dict.fromkeys(STAGE1 + FEATURES))
        self.record_cols = RAW_REC + RAW_NAT if raw else REC + NAT
        self.col = {k: i for i, k in enumerate(self.names)}
        self.X = table({**f, **rec, **nat}, self.names)
        n = NL * self.P
        self.run = np.repeat(np.arange(self.R), n)
        self.place = np.tile(np.arange(self.P), self.R * NL)
        self.lead = np.tile(np.repeat(LEADV, self.P), self.R)
        self.y = H["obs"].reshape(-1, 3)
        self.rec_present = float((self.X[:, self.col["rn"]] > 0).mean())

    def rows_of(self, runs):
        n = NL * self.P
        return (np.asarray(runs)[:, None] * n + np.arange(n)[None, :]).reshape(-1)

    def copy(self, kind, runs):
        """The rows of these runs with `kind` taken away ("norec": the record; else a voice, see `without`)."""
        Xa = self.X[self.rows_of(runs)].copy()
        if kind == "norec":
            Xa[:, [self.col[k] for k in self.record_cols]] = np.nan
            return Xa
        ai = None if self.ai is None else {v: self.ai[v][runs] for v in VARS}
        A2, ai2 = without(self.H["A"][runs], ai, kind)
        f2 = inputs(A2, self.H["init"][runs], self.lons, ai2, lats=self.lats)
        for k, x in f2.items():                         # the record stays: it is about earlier runs
            if k in self.col:
                Xa[:, self.col[k]] = np.asarray(x, dtype=np.float32).reshape(-1)
        return Xa


AUGMENT = tuple(k for k, _ in COPIES)
ARMS = {"stage1": (STAGE1, STAGE1_COPIES), "b3": (FEATURES, AUGMENT), "raw": (RAW_FEATURES, AUGMENT)}


def copy_runs(R, seed=7):
    """{kind: run indexes}: which runs get a copy with that taken away, for the training rows."""
    rng = np.random.default_rng(seed)
    return {kind: np.flatnonzero(rng.random(R) < share) for kind, share in COPIES}


def fit(T, arm, train_runs, places, copies, log=print, rounds=ROUNDS):
    """{var: Booster} for one recipe from these runs and airports (plus the copies that fall in them)."""
    import lightgbm as lgb
    feats, kinds = ARMS[arm]
    ci = [T.col[k] for k in feats]
    pl = np.tile(np.asarray(places, dtype=bool), NL)        # one run's rows: lead by lead, place by place
    # Build the training matrix once. Limit temporary copies to a few runs at a time.
    groups = [(None, train_runs)] + [(kind, np.intersect1d(train_runs, copies[kind])) for kind in kinds]
    count = sum(len(runs) for _, runs in groups) * int(pl.sum())
    X = np.empty((count, len(ci)), np.float32)
    y = np.empty((count, len(VARS)), np.float32)
    pos = 0
    for kind, runs in groups:
        for i in range(0, len(runs), 8):
            batch = runs[i:i + 8]
            mask = np.tile(pl, len(batch))
            rows = T.rows_of(batch)[mask]
            stop = pos + len(rows)
            Xa = T.X[rows] if kind is None else T.copy(kind, batch)[mask]
            X[pos:stop] = Xa[:, ci]
            y[pos:stop] = T.y[rows]
            pos = stop
            del Xa
    out = {}
    for vi, v in enumerate(VARS):
        b = feats.index(f"base_{v}")
        ok = np.isfinite(y[:, vi]) & np.isfinite(X[:, b])
        out[v] = lgb.train(PARAMS, lgb.Dataset(X[ok], y[ok, vi] - X[ok, b], feature_name=list(feats)), rounds)
    out["rows"] = int(len(X))
    return out


def predict(T, arm, boosters, X):
    """[rows, (t, td, ws)] from rows laid out like T.X."""
    feats, _ = ARMS[arm]
    Z = X[:, [T.col[k] for k in feats]]
    return np.column_stack([Z[:, feats.index(f"base_{v}")] + boosters[v].predict(Z) for v in VARS]).astype(np.float32)


def forward_test(T, log=print, rounds=ROUNDS):
    """Every arm's forecast for the rows of the test windows, from trees that only saw earlier runs and never the new
    places: {"pred": {arm: [rows, 3]}, "without": {arm: {kind: [rows, 3]}}, "newest": the same for the newest six
    weeks held out of all training, "windows": [...]}. NaN outside the test."""
    H = T.H
    init, in_mix = H["init"], H["in_mix"]
    N = len(T.X)
    known = np.arange(T.P) % NEW_EVERY != 0
    copies = copy_runs(T.R)
    raw = Tables(H, None, T.lats, T.lons)

    def one(a, b, label, pred, wo):
        te_runs = np.flatnonzero((init >= a) & (init < b))
        tr_runs = np.flatnonzero((init <= a - GAP_DAYS * 24) & in_mix)
        if not len(te_runs) or not len(tr_runs):
            return None
        rows = T.rows_of(te_runs)
        for arm in ("stage1", "b3"):
            bst = fit(T, arm, tr_runs, known, copies, log, rounds)
            alt = fit(raw, "raw", tr_runs, known, copies, log, rounds) if arm == "b3" else None

            def forecast(kind=None):
                X = T.copy(kind, te_runs) if kind else T.X[rows]
                first = predict(T, arm, bst, X)
                if alt is None:
                    return first
                Z = raw.copy(kind, te_runs) if kind else raw.X[rows]
                return combine(_fix(first), _fix(predict(raw, "raw", alt, Z)))

            pred[arm][rows] = forecast()
            if wo is not None:
                for kind in ARMS[arm][1]:
                    if kind not in wo[arm]:
                        wo[arm][kind] = np.full((N, 3), np.nan, dtype=np.float32)
                    wo[arm][kind][rows] = forecast(kind)
            log(f"3B test {label}: {arm} scored {len(te_runs)} runs from {len(tr_runs)} earlier runs ({bst['rows']:,} training rows)")
        return {"label": label, "runs": int(len(te_runs)), "trainedOn": int(len(tr_runs)), "from": _date(init[te_runs[0]]).isoformat(),
                "to": _date(init[te_runs[-1]]).isoformat()}

    blank = lambda: {arm: np.full((N, 3), np.nan, dtype=np.float32) for arm in ("stage1", "b3")}  # noqa: E731
    out = {"pred": blank(), "without": {"stage1": {}, "b3": {}}, "windows": [],
           "newest": {"pred": blank()}}
    for a, b, label in test_windows(init, H["complete"]):
        w = one(a, b, label, out["pred"], out["without"])
        if w:
            out["windows"].append(w)
    last = int(init[H["complete"]].max())
    out["newest"]["window"] = one(last - (NEWEST_DAYS - 1) * 24, last + 1, f"newest {NEWEST_DAYS} days", out["newest"]["pred"], None)
    return out


# ---- scoring ------------------------------------------------------------------------------

def _fix(p):
    p = p.copy()
    p[:, 1] = np.minimum(p[:, 1], p[:, 0])
    p[:, 2] = np.maximum(p[:, 2], 0)
    return p


class Gain:
    """% less miss than a reference on the same rows, with a 90% range from resampling whole runs."""

    def __init__(self, run, R, seed=9):
        self.run, self.R, self.rng = run, R, np.random.default_rng(seed)

    def __call__(self, e_ref, e_new, m):
        if not m.any():
            return None
        s0, s1 = np.bincount(self.run[m], e_ref[m], self.R), np.bincount(self.run[m], e_new[m], self.R)
        have = np.flatnonzero(np.bincount(self.run[m], minlength=self.R) > 0)
        if s0.sum() <= 0:
            return None
        picks = self.rng.choice(have, (BOOT, len(have)))
        g = 100 * (1 - s1[picks].sum(1) / s0[picks].sum(1))
        return {"ref": round(float(e_ref[m].mean()), 3), "new": round(float(e_new[m].mean()), 3), "rows": int(m.sum()), "runs": int(len(have)),
                "gain": float(100 * (1 - s1.sum() / s0.sum())), "lo": float(np.percentile(g, 5)), "hi": float(np.percentile(g, 95))}


def site_tuning(pred_t, obs_t, init, leads=LEADV):
    """The forecast with the website's own place tuning on top, as it would have been issued: for each run, the
    average of (measured minus forecast) over the checks of the 30 days before it (per valid hour, then per day, as
    the site's query does), shrunk by days / (days + 14) and capped at 4 °F; whole degrees as the site shows.
    pred_t, obs_t: [run, lead, place]. The airport stands in for a station next to a saved place."""
    R, _, P = pred_t.shape
    init = np.asarray(init, dtype=np.int64)
    p = np.rint(pred_t)
    err = obs_t - p
    valid = init[:, None] + np.asarray(leads)[None, :]
    out = np.full_like(p, np.nan)
    for r in np.flatnonzero(np.isfinite(p).any(axis=(1, 2))):
        m = (valid < init[r]) & (valid >= init[r] - SITE_LOOK_DAYS * 24) & (init[:, None] < init[r])
        rr, ll = np.nonzero(m)
        adj = np.zeros(P)
        if len(rr):
            e = err[rr, ll]
            uv, iv = np.unique(valid[rr, ll], return_inverse=True)
            ok = np.isfinite(e)
            sv, nv = np.zeros((len(uv), P)), np.zeros((len(uv), P))
            np.add.at(sv, iv, np.where(ok, e, 0))
            np.add.at(nv, iv, ok)
            ud, idd = np.unique(uv // 24, return_inverse=True)
            sd, nd = np.zeros((len(ud), P)), np.zeros((len(ud), P))
            with np.errstate(invalid="ignore", divide="ignore"):
                bv = np.where(nv > 0, sv / nv, np.nan)
                okv = np.isfinite(bv)
                np.add.at(sd, idd, np.where(okv, bv, 0))
                np.add.at(nd, idd, okv)
                days = (nd > 0).sum(0)
                bias = np.where(days > 0, np.where(nd > 0, sd / nd, 0).sum(0) / np.maximum(days, 1), 0)
            adj = np.round(np.where(days >= 2, np.clip(bias * days / (days + SITE_TUNE_K), -SITE_MAX_TUNE_F, SITE_MAX_TUNE_F), 0), 1)
        out[r] = np.rint(p[r] + adj[None, :])
    return out


def score(T, ft):
    """The test read against the gates: {target: {...numbers..., "gates": {...}}}."""
    H = T.H
    R = T.R
    run, place, lead, y = T.run, T.place, T.lead, T.y
    new = place % NEW_EVERY == 0
    counted = H["complete"][run]
    init_row = H["init"][run]
    gain = Gain(run, R)
    P = {a: _fix(p) for a, p in ft["pred"].items()}
    WO = {a: {k: _fix(p) for k, p in d.items()} for a, d in ft["without"].items()}
    NP = {a: _fix(p) for a, p in ft["newest"]["pred"].items()}
    out = {}
    for vi, v in enumerate(VARS):
        yv = y[:, vi]
        ok = np.isfinite(yv) & np.isfinite(P["b3"][:, vi]) & np.isfinite(P["stage1"][:, vi]) & counted
        e0, e1 = np.abs(P["stage1"][:, vi] - yv), np.abs(P["b3"][:, vi] - yv)
        runs = np.unique(run[ok])
        rep = {"runs": int(len(runs)), "from": _date(H["init"][runs[0]]).isoformat(), "to": _date(H["init"][runs[-1]]).isoformat(),
               "newPlaces": gain(e0, e1, ok & new), "knownAirports": gain(e0, e1, ok & ~new), "byLead": {}, "knownByLead": {}}
        for s in ("nbm", "aifs"):
            es = np.abs(T.X[:, T.col[f"{s}_{v}"]] - yv)
            m = ok & new & np.isfinite(es)
            rep.setdefault("alone", {})[s] = round(float(es[m].mean()), 3) if m.any() else None
        for a, b, lab in LEAD_GROUPS:
            inl = (lead >= a) & (lead <= b)
            rep["byLead"][lab] = gain(e0, e1, ok & new & inl)
            rep["knownByLead"][lab] = gain(e0, e1, ok & ~new & inl)
        cut = _hours(MODEL_CHANGED)
        rep["sinceModelChange"] = {"date": MODEL_CHANGED.isoformat(), "since": gain(e0, e1, ok & new & (init_row >= cut)),
                                   "before": gain(e0, e1, ok & new & (init_row < cut))}
        # one model missing / no record: 3B without it against stage 1 handling the same run
        rep["without"] = {}
        for kind, _ in COPIES:
            ea = np.abs(WO["b3"][kind][:, vi] - yv)
            er = np.abs(WO["stage1"][kind][:, vi] - yv) if kind in WO["stage1"] else e0
            m = ok & np.isfinite(ea) & np.isfinite(er)
            if kind == "hrrr":
                m &= lead <= 48                          # the HRRR only reaches 48 hours
            rep["without"][kind] = {"newPlaces": gain(er, ea, m & new), "knownAirports": gain(er, ea, m & ~new)}
        # the newest six weeks, held out of all training
        ok6 = np.isfinite(yv) & np.isfinite(NP["b3"][:, vi]) & np.isfinite(NP["stage1"][:, vi]) & counted
        n0, n1 = np.abs(NP["stage1"][:, vi] - yv), np.abs(NP["b3"][:, vi] - yv)
        rep["newest"] = {"days": NEWEST_DAYS, "newPlaces": gain(n0, n1, ok6 & new), "knownAirports": gain(n0, n1, ok6 & ~new)}
        if v == "t":   # the website tunes the temperature only
            shape = (R, NL, T.P)
            tuned = site_tuning(P["b3"][:, 0].reshape(shape), yv.reshape(shape), H["init"]).reshape(-1)
            alone = np.abs(np.rint(P["b3"][:, 0]) - yv)
            m = ok & np.isfinite(tuned)
            rep["siteTuning"] = {"newPlaces": gain(alone, np.abs(tuned - yv), m & new), "knownAirports": gain(alone, np.abs(tuned - yv), m & ~new)}
        rep["gates"] = gates(rep)
        out[TARGETS[v]] = rep
    return out


def _not_worse(g):
    """True unless it is measurably worse: the 90% range of the gain reaches zero or above."""
    return g is not None and g["hi"] >= 0


def gates(rep):
    """A field's gates from its test numbers (each True / False). The field ships only if all are True.

      size               at new places the miss is at least MIN_GAIN % under stage 1's, the whole 90% range above zero
                         (the record is kept against NOAA's analysis here, as on the map, and the score is against
                         airport readings: this is the gain as delivered)
      everyLead          no lead group at new places measurably worse
      knownAirports      the airports the trees know: not measurably worse
      sinceModelChange   at new places still ahead (whole range above zero) on the runs since NOAA's NBM v5.0
      newestSixWeeks     ahead at new places on the newest six weeks, held out of all training
      modelMissing       with any one model absent: not measurably worse at new places than stage 1 on the same run
      recordMissing      with no record: not measurably worse than stage 1 at new places
      siteTuning         (temperature) the website's own tuning on top is not measurably worse than 3B alone;
                         when False the website must stop tuning the 3B number
    """
    n = rep.get("newPlaces")
    since = (rep.get("sinceModelChange") or {}).get("since")
    newest = (rep.get("newest") or {}).get("newPlaces")
    wo = rep.get("without") or {}
    g = {"size": bool(n and n["gain"] >= MIN_GAIN and n["lo"] > 0),
         "everyLead": all(_not_worse(rep.get("byLead", {}).get(label)) for _, _, label in LEAD_GROUPS),
         "knownAirports": _not_worse(rep.get("knownAirports")),
         "sinceModelChange": bool(since and since["lo"] > 0),
         "newestSixWeeks": bool(newest and newest["gain"] > 0),
         "modelMissing": all(_not_worse(wo.get(k, {}).get("newPlaces")) for k, _ in COPIES if k != "norec"),
         "recordMissing": _not_worse(wo.get("norec", {}).get("newPlaces"))}
    if "siteTuning" in rep:
        g["siteTuning"] = _not_worse(rep["siteTuning"]["newPlaces"])
    return g


def passes(report):
    """Only the tuning check controls a separate site setting."""
    required = {"size", "everyLead", "knownAirports", "sinceModelChange", "newestSixWeeks", "modelMissing", "recordMissing"}
    return {name: all(report.get(name, {}).get("gates", {}).get(k, False) for k in required) for name in TARGETS.values()}


def train(data, local_native, stations, out_path, log=print, keep=None, rounds=ROUNDS):
    """Test 3B forward in time against the stage 1 recipe, write the public report, and train the trees that ship.

    local_native: the place-learning model in LightGBM's own format (local-v1.native.json), for the trees that ship.
    keep: a folder for the test's forecasts of every row (to draw them, or to fit the ranges around them).
    """
    import lightgbm as lgb
    n_air = len(stations)
    lats, lons = np.array([s["lat"] for s in stations]), np.array([s["lon"] for s in stations])
    H = load_history(data, n_air, log)
    A, init = H["A"], H["init"]
    wins = test_windows(init, H["complete"])
    honest = honest_correction(data, wins[0][0] - GAP_DAYS * 24, log)
    T = Tables(H, corrected_gfs(honest, A, init, lats, lons, H["zs"]), lats, lons)
    del honest
    log(f"3B: {len(T.X):,} rows x {len(T.names)} inputs; a record for {T.rec_present:.1%} of rows")
    ft = forward_test(T, log, rounds)
    # Validate the trees independently before any operational fallback. Retain
    # their original residuals for the 3B-specific confidence calibration.
    unguarded = score(T, ft)
    build_id = uuid.uuid4().hex
    if keep:
        os.makedirs(keep, exist_ok=True)
        np.savez_compressed(os.path.join(keep, "mix3b-held.npz"), init=init, obs=H["obs"], new_every=NEW_EVERY, build_id=build_id, version=VERSION,
                            stage1=_fix(ft["pred"]["stage1"]).reshape(T.R, NL, T.P, 3), b3=_fix(ft["pred"]["b3"]).reshape(T.R, NL, T.P, 3))
    from ml import mix3b_policy
    mix3b_policy.select_test(ft, T.P, np.arange(T.P) % NEW_EVERY != 0)
    report = score(T, ft)
    windows, newest = ft["windows"], ft["newest"]["window"]
    del ft, T
    # The trees that ship: every airport and every stage 1 mix day, with the corrected GFS the map uses.
    with open(local_native) as f:
        loc = json.load(f)
    prod = {k: lgb.Booster(model_str=v) for k, v in loc["targets"].items()}
    T = Tables(H, corrected_gfs(prod, A, init, lats, lons, H["zs"]), lats, lons)
    runs = np.flatnonzero(H["in_mix"])
    final = fit(T, "b3", runs, np.ones(T.P, dtype=bool), copy_runs(T.R, seed=11), log, rounds)
    del T
    raw = Tables(H, None, lats, lons)
    second = fit(raw, "raw", runs, np.ones(raw.P, dtype=bool), copy_runs(raw.R, seed=11), log, rounds)
    raw_ok = passes(unguarded)
    ok = {name: raw_ok[name] and passed for name, passed in passes(report).items()}
    through = _date(init[runs[-1]]).isoformat()
    made = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    rep = {"version": VERSION, "buildId": build_id, "weights": WEIGHTS, "trained": made, "trainedThrough": through,
           "kind": "60% of a blend using corrected GFS and 40% of an independently trained blend using raw GFS. "
                   "Both use AIFS, NBM, IFS, HRRR, forecast weather and local and national 30-day URMA records.",
           "test": {"what": "forward in time: each two-month window is forecast by trees that only saw runs started at least "
                            f"{GAP_DAYS} days before it; one airport in {NEW_EVERY} is never shown to any trees (new places). "
                            "Gains are % less average miss than the stage 1 recipe refitted the same way on the same rows, "
                            "with the 90% range from resampling runs.",
                    "windows": windows, "newest": newest, "minGain": MIN_GAIN},
           "report": report, "beforeSelection": unguarded, "selectionVersion": mix3b_policy.VERSION,
           "passes": ok, "rawInputs": len(RAW_FEATURES),
           "rows": final["rows"], "runs": int(len(runs)), "inputs": len(FEATURES), "credit": ECMWF_CREDIT}
    with open(out_path, "w") as f:
        json.dump({"version": VERSION, "buildId": build_id, "weights": WEIGHTS, "rawFeatures": RAW_FEATURES,
                   "selectionVersion": mix3b_policy.VERSION,
                   "rawTargets": {TARGETS[v]: second[v].model_to_string() for v in VARS},
                   "features": FEATURES, "voices": VOICES, "targets": {TARGETS[v]: final[v].model_to_string() for v in VARS},
                   "passes": ok, "siteTuning": bool(report[TARGETS["t"]]["gates"].get("siteTuning", True)),
                   # the line the website prints: the gain at new places in the test
                   "test": {name: {**report[name]["newPlaces"], "from": report[name]["from"], "to": report[name]["to"]} for name in TARGETS.values() if ok[name]},
                   "trained": made, "trainedThrough": through}, f)
    with open(os.path.splitext(out_path)[0] + "-report.json", "w") as f:
        json.dump(rep, f, indent=1)
    for v, name in TARGETS.items():
        r = report[name]
        log(f"3B {name}: new places {r['newPlaces']}, known {r['knownAirports']}; gates {r['gates']}")
    log(f"3B saved {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB); passes: {ok}")
    return rep
