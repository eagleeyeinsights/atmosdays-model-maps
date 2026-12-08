"""AtmosDays AI mix: one forecast made from three.

The place-learning model (train.py) corrects the GFS. A test at the 406 scoreboard
stations (forecasts made Nov 21 to Dec 2, 2026) showed that the corrected GFS alone
falls behind ECMWF's AI model (AIFS) and NOAA's National Blend of Models (NBM) after
day 3, while an even average of the three beat each one alone through day 5. This
file learns that mix properly: gradient-boosted trees (LightGBM) that take all three
forecasts (plus the raw GFS, the time of year and day, the place and how far ahead)
and predict what the station will measure.

Data (all free, all public, read a few fields at a time with byte ranges):
  - GFS archive, NOAA, AWS `noaa-gfs-bdp-pds`; corrected with the place-learning trees
  - ECMWF AIFS, ECMWF open data on AWS `ecmwf-forecasts` (from Feb 29, 2024; CC BY 4.0)
  - NBM, NOAA, AWS `noaa-nbm-grib2-pds`
  - what really happened: the same airport stations as the place-learning model

Rows are kept as month files `mix-YYYY-MM.npz` in the `ml-data` release. The days are
every third 00Z run from March 2024, leaving out the exact days the place-learning model
trains on and stopping before the live scoreboard starts (so the scoreboard stays a fair
test). The place-learning model does learn from the runs one and two days either side of
each mix day, at the same airports, so the AI-corrected GFS looks a little better on the
held-back days here than it will on new days. The live scoreboard (ml/live.py) is the
test that has none of that: score the mix there before trusting the held-back numbers.

Anything that shows the mix must also show the ECMWF credit line (it learned from
and uses AIFS numbers).
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import glob
import json
import math
import os
import random
import re
import time

import numpy as np

from ml.data import LEADS, SOURCES, c_to_f, chunk_days, gfs_day, sample
from render_models import LambertGrid, decode, get, idx_spans, nbm_url, ranges_get

ECMWF_AWS = "https://ecmwf-forecasts.s3.amazonaws.com"
FIRST_DAY = dt.date(2024, 3, 1)      # AIFS open data starts Feb 29, 2024
# The live scoreboard starts Nov 21, 2026: training stops before it, so the
# scoreboard is always scored on days the mix never learned from.
LAST_DAY = dt.date(2026, 11, 19)
EVERY_DAYS = 3
ECMWF_CREDIT = "Contains ECMWF AIFS data, © ECMWF, CC BY 4.0 (changed: blended with NOAA forecasts)."

# NOAA's GFS version 17 (planned for late 2026 or early 2027: 9 km grid, new physics, new
# file names) will miss in new ways, so the place-learning correction of the GFS goes
# stale that day. Set GFS_CHANGED_FROM (here or as an environment variable, YYYY-MM-DD)
# to the first v17 run: for GFS_RELEARN_DAYS after it the mix is fed only ECMWF's AI and
# NOAA's blend (it learned to work without the GFS), while the correction relearns.
GFS_CHANGED_FROM = os.environ.get("GFS_CHANGED_FROM", "")
GFS_RELEARN_DAYS = 90


def gfs_usable(day):
    """False while the GFS correction is relearning after a GFS upgrade."""
    if not GFS_CHANGED_FROM:
        return True
    start = dt.date.fromisoformat(GFS_CHANGED_FROM)
    return not (start <= day < start + dt.timedelta(days=GFS_RELEARN_DAYS))


# One stored row (float32): what each forecast said and what was measured.
COLS = ["station", "init", "lead", "gfs_t", "gfs_td", "gfs_ws", "gfs_zs",
        "aifs_t", "aifs_td", "aifs_ws", "aifs_ver", "nbm_t", "nbm_td", "nbm_ws",
        "obs_t", "obs_td", "obs_ws"]
C = {k: i for i, k in enumerate(COLS)}
VARS = ["t", "td", "ws"]
TARGETS = {"t": "t_f", "td": "td_f", "ws": "ws_mph"}
# What the mix trees see. The website and the map job build the same columns.
FEATURES = ["lead", "solar_hour", "doy_sin", "doy_cos", "lat", "lon",
            "gfs_t", "gfs_td", "gfs_ws", "ai_t", "ai_td", "ai_ws",
            "aifs_t", "aifs_td", "aifs_ws", "nbm_t", "nbm_td", "nbm_ws",
            "base_t", "base_td", "base_ws", "n_src"]
F = {k: i for i, k in enumerate(FEATURES)}
PARAMS = {"objective": "l1", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 300, "feature_fraction": 0.85,
          "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 0}
MAX_ROUNDS = 800
# Runs this many days either side of a held-back block are left out of the tuning model, so
# no training run's 7-day forecast is checked against the same measured hours as a held-back run.
GAP_DAYS = 8
# The mix must beat NOAA's blend by at least this much (°F or mph) at every lead.
MARGIN = 0.02
LEAD_BUCKETS = [(1, 24, "day 1"), (25, 48, "day 2"), (49, 72, "day 3"), (73, 120, "days 4-5"), (121, 168, "days 6-7")]


# ---- which days ----------------------------------------------------------------

def mix_days(today=None):
    """Every third 00Z run from FIRST_DAY, without the place-learning model's own days."""
    today = today or dt.date.today()
    last = min(LAST_DAY, today - dt.timedelta(days=10))  # station data posts late
    taken = set()
    for y in range(FIRST_DAY.year, last.year + 1):
        taken.update(chunk_days("gfs", y, today))
    days, d = [], FIRST_DAY
    while d <= last:
        if d not in taken:
            days.append(d)
        d += dt.timedelta(days=EVERY_DAYS)
    return days


def months_todo(data, today=None, newest_first=False):
    """Month files not built yet (oldest first, or newest first), with their days."""
    by_month = {}
    for d in mix_days(today):
        by_month.setdefault(d.strftime("%Y-%m"), []).append(d)
    return [(m, ds) for m, ds in sorted(by_month.items(), reverse=newest_first)
            if not os.path.exists(os.path.join(data, f"mix-{m}.npz"))]


# ---- forecasts at the stations -----------------------------------------------------

def sample_lambert(g, lats, lons):
    """Bilinear values of a Lambert grid (NBM) at the stations; outside the grid -> NaN."""
    from scipy.ndimage import map_coordinates
    x, y = g.xy(lats, lons)
    c, r = (x - g.x0) / g.dx, (y - g.y0) / g.dy
    v = map_coordinates(np.nan_to_num(g.values, nan=0), [r, c], order=1, mode="nearest")
    ny, nx = g.values.shape
    v[(r < 0) | (c < 0) | (r > ny - 1) | (c > nx - 1)] = np.nan
    return v


def nbm_day(run, lats, lons, leads):
    """{lead: (°F, dew °F, mph)} at the stations from one NBM run (lower 48 grid)."""
    def one(h):
        now = f"{h} hour fcst"
        want = {"t": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground" and f == now and r == "",
                "td": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground" and f == now and r == "",
                "ws": lambda v, lv, f, r: v == "WIND" and lv == "10 m above ground" and f == now and r == ""}
        try:
            url = nbm_url(run, h)
            spans = idx_spans(get(url + ".idx").decode(), want)
            if len(spans) < 3:
                return h, None
            raw = ranges_get(url, dict(spans))
            g = {k: sample_lambert(decode(v), lats, lons) for k, v in raw.items()}
        except Exception:  # noqa: BLE001  a missing or unreadable hour is left out
            return h, None
        t, td = g["t"] - 273.15, g["td"] - 273.15
        return h, (c_to_f(t), c_to_f(np.minimum(td, t)), g["ws"] * 2.23694)

    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        return {h: v for h, v in pool.map(one, leads) if v is not None}


AIFS_WANT = {"2t": "t", "2d": "td", "10u": "u", "10v": "v"}
_trees = {}


def sample_any(msg, lats, lons):
    """Station values from one GRIB message: a regular lat/lon grid (bilinear), or the reduced
    Gaussian grid ECMWF used for its first AIFS open data (inverse distance, 4 nearest points)."""
    import eccodes
    gid = eccodes.codes_new_from_message(msg)
    try:
        kind = eccodes.codes_get(gid, "gridType")
        if kind == "regular_ll":
            eccodes.codes_release(gid)
            gid = None
            return sample(decode(msg), lats, lons)
        vals = eccodes.codes_get_values(gid)
        n = len(vals)
        if n not in _trees:
            from scipy.spatial import cKDTree
            la = np.radians(eccodes.codes_get_array(gid, "latitudes"))
            lo = np.radians(eccodes.codes_get_array(gid, "longitudes"))
            _trees[n] = cKDTree(np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]))
    finally:
        if gid is not None:
            eccodes.codes_release(gid)
    la, lo = np.radians(lats), np.radians(lons)
    d, i = _trees[n].query(np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]), k=4)
    w = 1 / np.maximum(d, 1e-9)
    return np.sum(vals[i] * w, axis=1) / np.sum(w, axis=1)


def aifs_src(day):
    """ECMWF renamed the AIFS folder when AIFS Single 1.0 went live (Feb 25, 2025)."""
    return "aifs-single" if day >= dt.date(2025, 2, 25) else "aifs"


def aifs_day(run, lats, lons, leads, src="aifs-single", base=ECMWF_AWS, workers=3):
    """{lead: (°F, dew °F, mph)} at the stations from one ECMWF AIFS run (AWS copy, which keeps the history)."""
    def fetch(path, headers=None):
        return get(base + path, headers, tries=6)

    def one(h):
        path = f"/{run[:8]}/{run[8:]}z/{src}/0p25/oper/{run}0000-{h}h-oper-fc"
        try:
            idx = [json.loads(x) for x in fetch(path + ".index").decode().splitlines() if x.strip()]
            spans = {}
            for r in idx:
                k = AIFS_WANT.get(r["param"])
                if k and k not in spans and r.get("levtype") == "sfc":
                    spans[k] = (r["_offset"], r["_offset"] + r["_length"] - 1)
            if len(spans) < 4:
                return h, None
            raw = ranges_get(path + ".grib2", spans, fetch=fetch)
            g = {k: sample_any(v, lats, lons) for k, v in raw.items()}
        except Exception:  # noqa: BLE001  a missing or unreadable hour is left out
            return h, None
        t, td = g["t"] - 273.15, g["td"] - 273.15
        return h, (c_to_f(t), c_to_f(np.minimum(td, t)), np.hypot(g["u"], g["v"]) * 2.23694)

    out = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for h, v in pool.map(one, leads):
            if v is not None:
                out[h] = v
    # ECMWF's copy turns busy downloaders away (SlowDown): one slower pass for the hours missed.
    missed = [h for h in leads if h not in out]
    if missed and len(missed) < len(leads):
        time.sleep(15)
        for h in missed:
            _, v = one(h)
            if v is not None:
                out[h] = v
            time.sleep(1)
    return out


def day_rows(day, stations, obs, log=print):
    """Rows (COLS) for one 00Z run at every station and lead that was measured."""
    lats = np.array([s["lat"] for s in stations])
    lons = np.array([s["lon"] for s in stations])
    run = day.strftime("%Y%m%d") + "00"
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        fg = pool.submit(gfs_day, day, lats, lons)
        fa = pool.submit(aifs_day, run, lats, lons, LEADS, aifs_src(day))
        fn = pool.submit(nbm_day, run, lats, lons, LEADS)
        try:
            gfs = fg.result()
        except Exception as e:  # noqa: BLE001  GFS missing that day: the other two still teach the mix
            log(f"  {day}: GFS missing ({e!r})")
            gfs = {}
        aifs, nbm = fa.result(), fn.result()
    init = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() // 3600)
    ver = 1.0 if aifs_src(day) == "aifs-single" else 0.0
    nan3 = (np.full(len(stations), np.nan),) * 3
    rows = []
    for h in LEADS:
        g, a, n = gfs.get(h), aifs.get(h), nbm.get(h)
        if g is None and a is None and n is None:
            continue
        gt, gtd, gws, gzs = g if g is not None else (*nan3, None)
        if gzs is None:
            gzs = next((v[3] for v in gfs.values() if v[3] is not None), np.full(len(stations), np.nan))
        at, atd, aws = a if a is not None else nan3
        nt, ntd, nws = n if n is not None else nan3
        vh = init + h
        for i in range(len(stations)):
            m = obs.get(i, {}).get(vh)
            if m is None:
                continue
            rows.append([i, init, h, gt[i], gtd[i], gws[i], gzs[i], at[i], atd[i], aws[i], ver, nt[i], ntd[i], nws[i],
                         m[0], np.nan if m[1] is None else m[1], np.nan if m[2] is None else m[2]])
    log(f"  {day}: GFS {len(gfs)}, AIFS {len(aifs)}, NBM {len(nbm)} hours, {len(rows):,} rows")
    return rows


def build_month(month, days, stations, obs_for_year, log=print, parallel=2):
    """All rows for one month's runs (two runs fetched side by side)."""
    year = int(month[:4])
    obs = obs_for_year(year)
    if days[-1].month == 12:  # a December run looks into January
        nxt = obs_for_year(year + 1)
        obs = {i: {**obs.get(i, {}), **nxt.get(i, {})} for i in set(obs) | set(nxt)}

    def one(d):
        try:
            return day_rows(d, stations, obs, log)
        except Exception as e:  # noqa: BLE001  a bad day is skipped
            log(f"  {d}: skipped ({e!r})")
            return []

    rows = []
    with cf.ThreadPoolExecutor(max_workers=parallel) as pool:
        for r in pool.map(one, days):
            rows += r
    return np.array(rows, dtype=np.float32).reshape(-1, len(COLS))


def save_month(path, R):
    np.savez_compressed(path, R=R, cols=np.array(COLS), built=np.array(dt.date.today().isoformat()))


def load_rows(data):
    parts = []
    for p in sorted(glob.glob(os.path.join(data, "mix-*.npz"))):
        if not re.fullmatch(r"mix-\d{4}-\d{2}", os.path.basename(p)[:-4]):
            continue
        with np.load(p) as z:
            if [str(c) for c in z["cols"]] == COLS and len(z["R"]):
                parts.append(z["R"])
    if not parts:
        raise SystemExit("no mix rows yet")
    return np.concatenate(parts).astype(np.float64)


# ---- features --------------------------------------------------------------------

def corrected_gfs(local_model, R, stations):
    """The place-learning correction of the GFS columns (same trees the website walks)."""
    from ml.live import corrected
    lat = np.array([s["lat"] for s in stations])[R[:, C["station"]].astype(int)]
    lon = np.array([s["lon"] for s in stations])[R[:, C["station"]].astype(int)]
    X = feature_time(R[:, C["init"]], R[:, C["lead"]], lon)
    Xg = np.column_stack([np.full(len(R), SOURCES["gfs"]), R[:, C["lead"]], X["solar"], X["doy_sin"], X["doy_cos"], lat, lon,
                          R[:, C["gfs_zs"]], R[:, C["gfs_t"]], R[:, C["gfs_td"]], R[:, C["gfs_ws"]]])
    out = {k: np.full(len(R), np.nan) for k in VARS}
    ok = np.isfinite(R[:, C["gfs_t"]])
    if ok.any() and local_model:
        ai = corrected(local_model, Xg[ok])
        out["t"][ok], out["td"][ok], out["ws"][ok] = ai["t_f"], ai["td_f"], ai["ws_mph"]
    return out


def feature_time(init_h, lead, lon):
    valid = (np.asarray(init_h) + np.asarray(lead)) * 3600
    when = valid.astype("datetime64[s]")
    hour = (when - when.astype("datetime64[D]")).astype(np.int64) / 3600
    doy = (when.astype("datetime64[D]") - when.astype("datetime64[Y]")).astype(np.int64) + 1
    return {"solar": (hour + np.asarray(lon) / 15) % 24, "doy_sin": np.sin(2 * math.pi * doy / 365.25),
            "doy_cos": np.cos(2 * math.pi * doy / 365.25)}


def features(lead, init_h, lat, lon, gfs, ai, aifs, nbm):
    """The FEATURES matrix. gfs/ai/aifs/nbm: {"t","td","ws": arrays} (NaN where missing)."""
    n = len(lead)
    tm = feature_time(init_h, lead, lon)
    cols = {"lead": lead, "solar_hour": tm["solar"], "doy_sin": tm["doy_sin"], "doy_cos": tm["doy_cos"], "lat": lat, "lon": lon}
    for name, src in (("gfs", gfs), ("ai", ai), ("aifs", aifs), ("nbm", nbm)):
        for v in VARS:
            cols[f"{name}_{v}"] = np.asarray(src[v], dtype=np.float64)
    for v in VARS:
        stack = np.vstack([cols[f"ai_{v}"], cols[f"aifs_{v}"], cols[f"nbm_{v}"]])
        with np.errstate(all="ignore"):
            cols[f"base_{v}"] = np.nanmean(stack, axis=0)
    cols["n_src"] = np.sum(np.isfinite(np.vstack([cols["ai_t"], cols["aifs_t"], cols["nbm_t"]])), axis=0).astype(np.float64)
    return np.column_stack([np.broadcast_to(np.asarray(cols[k], dtype=np.float64), (n,)) for k in FEATURES])


def without(X, name):
    """The rows with one forecast taken away (and the average and count redone)."""
    Z = X.copy()
    for v in VARS:
        Z[:, F[f"{name}_{v}"]] = np.nan
        if name == "ai":  # the GFS is gone too (late or renamed)
            Z[:, F[f"gfs_{v}"]] = np.nan
        stack = np.vstack([Z[:, F[f"ai_{v}"]], Z[:, F[f"aifs_{v}"]], Z[:, F[f"nbm_{v}"]]])
        with np.errstate(all="ignore"):
            Z[:, F[f"base_{v}"]] = np.nanmean(stack, axis=0)
    Z[:, F["n_src"]] = np.sum(np.isfinite(Z[:, [F["ai_t"], F["aifs_t"], F["nbm_t"]]]), axis=1)
    return Z


def augmented(X, obs, v, seed, share=0.12):
    """Training rows plus copies of some with one forecast missing, so the mix still works on a
    day one of them is late. The target (measured minus the average of what's there) is redone
    for each copy. Rows with nothing measured are dropped."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [obs - X[:, F[f"base_{v}"]]]
    for name in ("aifs", "nbm", "ai"):
        pick = rng.random(len(X)) < share
        Z = without(X[pick], name)
        Xs.append(Z)
        ys.append(obs[pick] - Z[:, F[f"base_{v}"]])
    X2, y2 = np.concatenate(Xs), np.concatenate(ys)
    ok = np.isfinite(y2)
    return X2[ok], y2[ok]


def finish(pred, X):
    """Mixed values: base + predicted difference; dew point never above temperature, wind never below 0."""
    out = {v: X[:, F[f"base_{v}"]] + pred[v] for v in VARS}
    out["td"] = np.minimum(out["td"], out["t"])
    out["ws"] = np.maximum(out["ws"], 0)
    return out


def predict(model, X):
    """Mixed °F, dew °F, mph for rows of FEATURES (the exported trees, as the map job uses them)."""
    from ml.live import walk
    pred = {v: walk(model["targets"][TARGETS[v]]["trees"], X) for v in VARS}
    return finish(pred, X)


# ---- training ---------------------------------------------------------------------

def is_test(init_h):
    """Two-week blocks, one in five held back, so every season is tested on days never learned from."""
    day = (np.asarray(init_h) // 24).astype(np.int64)
    return (day // 14) % 5 == 2


def near_test(init_h, days=GAP_DAYS):
    """Runs within `days` of a held-back block (but not in it): left out of the tuning model."""
    day = (np.asarray(init_h) // 24).astype(np.int64)
    near = np.zeros(len(day), dtype=bool)
    for k in range(-days, days + 1):
        near |= is_test((day + k) * 24)
    return near & ~is_test(init_h)


def new_place(station):
    """One airport in five, left out of a second tuning model to check places the mix never saw."""
    return np.asarray(station).astype(np.int64) % 5 == 0


def mae(a):
    a = a[np.isfinite(a)]
    return round(float(np.mean(np.abs(a))), 2) if len(a) else None


def train(data, local_model, stations, out_path, log=print):
    import lightgbm as lgb
    from ml.train import export, predict_exported

    R = load_rows(data)
    lat = np.array([s["lat"] for s in stations])[R[:, C["station"]].astype(int)]
    lon = np.array([s["lon"] for s in stations])[R[:, C["station"]].astype(int)]
    gfs = {v: R[:, C[f"gfs_{v}"]] for v in VARS}
    aifs = {v: R[:, C[f"aifs_{v}"]] for v in VARS}
    nbm = {v: R[:, C[f"nbm_{v}"]] for v in VARS}
    ai = corrected_gfs(local_model, R, stations)
    X = features(R[:, C["lead"]], R[:, C["init"]], lat, lon, gfs, ai, aifs, nbm)
    Y = {v: R[:, C[f"obs_{v}"]] for v in VARS}
    test = is_test(R[:, C["init"]])
    gap = near_test(R[:, C["init"]])
    newp = new_place(R[:, C["station"]])
    first = dt.datetime.fromtimestamp(int(R[:, C["init"]].min()) * 3600, dt.timezone.utc).date()
    last = dt.datetime.fromtimestamp(int(R[:, C["init"]].max()) * 3600, dt.timezone.utc).date()
    log(f"mix: {len(R):,} rows, runs {first} to {last}, {test.sum():,} held back")
    model = {"version": 1, "kind": "LightGBM trees mixing the AI-corrected GFS, ECMWF AIFS and NOAA NBM; predicts measured minus their average",
             "trained": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "trainedThrough": last.isoformat(), "features": FEATURES, "targets": {}, "credit": ECMWF_CREDIT,
             "report": {"rows": int(len(R)), "from": first.isoformat(), "to": last.isoformat(), "heldBack": int(test.sum())}}
    native = {}
    lead = R[:, C["lead"]]
    all3 = np.isfinite(X[:, F["ai_t"]]) & np.isfinite(X[:, F["aifs_t"]]) & np.isfinite(X[:, F["nbm_t"]])
    for v in VARS:
        name = TARGETS[v]
        obs = Y[v]
        ok = np.isfinite(obs) & np.isfinite(X[:, F[f"base_{v}"]])
        tr = ok & ~test & ~gap
        # Tuning set: the last tenth of the training runs.
        cut = np.quantile(R[tr, C["init"]], 0.9)
        fit, val = tr & (R[:, C["init"]] < cut), tr & (R[:, C["init"]] >= cut)
        Xf, yf = augmented(X[fit], obs[fit], v, seed=7)
        dtr = lgb.Dataset(Xf, yf, feature_name=FEATURES, free_raw_data=True)
        dva = lgb.Dataset(X[val], obs[val] - X[val, F[f"base_{v}"]], reference=dtr)
        b = lgb.train(PARAMS, dtr, MAX_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        rounds = max(60, b.best_iteration or MAX_ROUNDS)

        def mixed(Z):
            m = Z[:, F[f"base_{v}"]] + b.predict(Z, num_iteration=rounds)
            return np.maximum(m, 0) if v == "ws" else m

        # Held-back report: every source and the mix on the same rows (all three present).
        sel = ok & test & all3
        Xt, ot = X[sel], obs[sel]
        mix = mixed(Xt)
        rep = {"rows": int(sel.sum()), "byLead": {}}
        for a, z, lab in LEAD_BUCKETS:
            m = (lead[sel] >= a) & (lead[sel] <= z)
            rep["byLead"][lab] = {s: mae(Xt[m, F[f"{s}_{v}"]] - ot[m]) for s in ("gfs", "ai", "aifs", "nbm")}
            rep["byLead"][lab].update({"even": mae(Xt[m, F[f"base_{v}"]] - ot[m]), "mix": mae(mix[m] - ot[m]), "n": int(m.sum())})
        rep["all"] = {s: mae(Xt[:, F[f"{s}_{v}"]] - ot) for s in ("gfs", "ai", "aifs", "nbm")}
        rep["all"].update({"even": mae(Xt[:, F[f"base_{v}"]] - ot), "mix": mae(mix - ot)})
        # One forecast missing: how the mix does without it (same rows).
        rep["without"] = {name2: mae(mixed(without(Xt, name2)) - ot) for name2 in ("aifs", "nbm", "ai")}
        # Places never learned from: the same trees without one airport in five, scored there on
        # the held-back runs (the AI-corrected GFS input still knows those airports).
        Xn, yn = augmented(X[fit & ~newp], obs[fit & ~newp], v, seed=13)
        bn = lgb.train(PARAMS, lgb.Dataset(Xn, yn, feature_name=FEATURES), rounds)
        seln = ok & test & all3 & newp
        Xs, os_ = X[seln], obs[seln]
        mn = Xs[:, F[f"base_{v}"]] + bn.predict(Xs)
        if v == "ws":
            mn = np.maximum(mn, 0)
        rep["newPlaces"] = {"rows": int(seln.sum()), "byLead": {}}
        for a, z, lab in LEAD_BUCKETS:
            m = (lead[seln] >= a) & (lead[seln] <= z)
            rep["newPlaces"]["byLead"][lab] = {"nbm": mae(Xs[m, F[f"nbm_{v}"]] - os_[m]), "mix": mae(mn[m] - os_[m]), "n": int(m.sum())}
        log(f"mix {name}: new places {rep['newPlaces']['byLead']}")
        log(f"mix {name}: held back {rep['all']}, without one {rep['without']} ({rounds} trees)")
        # The shipped trees learn from every run (held-back blocks too), with the tuned size.
        Xa, ya = augmented(X[ok], obs[ok], v, seed=11)
        final = lgb.train(PARAMS, lgb.Dataset(Xa, ya, feature_name=FEATURES), rounds)
        trees = export(final)
        chk = np.flatnonzero(ok)[:200]
        diff = np.max(np.abs(predict_exported(trees, X[chk]) - final.predict(X[chk])))
        if diff > 1e-3:
            raise SystemExit(f"mix {name}: exported trees disagree with LightGBM by {diff}")
        model["targets"][name] = {"trees": trees}
        model["report"][name] = rep
        native[name] = final.model_to_string()
    model["report"]["passes"] = passes(model["report"])
    with open(out_path, "w") as f:
        json.dump(model, f, separators=(",", ":"))
    with open(os.path.splitext(out_path)[0] + "-report.json", "w") as f:
        json.dump({k: model[k] for k in ("version", "kind", "trained", "trainedThrough", "report", "credit")}, f, indent=1)
    # LightGBM's own format, for the map job (fast on a whole grid).
    with open(os.path.splitext(out_path)[0] + ".native.json", "w") as f:
        json.dump({"features": FEATURES, "targets": native, "trainedThrough": model["trainedThrough"],
                   "passes": model["report"]["passes"]}, f)
    log(f"saved {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB); passes: {model['report']['passes']}")
    return model


def passes(report):
    """The mix goes on the maps only where it beats NOAA's blend by MARGIN at every lead, for each field."""
    out = {}
    for v in VARS:
        rep = report.get(TARGETS[v])
        if not rep:
            out[TARGETS[v]] = False
            continue
        out[TARGETS[v]] = all(b["mix"] is not None and b["nbm"] is not None and b["mix"] <= b["nbm"] - MARGIN
                              for b in rep["byLead"].values() if b["n"] >= 200)
    return out


if __name__ == "__main__":  # quick look at the plan
    ds = mix_days()
    print(len(ds), ds[:3], ds[-3:], random.choice(ds))
