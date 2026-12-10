"""AtmosDays AI sea-level pressure: stage 2's fourth field.

NOAA's blend has no pressure, so there is no NBM to correct or to beat. The trees learn how far
the average of the GFS, ECMWF IFS, ECMWF AIFS and HRRR (first 48 hours) ends up from the
sea-level pressure airports measured, and the bar is the best single model at each lead.

Truth is the airports' own reports (NOAA GHCN-hourly, sea_level_pressure, hPa) at 00/06/12/18Z
for the 406 airports of the stage 2 places; the analysis grids used for the other fields carry
no sea-level pressure. Collected per year into slp-YYYY.npz: S[hour, airport] with the hours.

Ships only if it beats the best single model by MARGIN at every lead on the held-back blocks.
Uses ECMWF IFS and AIFS open data: "Contains ECMWF data, © ECMWF, CC BY 4.0".
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import glob
import json
import os

import numpy as np

from ml.data import GHCNH, LEADS, get, ghcnh_id
from ml.mix import GAP_DAYS, LEAD_BUCKETS, is_test, near_test
from ml.stage2 import C

SRCS = ["gfs", "aifs", "ifs", "hrrr"]  # NBM has no pressure
SAME_SRCS = ["gfs", "aifs", "ifs"]  # the same-rows comparison (HRRR stops at 48 hours)
MARGIN = 0.03  # hPa
ECMWF_CREDIT = "Contains ECMWF AIFS and IFS data, © ECMWF, CC BY 4.0 (changed: blended with NOAA forecasts)."
FEATURES = (["lead", "solar_hour", "doy_sin", "doy_cos", "lat", "lon"] + [f"{s}_mslp" for s in SRCS]
            + [f"{s}_off" for s in SRCS] + ["spread", "n_src", "base", "trend6", "gfs_t", "gfs_ws"])
F = {k: i for i, k in enumerate(FEATURES)}
PARAMS = {"learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.8,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 4,
          "objective": "huber", "alpha": 1.0}
MAX_ROUNDS = 600


# ---- what the airports measured -----------------------------------------------------

def slp_hours(text):
    """{unix hour: hPa} at 00/06/12/18Z from one GHCN-hourly station-year file: the report nearest
    each hour (within 30 minutes) that carries a sea-level pressure passing NOAA's checks."""
    lines = text.split("\n")
    head = lines[0].split("|")
    try:
        di, pi, qi = head.index("DATE"), head.index("sea_level_pressure"), head.index("sea_level_pressure_Quality_Code")
    except ValueError:
        return {}
    out, best = {}, {}
    for ln in lines[1:]:
        r = ln.split("|")
        if len(r) <= qi or not r[pi]:
            continue
        q = r[qi].strip()
        if q in ("3", "7") or q.isalpha():  # failed or suspect
            continue
        try:
            when = dt.datetime.fromisoformat(r[di]).replace(tzinfo=dt.timezone.utc).timestamp()
            p = float(r[pi])
        except ValueError:
            continue
        hour = round(when / 3600)
        off = abs(when - hour * 3600)
        if hour % 6 or off > 1800 or best.get(hour, 1e9) <= off or not 870 < p < 1090:
            continue
        best[hour], out[hour] = off, p
    return out


def build_year(stations, year, log=print):
    """(S[hour, airport] float32 hPa, hours) for a year."""
    def one(i):
        try:
            return i, slp_hours(get(f"{GHCNH}/{year}/psv/GHCNh_{ghcnh_id(stations[i])}_{year}.psv").decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001  an airport missing a year is fine
            return i, {}
    t0 = int(dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc).timestamp() // 3600)
    t1 = int(dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc).timestamp() // 3600)
    hours = np.arange(t0, t1, 6)
    S = np.full((len(hours), len(stations)), np.nan, dtype=np.float32)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for i, got in pool.map(one, range(len(stations))):
            for h, p in got.items():
                if t0 <= h < t1:
                    S[(h - t0) // 6, i] = p
    log(f"slp-{year}: {int(np.isfinite(S).sum()):,} measured hours at {int(np.isfinite(S).any(axis=0).sum())} airports")
    return S, hours


def collect(data, stations, today=None, log=print):
    """Write slp-YEAR.npz for 2024 to this year (past years once, this year every time)."""
    today = today or dt.date.today()
    made = []
    for year in range(2024, today.year + 1):
        path = os.path.join(data, f"slp-{year}.npz")
        if year < today.year and os.path.exists(path):
            continue
        S, hours = build_year(stations, year, log)
        np.savez_compressed(path, S=S, hours=hours)
        made.append(path)
    return made


# ---- the trees -----------------------------------------------------------------------

def features(A, init_h, lats, lons):
    """X[run * lead * place, FEATURES] from A[run, lead, place, COLS] (ml.stage2)."""
    nr, nl, npl, _ = A.shape
    init = np.repeat(np.asarray(init_h, dtype=np.int64), nl * npl)
    lead = np.tile(np.repeat(np.array(LEADS[:nl], dtype=np.float32), npl), nr)
    lat = np.tile(np.asarray(lats, dtype=np.float32), nr * nl)
    lon = np.tile(np.asarray(lons, dtype=np.float32), nr * nl)
    valid = init + lead.astype(np.int64)
    doy = ((valid // 24) % 365.25).astype(np.float32)
    P = np.stack([A[..., C[f"{s}_mslp"]] for s in SRCS], axis=-1).astype(np.float64)  # run, lead, place, src
    n = np.isfinite(P).sum(axis=-1)
    with np.errstate(invalid="ignore"):
        base = np.where(n > 0, np.nansum(P, axis=-1) / np.maximum(n, 1), np.nan)
        spread = np.where(n > 1, np.nanmax(np.where(np.isfinite(P), P, -1e9), axis=-1) - np.nanmin(np.where(np.isfinite(P), P, 1e9), axis=-1), np.nan)
    trend = np.full(base.shape, np.nan)
    trend[:, 1:] = base[:, 1:] - base[:, :-1]  # the 6 hours before: falling or rising
    cols = {"lead": lead, "solar_hour": ((valid % 24) + lon / 15) % 24, "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25), "lat": lat, "lon": lon, "spread": spread.reshape(-1),
            "n_src": n.reshape(-1), "base": base.reshape(-1), "trend6": trend.reshape(-1),
            "gfs_t": A[..., C["gfs_t"]].reshape(-1), "gfs_ws": A[..., C["gfs_ws"]].reshape(-1)}
    for i, s in enumerate(SRCS):
        cols[f"{s}_mslp"] = P[..., i].reshape(-1)
        cols[f"{s}_off"] = (P[..., i] - base).reshape(-1)
    X = np.column_stack([np.asarray(cols[k], dtype=np.float64) for k in FEATURES])
    return X  # float64: pressures near 1000 hPa differ in the second decimal


def load(data, stations, lats, lons, every=1, log=print):
    """X, measured hPa, run hour, lead, place for every stored airport row that has a measurement."""
    truth = {}
    for p in sorted(glob.glob(os.path.join(data, "slp-*.npz"))):
        z = np.load(p)
        for i, h in enumerate(z["hours"]):
            truth[int(h)] = z["S"][i]
    n_air = len(stations)
    Xs, ys, ini, lead, place = [], [], [], [], []
    for p in sorted(glob.glob(os.path.join(data, "s2-*.npz"))):
        z = np.load(p)
        A = z["A"][::every, :, :n_air]
        days = [dt.date.fromisoformat(str(d)) for d in z["days"]][::every]
        init_h = np.array([int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() // 3600) for d in days])
        nr, nl, npl, _ = A.shape
        y = np.full((nr, nl, npl), np.nan, dtype=np.float32)
        for r in range(nr):
            for li, h in enumerate(LEADS):
                t = truth.get(int(init_h[r]) + h)
                if t is not None:
                    y[r, li] = t
        k = np.isfinite(y.reshape(-1))
        Xs.append(features(A, init_h, lats[:n_air], lons[:n_air])[k])
        ys.append(y.reshape(-1)[k])
        ini.append(np.repeat(init_h, nl * npl)[k])
        lead.append(np.tile(np.repeat(np.array(LEADS), npl), nr)[k].astype(np.int16))
        place.append(np.tile(np.arange(npl), nr * nl)[k].astype(np.int16))
        del A, z
    log(f"pressure: {sum(len(v) for v in ys):,} airport rows with a measurement")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ini), np.concatenate(lead), np.concatenate(place)


def mae(a):
    a = a[np.isfinite(a)]
    return round(float(np.abs(a).mean()), 3) if a.size else None


def score(pred, y, X, lead):
    """Average miss (hPa) of ours, each model and the plain average on the same rows, by lead. Each
    model is scored on the rows where it has a value; `best` is the lowest of them at that lead."""
    def row(m):
        r = {"mix": mae(pred[m] - y[m]), "average": mae(X[m, F["base"]] - y[m]), "rows": int(m.sum())}
        for s in SRCS:
            r[s] = mae(X[m, F[f"{s}_mslp"]] - y[m])
        single = [r[s] for s in SRCS if r[s] is not None]
        r["best"] = min(single) if single else None
        return r
    out = row(np.ones(len(y), bool))
    out["byLead"] = {name: row((lead >= lo) & (lead <= hi)) for lo, hi, name in LEAD_BUCKETS if ((lead >= lo) & (lead <= hi)).any()}
    # The same rows for everyone: only where the GFS, ECMWF IFS and ECMWF AIFS all have a value (HRRR
    # stops at 48 hours, so it is left out here), so no forecast is scored on easier rows than another.
    same = np.all([np.isfinite(X[:, F[f"{s}_mslp"]]) for s in SAME_SRCS], axis=0)
    out["sameRows"] = {"models": SAME_SRCS, **row(same),
                       "byLead": {name: row(same & (lead >= lo) & (lead <= hi)) for lo, hi, name in LEAD_BUCKETS if (same & (lead >= lo) & (lead <= hi)).any()}}
    return out


def headline(rep, new):
    """The claim in plain words, with its scope: day 1 on the full held-back test, at airports never
    learned from, and on the same rows for every model."""
    def pct(r):
        return None if not r or r.get("mix") is None or not r.get("best") else round(100 * (1 - r["mix"] / r["best"]))
    d1, n1, s1 = rep["byLead"].get("day 1"), new["byLead"].get("day 1"), rep.get("sameRows", {}).get("byLead", {}).get("day 1")
    parts = []
    if pct(d1) is not None:
        parts.append(f"{pct(d1)}% smaller day-1 miss than the best single model on the held-back weeks ({d1['mix']} vs {d1['best']} hPa, {d1['rows']:,} airport rows)")
    if pct(n1) is not None:
        parts.append(f"{pct(n1)}% at airports it never learned from ({n1['mix']} vs {n1['best']} hPa)")
    if pct(s1) is not None:
        parts.append(f"{pct(s1)}% when every model is scored on the same rows ({s1['mix']} vs {s1['best']} hPa)")
    return "; ".join(parts) + ". Measured at airport barometers; the map and spot file round to whole hPa." if parts else None


def passes(rep):
    rows = list(rep["byLead"].values())
    return bool(rows) and all(r["mix"] is not None and r["best"] is not None and r["mix"] <= r["best"] - MARGIN for r in rows)


def fit(X, resid, rows, val, rounds=None):
    import lightgbm as lgb
    d = lgb.Dataset(X[rows], resid[rows], feature_name=FEATURES, free_raw_data=True)
    if rounds is None:
        b = lgb.train(PARAMS, d, MAX_ROUNDS, valid_sets=[lgb.Dataset(X[val], resid[val], reference=d)],
                      callbacks=[lgb.early_stopping(40, verbose=False)])
        return b, max(60, b.best_iteration or MAX_ROUNDS)
    return lgb.train(PARAMS, d, rounds), rounds


def predict(b, X, rounds=None):
    return X[:, F["base"]] + b.predict(X, num_iteration=rounds)


def train(data, stations, out_path, every=1, log=print):
    from ml.stage2 import load_places
    lats, lons = load_places(stations)
    X, y, init, lead, place = load(data, stations, np.asarray(lats), np.asarray(lons), every, log)
    ok = np.isfinite(y) & np.isfinite(X[:, F["base"]]) & (X[:, F["n_src"]] >= 2)
    resid = (y - X[:, F["base"]]).astype(np.float32)
    test, gap, newp = is_test(init), near_test(init), place % 5 == 0
    tr = ok & ~test & ~gap
    cut = np.quantile(init[tr], 0.9)
    fitr, val = tr & (init < cut), tr & (init >= cut)
    b, rounds = fit(X, resid, fitr, val)
    sel = ok & test
    rep = score(predict(b, X[sel], rounds), y[sel], X[sel], lead[sel])
    bn, _ = fit(X, resid, fitr & ~newp, None, rounds)
    seln = sel & newp
    new = score(predict(bn, X[seln]), y[seln], X[seln], lead[seln])
    ok_pass = passes(rep)
    log(f"pressure held back ({int(sel.sum()):,} rows): ours {rep['mix']} hPa, average {rep['average']}, best single {rep['best']}; by lead "
        + json.dumps({k: (v['mix'], v['best']) for k, v in rep['byLead'].items()}) + f"; new airports {new['mix']} vs {new['best']}; passes {ok_pass}")
    full, _ = fit(X, resid, ok, None, rounds)
    first = dt.datetime.fromtimestamp(int(init.min()) * 3600, dt.timezone.utc).date()
    last = dt.datetime.fromtimestamp(int(init.max()) * 3600, dt.timezone.utc).date()
    model = {"version": 1, "kind": "LightGBM correction to the average sea-level pressure of GFS, ECMWF IFS, ECMWF AIFS and HRRR",
             "trained": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "trainedThrough": last.isoformat(),
             "from": first.isoformat(), "gapDays": GAP_DAYS, "features": FEATURES, "credit": ECMWF_CREDIT,
             "report": {"rows": int(ok.sum()), "headline": headline(rep, new), "heldBack": rep, "newPlaces": new, "rounds": rounds,
                        "margin": MARGIN, "passes": ok_pass}}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(os.path.splitext(out_path)[0] + "-report.json", "w") as f:
        json.dump(model, f, indent=1)
    with open(out_path, "w") as f:
        json.dump({"features": FEATURES, "trees": full.model_to_string(), "passes": ok_pass, "trainedThrough": last.isoformat()}, f)
    log(f"saved {out_path}; passes: {ok_pass}")
    return model
