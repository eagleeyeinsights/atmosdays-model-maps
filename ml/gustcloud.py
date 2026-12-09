"""AtmosDays AI wind gusts and cloud cover: stage 2's second pair of fields.

Same history as the rain trees (ml/stage2.py: every third 00Z run since March 2024 at 1,906
places, truth from NOAA's URMA analysis, which has gusts and cloud from mid-April 2024). For
each field the trees learn how far NOAA's blend (NBM) ends up from what happened, given what the
GFS, ECMWF IFS, HRRR (first 48 hours) and, for cloud, ECMWF's AI model say alongside it. The
forecast is NBM plus that correction (the other models' average where NBM is missing).

  gust   mph, the strongest gust in the analysis hour
  tcc    % of the sky covered

A field ships only if it beats NBM by a real margin at every lead on the held-back two-week
blocks (the same blocks, gap and new-places check as the mix and the rain trees).

Uses ECMWF IFS and AIFS open data: "Contains ECMWF data, © ECMWF, CC BY 4.0".
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os

import numpy as np

from ml.data import LEADS
from ml.mix import GAP_DAYS, LEAD_BUCKETS, is_test, near_test
from ml.stage2 import C, SRCS, TC

TARGETS = {"gust": {"unit": "mph", "margin": 0.05, "lo": 0.0, "hi": 150.0},
           "tcc": {"unit": "%", "margin": 0.3, "lo": 0.0, "hi": 100.0}}
ECMWF_CREDIT = "Contains ECMWF AIFS and IFS data, © ECMWF, CC BY 4.0 (changed: blended with NOAA forecasts)."
SRC_VALS = ["gust", "ws", "tcc", "dep"]  # dep = temperature minus dew point: how dry the air is
FEATURES = (["lead", "solar_hour", "doy_sin", "doy_cos", "lat", "lon"]
            + [f"{s}_{v}" for s in SRCS for v in SRC_VALS]
            + ["nbm_pop6", "p6_mean", "gust_mean", "gust_max", "gust_n", "tcc_mean", "tcc_spread", "tcc_n", "base_gust", "base_tcc"])
F = {k: i for i, k in enumerate(FEATURES)}
PARAMS = {"learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 400, "feature_fraction": 0.8,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 4,
          "objective": "huber", "alpha": 1.0}
MAX_ROUNDS = 600
KEEP = 0.4  # the share of rows kept, picked at random (a free runner's memory)


def _mean(cols):
    """Average over the sources that have a value (blank where none does), and how many do."""
    a = np.stack(cols, axis=-1)
    n = np.isfinite(a).sum(axis=-1)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, np.nansum(a, axis=-1) / np.maximum(n, 1), np.nan), n


def features(A, init_h, lats, lons):
    """X[run * lead * place, FEATURES] from A[run, lead, place, COLS] (ml.stage2), runs at init_h (hours since 1970)."""
    nr, nl, npl, _ = A.shape
    init = np.repeat(np.asarray(init_h, dtype=np.int64), nl * npl)
    lead = np.tile(np.repeat(np.array(LEADS[:nl], dtype=np.float32), npl), nr)
    lat = np.tile(np.asarray(lats, dtype=np.float32), nr * nl)
    lon = np.tile(np.asarray(lons, dtype=np.float32), nr * nl)
    valid = init + lead.astype(np.int64)
    doy = ((valid // 24) % 365.25).astype(np.float32)
    flat = lambda k: A[..., C[k]].reshape(-1)  # noqa: E731
    cols = {"lead": lead, "solar_hour": ((valid % 24) + lon / 15) % 24, "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25), "lat": lat, "lon": lon, "nbm_pop6": flat("nbm_pop6")}
    for s in SRCS:
        for v in ("gust", "ws", "tcc"):
            cols[f"{s}_{v}"] = flat(f"{s}_{v}")
        cols[f"{s}_dep"] = flat(f"{s}_t") - flat(f"{s}_td")
    cols["p6_mean"], _ = _mean([flat(f"{s}_p6") for s in SRCS])
    others = [cols[f"{s}_gust"] for s in SRCS if s != "nbm"]
    cols["gust_mean"], _ = _mean(others)
    allg = np.stack([cols[f"{s}_gust"] for s in SRCS], axis=-1)
    cols["gust_n"] = np.isfinite(allg).sum(axis=-1).astype(np.float32)
    with np.errstate(invalid="ignore"):
        cols["gust_max"] = np.where(cols["gust_n"] > 0, np.nanmax(np.where(np.isfinite(allg), allg, -1e9), axis=-1), np.nan)
    allc = np.stack([cols[f"{s}_tcc"] for s in SRCS], axis=-1)
    cols["tcc_mean"], n = _mean([cols[f"{s}_tcc"] for s in SRCS if s != "nbm"])
    cols["tcc_n"] = np.isfinite(allc).sum(axis=-1).astype(np.float32)
    with np.errstate(invalid="ignore"):
        hi = np.nanmax(np.where(np.isfinite(allc), allc, -1e9), axis=-1)
        lo = np.nanmin(np.where(np.isfinite(allc), allc, 1e9), axis=-1)
    cols["tcc_spread"] = np.where(cols["tcc_n"] > 1, hi - lo, np.nan)
    # What the correction is added to: NBM, or the others' average where NBM has nothing.
    cols["base_gust"] = np.where(np.isfinite(cols["nbm_gust"]), cols["nbm_gust"], cols["gust_mean"])
    cols["base_tcc"] = np.where(np.isfinite(cols["nbm_tcc"]), cols["nbm_tcc"], cols["tcc_mean"])
    return np.column_stack([np.asarray(cols[k], dtype=np.float32) for k in FEATURES])


def load(data, lats, lons, every=1, log=print, keep=KEEP):
    """X, what happened {"gust", "tcc"}, run hour, lead, place for a random share of the stored rows."""
    rng = np.random.default_rng(20261209)
    truth = {k: {} for k in TARGETS}
    for p in sorted(glob.glob(os.path.join(data, "truth-*.npz"))):
        z = np.load(p)
        for k in TARGETS:
            col = np.ascontiguousarray(z["T"][:, :, TC[k]])  # a copy of the one column: slices would hold every file whole
            for i, h in enumerate(z["hours"]):
                truth[k][int(h)] = col[i]
    Xs, ys, ini, lead, place = [], {k: [] for k in TARGETS}, [], [], []
    for p in sorted(glob.glob(os.path.join(data, "s2-*.npz"))):
        z = np.load(p)
        A = z["A"][::every]
        days = [dt.date.fromisoformat(str(d)) for d in z["days"]][::every]
        init_h = np.array([int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() // 3600) for d in days])
        nr, nl, npl, _ = A.shape
        y = {k: np.full((nr, nl, npl), np.nan, dtype=np.float32) for k in TARGETS}
        for r in range(nr):
            for li, h in enumerate(LEADS):
                for k in TARGETS:
                    t = truth[k].get(int(init_h[r]) + h)
                    if t is not None:
                        y[k][r, li] = t
        k_ = rng.random(nr * nl * npl) < keep
        k_ &= np.isfinite(y["gust"].reshape(-1)) | np.isfinite(y["tcc"].reshape(-1))
        Xs.append(features(A, init_h, lats, lons)[k_])
        for k in TARGETS:
            ys[k].append(y[k].reshape(-1)[k_])
        ini.append(np.repeat(init_h, nl * npl)[k_])
        lead.append(np.tile(np.repeat(np.array(LEADS), npl), nr)[k_].astype(np.int16))
        place.append(np.tile(np.arange(npl), nr * nl)[k_].astype(np.int16))
        del A, z
        log(f"  {os.path.basename(p)}: {nr} runs")
    return (np.concatenate(Xs), {k: np.concatenate(v) for k, v in ys.items()}, np.concatenate(ini),
            np.concatenate(lead), np.concatenate(place))


def mae(a):
    a = a[np.isfinite(a)]
    return round(float(np.abs(a).mean()), 3) if a.size else None


def score(pred, y, nbm, lead):
    """Average miss of ours and NBM's on the same rows, overall and by lead."""
    out = {"mix": mae(pred - y), "nbm": mae(nbm - y), "rows": int(len(y)), "byLead": {}}
    for lo, hi, name in LEAD_BUCKETS:
        m = (lead >= lo) & (lead <= hi)
        if m.any():
            out["byLead"][name] = {"mix": mae(pred[m] - y[m]), "nbm": mae(nbm[m] - y[m]), "rows": int(m.sum())}
    return out


def passes(rep, margin):
    """Beats NBM by the margin at every lead."""
    rows = list(rep["byLead"].values())
    return bool(rows) and all(r["mix"] is not None and r["nbm"] is not None and r["mix"] <= r["nbm"] - margin for r in rows)


def fit(X, resid, rows, val, rounds=None):
    import lightgbm as lgb
    d = lgb.Dataset(X[rows], resid[rows], feature_name=FEATURES, free_raw_data=True)
    if rounds is None:
        b = lgb.train(PARAMS, d, MAX_ROUNDS, valid_sets=[lgb.Dataset(X[val], resid[val], reference=d)],
                      callbacks=[lgb.early_stopping(40, verbose=False)])
        return b, max(60, b.best_iteration or MAX_ROUNDS)
    return lgb.train(PARAMS, d, rounds), rounds


def predict(booster, X, target, rounds=None):
    spec = TARGETS[target]
    return np.clip(X[:, F[f"base_{target}"]] + booster.predict(X, num_iteration=rounds), spec["lo"], spec["hi"])


def train(data, stations, out_path, every=1, log=print):
    from ml.stage2 import load_places
    lats, lons = load_places(stations)
    X, ys, init, lead, place = load(data, lats, lons, every, log)
    test, gap, newp = is_test(init), near_test(init), place % 5 == 0
    first = dt.datetime.fromtimestamp(int(init.min()) * 3600, dt.timezone.utc).date()
    last = dt.datetime.fromtimestamp(int(init.max()) * 3600, dt.timezone.utc).date()
    report, native = {}, {"features": FEATURES, "targets": {}, "passes": {}, "trainedThrough": last.isoformat()}
    for k, spec in TARGETS.items():
        y, base, nbm = ys[k], X[:, F[f"base_{k}"]], X[:, F[f"nbm_{k}"]]
        ok = np.isfinite(y) & np.isfinite(base) & np.isfinite(nbm)
        resid = (y - base).astype(np.float32)
        tr = ok & ~test & ~gap
        cut = np.quantile(init[tr], 0.9)
        fitr, val = tr & (init < cut), tr & (init >= cut)
        b, rounds = fit(X, resid, fitr, val)
        sel = ok & test
        rep = score(predict(b, X[sel], k, rounds), y[sel], nbm[sel], lead[sel])
        bn, _ = fit(X, resid, fitr & ~newp, None, rounds)
        seln = sel & newp
        new = score(predict(bn, X[seln], k), y[seln], nbm[seln], lead[seln])
        ok_pass = passes(rep, spec["margin"])
        log(f"{k} held back ({int(sel.sum()):,} rows): ours {rep['mix']} vs NBM {rep['nbm']} {spec['unit']}; by lead "
            + json.dumps({n: (v['mix'], v['nbm']) for n, v in rep['byLead'].items()}) + f"; new places {new['mix']} vs {new['nbm']}; passes {ok_pass}")
        full, _ = fit(X, resid, ok, None, rounds)
        report[k] = {"rows": int(ok.sum()), "heldBack": rep, "newPlaces": new, "rounds": rounds, "margin": spec["margin"],
                     "unit": spec["unit"], "passes": ok_pass}
        native["targets"][k] = full.model_to_string()
        native["passes"][k] = ok_pass
    model = {"version": 1, "kind": "LightGBM corrections to NBM gusts and cloud cover from GFS, ECMWF AIFS, ECMWF IFS and HRRR",
             "trained": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "trainedThrough": last.isoformat(),
             "from": first.isoformat(), "gapDays": GAP_DAYS, "features": FEATURES, "credit": ECMWF_CREDIT, "report": report}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(os.path.splitext(out_path)[0] + "-report.json", "w") as f:
        json.dump(model, f, indent=1)
    with open(out_path, "w") as f:
        json.dump(native, f)
    log(f"saved {out_path}; passes: {native['passes']}")
    return model
