"""AtmosDays AI rain on a map: the rain trees (ml/rain.py) worked out for the whole lower 48.

For one run, every 6 hours from 6 to 168 hours ahead, on the same 0.1 degree grid as the
rest of AtmosDays AI: read the 6-hour rain and cloud cover from the GFS, ECMWF AIFS, NBM,
ECMWF IFS and (first 48 hours) HRRR, build the same inputs the trees learned from
(ml.rain.features, so the maps and the test can't drift apart), and give each cell a rain
chance (%) and an amount (inches). The whole run is worked out once and kept, because each
hour's inputs include the 6 hours before and after.

Shown only if the trees passed their test against NOAA's blend (`passes` in the model file).
Uses ECMWF AIFS and IFS open data: the AtmosDays AI credit line covers both.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import os
import threading

import numpy as np

from ml.data import LEADS
from ml.stage2 import C, COLS

MODEL_DIR = os.environ.get("AI_MIX_MODELS", "ml-models")
HRRR_HOURS = [h for h in LEADS if h <= 48]
SMOOTH_CELLS = 1.0   # soften the trees' lat/lon steps over ~10 km
MIN_CHANCE = 15      # below this chance no amount is drawn
DETAIL_CELLS = 4.0   # storm detail keeps our amounts over about 25 miles and HRRR's shapes inside that
DETAIL_DOWN, DETAIL_UP = 3.0, 2.0  # HRRR's rain is cut to a third at most and doubled at most

_model = {}
_runs = {}
_run_lock = threading.Lock()
_model_lock = threading.Lock()


def load_model():
    """(features, chance trees, amount trees, passes) or None when not trained yet."""
    with _model_lock:  # several hours ask at once; the others must wait for the file, not see "none"
        return _load_model()


def _load_model():
    if "m" not in _model:
        _model["m"] = None
        try:
            import lightgbm as lgb
            with open(os.path.join(MODEL_DIR, "rain-v1.native.json")) as f:
                m = json.load(f)
            _model["m"] = (m["features"], lgb.Booster(model_str=m["chance"]), lgb.Booster(model_str=m["amount"]), m.get("passes") or {},
                           m.get("calibration"))
        except FileNotFoundError:
            pass
    return _model["m"]


def shown():
    """{"chance": bool, "amount": bool}: what passed its test."""
    m = load_model()
    return {"chance": bool(m and m[3].get("chance")), "amount": bool(m and m[3].get("chance") and m[3].get("amount"))}


# ---- inputs on the grid ------------------------------------------------------------

def _noaa(url, want, pa):
    from render_models import decode, get, idx_spans, ranges_get
    raw = ranges_get(url, dict(idx_spans(get(url + ".idx").decode(), want)))
    return {k: decode(v).sample(pa).ravel() for k, v in raw.items()}


def gfs_hour(run, h, pa):
    from render_models import gfs_url
    acc, now = f"{h - 6}-{h} hour acc fcst", f"{h} hour fcst"
    g = _noaa(gfs_url(run, h), {"p6": lambda v, l, f, r: v == "APCP" and f == acc,
                                "tcc": lambda v, l, f, r: v == "TCDC" and l == "entire atmosphere" and f == now,
                                "tcc_ave": lambda v, l, f, r: v == "TCDC" and l == "entire atmosphere" and "ave" in f}, pa)
    return {"p6": g.get("p6"), "tcc": g.get("tcc", g.get("tcc_ave"))}


def nbm_hour(run, h, pa):
    from render_models import nbm_url
    acc, now = f"{h - 6}-{h} hour acc fcst", f"{h} hour fcst"
    return _noaa(nbm_url(run, h), {"p6": lambda v, l, f, r: v == "APCP" and f == acc and r == "",
                                   "pop6": lambda v, l, f, r: v == "APCP" and f == acc and r.startswith("prob >0.254"),
                                   "tcc": lambda v, l, f, r: v == "TCDC" and l == "surface" and f == now and r == ""}, pa)


def hrrr_hour(run, h, pa):
    from render_models import hrrr_url
    return _noaa(hrrr_url(run, h), {"tp": lambda v, l, f, r: v == "APCP" and f.startswith("0-") and "acc" in f,
                                    "tcc": lambda v, l, f, r: v == "TCDC" and l == "entire atmosphere"}, pa)


def ec_hour(run, h, pa, src):
    """ECMWF rain since the run began (mm) and cloud cover (%)."""
    import eccodes
    from render_models import decode, ec_get, ec_url, ranges_get
    path = ec_url(run, h, src)
    idx = [json.loads(x) for x in ec_get(path + ".index").decode().splitlines() if x.strip()]
    spans = {}
    for r in idx:
        if r["param"] in ("tp", "tcc") and r["param"] not in spans and r.get("levtype") == "sfc":
            spans[r["param"]] = (r["_offset"], r["_offset"] + r["_length"] - 1)
    out = {}
    for k, msg in ranges_get(path + ".grib2", spans, fetch=ec_get).items():
        gid = eccodes.codes_new_from_message(msg)
        try:
            units = eccodes.codes_get(gid, "units")
        finally:
            eccodes.codes_release(gid)
        v = decode(msg).sample(pa).ravel()
        out[k] = v * (1000 if units == "m" else 1) if k == "tp" else v * (1 if units == "%" else 100)
    return out


def six_hourly(by_hour):
    """{hour: {"tp", ...}} -> adds "p6" (rain in the 6 hours before) where both ends are there."""
    for h in sorted(by_hour):
        tp = by_hour[h].get("tp")
        prev = 0.0 if h == 6 else (by_hour.get(h - 6) or {}).get("tp")
        if tp is not None and prev is not None:
            by_hour[h]["p6"] = np.maximum(tp - prev, 0)
    return by_hour


def gather(run, pa, log=print):
    """A[1, lead, cell, COLS] with the rain inputs filled in (everything else blank)."""
    n = len(pa.lats) * len(pa.lons)
    jobs = [("gfs", h, gfs_hour) for h in LEADS] + [("nbm", h, nbm_hour) for h in LEADS] \
        + [("hrrr", h, hrrr_hour) for h in HRRR_HOURS] \
        + [("aifs", h, lambda r, hh, p: ec_hour(r, hh, p, "aifs-single")) for h in LEADS] \
        + [("ifs", h, lambda r, hh, p: ec_hour(r, hh, p, "ifs")) for h in LEADS]
    got = {s: {} for s in ("gfs", "nbm", "hrrr", "aifs", "ifs")}

    def one(job):
        s, h, fn = job
        try:
            return s, h, fn(run, h, pa)
        except Exception as e:  # noqa: BLE001  a missing hour: the trees learned to work without one
            return s, h, e

    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        for s, h, v in pool.map(one, jobs):
            if isinstance(v, Exception):
                log(f"  atmosai rain {run} +{h}h: {s} missing ({v!r})")
            else:
                got[s][h] = v
    for s in ("hrrr", "aifs", "ifs"):
        six_hourly(got[s])
    A = np.full((1, len(LEADS), n, len(COLS)), np.nan, dtype=np.float32)
    for s, hours in got.items():
        for h, g in hours.items():
            li = LEADS.index(h)
            for k, col in (("p6", f"{s}_p6"), ("tcc", f"{s}_tcc"), ("pop6", "nbm_pop6")):
                if g.get(k) is not None and (k != "pop6" or s == "nbm"):
                    A[0, li, :, C[col]] = g[k]
    log(f"atmosai rain {run}: " + ", ".join(f"{s} {len(v)}" for s, v in got.items()) + " hours")
    return A


def smooth(v, ny, nx):
    from scipy.ndimage import gaussian_filter
    c = v.reshape(ny, nx)
    ok = np.isfinite(c)
    num = gaussian_filter(np.where(ok, c, 0.0), SMOOTH_CELLS, mode="nearest")
    den = gaussian_filter(ok.astype(float), SMOOTH_CELLS, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 0.05), num / den, np.nan)


def detail(ours, hrrr, ny, nx):
    """How to turn HRRR's 6-hour rain into ours while keeping its storm shapes: (scale, extra), both
    (ny, nx). Averaged over about 25 miles, HRRR x scale + extra is our amount; inside that the
    lines and cells stay where HRRR puts them. scale is blank where HRRR has no data."""
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(ours) & np.isfinite(hrrr)
    den = np.maximum(gaussian_filter(ok.astype(float), DETAIL_CELLS, mode="nearest"), 1e-6)
    a = gaussian_filter(np.where(ok, ours, 0.0), DETAIL_CELLS, mode="nearest") / den
    b = gaussian_filter(np.where(ok, hrrr, 0.0), DETAIL_CELLS, mode="nearest") / den
    scale = np.clip((a + 0.005) / (b + 0.005), 1 / DETAIL_DOWN, DETAIL_UP)
    extra = np.maximum(a - b * scale, 0.0)  # we expect rain where HRRR is nearly dry: kept, without detail
    extra = np.where(extra < 0.01, 0.0, extra)
    return np.where(ok, scale, np.nan).reshape(ny, nx), np.where(ok, extra, np.nan).reshape(ny, nx)


def whole_run(run, pa, log=print):
    """{hour: {"pop": % (ny, nx), "rain": inches in 6 hours, "total": inches since the run began}}, kept per run.
    The first 48 hours also carry "scale" and "extra" (see detail) for the storm-detail maps."""
    with _run_lock:  # the map job asks from several hours at once: work it out once
        if run not in _runs:
            _runs.clear()
            _runs[run] = _whole_run(run, pa, log)
        return _runs[run]


def _whole_run(run, pa, log):
    from ml.rain import F, FEATURES, calibrated, features
    feats, cb, ab, _, cal = load_model()
    if list(feats) != list(FEATURES):
        raise RuntimeError("the rain trees were trained on different inputs than this code builds; retrain")
    ny, nx = len(pa.lats), len(pa.lons)
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    A = gather(run, pa, log)
    init = int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)
    X = features(A, [init], lat.ravel(), lon.ravel())
    hrrr6 = {h: A[0, LEADS.index(h), :, C["hrrr_p6"]].astype(float).reshape(ny, nx) / 25.4 for h in HRRR_HOURS}
    del A
    n = ny * nx
    out, total = {}, np.zeros((ny, nx))
    for li, h in enumerate(LEADS):
        Xh = X[li * n:(li + 1) * n]
        blank = Xh[:, F["n_src"]] < 3
        pop = calibrated(cb.predict(Xh), cal) * 100
        amt = np.maximum(ab.predict(Xh), 0) ** 2 / 25.4
        pop[blank], amt[blank] = np.nan, np.nan
        pop, amt = np.clip(smooth(pop, ny, nx), 0, 100), smooth(amt, ny, nx)
        amt = np.where(pop < MIN_CHANCE, 0.0, amt)
        total = total + np.nan_to_num(amt)
        out[h] = {"pop": pop, "rain": amt, "total": np.where(np.isfinite(amt), total, np.nan)}
        if h in hrrr6 and np.isfinite(hrrr6[h]).mean() > 0.5:
            out[h]["scale"], out[h]["extra"] = detail(amt, hrrr6[h], ny, nx)
    return out
