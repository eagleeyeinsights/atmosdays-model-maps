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
MIN_CHANCE = 15      # below this chance no amount is drawn (ml.rain.SHOW_CHANCE, in %)
DETAIL_CELLS = 4.0   # storm detail keeps our amounts over about 25 miles and HRRR's shapes inside that
# HRRR's rain is cut to 0.55 at most and doubled at most. The cut used to go down to a third;
# replayed on 14 days against radar rainfall (2026-12) that left too few heavy cores (0.72 of the
# observed area at half an inch an hour, 0.61 at an inch). 0.55 keeps 0.93 and 0.82 and puts the
# average rain on the observed amount, with the amount over 25 miles still a sixth closer than raw
# HRRR. Raw HRRR draws 1.7 and 2.5 times too much heavy rain. (A floor of 0.6 gave 1.01 and 0.93
# with the average 3% high; 0.5 gave 0.86 and 0.74.) ml/storm_score.py watches these every week.
DETAIL_FLOOR, DETAIL_UP = 0.55, 2.0
# Rain we expect where HRRR is dry ("extra") has no storm shapes, so drawing all of it painted light
# rain over half again as much ground as got wet and filled the gaps between storms. It is drawn as
# rain only where it is likely and more than a trace; the rest is marked "a shower is possible".
SURE_CHANCE, SURE_IN = 50, 0.03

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
                           m.get("calibration"), m.get("amountCalibration"))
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
                                   "tcc": lambda v, l, f, r: v == "TCDC" and l == "surface" and f == now and r == "",
                                   # what kind of precipitation (chance of each, %), thunder in the 6 hours (%), inches of snow per inch of water
                                   "p_rain": lambda v, l, f, r: v == "PTYPE" and f == now and r.startswith("prob >=1 <2"),
                                   "p_snow": lambda v, l, f, r: v == "PTYPE" and f == now and r.startswith("prob >=5 <7"),
                                   "p_sleet": lambda v, l, f, r: v == "PTYPE" and f == now and r.startswith("prob >=8 <9"),
                                   "p_ice": lambda v, l, f, r: v == "PTYPE" and f == now and r.startswith("prob >=3 <4"),
                                   "tstm": lambda v, l, f, r: v == "TSTM" and f == acc,
                                   "slr": lambda v, l, f, r: v == "SNOWLR" and f == now and r == "",
                                   "asnow": lambda v, l, f, r: v == "ASNOW" and f == acc and r == ""}, pa)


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


def hrrr_standin(run, h, pa):
    """HRRR's rain in the 6 hours ending at hour h of this run, read from the run 6 hours earlier
    (its hours h and h + 6), for when this run's own files are missing. {"p6", "tcc"?}."""
    from ml.storm_grid import earlier_run
    if h + 6 > HRRR_HOURS[-1]:
        raise LookupError("the earlier run doesn't reach this hour")
    old = earlier_run(run)
    end, start = hrrr_hour(old, h + 6, pa), hrrr_hour(old, h, pa)
    out = {"p6": np.maximum(end["tp"] - start["tp"], 0)}
    if end.get("tcc") is not None:
        out["tcc"] = end["tcc"]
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
    for h in HRRR_HOURS:
        if (got["hrrr"].get(h) or {}).get("p6") is None:
            try:
                got["hrrr"][h] = {**(got["hrrr"].get(h) or {}), **hrrr_standin(run, h, pa)}
                log(f"  atmosai rain {run} +{h}h: HRRR's 6 hours taken from the run 6 hours earlier")
            except Exception as e:  # noqa: BLE001  no stand-in either: the trees work without HRRR, the map turns smooth
                log(f"  atmosai rain {run} +{h}h: no HRRR stand-in ({e!r})")
    A = np.full((1, len(LEADS), n, len(COLS)), np.nan, dtype=np.float32)
    for s, hours in got.items():
        for h, g in hours.items():
            li = LEADS.index(h)
            for k, col in (("p6", f"{s}_p6"), ("tcc", f"{s}_tcc"), ("pop6", "nbm_pop6")):
                if g.get(k) is not None and (k != "pop6" or s == "nbm"):
                    A[0, li, :, C[col]] = g[k]
    log(f"atmosai rain {run}: " + ", ".join(f"{s} {len(v)}" for s, v in got.items()) + " hours")
    kinds = {h: {k: g[k] for k in ("p_rain", "p_snow", "p_sleet", "p_ice", "tstm", "slr", "asnow") if g.get(k) is not None}
             for h, g in got["nbm"].items()}
    return A, kinds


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
    scale = np.clip((a + 0.005) / (b + 0.005), DETAIL_FLOOR, DETAIL_UP)
    extra = np.maximum(a - b * scale, 0.0)  # we expect rain where HRRR is nearly dry: kept, without detail
    extra = np.where(extra < 0.01, 0.0, extra)
    return np.where(ok, scale, np.nan).reshape(ny, nx), np.where(ok, extra, np.nan).reshape(ny, nx)


def sure_extra(pop, extra):
    """The part of the extra rain that is drawn as rain: likely (SURE_CHANCE) and more than a trace."""
    return np.where(np.isfinite(extra), np.where((pop >= SURE_CHANCE) & (extra >= SURE_IN), extra, 0.0), np.nan)


THUNDER_CHANCE = 30  # NOAA's 6-hour thunderstorm chance (%) that puts "storms" on a day


def kind_codes(pop, amt, k, ny, nx):
    """What falls in the 6 hours, from NOAA's blend (used past the 48 hours HRRR covers): 0 nothing,
    1 rain, 2 snow, 3 sleet, 4 freezing rain (the likeliest type), plus 8 where thunder is likely.
    Only where we expect something (our chance at least MIN_CHANCE and a measurable amount)."""
    probs = np.stack([np.nan_to_num(k[x]).reshape(ny, nx) for x in ("p_rain", "p_snow", "p_sleet", "p_ice")])
    code = (np.argmax(probs, axis=0) + 1).astype(float)
    wet = (pop >= MIN_CHANCE) & (np.nan_to_num(amt) >= 0.01) & (probs.max(axis=0) > 0)
    code = np.where(wet, code, 0.0)
    if "tstm" in k:
        code = code + np.where(wet & (np.nan_to_num(k["tstm"]).reshape(ny, nx) >= THUNDER_CHANCE), 8.0, 0.0)
    return np.where(np.isfinite(pop), code, np.nan)


def whole_run(run, pa, log=print):
    """{hour: {"pop": % (ny, nx), "rain": inches in 6 hours, "total": inches since the run began}}, kept per run.
    The first 48 hours also carry "scale", "extra" (see detail) and "sure" (see sure_extra) for the storm-detail maps."""
    with _run_lock:  # the map job asks from several hours at once: work it out once
        if run not in _runs:
            _runs.clear()
            _runs[run] = _whole_run(run, pa, log)
        return _runs[run]


def _whole_run(run, pa, log):
    from ml.rain import F, FEATURES, calibrated, expected_amount, features, shown_amount
    feats, cb, ab, _, cal, amount_cal = load_model()
    if list(feats) != list(FEATURES):
        raise RuntimeError("the rain trees were trained on different inputs than this code builds; retrain")
    ny, nx = len(pa.lats), len(pa.lons)
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    A, kinds = gather(run, pa, log)
    init = int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)
    X = features(A, [init], lat.ravel(), lon.ravel())
    hrrr6 = {h: A[0, LEADS.index(h), :, C["hrrr_p6"]].astype(float).reshape(ny, nx) / 25.4 for h in HRRR_HOURS}
    # NOAA's blend at the same cells, for the live rain scoreboard (ml/rainlive.py)
    nbm = {h: (A[0, li, :, C["nbm_p6"]].astype(float).reshape(ny, nx) / 25.4, A[0, li, :, C["nbm_pop6"]].astype(float).reshape(ny, nx))
           for li, h in enumerate(LEADS)}
    del A
    n = ny * nx
    out, total, snow_total = {}, np.zeros((ny, nx)), np.zeros((ny, nx))
    # A cell that misses a 6-hour piece (fewer than 3 forecasts had it) gets no running total from then
    # on: adding nothing for the gap would show a total that is too low with no sign of it.
    from ml import phase3d_grid
    prepared = phase3d_grid.prepared(run, pa, log)
    gap, snow_gap = np.zeros((ny, nx), bool), np.zeros((ny, nx), bool)
    for li, h in enumerate(LEADS):
        Xh = X[li * n:(li + 1) * n]
        blank = Xh[:, F["n_src"]] < 3
        pop = calibrated(cb.predict(Xh), cal) * 100
        # the trees' typical amount -> the amount to expect, so totals add up to what is measured
        every = expected_amount(np.maximum(ab.predict(Xh), 0) ** 2, amount_cal, h) / 25.4
        pop[blank], every[blank] = np.nan, np.nan
        # Only the displayed six-hour probability can change. Keep the previously
        # verified amount, running totals, phase, and storm products on their own path.
        display = phase3d_grid.rain(prepared, h, Xh, pop, log)
        changed = display is not pop
        pop, every = np.clip(smooth(pop, ny, nx), 0, 100), smooth(every, ny, nx)
        # Nothing is drawn where rain is unlikely, on the 6-hour maps and in the running total: keeping
        # those small amounts painted a trace of rain over every dry region by the end of the week.
        amt = shown_amount(pop, every)
        gap |= ~np.isfinite(amt)
        total = total + np.nan_to_num(amt)
        chance = (np.clip(smooth(display, ny, nx), 0, 100)
                  if prepared and 48 < h <= 120 else pop)
        out[h] = {"pop": chance, "rain": amt, "total": np.where(gap, np.nan, total), "nbm_rain": nbm[h][0], "nbm_pop": nbm[h][1]}
        if prepared and 48 < h <= 120 and display is not None and changed:
            out[h]["priorPop"] = pop
        k = kinds.get(h) or {}
        # Snow isn't learned yet (that needs a winter of measured snowfall): the snow maps and the
        # spot file's snow are NOAA's blended snowfall (NBM ASNOW) and nothing else, so the "NOAA
        # blended snowfall" label is always true. Where NOAA has no snowfall the cell is blank.
        # (Working it out from our water amount x NOAA's chance of snow x snow ratio ran 30 to 100%
        # above NOAA in tests, so it is not used as a stand-in.)
        if "asnow" in k:
            snow_all = k["asnow"].reshape(ny, nx) * 39.3701
            snow = np.where(snow_all < 0.05, 0.0, snow_all)
            snow_gap |= ~np.isfinite(snow_all)
            snow_total = snow_total + np.nan_to_num(snow_all)
            out[h]["snow"], out[h]["snow_total"] = snow, np.where(snow_gap, np.nan, snow_total)
        else:
            snow_gap[:] = True  # NOAA's snowfall missing for these 6 hours: no running total past them
        if all(x in k for x in ("p_rain", "p_snow", "p_sleet", "p_ice")):
            out[h]["wx"] = kind_codes(pop, amt, k, ny, nx)
        if h in hrrr6 and np.isfinite(hrrr6[h]).mean() > 0.5:
            out[h]["scale"], out[h]["extra"] = detail(amt, hrrr6[h], ny, nx)
            out[h]["sure"] = sure_extra(pop, out[h]["extra"])
    return out
