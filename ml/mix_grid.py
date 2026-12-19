"""AtmosDays AI on a map: the mix (ml/mix.py) worked out for the whole lower 48.

For each 00Z and 12Z run, once the GFS, ECMWF's AI model (AIFS) and NOAA's blend
(NBM) all have that run out to 7 days, every 6 hours from 6 to 168 hours ahead:

  1. read 2 m temperature, dew point and 10 m wind from each (byte ranges only) onto
     the same 0.1 degree grid the website reads spots from (600 x 290 cells);
  2. correct the GFS with the place-learning trees, then mix the three with the mix
     trees (LightGBM's own format: about a second per hour for the whole grid);
  3. draw temperature, feels like, dew point and wind maps, and save every cell's
     numbers (one byte each) so the website's forecast for any spot matches the maps.

A field goes on the maps only if the mix at least tied NOAA's blend on the held-back
days (`passes` in the mix model). The trained files come from the place-forecast job,
encrypted with the upload key; without them this model is skipped.

Uses ECMWF AIFS open data: anything that shows these maps or numbers carries
"Contains ECMWF AIFS data, © ECMWF, CC BY 4.0".
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import threading

import numpy as np

MODEL_DIR = os.environ.get("AI_MIX_MODELS", "ml-models")
HOURS = list(range(6, 169, 6))
# The storm-detail maps (ml/storm_grid.py) are hourly for the 48 hours HRRR covers; everything else is 6-hourly.
RUN_HOURS = sorted(set(range(1, 49)) | set(HOURS))
# The website reads one spot's numbers with one small read: [cell][field][hour], one byte each.
GRID = {"west": -126.0, "south": 21.5, "step": 0.1, "nx": 600, "ny": 290,
        # tlo/thi, wlo/whi, glo/ghi: how far below / above the temperature, wind and gust numbers the 80% range reaches (ml/conf_grid.py)
        "fields": ["t", "td", "ws", "pop", "rain", "wx", "gust", "sky", "mslp", "snow", "tlo", "thi", "wlo", "whi", "glo", "ghi", "mix3b"],  # bit mask per cell/hour: 1 temperature, 2 dew point, 4 wind
        "offsets": {"t": 80, "td": 80, "ws": 0, "pop": 0, "rain": 0, "wx": 0, "gust": 0, "sky": 0, "mslp": -900, "snow": 0,  # pressure is stored as hPa - 900
                    "tlo": 0, "thi": 0, "wlo": 0, "whi": 0, "glo": 0, "ghi": 0, "mix3b": 0},
        # snow in tenths of an inch; rain in hundredths of an inch (6 hours ending at each hour); range reaches in fifths of a degree / mph
        "scales": {"rain": 100, "snow": 10, "tlo": 5, "thi": 5, "wlo": 5, "whi": 5, "glo": 5, "ghi": 5},
        # 254 is the top of a byte: a stored 254 means "this much or more" (2.54+ in of rain, 25.4+ in of snow in 6 hours)
        "atLeast": {"rain": 254, "snow": 254},
        # wx (first 48 hours): what falls in the 6 hours: 0 nothing, 1 rain, 2 snow, 3 sleet, 4 freezing rain, +8 with lightning
        "missing": 255, "units": {"t": "F", "td": "F", "ws": "mph", "pop": "%", "rain": "in", "wx": "code", "gust": "mph", "sky": "%", "mslp": "hPa", "snow": "in",
                                    "tlo": "F", "thi": "F", "wlo": "mph", "whi": "mph", "glo": "mph", "ghi": "mph"}}
# Past this hour the rain maps carry no single storms (HRRR ends); the website and the app say so on those hours.
DETAIL_THROUGH = 48
OUTLOOK_NOTE = "Broad outlook: single storms are not drawn this far ahead."
CREDIT = "Contains ECMWF AIFS and IFS data, © ECMWF, CC BY 4.0. NOAA GFS, NBM and HRRR."
NOTE = ("AtmosDays AI combines forecasts from NOAA and ECMWF with trees trained on past forecasts at US airports. "
        "Gusts and cloud cover are NOAA's blend corrected by trees that also read the GFS, ECMWF and HRRR. Rain amounts are liquid equivalent (rain plus melted snow and ice). Snowfall is NOAA's blended snowfall, as NOAA gives it (ours needs a winter of measured snow to learn from). Sea-level pressure is the GFS, ECMWF and HRRR average corrected by trees that learned from airport barometers. Rain chance and amount come from another set of trees that also read ECMWF's main model and "
        "NOAA's HRRR, tested against NOAA's blend at 1,900 places. Hours 1 to 48: the hourly maps take each "
        "storm's shape, the rain, snow or ice type and the lightning (black outline) from the HRRR and the amounts from "
        "our trees. Computer radar shows HRRR simulated composite reflectivity each hour through hour 48, "
        "with rain echoes adjusted toward our forecast where possible. Individual storms can shift in time and place. "
        "Thin green stripes: a shower is possible there, but the HRRR places none. Nearby storm chance uses three or four distinct HRRR runs through hour 36. A missing hour can mean too few runs. The threshold is 0.1 inch of liquid equivalent within about 25 miles in one hour. Past 48 hours the rain maps "
        "are a broad outlook: no model can place single storms that far ahead, so none are drawn, and the type comes from NOAA's blend. Relative humidity uses the blended temperature and dew point. "
        "Every six hours, upper-air maps and precipitable water use an equal blend of GFS and ECMWF AIFS. "
        "Anomalies compare that blend with the 2000–2019 GEFS reforecast climate. Surface barbs combine "
        "AtmosDays AI wind speed with the direction of the GFS and AIFS mean wind. The upper-air fields, "
        "water vapor and wind direction are guidance from those models, not trained AtmosDays predictions.")
# (The ECMWF credit goes with the model's "credit"; the website and app show it under the maps.)
MAPS = ["trange", "ptype", "radar", "rain1", "stormnear", "temp", "feels", "dew", "wind", "gust", "sky", "mslp", "pop6", "rain6", "qpf", "snow6", "snow"]
GC_MAPS = {"gust": "gust", "sky": "tcc", "mslp": "mslp"}  # map -> which gust/cloud test it needs (ml/gustcloud.py)
NEEDS = {"trange": ["t_f"], "temp": ["t_f"], "dew": ["td_f"], "wind": ["ws_mph"], "feels": ["t_f", "td_f", "ws_mph"]}
RAIN_MAPS = {"pop6": "chance", "rain6": "amount", "qpf": "amount", "ptype": "amount", "radar": "amount",
             "rain1": "amount", "stormnear": "amount", "snow6": "amount", "snow": "amount"}  # map -> which rain test it needs

_models = {}
_models_lock = threading.Lock()


def load_models():
    """(place-learning native trees, mix native trees, passes) or None when not trained yet."""
    with _models_lock:  # several hours ask at once; the others must wait for the files, not see "none"
        return _load_models()


def _load_models():
    if "m" not in _models:
        _models["m"] = None
        try:
            import lightgbm as lgb
            with open(os.path.join(MODEL_DIR, "local-v1.native.json")) as f:
                loc = json.load(f)
            with open(os.path.join(MODEL_DIR, "mix-v1.native.json")) as f:
                mix = json.load(f)
            boost = lambda d: {k: lgb.Booster(model_str=v) for k, v in d["targets"].items()}  # noqa: E731
            _models["m"] = (loc["features"], boost(loc), mix["features"], boost(mix), mix.get("passes") or {},
                            mix.get("trainedThrough"))
        except FileNotFoundError:
            pass
    return _models["m"]


def shown_maps():
    m = load_models()
    if not m:
        return []
    passes = m[4]
    from ml import gc_grid, rain_grid
    rain, gc = rain_grid.shown(), gc_grid.shown()
    return [k for k in MAPS if (rain[RAIN_MAPS[k]] if k in RAIN_MAPS else gc[GC_MAPS[k]] if k in GC_MAPS
                                else all(passes.get(t) for t in NEEDS[k]))]


def grid_area():
    from render_models import PointArea
    return PointArea(GRID)


# ---- inputs -----------------------------------------------------------------------

def gfs_inputs(run, h, pa):
    """GFS °F, dew °F, mph and model terrain (m) on the grid."""
    from render_models import decode, get, gfs_url, idx_spans, ranges_get
    want = {"t": ("TMP", "2 m above ground"), "td": ("DPT", "2 m above ground"), "u": ("UGRD", "10 m above ground"),
            "v": ("VGRD", "10 m above ground"), "zs": ("HGT", "surface")}
    tests = {k: (lambda var, lvl: lambda v, l, f, r: v == var and l == lvl)(*vl) for k, vl in want.items()}
    url = gfs_url(run, h)
    raw = ranges_get(url, dict(idx_spans(get(url + ".idx").decode(), tests)))
    g = {k: decode(v).sample(pa) for k, v in raw.items()}
    t, td = g["t"] - 273.15, g["td"] - 273.15
    return {"t": t * 1.8 + 32, "td": np.minimum(td, t) * 1.8 + 32, "ws": np.hypot(g["u"], g["v"]) * 2.23694, "zs": g.get("zs")}


def aifs_inputs(run, h, pa):
    from render_models import decode, ec_get, ec_url, ranges_get
    path = ec_url(run, h, "aifs-single")
    idx = [json.loads(x) for x in ec_get(path + ".index").decode().splitlines() if x.strip()]
    names = {"2t": "t", "2d": "td", "10u": "u", "10v": "v"}
    spans = {}
    for r in idx:
        k = names.get(r["param"])
        if k and k not in spans and r.get("levtype") == "sfc":
            spans[k] = (r["_offset"], r["_offset"] + r["_length"] - 1)
    raw = ranges_get(path + ".grib2", spans, fetch=ec_get)
    g = {k: decode(v).sample(pa) for k, v in raw.items()}
    t, td = g["t"] - 273.15, g["td"] - 273.15
    return {"t": t * 1.8 + 32, "td": np.minimum(td, t) * 1.8 + 32, "ws": np.hypot(g["u"], g["v"]) * 2.23694}


def nbm_inputs(run, h, pa):
    from render_models import decode, get, idx_spans, nbm_url, ranges_get
    now = f"{h} hour fcst"
    want = {"t": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground" and f == now and r == "",
            "td": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground" and f == now and r == "",
            "ws": lambda v, lv, f, r: v == "WIND" and lv == "10 m above ground" and f == now and r == ""}
    url = nbm_url(run, h)
    raw = ranges_get(url, dict(idx_spans(get(url + ".idx").decode(), want)))
    g = {k: decode(v).sample(pa) for k, v in raw.items()}
    t, td = g["t"] - 273.15, g["td"] - 273.15
    return {"t": t * 1.8 + 32, "td": np.minimum(td, t) * 1.8 + 32, "ws": g["ws"] * 2.23694}


def site_locks_it():
    """True once the website refuses AtmosDays AI pictures without Weather+ (403), so the maps
    never go up on a website version that would show them to everyone."""
    import urllib.error
    import urllib.request
    from render_models import UA, site
    req = urllib.request.Request(f"{site()}/weather/models/img/atmosai/2000010100/temp/000.webp", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30):
            return False
    except urllib.error.HTTPError as e:
        return e.code == 403
    except Exception:  # noqa: BLE001  can't tell: stay off
        return False


IFS_WAIT_HOURS = 10  # ECMWF's main model usually lands 7-8 hours after the run time


def waits_for_ifs(now, run_time):
    """The rain trees read ECMWF's main model (IFS), which arrives last. A run is held until it is
    there, so the rain isn't drawn from four sources when a fifth is an hour away; after
    IFS_WAIT_HOURS the run goes ahead without it (the trees learned to work with a source missing)."""
    return now - run_time < dt.timedelta(hours=IFS_WAIT_HOURS)


def latest(now):
    """Newest 00Z/12Z run that the GFS, AIFS, NBM and (see waits_for_ifs) ECMWF's IFS all have out to 7 days."""
    from render_models import ec_exists, ec_url, exists, gfs_url, nbm_url
    if not load_models():
        print("atmosai: the mix isn't trained yet (no model files); skipping")
        return None
    if os.environ.get("MODELS_UPLOAD_KEY") and not site_locks_it():
        print("atmosai: the website doesn't lock AtmosDays AI to Weather+ yet (needs its update); skipping")
        return None
    t = now.replace(minute=0, second=0, microsecond=0)
    t -= dt.timedelta(hours=t.hour % 12)
    for _ in range(3):
        run = t.strftime("%Y%m%d%H")
        if (exists(gfs_url(run, HOURS[-1]) + ".idx") and exists(nbm_url(run, HOURS[-1]) + ".idx")
                and ec_exists(ec_url(run, HOURS[-1], "aifs-single") + ".index")
                and (not waits_for_ifs(now, t) or ec_exists(ec_url(run, HOURS[-1], "ifs") + ".index"))):
            return run
        t -= dt.timedelta(hours=12)
    return None


# ---- the mix on the grid -----------------------------------------------------------

SMOOTH_CELLS = 1.5  # trees step at lat/lon split points; soften the corrections (not the inputs) over ~15 km


def smooth(corr, ny, nx):
    """Blur a correction field a little, ignoring blank cells."""
    from scipy.ndimage import gaussian_filter
    c = corr.reshape(ny, nx)
    ok = np.isfinite(c)
    num = gaussian_filter(np.where(ok, c, 0.0), SMOOTH_CELLS, mode="nearest")
    den = gaussian_filter(ok.astype(float), SMOOTH_CELLS, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0.05, num / den, np.nan)
    return np.where(ok, out, np.nan).ravel()

def mixed(run, h, log=print):
    """{"t", "td", "ws"} arrays (ny, nx) of the AtmosDays AI forecast for one hour."""
    from ml.mix import features, gfs_usable, without
    lf, lb, mf, mb, _, _ = load_models()
    pa = grid_area()
    ny, nx = len(pa.lats), len(pa.lons)
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    lat, lon = lat.ravel(), lon.ravel()
    n = lat.size
    nan = {k: np.full(n, np.nan) for k in ("t", "td", "ws")}
    init = int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)
    lead = np.full(n, float(h))
    inits = np.full(n, init)

    def safe(fn, name):
        try:
            return {k: v.ravel() if v is not None else None for k, v in fn(run, h, pa).items()}
        except Exception as e:  # noqa: BLE001  a missing input: the mix learned to work without one
            log(f"  atmosai {run} +{h}h: {name} missing ({e!r})")
            return None

    gfs, aifs, nbm = safe(gfs_inputs, "GFS"), safe(aifs_inputs, "AIFS"), safe(nbm_inputs, "NBM")
    ai = dict(nan)
    if gfs:
        # The place-learning correction (same columns as ml/data.FEATURES).
        when = dt.datetime.fromtimestamp((init + h) * 3600, dt.timezone.utc)
        doy = when.timetuple().tm_yday
        cols = {"src": np.ones(n), "lead": lead, "solar_hour": (when.hour + lon / 15) % 24,
                "doy_sin": np.full(n, math.sin(2 * math.pi * doy / 365.25)), "doy_cos": np.full(n, math.cos(2 * math.pi * doy / 365.25)),
                "lat": lat, "lon": lon, "zs_m": gfs["zs"] if gfs.get("zs") is not None else np.full(n, np.nan),
                "t_f": gfs["t"], "td_f": gfs["td"], "ws_mph": gfs["ws"]}
        Xg = np.column_stack([cols[k] for k in lf])
        fix = lambda name: smooth(lb[name].predict(Xg), ny, nx)  # noqa: E731
        ai = {"t": gfs["t"] + fix("t_f"), "td": gfs["td"] + fix("td_f"), "ws": np.maximum(gfs["ws"] + fix("ws_mph"), 0)}
        ai["td"] = np.minimum(ai["td"], ai["t"])
    X = features(lead, inits, lat, lon, gfs or nan, ai, aifs or nan, nbm or nan)
    if not gfs_usable(dt.date(int(run[:4]), int(run[4:6]), int(run[6:8]))):
        X = without(X, "ai")  # GFS upgraded: its correction is relearning
    from ml.mix import F
    out = {}
    for v, name in (("t", "t_f"), ("td", "td_f"), ("ws", "ws_mph")):
        out[v] = X[:, F[f"base_{v}"]] + smooth(mb[name].predict(X), ny, nx)
    out["td"] = np.minimum(out["td"], out["t"])
    out["ws"] = np.maximum(out["ws"], 0)
    # Outside NBM's lower 48 grid with nothing else either: blank.
    none = X[:, F["n_src"]] == 0
    for v in out:
        out[v][none] = np.nan
    return {k: v.reshape(ny, nx) for k, v in out.items()}


def feels_like(t, td, ws):
    """NWS heat index from 80 °F, NWS wind chill at 50 °F and below with 3 mph or more (same as the website)."""
    tc, dc = (t - 32) / 1.8, (np.minimum(td, t) - 32) / 1.8
    e = lambda x: np.exp(17.625 * x / (243.04 + x))  # noqa: E731
    rh = np.clip(100 * e(dc) / e(tc), 1, 100)
    hi = 0.5 * (t + 61 + (t - 68) * 1.2 + rh * 0.094)
    full = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh - 0.00683783 * t * t - 0.05481717 * rh * rh
            + 0.00122874 * t * t * rh + 0.00085282 * t * rh * rh - 0.00000199 * t * t * rh * rh)
    hi = np.where((hi + t) / 2 >= 80, full, hi)
    wc = 35.74 + 0.6215 * t - 35.75 * ws ** 0.16 + 0.4275 * t * ws ** 0.16
    out = t.copy()
    out = np.where(t >= 80, np.maximum(hi, t), out)
    out = np.where((t <= 50) & (ws >= 3), np.minimum(wc, t), out)
    return out


def to_pixels(grid, ar):
    """Grid values (south to north, 0.1 degree) at a map area's pixels."""
    from scipy.ndimage import map_coordinates
    rows = (ar.lats - GRID["south"]) / GRID["step"]
    cols = (ar.lons - GRID["west"]) / GRID["step"]
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    v = map_coordinates(np.nan_to_num(grid, nan=0), [rr, cc], order=1, mode="nearest")
    bad = map_coordinates(np.isnan(grid).astype(np.float32), [rr, cc], order=1, mode="nearest") > 0.5
    bad |= (rr < 0) | (cc < 0) | (rr > GRID["ny"] - 1) | (cc > GRID["nx"] - 1)
    v[bad] = np.nan
    return v


def cell_pixels(ar):
    """The map pixel (row, col) at the middle of every grid cell, for reading pixel fields back onto the grid."""
    lats = GRID["south"] + np.arange(GRID["ny"]) * GRID["step"]
    lons = GRID["west"] + np.arange(GRID["nx"]) * GRID["step"]
    rows = np.clip(np.searchsorted(-ar.lats, -lats), 0, len(ar.lats) - 1)  # the pictures run north to south
    cols = np.clip(np.rint((lons - ar.lons[0]) / (ar.lons[1] - ar.lons[0])).astype(int), 0, len(ar.lons) - 1)
    return np.meshgrid(rows, cols, indexing="ij")


def with_ranges(run, h, g, pa, log=print):
    """Commit a candidate hour and its ranges together, or recompute on the original mix."""
    from ml import conf_grid, mix3b_grid

    def finish(hour):
        if hour.get("gust") is not None and hour.get("ws") is not None:
            hour["gust"] = np.maximum(hour["gust"], hour["ws"])
        hour.update(conf_grid.ranges(run, h, hour, pa, log))
        return hour

    try:
        b3 = mix3b_grid.hour(run, h, pa, log)
        if b3:
            trial = dict(g)
            changed = mix3b_grid.replace(trial, b3, log if h in (24, 120) else None)
            if changed:
                trial["stage1"] = changed
                finish(trial)
                # Dew point is validated but has no public interval in the spot file.
                required = (set(changed) & set(conf_grid.OUT)) | {"gust"}
                edges = [k for v in required for k in conf_grid.OUT[v]]
                if all(trial.get(k) is not None for k in edges):
                    active = trial["mix3b"] != 0
                    valid = np.logical_and.reduce([np.isfinite(trial[k]) & (trial[k] >= 0) for k in edges])
                    if np.all(valid | ~active):
                        return trial
                    if np.any(valid & active):
                        # Missing ensemble cells keep their original points and original ranges.
                        old = finish(dict(g))
                        revert = active & ~valid
                        ranges = [key for pair in conf_grid.OUT.values() for key in pair if key in trial]
                        for k in ("t", "td", "ws", "gust", *ranges):
                            trial[k] = np.where(revert, old.get(k, np.nan), trial[k])
                        trial["mix3b"][revert] = 0
                        trial["_fallback"] = "range-check"
                        return trial
                g["_fallback"] = "missing-calibration"
                log(f"  atmosai {run} +{h}h: missing 3B ranges, keeping stage 1")
    except Exception as e:
        g["_fallback"] = "3b-error"
        log(f"  atmosai {run} +{h}h: no 3B ({e!r})")
    try:
        return finish(g)
    except Exception as e:
        log(f"  atmosai {run} +{h}h: no ranges ({e!r})")
        return g


def fields(run, h):
    """One hour's numbers. The 6-hourly hours carry the mix and the rain trees; hours 1-48 also carry
    the storm detail (h not in HOURS: only that)."""
    from render_models import area
    from ml import gc_grid, rain_grid, storm_grid
    g = mixed(run, h) if h in HOURS else {}
    out, rain, show = {}, None, rain_grid.shown()
    if show["chance"]:
        try:
            rain = rain_grid.whole_run(run, grid_area())
            if h in HOURS:
                g["pop"] = rain[h]["pop"]
                if "priorPop" in rain[h]:
                    g["_priorPop"] = rain[h]["priorPop"]
                if show["amount"]:
                    g["rain"], g["total"] = rain[h]["rain"], rain[h]["total"]
                    if rain[h].get("snow") is not None:
                        g["snow"], g["snow_total"] = rain[h]["snow"], rain[h]["snow_total"]
                    if rain[h].get("wx") is not None:
                        g["wx"] = rain[h]["wx"]  # NOAA's blend; the first 48 hours are replaced by HRRR's below
        except Exception as e:  # noqa: BLE001  rain can't stop the temperature maps
            print(f"  atmosai {run} +{h}h: no rain ({e!r})", flush=True)
    if h in HOURS and any(gc_grid.shown().values()):
        try:
            r = gc_grid.whole_run(run, grid_area())[h]
            if r.get("gust") is not None:
                g["gust"] = r["gust"]
            if r.get("tcc") is not None:
                g["sky"] = r["tcc"]
            if r.get("mslp") is not None:
                g["mslp"] = r["mslp"]
        except Exception as e:  # noqa: BLE001  gusts and cloud can't stop the other maps
            print(f"  atmosai {run} +{h}h: no gusts or cloud ({e!r})", flush=True)
    if h in HOURS and g.get("t") is not None:
        g = with_ranges(run, h, g, grid_area())
    if rain and show["amount"]:
        ar = area("conus")
        try:
            if h in storm_grid.HOURLY:
                out["storm"] = storm_grid.hour(run, h, rain, ar, to_pixels)
                out["maybe_px"] = storm_grid.possible(run, storm_grid.block(h), rain, ar, to_pixels)
                try:
                    out["refc"] = storm_grid.radar(out["storm"], h, rain, ar, to_pixels, detail=out)
                except Exception as e:  # noqa: BLE001  missing radar must not cost the other storm maps
                    print(f"  atmosai {run} +{h}h: no computer radar ({e!r})", flush=True)
                try:
                    out["near_px"] = storm_grid.nearby(run, h, rain, ar, to_pixels)
                except Exception as e:  # noqa: BLE001  the other storm maps still go up
                    print(f"  atmosai {run} +{h}h: no storms-nearby map ({e!r})", flush=True)
            if h in HOURS:
                out["rain_px"] = storm_grid.six(run, h, rain, ar, to_pixels) if h <= storm_grid.HOURLY[-1] else None
                out["total_px"] = storm_grid.total(run, h, rain, ar, to_pixels)
                if h <= storm_grid.HOURLY[-1]:
                    codes = storm_grid.spot_codes(run, h, rain, ar, to_pixels, *cell_pixels(ar))
                    if codes is not None:
                        g["wx"] = codes
        except Exception as e:  # noqa: BLE001  the smooth rain maps are drawn instead
            print(f"  atmosai {run} +{h}h: no storm detail ({e!r})", flush=True)
    return {**g, **out, "pts": g if h in HOURS else None}


def detailed(px, smooth_grid, ar):
    """The storm-detail field where there is one, the smooth one elsewhere (outside HRRR, missing hours)."""
    smooth_px = to_pixels(smooth_grid, ar) if smooth_grid is not None else None
    if px is None:
        return smooth_px
    if smooth_px is None:
        return px
    # Fade from one to the other over about 50 miles at HRRR's edge (it stops offshore and in
    # Canada and Mexico), so the map has no straight seam there.
    from scipy.ndimage import gaussian_filter
    have = np.isfinite(px)
    w = np.clip(gaussian_filter(have.astype(np.float32), 12, mode="nearest") * 2 - 1, 0, 1)
    w = np.where(have, w, 0.0)
    return np.where(np.isfinite(smooth_px), np.nan_to_num(px) * w + smooth_px * (1 - w), np.where(have, px, np.nan))


STRIPE = (76, 201, 76, 150)  # the light-rain green, see-through


def striped(rgba, mask, every=7):
    """Thin slanted stripes over the masked pixels: "a shower is possible here" (we expect some rain
    in these 6 hours and HRRR places none), without painting it as rain."""
    if mask is None or not mask.any():
        return rgba
    yy, xx = np.indices(mask.shape)
    on = mask & ((xx + yy) % every < 2)
    out = rgba.copy()
    out[on] = STRIPE
    return out


def type_pic(ar, storm):
    """What is falling and how hard this hour, with a black outline around lightning."""
    from render_models import picture, ptype_rgba
    from ml.storm_grid import LIGHTNING
    if storm.get("ptype") is None:
        return picture(ar, None)
    lt = storm.get("ltng")
    lines = [(lt, [LIGHTNING], "#111827", 1.1, False, False)] if lt is not None and np.nanmax(lt) >= LIGHTNING else None
    return picture(ar, ptype_rgba(storm["ptype"], storm["rate"]), lines, sharp=True)


def temperature_width(f):
    """Width of the grid card's printed range. Use the same quantization as points_bytes."""
    if any(f.get(k) is None for k in ("t", "tlo", "thi")):
        return None
    lo, hi = (np.minimum(254, np.rint(f[k] * GRID["scales"][k])) for k in ("tlo", "thi"))
    t = np.rint(f["t"] + GRID["offsets"]["t"])
    valid = (t >= 0) & (t <= 254) & (lo >= 0) & (hi >= 0)
    # Fifths cannot land on a half degree. Round the two ends independently.
    return np.where(valid, np.rint(lo / 5) + np.rint(hi / 5), np.nan)


def range_pixels(width, ar):
    """Nearest cell like the spot reader. Never interpolate through missing forecasts."""
    r = np.floor((ar.lats - GRID["south"]) / GRID["step"] + .5).astype(int)
    c = np.floor((ar.lons - GRID["west"]) / GRID["step"] + .5).astype(int)
    ny, nx = width.shape
    px = width[np.ix_(r.clip(0, ny-1), c.clip(0, nx-1))]
    px[(r < 0) | (r >= ny)] = np.nan
    px[:, (c < 0) | (c >= nx)] = np.nan
    return px


def draw(f, h):
    from render_models import ai_radar_pic, area, colorize, fill, picture, temp_pic
    ar = area("conus")
    out = {}
    if h > HOURS[-1] and f.get("t") is not None:
        out["temp"] = temp_pic(ar, to_pixels(f["t"], ar))
        out["wind"] = picture(ar, colorize(to_pixels(f["ws"], ar), "wind"))
    elif f.get("t") is not None:
        t, td, ws = (to_pixels(f[k], ar) for k in ("t", "td", "ws"))
        out = {"temp": temp_pic(ar, t), "dew": picture(ar, fill(td, "dew")), "wind": picture(ar, colorize(ws, "wind")),
               "feels": temp_pic(ar, feels_like(t, td, ws))}
    width = temperature_width(f) if h in HOURS or h > HOURS[-1] else None
    if width is not None and np.isfinite(width).any():
        out["trange"] = picture(ar, colorize(range_pixels(width, ar), "trange"))
    if f.get("pop") is not None:
        out["pop6"] = picture(ar, fill(to_pixels(f["pop"], ar), "chance"))
    if f.get("gust") is not None:
        out["gust"] = picture(ar, colorize(to_pixels(f["gust"], ar), "gust"))
    if f.get("sky") is not None:
        out["sky"] = picture(ar, fill(to_pixels(f["sky"], ar), "sky"))
    # The standard renderer combines approved pressure with trained wind speed
    # and the direction from the GFS/AIFS vector mean.
    for name, px, key, legend in (("rain6", "rain_px", "rain", "rain6"), ("qpf", "total_px", "total", "qpf")):
        v = detailed(f.get(px), f.get(key), ar)
        if v is not None:
            rgba = fill(v, legend)
            if name == "rain6" and f.get(px) is not None and f.get("maybe_px") is not None:
                rgba = striped(rgba, f["maybe_px"] & np.isfinite(f[px]) & (np.nan_to_num(v) < 0.01))
            out[name] = picture(ar, rgba)
    if f.get("snow") is not None:
        out["snow6"] = picture(ar, fill(to_pixels(f["snow"], ar), "snow6"))
        out["snow"] = picture(ar, fill(to_pixels(f["snow_total"], ar), "snow"))
    if f.get("storm"):
        if f.get("refc") is not None:
            out["radar"] = ai_radar_pic(f["refc"], f["storm"].get("ptype"))
        rgba = fill(f["storm"]["rate"], "rain1")
        if f.get("maybe_px") is not None:
            rgba = striped(rgba, f["maybe_px"] & (np.nan_to_num(f["storm"]["rate"]) < 0.01))
        out["rain1"] = picture(ar, rgba)
        out["ptype"] = type_pic(ar, f["storm"])
    if f.get("near_px") is not None:
        out["stormnear"] = picture(ar, fill(f["near_px"], "chance"))
    keep = set(shown_maps())
    return {k: v for k, v in out.items() if k in keep}


def points_bytes(by_hour, hours=HOURS):
    """[cell][field][hour], one byte each: °F + 80 for temperature and dew point, mph for wind, % for the
    rain chance, hundredths of an inch for 6-hour rain (2.54 in and more is stored as 2.54); 255 = none."""
    ny, nx, nf, nh = GRID["ny"], GRID["nx"], len(GRID["fields"]), len(hours)
    out = np.full((ny, nx, nf, nh), GRID["missing"], dtype=np.uint8)
    # The manifest's copy of GRID says how to read the ranges, only when this file carries some.
    GRID.pop("conf", None)
    if any(p and p.get("tlo") is not None or p and p.get("wlo") is not None or p and p.get("glo") is not None for p in by_hour.values()):
        from ml import conf_grid
        info = conf_grid.manifest()
        if info:
            GRID["conf"] = info
    GRID.pop("b3", None)
    bits = 0
    for p in by_hour.values():
        if p and p.get("mix3b") is not None:
            bits |= int(np.bitwise_or.reduce(p["mix3b"], axis=None))
    if bits:
        from ml import mix3b_grid
        info = mix3b_grid.manifest(bits)   # which numbers are stage 3B's, how it tested, each model's recent record
        if info:
            GRID["b3"] = info
    for hi, h in enumerate(hours):
        p = by_hour.get(h)
        if not p:
            continue
        for fi, name in enumerate(GRID["fields"]):
            if p.get(name) is None:
                continue
            scale = GRID.get("scales", {}).get(name, 1)
            q = np.rint(np.nan_to_num(p[name] * scale + GRID["offsets"][name], nan=-1))
            if scale != 1:
                q = np.minimum(q, 254)  # an amount off the top of the byte is the top, not missing
            q = np.where((q < 0) | (q > 254), -1, q)
            out[:, :, fi, hi] = np.where(q < 0, GRID["missing"], q).astype(np.uint8)
    return out.tobytes()


def read_point(data, lat, lon, hours=HOURS):
    """One spot's numbers back from points_bytes (the website does the same read)."""
    r = int(round((lat - GRID["south"]) / GRID["step"]))
    c = int(round((lon - GRID["west"]) / GRID["step"]))
    nf, nh = len(GRID["fields"]), len(hours)
    off = (r * GRID["nx"] + c) * nf * nh
    cell = np.frombuffer(data[off:off + nf * nh], dtype=np.uint8).reshape(nf, nh)
    scales = GRID.get("scales", {})
    return {name: [None if b == GRID["missing"] else (int(b) - GRID["offsets"][name]) / scales[name] if name in scales
                   else int(b) - GRID["offsets"][name] for b in cell[fi]]
            for fi, name in enumerate(GRID["fields"])}
