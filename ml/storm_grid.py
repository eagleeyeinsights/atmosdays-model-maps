"""AtmosDays AI storm detail: hourly radar, rain, snow, ice and lightning for the first 48 hours.

The rain trees (ml/rain.py) are tested on how close they come on average, and a forecast that
wins that way is smooth: light rain spread wide, heavy cores flattened, no lines or cells. So
for the 48 hours NOAA's HRRR covers, the maps take the storm shapes, the type of precipitation
and the lightning from the HRRR (3 km, hourly) and the amounts from our trees: in each 6-hour
block HRRR's rain is scaled toward ours, averaged over about 25 miles (ml.rain_grid.detail; the
scaling stops at 0.55 and at double so the heavy cores survive). Past 48 hours no model places single storms, so those hours keep the
smooth maps.

Everything here is on the map's own pixels (about 2 miles), kept per run because the 6-hour and
running totals are sums of the hours.
"""
from __future__ import annotations

import threading

import numpy as np

HOURLY = list(range(1, 49))
LIGHTNING = 0.02  # HRRR flashes per km2 per 5 minutes that count as a thunderstorm
WX = {"rain": 1, "snow": 2, "sleet": 3, "ice": 4, "thunder": 8}  # the spot code: type + 8 with lightning

_lock = threading.Lock()
_locks = {}
_kept = {"run": None}


def _once(run, key, make):
    """make() worked out once per run and key, even when several hours ask at the same time."""
    with _lock:
        if _kept["run"] != run:
            _kept.clear()
            _locks.clear()
            _kept["run"] = run
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        if key not in _kept:
            _kept[key] = make()
        return _kept[key]


def block(h):
    """The 6-hour block an hour falls in, named by its last hour (hours 1-6 -> 6)."""
    return -(-h // 6) * 6


def earlier_run(run, hours=6):
    """The HRRR run that started `hours` before this one (only 00/06/12/18 UTC go out 48 hours)."""
    import datetime as dt
    return (dt.datetime.strptime(run, "%Y%m%d%H") - dt.timedelta(hours=hours)).strftime("%Y%m%d%H")


def hrrr_hour(run, h, ar, log=print):
    """HRRR's rain in the hour (inches), precipitation type (1 rain, 2 snow, 3 sleet, 4 freezing rain)
    and lightning on the map's pixels. When this run's file for the hour is missing, the same clock
    hour from the run 6 hours earlier stands in (its hour h + 6), so one lost download doesn't turn
    the whole 6-hour block smooth; "from" in the answer names the run used."""
    try:
        return {**_hrrr_hour(run, h, ar), "from": run}
    except Exception as e:  # noqa: BLE001
        if h + 6 > HOURLY[-1]:
            raise
        old = earlier_run(run)
        g = _hrrr_hour(old, h + 6, ar)
        log(f"  atmosai storm detail {run} +{h}h: HRRR hour missing ({e!r}); used the {old[8:]}Z run's hour {h + 6}")
        return {**g, "from": old}


def _hrrr_hour(run, h, ar, rain_only=False):
    from render_models import PTYPE_WANT, decode, get, hrrr_url, idx_spans, ptype_from, ranges_get
    acc = f"{h - 1}-{h} hour acc fcst"
    want = {"tp1": lambda v, l, f, r: v == "APCP" and f == acc}
    if not rain_only:
        want.update({"ltng": lambda v, l, f, r: v == "LTNG",
                     "refc": lambda v, l, f, r: v == "REFC" and l == "entire atmosphere" and f == f"{h} hour fcst",
                     **PTYPE_WANT})
    url = hrrr_url(run, h)
    spans = dict(idx_spans(get(url + ".idx").decode(), want))
    radar = spans.pop("refc", None)
    raw = ranges_get(url, spans)
    g = {}
    native_type = None
    for k, msg in raw.items():
        grid = decode(msg)
        g[k] = grid.sample(ar)
        # Preserve categorical flags before reprojection. Worst type wins,
        # matching ptype_from. Only the hourly radar needs this extra byte.
        if radar is not None and k in PTYPE_WANT and all(key in raw for key in PTYPE_WANT):
            if native_type is None:
                native_type = np.zeros(grid.values.shape, np.uint8)
            code = {"crain": 1, "csnow": 2, "cicep": 3, "cfrzr": 4}[k]
            np.maximum(native_type, code, out=native_type, where=grid.values >= 0.5)
    f32 = lambda v: None if v is None else v.astype(np.float32)  # noqa: E731  48 hours are kept: stay small
    if rain_only:
        return {"rate": f32(g["tp1"] / 25.4)}
    # Keep only the location. Totals, spot forecasts and scoring never need to
    # download REFC, and the hourly cache needn't hold 48 extra full-size grids.
    return {"rate": f32(g["tp1"] / 25.4), "ptype": f32(ptype_from(g)), "ltng": f32(g.get("ltng")),
            "radar_source": (url, radar) if radar is not None else None, "native_type": native_type}


def scaled(rate, scale):
    """HRRR's rain with our amounts: scaled where we have a scale, left alone where we don't."""
    return rate * np.where(np.isfinite(scale), scale, 1.0)


def with_our_amounts(rate, rain, h, ar, to_pixels):
    """HRRR's rain for hour h scaled toward our amounts (the hour's 6-hour block); unchanged without a scale."""
    r = rain.get(block(h)) or {}
    if r.get("scale") is None:
        return rate.astype(np.float32)
    return scaled(rate, to_pixels(r["scale"], ar)).astype(np.float32)


def reflectivity(refc, ptype, scale):
    """Adjust only liquid rain echoes, preserving the instantaneous HRRR composite.

    Z proportional to R**1.4 gives a change of 14 log10(scale) dBZ. The same
    neighborhood scale as rain1 (0.55 to 2) limits the change to about 4 dBZ.
    Taper to zero at 50 dBZ where ice aloft can dominate the composite.
    """
    if refc is None or ptype is None or scale is None:
        return refc
    wet = (ptype == WX["rain"]) & (refc > 0) & (refc < 50) & np.isfinite(scale) & (scale > 0)
    out = refc.copy()
    weight = np.minimum(1, (50 - refc[wet]) / 10)
    out[wet] += 14 * np.log10(scale[wet]) * weight
    return out


def native_radar(grid, kind, scale):
    """Lossless transport for the zoom viewer. No resizing or color mapping.
    R = half dBZ + 32 counts (0 missing), G = surface type (0 unknown).
    The projection is the one in the GRIB, with angles in radians.
    """
    import io
    from PIL import Image
    from scipy.ndimage import map_coordinates
    from ml.mix_grid import GRID

    z = grid.values.astype(np.float32)
    ny, nx = z.shape
    meta = {k: float(getattr(grid, k)) for k in ("dx", "dy", "radius", "lov", "n", "f", "rho0", "x0", "y0")}
    meta.update(nx=nx, ny=ny)
    if kind is None:
        kind = np.zeros_like(z, dtype=np.uint8)
    if scale is not None:
        # Inverse Lambert at the raining cells only. Sample the same 6-hour
        # neighborhood correction at cell centers, leaving all other types alone.
        wet = (kind == WX["rain"]) & (z > 0) & (z < 50)
        j, i = np.nonzero(wet)
        x = grid.x0 + i * grid.dx
        y = grid.rho0 - grid.y0 - j * grid.dy
        lon = np.degrees(grid.lov + np.arctan2(x, y) / grid.n)
        lat = np.degrees(2 * np.arctan((grid.radius * grid.f / np.hypot(x, y)) ** (1 / grid.n))) - 90
        ij = [(lat - GRID["south"]) / GRID["step"], (lon - GRID["west"]) / GRID["step"]]
        factor = map_coordinates(scale, ij, order=1, cval=np.nan)
        z[wet] = reflectivity(z[wet], kind[wet], factor)
    rgb = np.zeros((ny, nx, 3), np.uint8)
    rgb[..., 0] = np.where(np.isfinite(z), np.clip(np.rint(z * 2) + 32, 1, 255), 0)
    rgb[..., 1] = kind
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="WEBP", lossless=True, method=2)
    return meta, buf.getvalue()


def reference_sample(field, ar):
    """Keep the raw HRRR comparison without retaining another 48 full grids."""
    try:
        from ml.storm_verification import sample
        return sample(field, ar)
    except Exception as exc:  # verification must never suppress a published map
        print(f"::warning::Missing HRRR comparison ({type(exc).__name__})")
        return None


def radar(storm, h, rain, ar, to_pixels, detail=None):
    """Read the snapshot from the same HRRR file as the hour's precipitation type, including stand-ins."""
    from render_models import decode, ranges_get
    if not storm.get("radar_source"):
        return None
    url, span = storm["radar_source"]
    grid = decode(ranges_get(url, {"refc": span})["refc"])
    refc = grid.sample(ar).astype(np.float32)
    scale = (rain.get(block(h)) or {}).get("scale")
    if detail is not None:
        detail["rawRadar"] = reference_sample(refc, ar)
        try:
            detail["native_radar"] = native_radar(grid, storm.get("native_type"), scale)
        except Exception as e:  # noqa: BLE001  keep the overview if a source changes projection
            print(f"  radar detail +{h}h unavailable ({e!r})", flush=True)
    return reflectivity(refc, storm["ptype"], to_pixels(scale, ar) if scale is not None else None)


def hour(run, h, rain, ar, to_pixels):
    """One hour's rate, ptype, ltng, radar source and run; rain = ml.rain_grid.whole_run(run)."""
    def make():
        g = hrrr_hour(run, h, ar)
        g["rawRain"] = reference_sample(g["rate"], ar)
        g["rate"] = with_our_amounts(g["rate"], rain, h, ar, to_pixels)
        return g
    return _once(run, ("hour", h), make)


def six(run, h6, rain, ar, to_pixels):
    """Rain in the 6 hours ending h6 with storm detail (inches, pixels): the six hours added up plus
    the rain we are sure of where HRRR is dry (ml.rain_grid.sure_extra). None when an hour is missing
    even in the run 6 hours earlier (the smooth map is drawn)."""
    def make():
        r = rain.get(h6) or {}
        if r.get("scale") is None:
            return None
        try:
            total = sum(hour(run, h, rain, ar, to_pixels)["rate"].astype(float) for h in range(h6 - 5, h6 + 1))
        except Exception:  # noqa: BLE001
            return None
        return (total + np.nan_to_num(to_pixels(r["sure"], ar))).astype(np.float32)
    return _once(run, ("six", h6), make)


def possible(run, h6, rain, ar, to_pixels):
    """Yes/no on the pixels: in the 6 hours ending h6 we expect some rain that HRRR doesn't place
    (the maps stripe these spots where they draw no rain: "a shower is possible"). None without detail."""
    def make():
        r = rain.get(h6) or {}
        if r.get("extra") is None:
            return None
        return np.nan_to_num(to_pixels(r["extra"], ar)) >= 0.01
    return _once(run, ("possible", h6), make)


def total(run, h6, rain, ar, to_pixels):
    """Rain since the run began (inches, pixels): detail through 48 hours, the smooth amounts after."""
    def make():
        last = max(h for h in rain if rain[h].get("scale") is not None and h <= h6) if any(
            rain[h].get("scale") is not None and h <= h6 for h in rain) else None
        if last is None:
            return None
        parts = [six(run, h, rain, ar, to_pixels) for h in range(6, last + 1, 6)]
        if any(p is None for p in parts):
            return None
        out = sum(p.astype(float) for p in parts)
        if h6 > last:
            out = out + to_pixels(rain[h6]["total"] - rain[last]["total"], ar)
        return out
    return _once(run, ("total", h6), make)


# ---- chance of a storm nearby ---------------------------------------------------------
# One HRRR run draws realistic storms in the wrong spots: scored against radar rainfall (9 runs,
# 2026-12), "this run has a storm within 25 miles" did worse than always saying the usual odds.
# The last four runs together did better than both, once read through what their agreement
# turned out to mean: all four agreeing was right 6 times in 10, none of them 1 time in 50.
NEAR_RUNS = (6, 12, 18)   # hours back: the earlier runs read next to this one
NEAR_RATE = 0.1           # inches an hour that count as a storm
NEAR_PX = 12              # about 25 miles on the lower-48 map
NEAR_SMOOTH = 4           # pixels: softens the circles' edges
NEAR_MIN_RUNS = 3         # fewer runs than this reach the hour: no map (so hours 1-36)
NEAR_LAST = HOURLY[-1] - NEAR_RUNS[NEAR_MIN_RUNS - 2]
# share of the runs with a storm nearby (after smoothing) -> how often radar had one, same test
NEAR_SAID = [0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
NEAR_HAPPENED = [0.01, 0.02, 0.15, 0.19, 0.25, 0.28, 0.34, 0.37, 0.44, 0.49, 0.65, 0.68]


def within(mask, px=NEAR_PX):
    """Yes/no: is a yes pixel within px pixels?"""
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~mask) <= px if mask.any() else mask


def near_chance(members):
    """Chance (%) of a storm (NEAR_RATE or more) within about 25 miles, from several runs' rain for
    the same hour (inches, pixels; blank outside HRRR)."""
    from scipy.ndimage import gaussian_filter
    count = np.zeros(members[0].shape, np.uint8)
    votes = np.zeros_like(count)
    for m in members:
        valid = np.isfinite(m)
        count += valid
        votes += valid & within(valid & (m >= NEAR_RATE))
    have = np.isfinite(members[0]) & (count >= NEAR_MIN_RUNS)
    share = np.where(have, votes.astype(np.float32) / np.maximum(count, 1), 0)
    weight = gaussian_filter(have.astype(np.float32), NEAR_SMOOTH)
    smooth = gaussian_filter(share, NEAR_SMOOTH) / np.maximum(weight, 1e-8)
    chance = np.interp(smooth, NEAR_SAID, NEAR_HAPPENED) * 100
    return np.where(have, chance, np.nan).astype(np.float32)


def nearby(run, h, rain, ar, to_pixels, log=print):
    """The chance map for hour h: this run's hour and the same clock hour of the runs 6, 12 and 18
    hours earlier, all with our amounts. None past NEAR_LAST or when too few runs have the hour."""
    def make():
        if h > NEAR_LAST:
            return None
        current = hour(run, h, rain, ar, to_pixels)
        members = [current["rate"]]
        for back in NEAR_RUNS:
            # A stand-in already contributes its own vote for this valid hour.
            if h + back > HOURLY[-1] or earlier_run(run, back) == current.get("from"):
                continue
            try:
                old = _hrrr_hour(earlier_run(run, back), h + back, ar, rain_only=True)["rate"]
                members.append(with_our_amounts(old, rain, h, ar, to_pixels))
            except Exception as e:  # noqa: BLE001  one earlier run missing: the others still count
                log(f"  atmosai storms nearby {run} +{h}h: the run {back} hours earlier is missing ({e!r})", flush=True)
        return near_chance(members) if len(members) >= NEAR_MIN_RUNS else None
    return _once(run, ("near", h), make)


def spot_codes(run, h6, rain, ar, to_pixels, rows, cols):
    """What falls in the 6 hours ending h6 at each grid cell (rows/cols = the cell centers' pixels):
    0 nothing, 1 rain, 2 snow, 3 sleet, 4 freezing rain, plus 8 where HRRR has lightning. The worst
    type of any hour with 0.01 inch or more wins. None when an hour is missing."""
    try:
        hrs = [hour(run, h, rain, ar, to_pixels) for h in range(h6 - 5, h6 + 1)]
    except Exception:  # noqa: BLE001
        return None
    code = np.zeros(rows.shape, np.uint8)
    thunder = np.zeros(rows.shape, bool)
    for g in hrs:
        if g["ptype"] is not None:
            p = np.nan_to_num(g["ptype"][rows, cols]).astype(np.uint8)
            code = np.maximum(code, np.where(g["rate"][rows, cols] >= 0.01, p, 0))
        if g["ltng"] is not None:
            thunder |= near(g["ltng"] >= LIGHTNING)[rows, cols]
    return (code + np.where(thunder, WX["thunder"], 0)).astype(float)


def near(mask, px=3):
    """A yes/no field widened by a few pixels (a cell 5 miles from the lightning still hears it)."""
    from scipy.ndimage import binary_dilation
    return binary_dilation(mask, iterations=px) if mask.any() else mask
