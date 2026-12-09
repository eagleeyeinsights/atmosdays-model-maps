"""AtmosDays AI storm detail: hour-by-hour rain, snow, ice and lightning for the first 48 hours.

The rain trees (ml/rain.py) are tested on how close they come on average, and a forecast that
wins that way is smooth: light rain spread wide, heavy cores flattened, no lines or cells. So
for the 48 hours NOAA's HRRR covers, the maps take the storm shapes, the type of precipitation
and the lightning from the HRRR (3 km, hourly) and the amounts from our trees: in each 6-hour
block HRRR's rain is scaled so that, averaged over about 25 miles, it adds up to ours
(ml.rain_grid.detail). Past 48 hours no model places single storms, so those hours keep the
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


def hrrr_hour(run, h, ar):
    """HRRR's rain in the hour (inches), precipitation type (1 rain, 2 snow, 3 sleet, 4 freezing rain)
    and lightning on the map's pixels."""
    from render_models import PTYPE_WANT, decode, get, hrrr_url, idx_spans, ptype_from, ranges_get
    acc = f"{h - 1}-{h} hour acc fcst"
    want = {"tp1": lambda v, l, f, r: v == "APCP" and f == acc, "ltng": lambda v, l, f, r: v == "LTNG", **PTYPE_WANT}
    url = hrrr_url(run, h)
    raw = ranges_get(url, dict(idx_spans(get(url + ".idx").decode(), want)))
    g = {k: decode(v).sample(ar) for k, v in raw.items()}
    f32 = lambda v: None if v is None else v.astype(np.float32)  # noqa: E731  48 hours are kept: stay small
    return {"rate": f32(g["tp1"] / 25.4), "ptype": f32(ptype_from(g)), "ltng": f32(g.get("ltng"))}


def scaled(rate, scale):
    """HRRR's rain with our amounts: scaled where we have a scale, left alone where we don't."""
    return rate * np.where(np.isfinite(scale), scale, 1.0)


def hour(run, h, rain, ar, to_pixels):
    """One hour's {"rate", "ptype", "ltng"} on the pixels; rain = ml.rain_grid.whole_run(run)."""
    def make():
        g = hrrr_hour(run, h, ar)
        r = rain.get(block(h)) or {}
        if r.get("scale") is not None:
            g["rate"] = scaled(g["rate"], to_pixels(r["scale"], ar))
        g["rate"] = g["rate"].astype(np.float32)
        return g
    return _once(run, ("hour", h), make)


def six(run, h6, rain, ar, to_pixels):
    """Rain in the 6 hours ending h6 with storm detail (inches, pixels): the six hours added up plus
    the rain we expect where HRRR is dry. None when an hour is missing (the smooth map is drawn)."""
    def make():
        r = rain.get(h6) or {}
        if r.get("scale") is None:
            return None
        try:
            total = sum(hour(run, h, rain, ar, to_pixels)["rate"].astype(float) for h in range(h6 - 5, h6 + 1))
        except Exception:  # noqa: BLE001
            return None
        return (total + np.nan_to_num(to_pixels(r["extra"], ar))).astype(np.float32)
    return _once(run, ("six", h6), make)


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
            out = out + np.nan_to_num(to_pixels(rain[h6]["total"] - rain[last]["total"], ar))
        return out
    return _once(run, ("total", h6), make)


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
