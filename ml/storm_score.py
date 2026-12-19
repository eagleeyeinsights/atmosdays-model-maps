"""AtmosDays AI storm detail score: do the hourly rain maps keep storms the way radar saw them?

The rain trees are tested on chance and amount at single places (ml/rain.py). That test can't
tell one smeared rain area from separate cells and lines, so this one looks at whole maps. For
a few past runs each week it draws the hourly rain the way the site does (ml/storm_grid.py),
next to raw HRRR from the same run, and compares both with NOAA's radar-plus-gauge rainfall
(MRMS, hourly, averaged to the maps' own pixels):

  - cells: separate rain areas of 0.1 inch an hour or more on a map;
  - gapShare: the dry share inside the rain areas (gaps under about 35 miles count);
  - heavyArea: the area at 0.25, 0.5 and 1 inch an hour, against the observed area (1 = the same);
  - amountError: how far the amount averaged over about 25 miles is from what fell (inches an hour);
  - placement: the fractions skill score within about 12 miles (1 perfect, 0 no skill).

The results (storm-score-report.json in the ml-data release) are public. A change that smears
the maps shows as fewer cells and a lower gapShare than HRRR; a change that cuts the cores too
hard shows as heavyArea falling under 1.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json

import numpy as np

MRMS = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS"
PRODUCT = "MultiSensor_QPE_01H_Pass2"
HOURS = list(range(1, 49))
BOX = (-104.0, 25.5, -70.0, 49.0)    # east of the Rockies, where radar sees the rain well
CELL_IN, WET_IN = 0.1, 0.01
HEAVY = (0.25, 0.5, 1.0)
PLACE = (0.01, 0.1, 0.25)
NEAR_PX = 11                         # about 12 miles either way on the lower-48 map
GAP_PX = 8                           # gaps up to about 35 miles across count as inside a rain area
AVG_PX = 6                           # about 25 miles
KEEP_RUNS = 120
SOURCES = ("hrrr", "ai")


def valid_time(run, h):
    return (dt.datetime.strptime(run, "%Y%m%d%H") + dt.timedelta(hours=h)).strftime("%Y%m%d%H")


def observed(valid, ar):
    """What fell in the hour ending `valid` (YYYYMMDDHH), inches on the map's pixels. MRMS is 1 km:
    it is averaged over 3 x 3 first so its pixels are the size of HRRR's."""
    import render_models as rm
    url = f"{MRMS}/{PRODUCT}_00.00/{valid[:8]}/MRMS_{PRODUCT}_00.00_{valid[:8]}-{valid[8:]}0000.grib2.gz"
    g = rm.decode(gzip.decompress(rm.get(url, tries=2)))
    v = np.array(g.values, dtype=np.float32)
    v[v < 0] = np.nan  # no radar coverage
    ny, nx = v.shape[0] // 3, v.shape[1] // 3
    b = v[:ny * 3, :nx * 3].reshape(ny, 3, nx, 3)
    ok = np.isfinite(b)
    n = ok.sum(axis=(1, 3))
    m = np.where(n >= 5, np.where(ok, b, 0).sum(axis=(1, 3)) / np.maximum(n, 1), np.nan)
    lat0, lon0 = g.lat0 + g.dlat, g.lon0 + g.dlon
    # Normalize the interpolation at gaps. Unmeasured neighbors are not zero rainfall.
    out = rm.Grid(np.nan_to_num(m), lat0, g.dlat * 3, lon0, g.dlon * 3).sample(ar)
    weight = rm.Grid(np.isfinite(m).astype(np.float32), lat0, g.dlat * 3, lon0, g.dlon * 3).sample(ar)
    out = np.where(weight >= .5, out / np.maximum(weight, .5), np.nan)
    return (out / 25.4).astype(np.float32)


def box_slices(ar, box=BOX):
    w, s, e, n = box
    r = np.where((ar.lats <= n) & (ar.lats >= s))[0]
    c = np.where((ar.lons >= w) & (ar.lons <= e))[0]
    return slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)


# ---- the measures (all on plain 2-D arrays, blanks already set to 0) -------------------

def cells(f, at=CELL_IN, min_px=2):
    """How many separate rain areas reach `at`."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(f >= at)
    return int((np.bincount(lab.ravel())[1:] >= min_px).sum()) if n else 0


def gap_share(f, at=WET_IN, r=GAP_PX):
    """The dry share inside the rain areas: (filled-in area - wet area) / filled-in area. None with almost no rain."""
    from scipy import ndimage as ndi
    wet = f >= at
    if wet.sum() < 20:
        return None
    st = ndi.generate_binary_structure(2, 1)
    pad = np.pad(wet, r + 2)
    closed = ndi.binary_erosion(ndi.binary_dilation(pad, st, iterations=r), st, iterations=r)[r + 2:-(r + 2), r + 2:-(r + 2)] | wet
    return float(1 - wet.sum() / closed.sum())


def placement_parts(f, o, at, ok, n=NEAR_PX):
    """The two sums of the fractions skill score (score = 1 - first / second), so maps can be added up."""
    from scipy import ndimage as ndi
    pf = ndi.uniform_filter((f >= at).astype(np.float32), n, mode="constant")
    po = ndi.uniform_filter((o >= at).astype(np.float32), n, mode="constant")
    return float(((pf - po) ** 2)[ok].sum()), float((pf ** 2 + po ** 2)[ok].sum())


def amount_error(f, o, ok, sig=AVG_PX):
    from scipy import ndimage as ndi
    return float(np.abs(ndi.gaussian_filter(f, sig) - ndi.gaussian_filter(o, sig))[ok].mean())


def score_maps(maps, obs):
    """Sums over a list of maps for one source ({"maps", "cells", "gap", "gapMaps", "area", "err", "place"}); obs = what
    fell on the same pixels, or None to sum the observed maps themselves."""
    out = {"maps": 0, "cells": 0, "gap": 0.0, "gapMaps": 0, "area": {str(t): 0 for t in HEAVY}, "wet": 0, "px": 0,
           "err": 0.0, "place": {str(t): [0.0, 0.0] for t in PLACE}}
    for i, f in enumerate(maps):
        o = f if obs is None else obs[i]
        ok = np.isfinite(f) & np.isfinite(o)
        f0, o0 = np.where(ok, f, 0.0), np.where(ok, o, 0.0)
        out["maps"] += 1
        out["cells"] += cells(f0)
        g = gap_share(f0)
        if g is not None:
            out["gap"] += g
            out["gapMaps"] += 1
        for t in HEAVY:
            out["area"][str(t)] += int((f0 >= t).sum())
        out["wet"] += int((f0 >= WET_IN).sum())
        out["px"] += int(ok.sum())
        if obs is not None:
            out["err"] += amount_error(f0, o0, ok)
            for t in PLACE:
                a, b = placement_parts(f0, o0, t, ok)
                out["place"][str(t)][0] += a
                out["place"][str(t)][1] += b
    return out


def add(runs, key):
    tot = None
    for r in runs:
        s = r[key]
        if tot is None:
            tot = json.loads(json.dumps(s))
            continue
        for k in ("maps", "cells", "gap", "gapMaps", "wet", "px", "err"):
            tot[k] += s[k]
        for t in s["area"]:
            tot["area"][t] += s["area"][t]
        for t in s["place"]:
            tot["place"][t] = [tot["place"][t][0] + s["place"][t][0], tot["place"][t][1] + s["place"][t][1]]
    return tot


def summary(runs):
    """Per-run sums -> the numbers people read, for hrrr, ai and observed."""
    if not runs:
        return {}
    obs = add(runs, "observed")
    out = {"runs": len(runs), "maps": obs["maps"], "from": min(r["run"] for r in runs), "to": max(r["run"] for r in runs)}
    for key in SOURCES + ("observed",):
        s = obs if key == "observed" else add(runs, key)
        row = {"cells": round(s["cells"] / max(s["maps"], 1), 1), "gapShare": round(s["gap"] / max(s["gapMaps"], 1), 3),
               "wetShare": round(s["wet"] / max(s["px"], 1), 4)}
        if key != "observed":
            row["heavyArea"] = {t: (round(s["area"][t] / obs["area"][t], 2) if obs["area"][t] else None) for t in s["area"]}
            row["amountError"] = round(s["err"] / max(s["maps"], 1), 5)
            row["placement"] = {t: (round(1 - a / b, 3) if b else None) for t, (a, b) in s["place"].items()}
        out[key] = row
    return out


# ---- one run ------------------------------------------------------------------------

def score_run(run, log=print, hours=HOURS):
    """{"run", "hrrr", "ai", "observed"} sums for one past run; hours without radar data or HRRR are skipped."""
    import concurrent.futures as cf
    import render_models as rm
    from ml import mix_grid, rain_grid, storm_grid
    ar = rm.area("conus")
    sl = box_slices(ar)
    rain = rain_grid.whole_run(run, mix_grid.grid_area(), log=log)

    def one(h):
        try:
            raw = storm_grid._hrrr_hour(run, h, ar, rain_only=True)["rate"]
            ai = storm_grid.with_our_amounts(raw, rain, h, ar, mix_grid.to_pixels)
            raw, ai, obs = raw[sl], ai[sl], observed(valid_time(run, h), ar)[sl]
            good = np.isfinite(raw) & np.isfinite(ai) & np.isfinite(obs)
            if not good.any():
                return None
            return h, *(np.where(good, v, np.nan) for v in (raw, ai, obs))
        except Exception as e:  # noqa: BLE001
            log(f"  storm score {run} +{h}h: skipped ({e!r})")
            return None
    # Limit concurrent full MRMS decodes and discard maps after scoring each block.
    blocks = []
    scored = []
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        for first in range(0, len(hours), 6):
            got = [g for g in pool.map(one, hours[first:first+6]) if g is not None]
            if not got:
                continue
            leads, raw, ai, obs = zip(*got)
            scored.extend(leads)
            blocks.append(dict(run=run, hrrr=score_maps(raw, obs), ai=score_maps(ai, obs),
                               observed=score_maps(obs, None)))
    if not blocks:
        return None
    return dict(run=run, hours=scored, **{key: add(blocks, key) for key in (*SOURCES, "observed")})


def runs_to_score(today, have, count=4):
    """The 12Z runs of 3, 5, 7 and 9 days ago that aren't scored yet (radar rainfall for their 48 hours is in by then)."""
    out = []
    for back in range(3, 3 + 2 * count, 2):
        run = (today - dt.timedelta(days=back)).strftime("%Y%m%d") + "12"
        if run not in have:
            out.append(run)
    return out


def update(prev, runs, log=print, now=None):
    """The report with these runs added: {"version", "updated", "runs": [...], "latest": summary of
    the runs just added, "all": summary of every kept run}."""
    kept = list((prev or {}).get("runs") or [])
    new = []
    for run in runs:
        r = score_run(run, log=log)
        if r:
            new.append(r)
            log(f"storm score {run}: {json.dumps(summary([r]))}")
    kept = sorted({r["run"]: r for r in kept + new}.values(), key=lambda r: r["run"])[-KEEP_RUNS:]
    now = now or dt.datetime.now(dt.timezone.utc)
    return {"version": 2, "kind": "atmosai-storm-score", "updated": now.isoformat(timespec="seconds"),
            "about": "Hourly rain maps of AtmosDays AI and raw NOAA HRRR against NOAA radar-plus-gauge rainfall (MRMS), "
                     "Hours 1-48 east of the Rockies. Legacy runs sampled every third hour through 36. cells: separate rain areas of 0.1 in/h or more per map. "
                     "gapShare: dry share inside rain areas. heavyArea: area at each inches-per-hour amount against observed. "
                     "amountError: inches per hour, averaged over about 25 miles. placement: fractions skill score within about 12 miles.",
            "complete48": summary([r for r in kept if r.get("hours") == HOURS]),
            "latest": summary(new), "all": summary(kept), "runs": kept}
