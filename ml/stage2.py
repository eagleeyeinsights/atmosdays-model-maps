"""AtmosDays AI stage 2: past forecasts and what happened, for rain, gusts, cloud and pressure.

Stage 1 (ml/mix.py) kept only temperature, dew point and wind at the airports. This
collects, in one pass, everything the next fields need:

  - five forecasts: NOAA GFS, ECMWF AIFS, NOAA NBM, ECMWF IFS and NOAA HRRR (first 48 hours),
    each with 6-hour rain, gusts, cloud cover and sea-level pressure where the model has them
    (plus temperature, dew point and wind, so the stage 1 mix can be tested at new places);
  - what happened, from NOAA's analyses instead of airport reports (airports only write down
    rain and gusts when they happen): the 6-hour rain analysis (radar plus gauges) and the
    hourly surface analysis (URMA), both on a 2.5 km grid covering the lower 48;
  - at the 406 airports plus about 1,500 other places (ml/extra_points.json), so the trees
    learn hills, valleys, coasts and small towns too.

Files in the `ml-data` release:
  s2-YYYY-MM.npz     A[run, lead, place, COLS] float32, with the run days
  truth-YYYY-MM.npz  T[valid hour, place, TRUTH] float32, every 6 hours of the month

All free public data on AWS. Anything that shows numbers learned from these must show the
ECMWF credit line (AIFS and IFS are CC BY 4.0).
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import os
import time

import numpy as np

from ml.data import GFS, LEADS, c_to_f, sample
from ml.mix import ECMWF_AWS, aifs_src, sample_any, sample_lambert
from render_models import decode, get, hrrr_url, idx_spans, nbm_url, ranges_get

URMA = "https://noaa-urma-pds.s3.amazonaws.com"
FIRST_DAY = dt.date(2024, 3, 1)   # AIFS and 0.25 degree IFS open data start here
EVERY_DAYS = 3
WAIT_DAYS = 9                     # a run is collected once its 7 days have happened and been analysed
HRRR_LEADS = [h for h in LEADS if h <= 48]
SRCS = ["gfs", "aifs", "nbm", "ifs", "hrrr"]
VALS = ["t", "td", "ws", "gust", "tcc", "mslp", "p6"]   # °F, °F, mph, mph, %, hPa, mm in 6 hours
COLS = [f"{s}_{v}" for s in SRCS for v in VALS] + ["nbm_pop6"]  # NBM's own 6-hour rain chance, %
C = {k: i for i, k in enumerate(COLS)}
TRUTH = ["p6", "t", "td", "ws", "gust", "tcc"]
TC = {k: i for i, k in enumerate(TRUTH)}
MPH = 2.23694
HERE = os.path.dirname(os.path.abspath(__file__))


def load_places(stations):
    """The airports first (same order as stations.json), then the extra places."""
    with open(os.path.join(HERE, "extra_points.json")) as f:
        extra = json.load(f)["points"]
    lats = np.array([s["lat"] for s in stations] + [p[0] for p in extra], dtype=np.float64)
    lons = np.array([s["lon"] for s in stations] + [p[1] for p in extra], dtype=np.float64)
    return lats, lons


def run_days(today=None):
    today = today or dt.date.today()
    last = today - dt.timedelta(days=WAIT_DAYS)
    days, d = [], FIRST_DAY
    while d <= last:
        days.append(d)
        d += dt.timedelta(days=EVERY_DAYS)
    return days


def months(today=None):
    by = {}
    for d in run_days(today):
        by.setdefault(d.strftime("%Y-%m"), []).append(d)
    return by


def month_done(path, days):
    """A month file is finished when it holds every run day (the newest month grows)."""
    if not os.path.exists(path):
        return False
    try:
        have = set(str(x) for x in np.load(path)["days"])
    except Exception:  # noqa: BLE001  a cut-off download
        return False
    return all(d.isoformat() in have for d in days)


# ---- the five forecasts ------------------------------------------------------------

def blank(n):
    return {v: np.full(n, np.nan, dtype=np.float32) for v in VALS}


def temps(g, out):
    if "t" in g:
        t = g["t"] - 273.15
        out["t"] = c_to_f(t)
        if "td" in g:
            out["td"] = c_to_f(np.minimum(g["td"] - 273.15, t))


def pooled(fn, leads, workers):
    out = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for h, v in pool.map(fn, leads):
            if v is not None:
                out[h] = v
    return out


def gfs_run(day, lats, lons, hh="00", leads=None):
    ymd = day.strftime("%Y%m%d")

    def one(h):
        acc = f"{h - 6}-{h} hour acc fcst"
        now = f"{h} hour fcst"
        want = {"t": lambda v, l, f, r: v == "TMP" and l == "2 m above ground",
                "td": lambda v, l, f, r: v == "DPT" and l == "2 m above ground",
                "u": lambda v, l, f, r: v == "UGRD" and l == "10 m above ground",
                "v": lambda v, l, f, r: v == "VGRD" and l == "10 m above ground",
                "gust": lambda v, l, f, r: v == "GUST" and l == "surface",
                "tcc": lambda v, l, f, r: v == "TCDC" and l == "entire atmosphere" and f == now,
                "tcc_ave": lambda v, l, f, r: v == "TCDC" and l == "entire atmosphere" and "ave" in f,
                "mslp": lambda v, l, f, r: v == "PRMSL",
                "p6": lambda v, l, f, r: v == "APCP" and f == acc}
        try:
            url = f"{GFS}/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{h:03d}"
            spans = idx_spans(get(url + ".idx").decode(), want)
            g = {k: sample(decode(v), lats, lons) for k, v in ranges_get(url, dict(spans)).items()}
        except Exception:  # noqa: BLE001  a missing hour is left out
            return h, None
        o = blank(len(lats))
        temps(g, o)
        if "u" in g and "v" in g:
            o["ws"] = np.hypot(g["u"], g["v"]) * MPH
        if "gust" in g:
            o["gust"] = g["gust"] * MPH
        cloud = g.get("tcc", g.get("tcc_ave"))
        if cloud is not None:
            o["tcc"] = cloud
        if "mslp" in g:
            o["mslp"] = g["mslp"] / 100
        if "p6" in g:
            o["p6"] = g["p6"]
        return h, o

    return pooled(one, leads or LEADS, 6)


def nbm_run(run, lats, lons, leads=None):
    def one(h):
        acc = f"{h - 6}-{h} hour acc fcst"
        now = f"{h} hour fcst"
        want = {"t": lambda v, l, f, r: v == "TMP" and l == "2 m above ground" and f == now and r == "",
                "td": lambda v, l, f, r: v == "DPT" and l == "2 m above ground" and f == now and r == "",
                "ws": lambda v, l, f, r: v == "WIND" and l == "10 m above ground" and f == now and r == "",
                "gust": lambda v, l, f, r: v == "GUST" and l == "10 m above ground" and f == now and r == "",
                "tcc": lambda v, l, f, r: v == "TCDC" and l == "surface" and f == now and r == "",
                "p6": lambda v, l, f, r: v == "APCP" and f == acc and r == "",
                "pop6": lambda v, l, f, r: v == "APCP" and f == acc and r.startswith("prob >0.254")}
        try:
            url = nbm_url(run, h)
            spans = idx_spans(get(url + ".idx").decode(), want)
            g = {k: sample_lambert(decode(v), lats, lons) for k, v in ranges_get(url, dict(spans)).items()}
        except Exception:  # noqa: BLE001
            return h, None
        o = blank(len(lats))
        temps(g, o)
        for k, f in (("ws", MPH), ("gust", MPH), ("tcc", 1), ("p6", 1)):
            if k in g:
                o[k] = g[k] * f
        o["pop6"] = g.get("pop6", np.full(len(lats), np.nan))
        return h, o

    return pooled(one, leads or LEADS, 6)


def hrrr_run(run, lats, lons, leads=None):
    def one(h):
        want = {"t": lambda v, l, f, r: v == "TMP" and l == "2 m above ground",
                "td": lambda v, l, f, r: v == "DPT" and l == "2 m above ground",
                "u": lambda v, l, f, r: v == "UGRD" and l == "10 m above ground",
                "v": lambda v, l, f, r: v == "VGRD" and l == "10 m above ground",
                "gust": lambda v, l, f, r: v == "GUST" and l == "surface",
                "tcc": lambda v, l, f, r: v == "TCDC" and l == "entire atmosphere",
                "mslp": lambda v, l, f, r: v == "MSLMA",
                # rain since the run began ("0-12 hour acc", and "0-1 day acc" at 24 hours)
                "tp": lambda v, l, f, r: v == "APCP" and f.startswith("0-") and "acc" in f}
        try:
            url = hrrr_url(run, h)
            spans = idx_spans(get(url + ".idx").decode(), want)
            g = {k: sample_lambert(decode(v), lats, lons) for k, v in ranges_get(url, dict(spans)).items()}
        except Exception:  # noqa: BLE001
            return h, None
        o = blank(len(lats))
        temps(g, o)
        if "u" in g and "v" in g:
            o["ws"] = np.hypot(g["u"], g["v"]) * MPH
        if "gust" in g:
            o["gust"] = g["gust"] * MPH
        if "tcc" in g:
            o["tcc"] = g["tcc"]
        if "mslp" in g:
            o["mslp"] = g["mslp"] / 100
        o["tp"] = g.get("tp")
        return h, o

    out = pooled(one, [h for h in HRRR_LEADS if not leads or h in leads], 4)
    running_total(out)
    return out


def running_total(out):
    """Turn rain since the start of the run ("tp") into rain in the 6 hours before each lead."""
    for h in sorted(out):
        tp = out[h].pop("tp", None)
        prev = 0.0 if h == 6 else out.get(h - 6, {}).get("_tp")
        out[h]["_tp"] = tp
        if tp is not None and prev is not None:
            out[h]["p6"] = np.maximum(tp - prev, 0).astype(np.float32)
    for o in out.values():
        o.pop("_tp", None)


EC_WANT = {"2t": "t", "2d": "td", "10u": "u", "10v": "v", "msl": "mslp", "tp": "tp", "tcc": "tcc", "10fg": "gust"}


def ec_message(msg, lats, lons):
    """Values at the places and the field's unit (ECMWF's two models don't agree on rain's)."""
    import eccodes
    gid = eccodes.codes_new_from_message(msg)
    try:
        units = eccodes.codes_get(gid, "units")
    finally:
        eccodes.codes_release(gid)
    return sample_any(msg, lats, lons), units


def ec_run(run, lats, lons, src, workers=3, fetch=None, leads=None):
    """One ECMWF run (src "ifs", "aifs" or "aifs-single") from the AWS copy, which keeps the history
    (or through `fetch`, for a fresh run that the faster copies still hold)."""
    def aws(path, headers=None):
        return get(ECMWF_AWS + path, headers, tries=6)
    fetch = fetch or aws

    def one(h):
        path = f"/{run[:8]}/{run[8:]}z/{src}/0p25/oper/{run}0000-{h}h-oper-fc"
        try:
            idx = [json.loads(x) for x in fetch(path + ".index").decode().splitlines() if x.strip()]
            spans = {}
            for r in idx:
                k = EC_WANT.get(r["param"])
                if k and k not in spans and r.get("levtype") == "sfc":
                    spans[k] = (r["_offset"], r["_offset"] + r["_length"] - 1)
            if "t" not in spans:
                return h, None
            g, units = {}, {}
            for k, v in ranges_get(path + ".grib2", spans, fetch=fetch, gap=1 << 18).items():
                g[k], units[k] = ec_message(v, lats, lons)
        except Exception:  # noqa: BLE001
            return h, None
        o = blank(len(lats))
        temps(g, o)
        if "u" in g and "v" in g:
            o["ws"] = np.hypot(g["u"], g["v"]) * MPH
        if "gust" in g:
            o["gust"] = g["gust"] * MPH
        if "tcc" in g:
            o["tcc"] = g["tcc"] * (100 if units["tcc"] != "%" else 1)
        if "mslp" in g:
            o["mslp"] = g["mslp"] / 100
        if "tp" in g:
            o["tp"] = g["tp"] * (1000 if units["tp"] == "m" else 1)
        return h, o

    leads = leads or LEADS
    out = pooled(one, leads, workers)
    missed = [h for h in leads if h not in out]
    if missed and len(missed) < len(leads):  # ECMWF's copy turns busy downloaders away: one slower pass
        time.sleep(15)
        for h in missed:
            v = one(h)[1]
            if v is not None:
                out[h] = v
    running_total(out)
    return out


def run_block(day, lats, lons, log=print, hh="00", ec_fetch=None, leads=None):
    """A[lead, place, COLS] for one run (the history is all 00Z; the maps also read 12Z runs).
    With `leads`, only those hours are read (the rest stay blank): the record job needs the first 48."""
    run = day.strftime("%Y%m%d") + hh
    jobs = {"gfs": lambda: gfs_run(day, lats, lons, hh, leads), "nbm": lambda: nbm_run(run, lats, lons, leads),
            "hrrr": lambda: hrrr_run(run, lats, lons, leads), "aifs": lambda: ec_run(run, lats, lons, aifs_src(day), fetch=ec_fetch, leads=leads),
            "ifs": lambda: ec_run(run, lats, lons, "ifs", fetch=ec_fetch, leads=leads)}
    got = {}
    with cf.ThreadPoolExecutor(max_workers=5) as pool:
        futs = {s: pool.submit(f) for s, f in jobs.items()}
        for s, f in futs.items():
            try:
                got[s] = f.result()
            except Exception as e:  # noqa: BLE001  one model missing that day: the others still teach
                log(f"  {day}: {s} missing ({e!r})")
                got[s] = {}
    A = np.full((len(LEADS), len(lats), len(COLS)), np.nan, dtype=np.float32)
    for s in SRCS:
        for h, o in got[s].items():
            li = LEADS.index(h)
            for v in VALS:
                A[li, :, C[f"{s}_{v}"]] = o[v]
            if s == "nbm":
                A[li, :, C["nbm_pop6"]] = o["pop6"]
    log(f"  {day}: " + ", ".join(f"{s} {len(got[s])}" for s in SRCS) + " hours")
    return A


def build_month(month, days, lats, lons, old=None, log=print, parallel=2):
    """Collect a month's runs (keeping any already in the file)."""
    kept = {}
    if old and os.path.exists(old):
        try:
            z = np.load(old)
            kept = {str(d): z["A"][i] for i, d in enumerate(z["days"])}
        except Exception:  # noqa: BLE001
            kept = {}
    need = [d for d in days if d.isoformat() not in kept]
    with cf.ThreadPoolExecutor(max_workers=parallel) as pool:
        for d, A in zip(need, pool.map(lambda d: run_block(d, lats, lons, log), need)):
            if np.isfinite(A[:, :, C["gfs_t"]]).any() or np.isfinite(A[:, :, C["nbm_t"]]).any():
                kept[d.isoformat()] = A  # a run with neither NOAA model is tried again next time
    names = sorted(kept)
    return np.stack([kept[n] for n in names]), names


def save_month(path, A, names):
    np.savez_compressed(path, A=A, days=np.array(names), cols=np.array(COLS), leads=np.array(LEADS))


# ---- what happened -----------------------------------------------------------------

def lambert_at(grid, lats, lons):
    """Like sample_lambert, but a place next to a missing cell is missing (not pulled toward zero)."""
    v = sample_lambert(grid, lats, lons)
    bad = np.isnan(grid.values)
    if bad.any():
        grid.values = bad.astype(np.float64)
        v[sample_lambert(grid, lats, lons) > 0] = np.nan
    return v


def truth_hour(when, lats, lons, rain=True):
    """TRUTH values at the places for one valid hour (a datetime, UTC). rain=False leaves the rain file unread."""
    out = np.full((len(lats), len(TRUTH)), np.nan, dtype=np.float32)
    ymd, hh = when.strftime("%Y%m%d"), when.strftime("%H")
    try:  # rain in the 6 hours ending now
        if not rain:
            raise LookupError("not asked for")
        g = decode(get(f"{URMA}/urma2p5.{ymd}/urma2p5.{ymd}{hh}.pcp_06h.wexp.grb2", tries=3))
        out[:, TC["p6"]] = lambert_at(g, lats, lons)
    except Exception:  # noqa: BLE001
        pass
    try:  # the surface analysis (index files start in mid 2024)
        url = f"{URMA}/urma2p5.{ymd}/urma2p5.t{hh}z.2dvaranl_ndfd.grb2_wexp"
        want = {"t": lambda v, l, f, r: v == "TMP", "td": lambda v, l, f, r: v == "DPT",
                "ws": lambda v, l, f, r: v == "WIND", "gust": lambda v, l, f, r: v == "GUST",
                "tcc": lambda v, l, f, r: v == "TCDC"}
        spans = idx_spans(get(url + ".idx", tries=2).decode(), want)
        g = {k: lambert_at(decode(v), lats, lons) for k, v in ranges_get(url, dict(spans)).items()}
        if "t" in g:
            out[:, TC["t"]] = c_to_f(g["t"] - 273.15)
        if "td" in g:
            out[:, TC["td"]] = c_to_f(g["td"] - 273.15)
        for k, f in (("ws", MPH), ("gust", MPH), ("tcc", 1)):
            if k in g:
                out[:, TC[k]] = g[k] * f
    except Exception:  # noqa: BLE001
        pass
    return out


def month_hours(month, today=None):
    """Every 6 hours of a month that has been analysed by now."""
    y, m = int(month[:4]), int(month[5:])
    t = dt.datetime(y, m, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime.combine((today or dt.date.today()) - dt.timedelta(days=1), dt.time(), dt.timezone.utc)
    out = []
    while t.month == m and t <= end:
        out.append(t)
        t += dt.timedelta(hours=6)
    return out


def truth_done(path, month, today=None):
    if not os.path.exists(path):
        return False
    try:
        return len(np.load(path)["hours"]) >= len(month_hours(month, today))
    except Exception:  # noqa: BLE001
        return False


def build_truth(month, lats, lons, today=None, log=print):
    hours = month_hours(month, today)
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        T = np.stack(list(pool.map(lambda t: truth_hour(t, lats, lons), hours)))
    unix = np.array([int(t.timestamp() // 3600) for t in hours], dtype=np.int64)
    log(f"truth-{month}: {len(hours)} hours; rain known {np.isfinite(T[:, :, TC['p6']]).mean():.0%}, "
        f"gusts known {np.isfinite(T[:, :, TC['gust']]).mean():.0%}")
    return T, unix


def save_truth(path, T, unix):
    np.savez_compressed(path, T=T, hours=unix, cols=np.array(TRUTH))
