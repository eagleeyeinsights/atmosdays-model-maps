"""AtmosDays AI stage 3: the ensemble archive.

An ensemble is one model run dozens of times with small changes. Where the runs agree the
forecast is firm; where they scatter it is not. Stage 3 learns how far to trust each forecast
from that scatter, so it first needs a saved history of it. This keeps, for every run, the
ensemble's average, spread and chances at the same 1,906 public places as the stage 2
history (406 airports + ml/extra_points.json), plus a coarse North America grid of ECMWF's
upper-air fields for the pattern work (3C). Nothing here reaches customers.

Feeds (all free and public; nothing is paid for):

  aifs     ECMWF AI ensemble (AIFS ENS, 51 members), ECMWF's own statistics files: average and
           spread of 2 m temperature, 10 m and 100 m wind, sea-level pressure (0-360 h, every
           6 h), ECMWF's chances (rain in 24 h of 1/5/10/20/25/50/100 mm, below freezing, wind of
           10/15 m/s, days 5-10 dry/wet spells), and the upper-air grid. 00/06/12/18Z.
  ifsgust  ECMWF physics ensemble (IFS ENS): its chances of gusts of 10/15/25 m/s (22/34/56 mph)
           and of rain in 24 h, the only gust uncertainty ECMWF publishes. 00/12Z.
  gefs     NOAA GEFS (31 members) average and spread files: temperature, dew point, wind,
           gusts, cloud, 6-hour rain, pressure, storm energy (CAPE), moisture (PWAT). 6-240 h. 00/12Z.
  aigefs   NOAA experimental EAGLE ensemble (31 members), distinct from operational aigefs_op:
           average, spread, 10th/50th/90th percentile of temperature, wind, pressure and 6-hour
           rain, and member counts (chances) for rain, freezing and wind thresholds. 6-384 h. 00/12Z.
  hgefs    NOAA hybrid (GEFS + AIGEFS, 62 members) average and spread, from NOAA's own server,
           which keeps only the last couple of days: live only, no history. 6-240 h. 00/12Z.

ECMWF's AI ensemble has no gusts at all, and fetching its single members (dew point, cloud)
means ~10,000 small requests per run against a server that throttles after a handful a minute,
so those are left out; GEFS spread covers dew point, cloud and gusts.

What gets saved: one file per feed per run, `<feed>-YYYYMMDDHH.npz`, in a release per month
`ens-YYYY-MM`. A run counts as done when its file is there, so a missed day is picked up by
the next job. The history matches the stage 2 history (00Z every third day since each feed's
first day) so the two line up for training; from ARCHIVE_START on, every run is kept.

ECMWF data: CC BY 4.0. Anything that shows numbers learned from it must show the credit line.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import os
import threading
import time

import numpy as np

from ml.data import sample
from ml.stage2 import EVERY_DAYS, FIRST_DAY as S2_FIRST_DAY
from render_models import ECMWF_MIRRORS, decode, get, idx_spans, ranges_get

ECMWF_AWS = "https://ecmwf-forecasts.s3.amazonaws.com"
GEFS_AWS = "https://noaa-gefs-pds.s3.amazonaws.com"
AIGEFS_AWS = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com/EAGLE_ensemble"
NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"
CREDIT = "Contains ECMWF AIFS ENS and IFS ENS data, © ECMWF, CC BY 4.0. NOAA GEFS, EAGLE, AIGEFS and HGEFS data are public domain."

ARCHIVE_START = dt.date(2026, 12, 11)  # every run from here on; before it, the stage 2 days only
MPH = 2.23694
LEADS_EC = list(range(0, 361, 6))
LEADS_GEFS = list(range(6, 241, 6))
LEADS_AIGEFS = list(range(6, 385, 6))
GLAT = np.arange(14.0, 70.01, 2.0)    # upper-air grid over North America, 2 degrees
GLON = np.arange(-150.0, -49.99, 2.0)

FEEDS = {
    #          first day with files      runs kept live   hours after the run it is complete   history?
    "aifs":    dict(first=dt.date(2025, 7, 2), hours=(0, 6, 12, 18), ready=7, history=True),
    "ifsgust": dict(first=dt.date(2025, 7, 2), hours=(0, 12), ready=9, history=True),
    "gefs":    dict(first=dt.date(2025, 6, 1), hours=(0, 12), ready=6, history=True),
    "aigefs":  dict(first=dt.date(2025, 6, 1), hours=(0, 12), ready=7.5, history=True),
    "hgefs":   dict(first=ARCHIVE_START, hours=(0, 12), ready=7, history=False, keep_days=2),
}


class Missing(Exception):
    """The run isn't on the server (yet, or ever)."""


# ---- which runs ---------------------------------------------------------------------

def wanted_runs(feed, now=None):
    """Every run this feed should have, newest first, as 'YYYYMMDDHH'."""
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    f = FEEDS[feed]
    out = []
    if f["history"]:
        d = S2_FIRST_DAY
        while d < ARCHIVE_START:
            if d >= f["first"]:
                out.append(d.strftime("%Y%m%d") + "00")
            d += dt.timedelta(days=EVERY_DAYS)
    start = max(ARCHIVE_START, f["first"])
    if "keep_days" in f:
        start = max(start, (now - dt.timedelta(days=f["keep_days"])).date())
    d = start
    while d <= now.date():
        for h in f["hours"]:
            t = dt.datetime(d.year, d.month, d.day, h)
            if t + dt.timedelta(hours=f["ready"]) <= now:
                out.append(t.strftime("%Y%m%d%H"))
        d += dt.timedelta(days=1)
    return sorted(set(out), reverse=True)


def share_of(feed, run, parts):
    """Which runner saves this run. Both ECMWF feeds go to runner 0, so only one runner at a time
    asks ECMWF's copy for anything; the NOAA feeds are spread over the others."""
    import zlib
    if parts == 1 or feed in ("aifs", "ifsgust"):
        return 0
    return 1 + zlib.crc32(f"{feed}-{run}".encode()) % (parts - 1)


def release_of(run):
    return f"ens-{run[:4]}-{run[4:6]}"


def asset_of(feed, run):
    return f"{feed}-{run}.npz"


# ---- downloads ----------------------------------------------------------------------

_ec_lock = threading.Lock()
_ec_last = [0.0]
EC_GAP = 12.0  # seconds between requests to ECMWF's copy: it answers "SlowDown" after a few a minute


def ec_get(url, headers=None):
    with _ec_lock:
        wait = _ec_last[0] + EC_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _ec_last[0] = time.time()
    try:
        return get(url, headers, tries=8 if url.startswith(ECMWF_AWS + "/") else 2)
    except Exception as e:  # noqa: BLE001
        if getattr(e, "code", None) in (403, 404):
            raise Missing(url) from e
        raise


def noaa_get(url, headers=None):
    try:
        return get(url, headers, tries=6)
    except Exception as e:  # noqa: BLE001
        if getattr(e, "code", None) in (403, 404):
            raise Missing(url) from e
        raise


def at(msg, lats, lons):
    return sample(decode(msg), lats, lons).astype(np.float32)


def grid_points():
    la, lo = np.meshgrid(GLAT, GLON, indexing="ij")
    return la.ravel(), lo.ravel()


def window(step):
    """ECMWF step '24-48' -> (24, 48); '36' -> (36, 36)."""
    a, _, b = step.partition("-")
    return int(a), int(b or a)


# ---- ECMWF AI ensemble statistics -----------------------------------------------------

EC_POINT = {("2t", ""): ("t", lambda v: (v - 273.15) * 1.8 + 32, lambda s: s * 1.8),
            ("10si", ""): ("ws", lambda v: v * MPH, lambda s: s * MPH),
            ("100si", ""): ("ws100", lambda v: v * MPH, lambda s: s * MPH),
            ("msl", ""): ("mslp", lambda v: v / 100, lambda s: s / 100)}
EC_POINT_COLS = [f"{n}_{k}" for n, _, _ in EC_POINT.values() for k in ("mean", "sd")]
# upper air on the grid: °C, knots, decametres, hPa
KT = 1.94384
EC_GRID = {("t", "250"): ("t250", lambda v: v - 273.15, lambda s: s), ("t", "500"): ("t500", lambda v: v - 273.15, lambda s: s),
           ("t", "850"): ("t850", lambda v: v - 273.15, lambda s: s), ("ws", "250"): ("ws250", lambda v: v * KT, lambda s: s * KT),
           ("ws", "850"): ("ws850", lambda v: v * KT, lambda s: s * KT), ("z", "300"): ("z300", lambda v: v / 98.0665, lambda s: s / 98.0665),
           ("z", "500"): ("z500", lambda v: v / 98.0665, lambda s: s / 98.0665), ("z", "1000"): ("z1000", lambda v: v / 98.0665, lambda s: s / 98.0665),
           ("msl", ""): ("mslp", lambda v: v / 100, lambda s: s / 100), ("2t", ""): ("t2m", lambda v: v - 273.15, lambda s: s)}
EC_GRID_COLS = [f"{n}_{k}" for n, _, _ in EC_GRID.values() for k in ("mean", "sd")]


def ec_files(run, model):
    day, hh = run[:8], run[8:]
    base = f"{ECMWF_AWS}/{day}/{hh}z/{model}/0p25/enfo/{day}{hh}0000-"
    return [base + "240h-enfo-ep", base + "360h-enfo-ep"]


EC_CHUNK = 128 << 20  # bytes per request: long downloads get cut off, and a cut one is easy to redo


def ec_span(url, headers):
    """One byte range from ECMWF's copy, fetched in EC_CHUNK pieces, each checked for length."""
    a, b = (int(x) for x in headers["Range"].split("=")[1].split("-"))
    parts = []
    for lo in range(a, b + 1, EC_CHUNK):
        hi = min(b, lo + EC_CHUNK - 1)
        for tries in range(4):
            got = ec_get(url, {"Range": f"bytes={lo}-{hi}"})
            if len(got) == hi - lo + 1:
                break
        else:
            raise IOError(f"{url}: bytes {lo}-{hi} kept coming back short")
        parts.append(got)
    return b"".join(parts)


def ec_size(url):
    import urllib.request
    from render_models import UA
    with _ec_lock:
        wait = _ec_last[0] + EC_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _ec_last[0] = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA}), timeout=60) as r:
            return int(r.headers["Content-Length"])
    except Exception as e:  # noqa: BLE001
        if getattr(e, "code", None) in (403, 404):
            raise Missing(url) from e
        raise


def read_ec_file(run, path, reader, *args):
    """Restart the entire file on failover, including the index and all byte ranges."""
    init = dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    if dt.datetime.now(dt.timezone.utc) - init <= dt.timedelta(hours=72):
        for base in ECMWF_MIRRORS:
            if base != ECMWF_AWS:
                try:
                    return reader(base + path.removeprefix(ECMWF_AWS), *args)
                except (OSError, Missing, ValueError) as exc:
                    print(f"ECMWF {run}: retrying the same product from archive ({type(exc).__name__})", flush=True)
    return reader(path, *args)


def ec_whole(path):
    """(keys, GRIB message) for every message of an AIFS ENS statistics file, read straight through.
    The .index files next to these are wrong (offsets overlap, sizes don't match the file), so
    the file itself is walked with ecCodes."""
    import tempfile

    import eccodes
    url = path + ".grib2"
    raw = ec_span(url, {"Range": f"bytes=0-{ec_size(url) - 1}"})
    out = []
    with tempfile.TemporaryFile() as f:
        f.write(raw)
        del raw
        f.seek(0)
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                g = lambda k: eccodes.codes_get(h, k)  # noqa: E731
                lev = g("typeOfLevel")
                keys = {"type": g("dataType"), "param": g("shortName"), "step": str(g("stepRange")),
                        "levelist": str(g("level")) if lev == "isobaricInhPa" else ""}
                out.append((keys, eccodes.codes_get_message(h)))
            finally:
                eccodes.codes_release(h)
    return out


def ec_rows(path, want=None):
    """(index row, GRIB message) for the wanted rows of an IFS ENS statistics file, in ranges joined
    when less than 16 MB apart (the server counts requests, not bytes). IFS's .index files are right."""
    text = ec_get(path + ".index").decode()
    rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    rows = [r for r in rows if want is None or want(r)]
    if not rows:
        return []
    spans = {i: (r["_offset"], r["_offset"] + r["_length"] - 1) for i, r in enumerate(rows)}
    got = ranges_get(path + ".grib2", spans, gap=16 << 20, fetch=ec_span)
    return [(rows[i], got[i]) for i in range(len(rows))]


def chances_from(rows, lats, lons):
    """{param: (uint8 [window, place] in %, 'a-b' window labels)} from ECMWF 'ep' rows."""
    by = {}
    for r, msg in rows:
        if r.get("type") == "ep":
            by.setdefault(r["param"], {})[r["step"]] = msg
    out = {}
    for p, steps in by.items():
        keys = sorted(steps, key=window)
        raw = np.stack([at(steps[k], lats, lons) for k in keys])
        if not np.isfinite(raw).all():
            raise ValueError(f"missing probability in {p}")
        vals = np.clip(np.rint(raw), 0, 100).astype(np.uint8)
        out[p] = (vals, np.array(keys))
    return out


def aifs_run(run, lats, lons, log=print):
    glat, glon = grid_points()
    P = np.full((len(LEADS_EC), len(lats), len(EC_POINT_COLS)), np.nan, dtype=np.float32)
    G = np.full((len(LEADS_EC), len(glat), len(EC_GRID_COLS)), np.nan, dtype=np.float32)
    ep_rows = []
    for path in ec_files(run, "aifs-ens"):
        for r, msg in read_ec_file(run, path, ec_whole):
            if r.get("type") == "ep":
                ep_rows.append((r, msg))
                continue
            k = (r["param"], r.get("levelist", ""))
            h = int(r["step"])
            if h not in LEADS_EC or r.get("type") not in ("em", "es"):
                continue
            li, sd = LEADS_EC.index(h), r["type"] == "es"
            if k in EC_POINT:
                name, fm, fs = EC_POINT[k]
                P[li, :, EC_POINT_COLS.index(f"{name}_{'sd' if sd else 'mean'}")] = (fs if sd else fm)(at(msg, lats, lons))
            if k in EC_GRID:
                name, fm, fs = EC_GRID[k]
                G[li, :, EC_GRID_COLS.index(f"{name}_{'sd' if sd else 'mean'}")] = (fs if sd else fm)(at(msg, glat, glon))
    if not np.isfinite(P).any():
        raise Missing(run)
    out = {"P": np.round(P, 2), "cols": np.array(EC_POINT_COLS), "leads": np.array(LEADS_EC),
           "G": G.reshape(len(LEADS_EC), len(GLAT), len(GLON), -1).astype(np.float16), "gcols": np.array(EC_GRID_COLS),
           "glat": GLAT, "glon": GLON}
    for p, (v, keys) in chances_from(ep_rows, lats, lons).items():
        out[f"ep_{p}"], out[f"ep_{p}_steps"] = v, keys
    return out


def ifsgust_run(run, lats, lons, log=print):
    """IFS ENS chances of gusts (10fgg10/15/25) and 24-hour rain (tpg*), fetched as ranges."""
    def want(r):
        return r.get("type") == "ep" and (r["param"].startswith("10fgg") or r["param"].startswith("tpg"))
    rows = []
    for path in ec_files(run, "ifs"):
        try:
            rows += read_ec_file(run, path, ec_rows, want)
        except Missing:
            if not rows:
                raise
    out = {}
    for p, (v, keys) in chances_from(rows, lats, lons).items():
        out[f"ep_{p}"], out[f"ep_{p}_steps"] = v, keys
    if not any(k.startswith("ep_10fgg") for k in out):
        raise Missing(run)
    return out


# ---- NOAA average and spread files (GEFS, HGEFS) ---------------------------------------

def gefs_want(h, hybrid=False):
    now = f"{h} hour fcst"
    ave = f"{h - 6}-{h} hour ave fcst"
    w = {"t": lambda v, l, f, r: v == "TMP" and l == "2 m above ground" and f == now,
         "u": lambda v, l, f, r: v == "UGRD" and l == "10 m above ground" and f == now,
         "v": lambda v, l, f, r: v == "VGRD" and l == "10 m above ground" and f == now,
         "mslp": lambda v, l, f, r: v == "PRMSL" and f == now,
         "p6": lambda v, l, f, r: v == "APCP" and f == f"{h - 6}-{h} hour acc fcst"}
    if not hybrid:
        w.update({"td": lambda v, l, f, r: v == "DPT" and l == "2 m above ground" and f == now,
                  "gust": lambda v, l, f, r: v == "GUST" and l == "surface" and f == now,
                  "tcc": lambda v, l, f, r: v == "TCDC" and l == "entire atmosphere" and f == ave,
                  "cape": lambda v, l, f, r: v == "CAPE" and l == "surface" and f == now,
                  "pwat": lambda v, l, f, r: v == "PWAT" and f == now})
    return w


def _units(name, v, sd):
    if name in ("t", "td"):
        return v * 1.8 if sd else (v - 273.15) * 1.8 + 32
    if name in ("u", "v", "gust"):
        return v * MPH
    if name == "mslp":
        return v / 100
    return v  # tcc %, p6 mm (kg/m2), cape J/kg, pwat mm


GEFS_VARS = ["t", "td", "u", "v", "gust", "tcc", "p6", "mslp", "cape", "pwat"]
HGEFS_VARS = ["t", "u", "v", "p6", "mslp"]


def stat_run(run, lats, lons, urls, names, leads, hybrid, workers=6):
    """{'P': [lead, place, name_mean/name_sd]} from average + spread files. urls(kind, h) -> url."""
    cols = [f"{n}_{k}" for n in names for k in ("mean", "sd")]
    P = np.full((len(leads), len(lats), len(cols)), np.nan, dtype=np.float32)

    def one(h):
        got = 0
        for kind, sd in (("avg", False), ("spr", True)):
            url = urls(kind, h)
            try:
                spans = idx_spans(noaa_get(url + ".idx").decode(), gefs_want(h, hybrid))
                fields = ranges_get(url, spans, fetch=noaa_get)
            except Missing:
                continue
            for name, msg in fields.items():
                P[leads.index(h), :, cols.index(f"{name}_{'sd' if sd else 'mean'}")] = _units(name, at(msg, lats, lons), sd)
                got += 1
        return got

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        n = sum(pool.map(one, leads))
    if n == 0:
        raise Missing(run)
    return {"P": np.round(P, 2), "cols": np.array(cols), "leads": np.array(leads)}


def gefs_run(run, lats, lons, log=print, leads=None):
    """leads: the hours to read (default: all 10 days the archive keeps)."""
    day, hh = run[:8], run[8:]

    def url(kind, h):
        pre = "geavg" if kind == "avg" else "gespr"
        return f"{GEFS_AWS}/gefs.{day}/{hh}/atmos/pgrb2sp25/{pre}.t{hh}z.pgrb2s.0p25.f{h:03d}"
    return stat_run(run, lats, lons, url, GEFS_VARS, list(leads or LEADS_GEFS), hybrid=False)


def hgefs_run(run, lats, lons, log=print):
    day, hh = run[:8], run[8:]

    def url(kind, h):
        return f"{NOMADS}/hgefs/prod/hgefs.{day}/{hh}/ensstat/products/atmos/grib2/hgefs.t{hh}z.sfc.{kind}.f{h:03d}.grib2"
    return stat_run(run, lats, lons, url, HGEFS_VARS, LEADS_GEFS, hybrid=True, workers=2)


# ---- NOAA AI ensemble members (AIGEFS) --------------------------------------------------

AIGEFS_MEMBERS = 31
AI_VARS = ["t", "ws", "mslp", "p6"]
AI_STATS = ["mean", "sd", "p10", "p50", "p90"]
AI_COLS = [f"{v}_{s}" for v in AI_VARS for s in AI_STATS]
# chances, % of members: 6-hour rain of 0.01/0.1/0.25/0.5/1 in, 24-hour rain of 0.04/0.5/1 in,
# at or below freezing, wind of 22 and 34 mph (ECMWF's 10 and 15 m/s)
AI_CHANCES = [("p6", 0.254), ("p6", 2.54), ("p6", 6.35), ("p6", 12.7), ("p6", 25.4),
              ("p24", 1.0), ("p24", 12.7), ("p24", 25.4), ("tle32", 32.0), ("ws", 22.37), ("ws", 33.55)]
AI_CHANCE_COLS = ["p6_ge_0.01in", "p6_ge_0.1in", "p6_ge_0.25in", "p6_ge_0.5in", "p6_ge_1in",
                  "p24_ge_0.04in", "p24_ge_0.5in", "p24_ge_1in", "t_le_32f", "ws_ge_22mph", "ws_ge_34mph"]


def member_stats(M):
    """M[member, ...] -> [..., AI_STATS] (members that are missing are left out)."""
    with np.errstate(all="ignore"):
        return np.stack([np.nanmean(M, 0), np.nanstd(M, 0), *np.nanpercentile(M, [10, 50, 90], axis=0)], -1)


def member_chances(M, thr, below=False):
    ok = np.isfinite(M)
    hit = (M <= thr) if below else (M >= thr)
    n = ok.sum(0)
    with np.errstate(all="ignore"):
        return np.where(n > 0, 100.0 * (hit & ok).sum(0) / np.maximum(n, 1), np.nan)


def eagle_url(run, m, h):
    day, hh = run[:8], run[8:]
    return f"{AIGEFS_AWS}/aigefs.{day}/{hh}/mem{m:03d}/model/atmos/grib2/aigefs.t{hh}z.sfc.f{h:03d}.grib2"


def eagle_available(run, h, member=AIGEFS_MEMBERS-1):
    try:
        return bool(noaa_get(eagle_url(run, member, h) + ".idx"))
    except Missing:
        return False


def aigefs_member(run, m, h, lats, lons):
    url = eagle_url(run, m, h)
    now = f"{h} hour fcst"
    want = {"u": lambda v, l, f, r: v == "UGRD" and l == "10 m above ground" and f == now,
            "v": lambda v, l, f, r: v == "VGRD" and l == "10 m above ground" and f == now,
            "t": lambda v, l, f, r: v == "TMP" and l == "2 m above ground" and f == now,
            "mslp": lambda v, l, f, r: v == "PRMSL" and f == now,
            "p6": lambda v, l, f, r: v == "APCP" and f == f"{h - 6}-{h} hour acc fcst"}
    try:
        spans = idx_spans(noaa_get(url + ".idx").decode(), want)
        g = {k: at(v, lats, lons) for k, v in ranges_get(url, spans, gap=1 << 22, fetch=noaa_get).items()}
    except Missing:
        return m, h, None
    o = np.full((len(AI_VARS), len(lats)), np.nan, dtype=np.float32)
    if "t" in g:
        o[0] = (g["t"] - 273.15) * 1.8 + 32
    if "u" in g and "v" in g:
        o[1] = np.hypot(g["u"], g["v"]) * MPH
    if "mslp" in g:
        o[2] = g["mslp"] / 100
    if "p6" in g:
        o[3] = np.maximum(g["p6"], 0)
    return m, h, o


def aigefs_run(run, lats, lons, log=print, workers=16):
    # A missing cycle should cost one probe, not almost two thousand requests.
    if dt.datetime.strptime(run, "%Y%m%d%H").date() >= ARCHIVE_START:
        if not eagle_available(run, LEADS_AIGEFS[-1]):
            raise Missing(run)
    M = np.full((AIGEFS_MEMBERS, len(LEADS_AIGEFS), len(AI_VARS), len(lats)), np.nan, dtype=np.float32)
    jobs = [(m, h) for m in range(AIGEFS_MEMBERS) for h in LEADS_AIGEFS]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for m, h, o in pool.map(lambda j: aigefs_member(run, j[0], j[1], lats, lons), jobs):
            if o is not None:
                M[m, LEADS_AIGEFS.index(h)] = o
    have = np.isfinite(M).all(axis=(2, 3)).sum(0)  # complete members per lead
    if have.max() == 0:
        raise Missing(run)
    return aigefs_pack(M, have)


def aigefs_pack(M, have):
    """Boil members M[member, lead, var, place] down to the saved statistics."""
    S = member_stats(M)                                       # [lead, var, place, stat]
    P = np.transpose(S, (0, 2, 1, 3)).reshape(M.shape[1], M.shape[3], -1)  # [lead, place, var*stat]
    p6 = M[:, :, AI_VARS.index("p6")]
    p24 = np.full_like(p6, np.nan)
    p24[:, 3:] = p6[:, 3:] + p6[:, 2:-1] + p6[:, 1:-2] + p6[:, :-3]  # the 24 hours ending at each lead
    src = {"p6": p6, "p24": p24, "tle32": M[:, :, AI_VARS.index("t")], "ws": M[:, :, AI_VARS.index("ws")]}
    Ch = np.stack([member_chances(src[k], thr, below=(k == "tle32")) for k, thr in AI_CHANCES], -1)  # [lead, place, n]
    return {"P": np.round(P, 2).astype(np.float32), "cols": np.array(AI_COLS), "leads": np.array(LEADS_AIGEFS),
            "chances": np.where(np.isfinite(Ch), np.rint(Ch), 255).astype(np.uint8), "chance_cols": np.array(AI_CHANCE_COLS),
            "members": have.astype(np.uint8)}


RUNNERS = {"aifs": aifs_run, "ifsgust": ifsgust_run, "gefs": gefs_run, "aigefs": aigefs_run, "hgefs": hgefs_run}


def save_run(path, feed, run, data, lats, lons):
    np.savez_compressed(path, feed=feed, run=run, lats=lats.astype(np.float32), lons=lons.astype(np.float32),
                        saved=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), credit=CREDIT, **data)


def save_missing(path, feed, run, why):
    """A run that will never come (an old run the server doesn't have): saved so it isn't asked for again."""
    np.savez_compressed(path, feed=feed, run=run, missing=True, why=why)
