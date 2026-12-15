"""Each model's recent record on the map, for the stage 3B mix (ml/mix3b.py).

The 3B trees read, for every forecast model, how far off it has run lately at the spot and which
way. At the airports that could be kept against the airport's own readings, but most spots on the
map have no weather station, so the record that ships is kept against NOAA's hourly surface
analysis (URMA), which covers the whole lower 48 on a 2.5 km grid. The trees were trained on the
record kept the same way.

Once a day this job:
  1. takes the 00Z run of two days ago, whose first 48 hours have now all been analysed, reads the
     five forecasts for those hours at every cell of the 0.1 degree grid (the history collector's
     own reader, ml.stage2.run_block) and the analysis for the same hours, and saves that run's
     part of the record: per cell, model and field, the average miss by night and by day, the
     average size of the miss, and how many hours went in;
  2. adds up the parts of the runs 3, 6, ... 30 days before tomorrow (the same ten runs the trees
     saw in the every-third-day history) into tomorrow's record file, which the map job reads.

Files in the `ai-record` release (all public NOAA and ECMWF open data, no customer places):
  recrun-YYYYMMDD.npz   one 00Z run's part
  record-YYYYMMDD.npz   the record that a run starting on that day reads
  record-latest.json    the country-wide numbers, for the scorecard page

Uses ECMWF AIFS and IFS open data: the AtmosDays AI credit line covers both.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import zipfile

import numpy as np

from ml import mix3b
from ml.mix3b import REC_DAYS, REC_EVERY, REC_LEADS, STATS, VARS

# Both recipes share the source histories, but their starting averages differ.
REC_SRCS = mix3b.REC_SRCS + ["rawbase"]

RELEASE = "ai-record"
KEEP_DAYS = 45          # older files are removed from the release
MIN_RUNS = 5            # a record is written once at least this many of its ten runs are in
STALE_DAYS = 2          # the map job may read a record made for up to this many days earlier
UTC = dt.timezone.utc


def part_name(day):
    return f"recrun-{day:%Y%m%d}.npz"


def record_name(day):
    return f"record-{day:%Y%m%d}.npz"


def window_days(day):
    """The run days whose parts make up the record of a run starting on `day`."""
    return [day - dt.timedelta(days=k) for k in range(REC_EVERY, REC_DAYS + 1, REC_EVERY)]


def ready(day, now):
    """A run's first 48 hours are analysed about 7 hours after they end (URMA posts that late)."""
    end = dt.datetime.combine(day, dt.time(), UTC) + dt.timedelta(hours=REC_LEADS[-1])
    return now >= end + dt.timedelta(hours=9)


# ---- one run's part ---------------------------------------------------------------------

def analysis(when, lats, lons):
    """[place, (t °F, dew °F, wind mph)] from NOAA's surface analysis for one hour (NaN where it has none)."""
    from ml.stage2 import TC, truth_hour
    return truth_hour(when, lats, lons, rain=False)[:, [TC["t"], TC["td"], TC["ws"]]]


def run_part(day, lats, lons, corrected=None, log=print, read=None, truth=None):
    """S[place, REC_SRCS, VARS, STATS] for the 00Z run of `day`, or None when neither NOAA model nor
    the analysis could be read. corrected(A, init_h) -> {"t","td","ws"} [1, lead, place]: the
    place-learning correction of the run's GFS (needed when the trees use it as a voice).
    `read` and `truth` stand in for the downloads in tests."""
    import concurrent.futures as cf
    from ml.stage2 import C, run_block
    n = len(REC_LEADS)
    A = (read or run_block)(day, lats, lons, log=log, hh="00", leads=REC_LEADS)[:n][None]
    if not (np.isfinite(A[..., C["gfs_t"]]).any() or np.isfinite(A[..., C["nbm_t"]]).any()):
        return None
    start = dt.datetime.combine(day, dt.time(), UTC)
    init_h = int(start.timestamp() // 3600)
    ai = corrected(A, [init_h]) if corrected and "ai" in REC_SRCS else None
    if ai is None and "ai" in REC_SRCS:
        ai = {v: np.full(A.shape[:3], np.nan, dtype=np.float32) for v in VARS}
    f = mix3b.inputs(A, [init_h], lons, ai, leads=REC_LEADS)
    whens = [start + dt.timedelta(hours=h) for h in REC_LEADS]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        T = np.stack(list(pool.map(lambda t: (truth or analysis)(t, lats, lons), whens)))[None]
    if not np.isfinite(T).any():
        return None
    raw = mix3b.inputs(A, [init_h], lons, leads=REC_LEADS)
    for v in VARS:
        f["rawbase_" + v] = raw["base_" + v]
    return mix3b.run_stats(f, T, REC_SRCS)[0]


def save_part(path, S):
    """Averages (float16) and counts (uint8) instead of sums: a third of the size, nothing lost that matters."""
    with np.errstate(invalid="ignore", divide="ignore"):
        night = np.where(S[..., 1] > 0, S[..., 0] / S[..., 1], 0)
        day = np.where(S[..., 3] > 0, S[..., 2] / S[..., 3], 0)
        n = S[..., 1] + S[..., 3]
        miss = np.where(n > 0, S[..., 4] / n, 0)
    np.savez_compressed(path, night=night.astype(np.float16), day=day.astype(np.float16), miss=miss.astype(np.float16),
                        night_n=S[..., 1].astype(np.uint8), day_n=S[..., 3].astype(np.uint8),
                        srcs=np.array(REC_SRCS), vars=np.array(VARS))


def load_part(path):
    """S back from save_part, or None when the file was made for other models than this code reads."""
    with np.load(path) as z:
        if [str(s) for s in z["srcs"]] != list(REC_SRCS) or [str(v) for v in z["vars"]] != VARS:
            return None
        nn, dn = z["night_n"].astype(np.float32), z["day_n"].astype(np.float32)
        S = np.zeros(nn.shape + (len(STATS),), dtype=np.float32)
        S[..., 0], S[..., 1] = z["night"].astype(np.float32) * nn, nn
        S[..., 2], S[..., 3] = z["day"].astype(np.float32) * dn, dn
        S[..., 4] = z["miss"].astype(np.float32) * (nn + dn)
    return S


# ---- the record a run reads ---------------------------------------------------------------

def airport_cells(stations, grid):
    """The grid cell (index into the flattened grid) each airport sits in; -1 outside the grid."""
    r = np.rint((np.array([s["lat"] for s in stations]) - grid["south"]) / grid["step"]).astype(int)
    c = np.rint((np.array([s["lon"] for s in stations]) - grid["west"]) / grid["step"]).astype(int)
    ok = (r >= 0) & (c >= 0) & (r < grid["ny"]) & (c < grid["nx"])
    return np.where(ok, r * grid["nx"] + c, -1)


def save_record(path, parts, cells, day, used):
    """Add the parts up and keep what the trees read: per cell the bias by night and day, the miss and the
    count, and the same pooled over the airports' cells."""
    W = np.sum(parts, axis=0)
    bias, miss, n = mix3b.record_values(W, REC_SRCS)
    nb, nm, _ = mix3b.record_values(W[cells[cells >= 0]].sum(0), REC_SRCS)
    np.savez_compressed(path, bias=bias.astype(np.float16), miss=miss.astype(np.float16), n=np.minimum(n, 255).astype(np.uint8),
                        nat_bias=nb, nat_miss=nm, srcs=np.array(REC_SRCS), vars=np.array(VARS),
                        day=np.array(day.isoformat()), runs=np.array([d.isoformat() for d in used]))
    return {"day": day.isoformat(), "runs": [d.isoformat() for d in used],
            "night": {s: {v: _r(nb[si, vi, 0]) for vi, v in enumerate(VARS)} for si, s in enumerate(REC_SRCS)},
            "day_": {s: {v: _r(nb[si, vi, 1]) for vi, v in enumerate(VARS)} for si, s in enumerate(REC_SRCS)},
            "miss": {s: {v: _r(nm[si, vi]) for vi, v in enumerate(VARS)} for si, s in enumerate(REC_SRCS)}}


def _r(x):
    return None if not np.isfinite(x) else round(float(x), 2)


def load_record(path):
    """{"bias" [cell, src, var, night/day], "miss" [cell, src, var], "n" [cell], "nat_bias", "nat_miss", "day", "runs"},
    or None when the file was made for other models than this code reads."""
    with np.load(path) as z:
        if [str(s) for s in z["srcs"]] != list(REC_SRCS) or [str(v) for v in z["vars"]] != VARS:
            return None
        return {"bias": z["bias"].astype(np.float32), "miss": z["miss"].astype(np.float32), "n": z["n"].astype(np.float32),
                "nat_bias": z["nat_bias"].astype(np.float32), "nat_miss": z["nat_miss"].astype(np.float32),
                "day": str(z["day"]), "runs": [str(d) for d in z["runs"]]}


def record_inputs(rec, solar_hour, raw=False):
    """Map the shared history onto one model's training schema, including its own base."""
    srcs = mix3b.RAW_SRCS if raw else mix3b.REC_SRCS
    if rec is None:
        keys = mix3b.RAW_REC + mix3b.RAW_NAT if raw else mix3b.REC + mix3b.NAT
        return {k: np.full(solar_hour.shape, np.nan, dtype=np.float32) for k in keys}
    idx = [REC_SRCS.index("rawbase" if raw and s == "base" else s) for s in srcs]
    # Index sources before adding the run axis so NumPy keeps the cell dimension first.
    local = (rec["bias"][:, idx][None], rec["miss"][:, idx][None], rec["n"][None])
    national = (rec["nat_bias"][idx][None], rec["nat_miss"][idx][None], None)
    f = mix3b.record_inputs(local, solar_hour, srcs=srcs)
    f.update(mix3b.record_inputs(national, solar_hour, prefix="nat_", srcs=srcs))
    return f


def valid(rec, day, cells=None):
    """Reject stale, incomplete or incompatible records before exposing them on a map."""
    if not rec:
        return False
    try:
        target = dt.date.fromisoformat(rec["day"])
        runs = [dt.date.fromisoformat(s) for s in rec["runs"]]
        if not 0 <= (day - target).days <= STALE_DAYS:
            return False
        if len(set(runs)) != len(runs) or len(runs) < MIN_RUNS or not set(runs).issubset(window_days(target)):
            return False
        n = rec["n"]
        shape = (len(REC_SRCS), len(VARS))
        return (n.ndim == 1 and (cells is None or len(n) == cells) and np.any(n > 0)
                and rec["bias"].shape == (len(n), *shape, 2) and rec["miss"].shape == (len(n), *shape)
                and rec["nat_bias"].shape == (*shape, 2) and rec["nat_miss"].shape == shape
                and np.isfinite(rec["nat_miss"]).any())
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


# ---- the release ---------------------------------------------------------------------------

def release_url(name):
    repo = os.environ.get("GITHUB_REPOSITORY", "eagleeyeinsights/atmosdays-model-maps")
    return f"https://github.com/{repo}/releases/download/{RELEASE}/{name}"


def fetch(name, folder, getter=None):
    """Download one release file into `folder` (kept if already there). The path, or None when it isn't in the release."""
    path = os.path.join(folder, name)
    if os.path.exists(path):
        return path
    if getter is None:
        from render_models import get as getter
    try:
        data = getter(release_url(name), tries=2)
    except Exception:  # noqa: BLE001  not made yet
        return None
    os.makedirs(folder, exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    return path


def outdated(names, today):
    """The release files older than KEEP_DAYS (their day is in the name)."""
    import re
    out = []
    for name in names:
        m = re.fullmatch(r"(?:recrun|record)-(\d{4})(\d{2})(\d{2})\.npz", name)
        if m and (today - dt.date(int(m[1]), int(m[2]), int(m[3]))).days > KEEP_DAYS:
            out.append(name)
    return out


def for_run(run, folder, getter=None, log=print):
    """The loaded record for a map run ("YYYYMMDDHH"): the one made for its day, else for up to
    STALE_DAYS earlier (ten runs, shifted by a day or two), else None (the map keeps stage 1)."""
    day = dt.date(int(run[:4]), int(run[4:6]), int(run[6:8]))
    for back in range(STALE_DAYS + 1):
        path = fetch(record_name(day - dt.timedelta(days=back)), folder, getter)
        if path:
            try:
                rec = load_record(path)
            except Exception as e:  # noqa: BLE001  a cut-off download: as if not there
                log(f"  atmosai {run}: record file unreadable ({e!r})")
                rec = None
            if valid(rec, day) and rec["day"] == (day - dt.timedelta(days=back)).isoformat():
                return rec
    log(f"  atmosai {run}: no record of the last {STALE_DAYS + 1} days; keeping stage 1")
    return None


def daily(folder, stations, grid, lats, lons, corrected=None, now=None, max_parts=24, upload=None, have=None, log=print,
          read=None, truth=None):
    """Make the missing parts and the records for today and tomorrow. `upload(path)` sends a file to the
    release; `have(name)` fetches one from it (path or None). Returns the names written."""
    now = now or dt.datetime.now(UTC)
    today = now.date()
    have = have or (lambda name: fetch(name, folder))
    os.makedirs(folder, exist_ok=True)
    cells = airport_cells(stations, grid)
    wrote, made = [], 0
    summary = None
    for target in (today, today + dt.timedelta(days=1)):
        parts, used = [], []
        for d in window_days(target):
            path = have(part_name(d))
            try:
                S = load_part(path) if path else None
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
                log(f"record: rebuilding unreadable part for {d} ({e!r})")
                S = None
            if S is None and ready(d, now) and made < max_parts:
                S = run_part(d, lats, lons, corrected, log=lambda m: log("record" + m), read=read, truth=truth)
                made += 1
                if S is not None:
                    path = os.path.join(folder, part_name(d))
                    save_part(path, S)
                    S = load_part(path)          # exactly what later days will read back
                    wrote.append(part_name(d))
                    if upload:
                        upload(path)
            if S is not None:
                parts.append(S)
                used.append(d)
        if len(parts) < MIN_RUNS:
            log(f"record for {target}: only {len(parts)} of {len(window_days(target))} runs in; not written")
            continue
        path = os.path.join(folder, record_name(target))
        summary = save_record(path, parts, cells, target, used)
        wrote.append(record_name(target))
        log(f"record for {target}: {len(parts)} runs, {used[-1]} to {used[0]}")
        if upload:
            upload(path)
    if summary:
        path = os.path.join(folder, "record-latest.json")
        with open(path, "w") as f:
            json.dump({"made": now.isoformat(timespec="seconds"), "against": "NOAA URMA surface analysis",
                       "what": "Average miss (forecast minus analysis) at the 406 airports' grid cells over the first 48 hours "
                               "of up to ten 00Z runs in the last 30 days. Temperature and dew point in °F, wind in mph.",
                       "credit": mix3b.ECMWF_CREDIT, **summary}, f, indent=1)
        wrote.append("record-latest.json")
        if upload:
            upload(path)
    return wrote
