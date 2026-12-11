"""Live rain scoreboard for AtmosDays AI: the rain the site showed, scored once it has fallen.

Each day this works out one finished AtmosDays AI run (yesterday's 12Z, so every source is in)
with the same code the map job uses (ml/rain_grid.py), packs it into the same spot file
(ml/mix_grid.points_bytes, so the rounding and the 2.54 in top are the site's) and reads the
chance and amount back at the 1,906 stage 2 places (406 airports and 1,500 others), next to
NOAA's blend at the same cells. Once NOAA's 6-hour rain analysis (URMA, radar plus gauges)
has those hours, the saved runs are scored the way ml/rain.py scores its newest weeks: chance
(Brier), 6-hour amount, day and week totals, the wettest weeks. Saved runs are never learned
from, so this is the forecast as people saw it, on weather that came after it.

Files (release ml-data): rainlive-YYYY-MM.npz (runs, R[run, lead, place, 4] = chance %, rain in,
NOAA chance %, NOAA rain in), rainlive-truth.npz (hours, measured rain mm at the places),
rain-live-report.json (the scoreboard). Only public places: never customer places.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import glob
import json
import os

import numpy as np

from ml.data import LEADS

KEEP_DAYS = 120  # the scoreboard covers the runs of the last four months
COLS = ["pop", "rain", "nbm_pop", "nbm_rain"]


def run_to_save(today):
    """Yesterday's 12Z run: by the morning every source of it is out."""
    return (today - dt.timedelta(days=1)).strftime("%Y%m%d") + "12"


def month_path(data, run):
    return os.path.join(data, f"rainlive-{run[:4]}-{run[4:6]}.npz")


def at_places(run, lats, lons, log=print):
    """R[lead, place, 4] for one run, as the site's spot file holds it."""
    from ml import mix_grid, rain_grid
    pa = mix_grid.grid_area()
    whole = rain_grid.whole_run(run, pa, log)
    data = mix_grid.points_bytes({h: {"pop": w["pop"], "rain": w["rain"]} for h, w in whole.items()})
    R = np.full((len(LEADS), len(lats), len(COLS)), np.nan, dtype=np.float32)
    r = np.rint((np.asarray(lats) - mix_grid.GRID["south"]) / mix_grid.GRID["step"]).astype(int)
    c = np.rint((np.asarray(lons) - mix_grid.GRID["west"]) / mix_grid.GRID["step"]).astype(int)
    inside = (r >= 0) & (c >= 0) & (r < mix_grid.GRID["ny"]) & (c < mix_grid.GRID["nx"])
    for k in np.flatnonzero(inside):
        got = mix_grid.read_point(data, lats[k], lons[k])
        for li, h in enumerate(LEADS):
            hi = mix_grid.HOURS.index(h)
            R[li, k, 0] = np.nan if got["pop"][hi] is None else got["pop"][hi]
            R[li, k, 1] = np.nan if got["rain"][hi] is None else got["rain"][hi]
    for li, h in enumerate(LEADS):
        w = whole.get(h) or {}
        if w.get("nbm_pop") is not None:
            R[li, inside, 2] = w["nbm_pop"][r[inside], c[inside]]
            R[li, inside, 3] = w["nbm_rain"][r[inside], c[inside]]
    return R


def save_run(data, run, lats, lons, log=print):
    """Adds the run to its month file (replacing it if saved before). Returns the file path."""
    R = at_places(run, lats, lons, log)
    path = month_path(data, run)
    runs, Rs = [], []
    if os.path.exists(path):
        z = np.load(path)
        runs, Rs = [str(x) for x in z["runs"]], list(z["R"])
    if run in runs:
        Rs[runs.index(run)] = R
    else:
        runs.append(run)
        Rs.append(R)
    np.savez_compressed(path, runs=np.array(runs), R=np.stack(Rs))
    log(f"rain live: saved run {run} ({int(np.isfinite(R[..., 1]).sum()):,} amounts)")
    return path


def _hour_dt(h):
    return dt.datetime.fromtimestamp(int(h) * 3600, dt.timezone.utc)


def truth_at(hours, lats, lons, log=print):
    """{unix hour: measured 6-hour rain (mm) at the places} from NOAA's URMA analysis, where it is out."""
    from render_models import decode, get
    from ml.stage2 import URMA, lambert_at

    def one(h):
        t = _hour_dt(h)
        ymd, hh = t.strftime("%Y%m%d"), t.strftime("%H")
        try:
            g = decode(get(f"{URMA}/urma2p5.{ymd}/urma2p5.{ymd}{hh}.pcp_06h.wexp.grb2", tries=2))
            return h, lambert_at(g, lats, lons).astype(np.float32)
        except Exception:  # noqa: BLE001  not analysed yet (or missing): tried again tomorrow
            return h, None
    out = {}
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        for h, v in pool.map(one, hours):
            if v is not None:
                out[h] = v
    log(f"rain live: {len(out)} of {len(hours)} new hours measured")
    return out


def load_saved(data, today):
    runs, Rs = [], []
    first = today - dt.timedelta(days=KEEP_DAYS)
    for p in sorted(glob.glob(os.path.join(data, "rainlive-2*.npz"))):
        z = np.load(p)
        for run, R in zip(z["runs"], z["R"]):
            if dt.datetime.strptime(str(run)[:8], "%Y%m%d").date() >= first:
                runs.append(str(run))
                Rs.append(R)
    return runs, Rs


def update_truth(data, runs, lats, lons, now, log=print):
    path = os.path.join(data, "rainlive-truth.npz")
    have = {}
    if os.path.exists(path):
        z = np.load(path)
        have = {int(h): v for h, v in zip(z["hours"], z["T"])}
    want = set()
    now_h = int(now.timestamp() // 3600)
    for run in runs:
        init = int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)
        want |= {init + h for h in LEADS if init + h <= now_h - 3}
    new = truth_at(sorted(want - set(have)), lats, lons, log)
    have.update(new)
    keep = sorted(h for h in have if h >= now_h - 24 * (KEEP_DAYS + 8))
    if keep:
        np.savez_compressed(path, hours=np.array(keep), T=np.stack([have[h] for h in keep]))
    return {h: have[h] for h in keep}, path


def scoreboard(runs, Rs, truth, n_air):
    """The saved runs against what fell, scored like the newest weeks in ml/rain.py."""
    from ml.rain import MM_IN, later_score
    pop, amt, nbp, nbr, y, init, lead, place = ([] for _ in range(8))
    for run, R in zip(runs, Rs):
        i0 = int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)
        for li, h in enumerate(LEADS):
            t = truth.get(i0 + h)
            if t is None:
                continue
            ok = np.isfinite(t) & np.all(np.isfinite(R[li]), axis=1)
            k = np.flatnonzero(ok)
            pop.append(R[li, k, 0]); amt.append(R[li, k, 1]); nbp.append(R[li, k, 2]); nbr.append(R[li, k, 3] * MM_IN)
            y.append(t[k]); init.append(np.full(len(k), i0)); lead.append(np.full(len(k), h)); place.append(k)
    if not y:
        return None
    cat = np.concatenate
    rep = later_score(cat(pop), cat(amt), cat(y), cat(nbr), cat(nbp), cat(init), cat(lead), cat(place))
    rep["what"] = ("AtmosDays AI rain as the site showed it (the spot file, after the 15% cutoff and rounding), saved before "
                   "the rain fell, against NOAA's 6-hour rain analysis (URMA) at 406 airports and 1,500 other places, "
                   "next to NOAA's National Blend of Models at the same places and hours.")
    rep["airportsFirst"] = n_air
    return rep


def run(data, stations, today=None, log=print):
    """Save yesterday's 12Z run, fill in what has been measured, write rain-live-report.json.
    Returns the files to keep in the release."""
    from ml.stage2 import load_places
    today = today or dt.date.today()
    now = dt.datetime.now(dt.timezone.utc)
    lats, lons = load_places(stations)
    keep = []
    try:
        keep.append(save_run(data, run_to_save(today), lats, lons, log))
    except Exception as e:  # noqa: BLE001  a missing run must not stop the scoring
        log(f"rain live: run not saved: {e!r}")
    runs, Rs = load_saved(data, today)
    truth, tpath = update_truth(data, runs, lats, lons, now, log)
    keep.append(tpath)
    rep = scoreboard(runs, Rs, truth, len(stations))
    out = {"made": now.isoformat(timespec="seconds"), "runsSaved": len(runs), "score": rep}
    path = os.path.join(data, "rain-live-report.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    keep.append(path)
    if rep:
        log("rain live: " + json.dumps({k: rep[k] for k in ("runsFrom", "runsTo", "runs", "rows", "chance", "averageIn")})
            + " week " + json.dumps(rep["totals"]["week"]))
    return [p for p in keep if p and os.path.exists(p)]
