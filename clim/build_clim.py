"""Builds the average (climatology) behind the anomaly maps: 500 mb height and 850 mb
temperature for every day of the year and time of day, from NOAA's GEFSv12 reforecast
control run (2000-2019, the 20 years NOAA reran with today's GEFS; public on AWS).

For each grid spot it fits the yearly cycle (3 harmonics) plus the daily cycle (1
harmonic) to short forecasts (6-24 h) from every 4th day, by least squares. The
result is a small file the map job reads (clim/clim_na.npz). Run once by hand:

  python clim/build_clim.py --out clim/clim_na.npz
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import threading
import time
import urllib.request

import eccodes
import numpy as np
from scipy.ndimage import map_coordinates

SRC = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
# Output grid: 0.5 degree, a bit wider than the North America map.
WEST, SOUTH, STEP, NX, NY = -140.0, 10.0, 0.5, 181, 111
# (file, idx field, leads): four times a day, so the daily cycle (sin and cos of the hour) can be fitted.
WANT = {"z500": ("hgt_pres_abv700mb", "HGT:500 mb", (6, 12, 18, 24)),
        "t850": ("tmp_pres", "TMP:850 mb", (6, 12, 18, 24))}
NTERM = 9


def terms(when):
    d = (when.timetuple().tm_yday - 1 + when.hour / 24) / 365.25 * 2 * np.pi
    hr = when.hour / 24 * 2 * np.pi
    return np.array([1, np.cos(d), np.sin(d), np.cos(2 * d), np.sin(2 * d), np.cos(3 * d), np.sin(3 * d),
                     np.cos(hr), np.sin(hr)])


def get(url, rng=None, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def to_grid(msg):
    gid = eccodes.codes_new_from_message(msg)
    try:
        g = lambda k: eccodes.codes_get(gid, k)  # noqa: E731
        vals = eccodes.codes_get_values(gid).reshape(g("Nj"), g("Ni"))
        lat0, lat1 = g("latitudeOfFirstGridPointInDegrees"), g("latitudeOfLastGridPointInDegrees")
        lon0, dlon = g("longitudeOfFirstGridPointInDegrees"), g("iDirectionIncrementInDegrees")
    finally:
        eccodes.codes_release(gid)
    dlat = (lat1 - lat0) / (vals.shape[0] - 1)
    lats = SOUTH + np.arange(NY) * STEP
    lons = (WEST + np.arange(NX) * STEP) % 360
    rr, cc = np.meshgrid((lats - lat0) / dlat, (lons - lon0) / dlon, indexing="ij")
    return map_coordinates(vals, [rr, cc], order=1, mode="nearest")


def one_run(run):
    out = []
    stamp = run.strftime("%Y%m%d%H")
    for name, (fname, field, leads) in WANT.items():
        base = f"{SRC}/{run.year}/{stamp}/c00/Days:1-10/{fname}_{stamp}_c00.grib2"
        rows = [r.split(":") for r in get(base + ".idx").decode().splitlines()]
        for i, r in enumerate(rows):
            lead = r[5].split(" ")[0]
            if ":".join(r[3:5]) == field and r[5] == f"{lead} hour fcst" and int(lead) in leads:
                end = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else None
                msg = get(base, (int(r[1]), end if end is not None else ""))
                out.append((name, run + dt.timedelta(hours=int(lead)), to_grid(msg)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="clim/clim_na.npz")
    ap.add_argument("--every", type=int, default=4, help="days between runs")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    runs, t = [], dt.datetime(2000, 1, 1)
    while t.year < 2020:
        runs.append(t)
        t += dt.timedelta(days=a.every)
    xtx = {k: np.zeros((NTERM, NTERM)) for k in WANT}
    xty = {k: np.zeros((NTERM, NY * NX)) for k in WANT}
    count = {k: 0 for k in WANT}
    lock, done, failed = threading.Lock(), [0], []
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(one_run, r): r for r in runs}
        for fu in cf.as_completed(futs):
            try:
                res = fu.result()
            except Exception as e:  # noqa: BLE001
                failed.append((futs[fu], repr(e)))
                continue
            with lock:
                for name, when, grid in res:
                    x = terms(when)
                    xtx[name] += np.outer(x, x)
                    xty[name] += np.outer(x, grid.ravel())
                    count[name] += 1
                done[0] += 1
                if done[0] % 100 == 0:
                    print(f"{done[0]}/{len(runs)} runs, {time.time() - t0:.0f}s", flush=True)
    for k in WANT:
        # Every term must be pinned down by the samples (times of day and of year).
        cond = np.linalg.cond(xtx[k])
        print(f"{k}: {count[k]} samples, fit condition number {cond:.1f}")
        if cond > 1e4:
            raise SystemExit(f"{k}: the samples can't pin down every term (condition {cond:.3g})")
    coef = {k: np.linalg.solve(xtx[k], xty[k]).reshape(NTERM, NY, NX).astype(np.float32) for k in WANT}
    np.savez_compressed(a.out, west=WEST, south=SOUTH, step=STEP, z500=coef["z500"], t850=coef["t850"],
                        samples=np.array([count["z500"], count["t850"]]), period=np.array([2000, 2019]))
    print(f"saved {a.out}: samples {count}, failed runs {len(failed)} {failed[:3]}")


if __name__ == "__main__":
    main()
