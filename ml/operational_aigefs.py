"""Operational AIGEFS. The existing aigefs key continues to mean the EAGLE S3 path.

Collect the same 00/12 UTC cycles as HGEFS. Never fill a missing member with
EAGLE or save a partial cycle. Only public archive points leave this runner.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
from pathlib import Path
import subprocess

import eccodes as ec
import numpy as np

from ml import ensarchive as ea
from ml.stage2 import load_places

FEED = "aigefs_op"
ROOT = ea.NOMADS + "/aigefs/prod"
FIELDS = {"10u": "m s**-1", "10v": "m s**-1", "2t": "K", "prmsl": "Pa", "tp": "kg m**-2"}


def wanted(now):
    # NOMADS rotates by UTC date. Retry yesterday while it is still available.
    for day in (now.date(), now.date() - dt.timedelta(days=1)):
        for hh in (12, 0):
            init = dt.datetime.combine(day, dt.time(hh), tzinfo=dt.timezone.utc)
            if now >= init + dt.timedelta(hours=7, minutes=30):
                yield init.strftime("%Y%m%d%H")


def url(run, member, lead):
    day, hour = run[:8], run[8:]
    return (f"{ROOT}/aigefs.{day}/{hour}/mem{member:03d}/model/atmos/grib2/"
            f"aigefs.t{hour}z.sfc.f{lead:03d}.grib2")


def read_fields(blob, run, member, lead, lat, lon):
    """Validate identities before interpolation. One request contains all five fields."""
    fields = {}
    while blob:
        length = int.from_bytes(blob[8:16], "big")
        if blob[:4] != b"GRIB" or length < 20 or length > len(blob) or blob[length-4:length] != b"7777":
            raise ValueError("truncated operational GRIB")
        message, blob = blob[:length], blob[length:]
        gid = ec.codes_new_from_message(message)
        try:
            def get(key):
                return ec.codes_get(gid, key)
            name = get("shortName")
            if name not in FIELDS:
                continue
            identity = (get("dataDate"), get("dataTime"), get("perturbationNumber"),
                        get("numberOfForecastsInEnsemble"), get("endStep"), get("startStep"),
                        get("stepType"), get("units"), get("stepUnits"))
            expected = (int(run[:8]), int(run[8:])*100, member, ea.AIGEFS_MEMBERS, lead,
                        lead-6 if name == "tp" else lead, "accum" if name == "tp" else "instant",
                        FIELDS[name], 1)
            if identity != expected or name in fields:
                raise ValueError(f"{name} identity mismatch or duplicate: {identity}")
        finally:
            ec.codes_release(gid)
        fields[name] = ea.at(message, lat, lon)
    if fields.keys() != FIELDS.keys():
        raise ValueError(f"incomplete operational GRIB: {list(fields)}")
    x = np.stack([ea._units("t", fields["2t"], False),
                  np.hypot(fields["10u"], fields["10v"]) * ea.MPH,
                  fields["prmsl"] / 100, fields["tp"]])
    if not np.isfinite(x).all() or x[3].min() < -0.001:
        raise ValueError("invalid operational member")
    x[3] = np.maximum(x[3], 0)
    return x


def collect(run, lat, lon, workers=3):
    leads = ea.LEADS_AIGEFS
    members = ea.AIGEFS_MEMBERS
    cube = np.empty((members, len(leads), 4, len(lat)), dtype=np.float32)

    def one(pair):
        m, j = pair
        lead = leads[j]
        blob = ea.noaa_get(url(run, m, lead))
        cube[m, j] = read_fields(blob, run, m, lead, lat, lon)

    # Start with the last forecast so late upstream cycles fail quickly.
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for j in reversed(range(len(leads))):
            list(pool.map(one, [(m, j) for m in range(members)]))
            if j % 8 == 0:
                print(f"{run}: {len(leads)-j}/{len(leads)} steps complete", flush=True)
    packed = ea.aigefs_pack(cube, np.full(len(leads), members))
    # Preserve coherent trajectories for cold spells and multi-day rain totals.
    packed.update(source=ROOT, member_id=np.arange(members), t_members=cube[:, :, 0],
                  p6_members=cube[:, :, 3])
    return packed


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True)


def main():
    folder = Path("data")
    lat, lon = load_places(json.loads((folder / "stations.json").read_text()))
    if len(lat) != 1906:
        raise ValueError("archive point count changed")
    failed = []
    for run in wanted(dt.datetime.now(dt.timezone.utc)):
        tag, name = ea.release_of(run), ea.asset_of(FEED, run)
        try:
            # The shared archive creates the month release. Never overwrite another job.
            assets = json.loads(gh("release", "view", tag, "--json", "assets"))["assets"]
            if any(a["name"] == name for a in assets):
                continue
            data = collect(run, lat, lon)
            path = folder / name
            ea.save_run(path, FEED, run, data, lat, lon)
            gh("release", "upload", tag, str(path))
            print(f"uploaded {tag}/{name}", flush=True)
        except Exception as exc:
            print(f"{run} incomplete, retry on next schedule: {exc!r}", flush=True)
            failed.append(run)
    if failed:
        raise SystemExit(f"Missing cycles: {failed}")


if __name__ == "__main__":
    main()
