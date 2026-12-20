"""Rehearse one 00Z issue privately. No card, map, product or tuning writes."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

from ml import issued
from ml.delivery import HOUR, UTC, start
from ml.phase3d_prepare import unpack
from ml.station_identity import RETIRED


def package(root, expected):
    """Only read a content-addressed object from the authenticated private origin."""
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("invalid preview digest")
    # Refuse redirects. Never forward the uploader's authorization to another host.
    url = "https://atmosdays.eagleeyeinsightsllc.com" + issued.ROOT + "phase3d/" + expected + ".zip"
    # Identify this job just like the existing publisher. The origin rejects anonymous urllib clients.
    from render_models import UA
    request = urllib.request.Request(url, headers={
        "Authorization": "Bearer " + os.environ["MODELS_UPLOAD_KEY"],
        "User-Agent": UA, "Accept": "application/zip",
    })
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None
    path = root / "frozen.zip"
    with urllib.request.build_opener(NoRedirect).open(request, timeout=60) as response:
        if response.headers.get_content_type() != "application/zip":
            raise ValueError("expected a private package")
        with path.open("xb") as out:
            out.write(response.read(32 * 1024 * 1024))
    unpack(path, expected, root)


def pair(record, original, digest):
    """Link the private file to first-publication values, never to a later redraw."""
    run = original["run"]
    when = dt.datetime.fromisoformat(record["issued"])
    if (record["run"] != run or not run.endswith("00") or original.get("status") != "issued"
            or not original.get("sha256") or record.get("layout") != original.get("layout")
            or not start(run) <= dt.datetime.fromisoformat(original["issued"]) <= when < start(run) + 24*HOUR
            or record.get("extendedHours") != list(range(174, 241, 6))
            or not record.get("extendedSha256")):
        raise ValueError("incomplete or unmatched private run")
    if set(record["sites"]) != set(original["sites"]) - RETIRED:
        raise ValueError("incomplete verification inventory")
    compared = {h: 0 for h in range(54, 121, 6)}
    changed = 0
    for sid, site in record["sites"].items():
        base = original["sites"].get(sid)
        if sid in RETIRED or not base or any(base[k] != site[k] for k in ("lat", "lon", "cell")):
            raise ValueError("mismatched site")
        prior = {row["lead"]: row for row in base["rows"]}
        if [row["lead"] for row in site["rows"]] != list(range(6,241,6)):
            raise ValueError("incomplete preview timeline")
        for row in site["rows"]:
            h = row["lead"]
            valid = start(run) + h * HOUR
            if dt.datetime.fromisoformat(row["valid"]) != valid:
                raise ValueError("mismatched valid time")
            if h > 168:
                if row.get("product") != "extended" or not row.get("tRange") or not row.get("wsRange"):
                    raise ValueError("incomplete private extension")
                continue
            old = prior[h]
            if old["valid"] != row["valid"]:
                raise ValueError("mismatched reference time")
            # Count input or vintage differences without crediting them as a model improvement.
            if (any(row.get(k) != old.get(k) for k in ("t","td","ws","gust","rain","wx","mask"))
                    or (h not in compared and row.get("pop") != old.get("pop"))):
                changed += 1
            previous = row.pop("priorPop", None)
            if (h in compared and previous is not None and previous == old.get("pop")
                    and 0 <= previous <= 100 and row.get("pop") is not None
                    and 0 <= row["pop"] <= 100 and valid - 6*HOUR >= when):
                row["priorPop"] = previous
                compared[h] += 1
    if not all(compared.values()):
        raise ValueError("no matched prior probability at one or more required leads")
    record.update(mode="verification-only", status="preview", packageSha256=digest,
                  baselineSha256=original["sha256"], baselineIssued=original["issued"],
                  matchedRain=compared, changedBaselineRows=changed)
    return record


def preview(now, digest, check_only=False):
    run = now.strftime("%Y%m%d") + "00"
    if not check_only:
        # Public delivery always goes first. Stay clear of the next 12Z publication.
        if not 7 <= (now-start(run))/HOUR < 17:
            return "outside the 00Z rehearsal window"
        if issued.api("shadow/" + run).get("issued"):
            return "first private issue already stored"
        original = issued.api("grid/" + run)
        if original.get("status") != "issued" or original.get("run") != run:
            return "waiting for the matching public issue"
    with tempfile.TemporaryDirectory(prefix="phase3d-") as directory:
        root = Path(directory)
        from ml import ensarchive as ea
        # A small index lookup avoids repeatedly transferring the bundle during a feed outage.
        ready = ea.eagle_available(run, 240)
        if not ready and not check_only:
            return "waiting for EAGLE at hour 240"
        package(root, digest)
        if check_only:
            return "private package verified; EAGLE index " + ("present" if ready else "unavailable")
        env = dict(os.environ)
        for key in ("MODELS_UPLOAD_KEY","AI_3D_PACKAGE","AI_3D_GRID","AI_3D_RELEASE","GH_TOKEN","GITHUB_TOKEN"):
            env.pop(key, None)
        subprocess.run([sys.executable, "-m", "ml.phase3d_prepare", "capture", str(root), run],
                       check=True, timeout=1200, env=env)
        env["AI_3D_GRID"] = str(root)
        folder = root / "out"
        subprocess.run([sys.executable, "render_models.py", "--out", str(folder), "--models", "atmosai"],
                       check=True, timeout=3600, env=env)
        record = json.loads((folder/"private-issue.json").read_bytes())
        record = pair(record, original, digest)
        result = issued.api("shadow/" + run, record)
        return "private issue saved" if result.get("created") else "first private issue retained"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print("Phase 3D:", preview(dt.datetime.now(UTC), os.environ["AI_3D_PREVIEW_SHA256"], args.check_only))
