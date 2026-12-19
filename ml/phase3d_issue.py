"""Issue and reconcile private extended-range receipts for fixed airport cells only."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from ml.delivery import HOUR, UTC, start, require_complete, timing
from ml.phase3d import Inputs, Frozen, features
from ml.station_identity import eligible
from ml import confidence, stage2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def issue(archive, models, tables, operational, run):
    stations = json.loads((archive/"stations.json").read_text())
    lat, lon = stage2.load_places(stations)
    now = dt.datetime.now(UTC)
    data = Inputs(archive, run, lat, lon, now)
    model = Frozen(models, tables, run)
    rows = {s["icao"]: [] for s in stations if eligible(s)}
    refs = {}
    for feed in data.data:
        path = archive/f"{feed}-{run}.npz"
        refs[path.name] = digest(path)
    for h in range(174,241,6):
        valid = start(run) + HOUR*h
        if valid <= now:
            continue
        x = features(h, lon, data.at(h))
        fields = {}
        for v in ("t","ws"):
            center, below, above = model.band(h,v,x)
            lo, hi = confidence.shown(below,above,center,v)
            fields[v] = np.rint(np.column_stack([center,center+lo,center+hi]))
        for i,s in enumerate(stations):
            if eligible(s):
                rows[s["icao"]].append(dict(valid=valid.isoformat(), lead=h,
                    **{v:a[i].tolist() for v,a in fields.items()}))
    # The NOAA comparison has its own cycle. It never extends the ML ranges.
    path = Path(operational)
    with np.load(path, allow_pickle=False) as z:
        source = str(z["run"])
        if (str(z["feed"]) != "aigefs_op" or
                not start(source) <= dt.datetime.fromisoformat(str(z["saved"]).replace("Z","+00:00")) <= now):
            raise ValueError("wrong operational source or time")
        for coord, wanted in [("lats",lat), ("lons",lon)]:
            if not np.allclose(z[coord], wanted, atol=1.e-5, rtol=0):
                raise ValueError("unmatched operational coordinates")
        from ml.operational_aigefs import ROOT
        if str(z["source"]) != ROOT:
            raise ValueError("expected operational AIGEFS provenance")
        op = dict(z)
        require_complete("aigefs_op",op,len(lat))
    refs[path.name] = digest(path)
    for folder, patterns in [(models,["long_t_trial*","long_ws_trial*"]),
                             (tables,["updates.csv","season_factors.csv"])]:
        for pattern in patterns:
            for file in folder.glob(pattern):
                refs[file.name] = digest(file)
    stamp = dt.datetime.now(UTC)
    target = stamp + 240*HOUR
    hourly = {}
    for k,series in rows.items():
        rows[k] = [r for r in series if dt.datetime.fromisoformat(r["valid"]) > stamp]
    if not rows or not all(rows.values()):
        raise ValueError("no eligible future range forecasts")
    cols = list(op["cols"])
    for j,h in enumerate(op["leads"]):
        valid = start(source)+int(h)*HOUR
        if stamp < valid < target + 6*HOUR:
            hourly[int(h)] = op["P"][j,:, [cols.index("t_mean"),cols.index("ws_mean")]].T
    comparison = {}
    for i,s in enumerate(stations):
        if eligible(s):
            comparison[s["icao"]] = [dict(valid=(start(source)+h*HOUR).isoformat(),
                    t=float(values[i,0]), ws=float(values[i,1])) for h,values in hourly.items()]
    finish = start(run) + 240*HOUR
    return dict(version=1, mode="verification-only", issued=stamp.isoformat(), run=run,
                units={"t":"F", "ws":"mph"}, order=["point","lower80","upper80"],
                inputHashes=refs, validThrough=finish.isoformat(),
                reachesTenDays=finish>=target, remainingHours=(finish-stamp)/HOUR,
                sites=rows, operational=dict(run=source, source="NOAA operational AIGEFS mean",
                coverage=timing(source,stamp,hourly,6,240),sites=comparison))


def verify(record, now, lookup):
    from ml.station_identity import RETIRED
    if record["mode"] != "verification-only" or record["version"] != 1:
        raise ValueError("unsupported receipt")
    issue_time = dt.datetime.fromisoformat(record["issued"])
    if issue_time >= now:
        raise ValueError("future receipt")
    due = [(sid,dt.datetime.fromisoformat(row["valid"]),row) for sid,rows in record["sites"].items()
           for row in rows if sid not in RETIRED and
           issue_time < dt.datetime.fromisoformat(row["valid"]) <= now-HOUR/2]
    obs = lookup(sorted({r[0] for r in due}),min(r[1] for r in due),max(r[1] for r in due)+24*HOUR) if due else {}
    comparison = {(sid,dt.datetime.fromisoformat(r["valid"])):r
                  for sid,rows in record["operational"]["sites"].items() for r in rows}
    scores = {}
    for sid,valid,row in due:
        lead = int((valid-issue_time).total_seconds()//3600)
        if start(record["run"])+row["lead"]*HOUR != valid:
            raise ValueError("inconsistent valid time")
        for v in ("t","ws"):
            truth = obs.get((sid,valid),{}).get(v)
            if truth is None or not np.isfinite(truth):
                continue
            point,lo,hi = row[v]
            ref = comparison.get((sid,valid),{}).get(v)
            scores.setdefault((v,row["lead"],lead),[]).append(
                (abs(point-truth),lo<=truth<=hi,None if ref is None else abs(ref-truth)))
    out = []
    for (v,h,lead),a in sorted(scores.items()):
        paired = [r for r in a if r[2] is not None]
        out.append(dict(field=v,modelHour=h,fullHoursFromIssue=lead,n=len(a),
                        mae=float(np.mean([r[0] for r in a])), coverage=float(np.mean([r[1] for r in a])),
                        paired=len(paired),pairedMae=float(np.mean([r[0] for r in paired])) if paired else None,
                        operationalMae=float(np.mean([r[2] for r in paired])) if paired else None))
    return dict(run=record["run"],checked=now.isoformat(),due=len(due),scores=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",type=Path)
    for key in ("archive","models","tables","operational","output"):
        parser.add_argument("--"+key,type=Path,required=key=="output")
    parser.add_argument("--run")
    a = parser.parse_args()
    if a.verify:
        from ml.verify import airports
        result = verify(json.loads(a.verify.read_text()),dt.datetime.now(UTC),airports)
    else:
        if not all([a.archive,a.models,a.tables,a.operational,a.run]):
            parser.error("issue requires archive, models, tables, operational and run")
        result = issue(a.archive,a.models,a.tables,a.operational,a.run)
    with a.output.open("x") as out:
        json.dump(result,out,allow_nan=False)
    print(a.output.name, result.get("due"), len(result.get("sites",{})),result.get("remainingHours"),
          result.get("operational",{}).get("coverage"))
