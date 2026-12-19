"""Run the place-learning forecast job (see ml/README.md).

  python -m ml.run build --data DIR [--max-minutes N] [--release TAG]
      Builds the year chunks that are missing (oldest history first) and
      rebuilds this year's (and, early in the year, last year's) GFS chunk so
      new days keep coming in. With --release, each finished chunk is uploaded
      to that GitHub release right away, so a run that stops keeps its work.
  python -m ml.run train --data DIR --out FILE [--upload]
      Trains, tests on held-back years and writes the model + report. With
      --upload, sends both to the website (MODELS_UPLOAD_KEY).
  python -m ml.run mixbuild --data DIR [--max-minutes N] [--release TAG]
      Collects the AtmosDays AI mix rows (GFS, ECMWF AIFS and NBM at the stations,
      see ml/mix.py), one month file at a time, oldest first.
  python -m ml.run s2build --data DIR [--max-minutes N] [--release TAG] [--part I --parts N]
      Collects the stage 2 history (rain, gusts, cloud, pressure; see ml/stage2.py).
  python -m ml.run ensarchive --data DIR [--feeds aifs,gefs,...] [--max-minutes N] [--part I --parts N] [--runs RUN,RUN] [--no-upload]
      Saves the stage 3 ensemble archive (ml/ensarchive.py): one file per feed per run, newest first,
      in the ens-YYYY-MM releases. Runs already saved are skipped, so it catches up by itself.
  python -m ml.run raintrain --data DIR --out FILE
  python -m ml.run gctrain --data DIR --out FILE     (wind gusts and cloud cover, ml/gustcloud.py)
      Trains rain chance and amount (ml/rain.py) from the stage 2 history.
  python -m ml.run conftrain --data DIR --ens DIR --out FILE [--b3 FILE]
      Trains and tests the stage 3A ranges and confidence (ml/confidence.py) from the stage 2 history in
      --data (with the airport readings obs-YEAR.npz) and the GEFS files of the ensemble archive in --ens.
  python -m ml.run agree --data DIR --out FILE [--months N] [--upload]
      Measures what a gap between the models has meant (ml/agree.py) and, with
      --upload, sends the table to the website.
  python -m ml.run stormscore --out FILE [--prev FILE] [--runs RUN,RUN]
      Scores the hourly rain maps of past runs against radar rainfall (ml/storm_score.py).
  python -m ml.run mixtrain --data DIR --model FILE --out FILE [--partial]
      Trains the mix (needs the place-learning model FILE for its GFS correction).
  python -m ml.run mix3btrain --data DIR --model FILE --out FILE [--keep DIR]
      Tests stage 3B (ml/mix3b.py) forward in time against the stage 1 recipe, writes the public report and
      trains the trees that ship. --data holds the stage 2 history, the airport readings, the stage 1 mix rows
      and the place-learning chunks; --model is the place-learning model in LightGBM's format (local-v1.native.json).
  python -m ml.run record --data DIR [--release TAG] [--max-parts N]
      Keeps each model's recent record on the map against NOAA's analysis (ml/record.py), for the 3B trees.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.data import build_chunk, load_stations, save_chunk  # noqa: E402

FIRST_RF, LAST_RF, FIRST_GFS = 2000, 2019, 2021
FRESH_DAYS = 6  # rebuild the current GFS chunk when it's older than this


def chunk_names(today):
    names = [f"rf-{y}" for y in range(FIRST_RF, LAST_RF + 1)] + [f"gfs-{y}" for y in range(FIRST_GFS, today.year + 1)]
    return names


def is_live(name, today):
    """Chunks still collecting days: this year's GFS, and last year's for the first weeks of January."""
    src, year = name.split("-")
    return src == "gfs" and (int(year) == today.year or (int(year) == today.year - 1 and today.timetuple().tm_yday <= 15))


def built_on(path):
    """The day a chunk was built (saved inside it; a downloaded file's own date is the download)."""
    import numpy as np
    try:
        return dt.date.fromisoformat(str(np.load(path)["built"]))
    except Exception:  # noqa: BLE001  unreadable or old: rebuild
        return dt.date(1970, 1, 1)


def rows_in(path):
    import numpy as np
    try:
        return len(np.load(path)["X"])
    except Exception:  # noqa: BLE001  unreadable: rebuild
        return 0


def todo(data, today):
    out = []
    for name in chunk_names(today):
        path = os.path.join(data, f"{name}.npz")
        if not os.path.exists(path) or rows_in(path) == 0:  # missing, or an empty failed build
            out.append(name)
        elif is_live(name, today) and (today - built_on(path)).days > FRESH_DAYS:
            out.append(name)
    # The live chunk first (keeps learning), then history oldest first.
    return sorted(out, key=lambda n: (not is_live(n, today), n))


def upload_release(tag, path):
    subprocess.run(["gh", "release", "upload", tag, path, "--clobber"], check=True)


def build(a):
    today = dt.date.today()
    os.makedirs(a.data, exist_ok=True)
    stations = load_stations(os.path.join(a.data, "stations.json"), today)
    print(f"{len(stations)} stations", flush=True)
    if a.release:
        upload_release(a.release, os.path.join(a.data, "stations.json"))
    t0 = time.time()
    for name in todo(a.data, today):
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time's up; the next run carries on", flush=True)
            break
        src, year = name.split("-")
        X, Y, M = build_chunk(src, int(year), stations, today=today, log=lambda m: print(m, flush=True))
        path = os.path.join(a.data, f"{name}.npz")
        save_chunk(path, X, Y, M)
        print(f"{name}: {len(X):,} rows saved", flush=True)
        if a.release:
            upload_release(a.release, path)


def train(a):
    import json
    from ml.train import main as train_main
    model = train_main(a.data, a.out, log=lambda m: print(m, flush=True))
    if a.upload:
        if len(os.environ.get("MODELS_UPLOAD_KEY", "")) < 24:
            print("MODELS_UPLOAD_KEY is not set; not uploading")
            return
        from render_models import send
        with open(a.out, "rb") as f:
            send("PUT", "/weather/models/upload/ml/local-v1.json", f.read(), "application/json")
        report = os.path.splitext(a.out)[0] + "-report.json"
        with open(report, "rb") as f:
            send("PUT", "/weather/models/upload/ml/local-v1-report.json", f.read(), "application/json")
        print("uploaded the model and its report", flush=True)
    print(json.dumps(model["report"], indent=1))


def live(a):
    """Save today's forecasts at the stations (raw GFS, AI-corrected GFS, ECMWF AIFS, NBM and,
    once trained, the AtmosDays AI mix); score what's measured."""
    import json
    from ml.live import add_day, fill_saved, scoreboard
    today = dt.date.today()
    stations = load_stations(os.path.join(a.data, "stations.json"), today)
    model = mix_model = None
    if os.path.exists(a.model):
        with open(a.model) as f:
            model = json.load(f)
    if a.mix and os.path.exists(a.mix):
        with open(a.mix) as f:
            mix_model = json.load(f)
    log = lambda m: print(m, flush=True)  # noqa: E731
    try:
        for p in fill_saved(a.data, stations, mix_model, log):
            if a.release:
                upload_release(a.release, p)
    except Exception as e:  # noqa: BLE001  never stops today's save
        log(f"filling saved days failed: {e!r}")
    try:
        path = add_day(a.data, today, stations, model, log, mix_model)
        if path and a.release:
            upload_release(a.release, path)
    except Exception as e:  # noqa: BLE001  a bad day must not stop the scoring
        log(f"live save failed: {e!r}")
    sb, rebuilt = scoreboard(a.data, stations, today, log)
    for p in rebuilt:
        if a.release:
            upload_release(a.release, p)
    print(json.dumps(sb, indent=1), flush=True)
    report = os.path.splitext(a.model)[0] + "-report.json"
    if os.path.exists(report):
        with open(report) as f:
            rep = json.load(f)
        rep["live"] = sb
        # The live rain scoreboard (ml/rainlive.py, its own morning job), when it has scored runs.
        rain_live = os.path.join(a.data, "rain-live-report.json")
        if os.path.exists(rain_live):
            try:
                with open(rain_live) as f:
                    rep["liveRain"] = json.load(f).get("score")
            except ValueError:
                pass
        if mix_model:
            rep["mix"] = {k: mix_model.get(k) for k in ("trained", "trainedThrough", "report", "credit")}
        with open(report, "w") as f:
            json.dump(rep, f, indent=1)
        if a.upload and len(os.environ.get("MODELS_UPLOAD_KEY", "")) >= 24:
            from render_models import send
            with open(report, "rb") as f:
                send("PUT", "/weather/models/upload/ml/local-v1-report.json", f.read(), "application/json")
            log("uploaded the report with the live scoreboard")


def obs_loader(data, stations, today, release, log):
    """{station: {unix hour: values}} for a year, cached as obs-YEAR.npz (shared with the scoreboard)."""
    import numpy as np
    from ml.live import load_obs

    def get_year(year):
        flat, rebuilt = load_obs(data, year, stations, today, log)
        if rebuilt and release:
            upload_release(release, rebuilt)
        out = {}
        for (i, h), v in flat.items():
            out.setdefault(i, {})[h] = tuple(None if not np.isfinite(x) else float(x) for x in v)
        return out
    return get_year


def mixbuild(a):
    from ml.mix import build_month, months_todo, save_month
    today = dt.date.today()
    stations = load_stations(os.path.join(a.data, "stations.json"), today)
    log = lambda m: print(m, flush=True)  # noqa: E731
    obs_year = obs_loader(a.data, stations, today, a.release, log)
    cache = {}

    def obs_for_year(y):
        if y not in cache:
            cache[y] = obs_year(y)
        return cache[y]

    t0 = time.time()
    todo = months_todo(a.data, today, newest_first=a.newest_first)
    log(f"mix: {len(todo)} months to collect{' (newest first)' if a.newest_first else ''}")
    for month, days in todo:
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time's up; the next run carries on", flush=True)
            break
        R = build_month(month, days, stations, obs_for_year, log)
        path = os.path.join(a.data, f"mix-{month}.npz")
        save_month(path, R)
        log(f"mix-{month}: {len(R):,} rows saved")
        if a.release:
            upload_release(a.release, path)


def mixtrain(a):
    import json
    from ml.mix import months_todo, train as mix_train
    today = dt.date.today()
    left = months_todo(a.data, today)
    if left and not a.partial:
        print(f"mix: {len(left)} months still to collect; not training yet", flush=True)
        return
    stations = load_stations(os.path.join(a.data, "stations.json"), today)
    with open(a.model) as f:
        local = json.load(f)
    # The website gets the mix's test results inside the place-learning report (live step).
    model = mix_train(a.data, local, stations, a.out, log=lambda m: print(m, flush=True))
    print(json.dumps(model["report"], indent=1))


def s2build(a):
    """Collect AtmosDays AI stage 2 history (ml/stage2.py): forecasts by month, then what happened."""
    import json
    from ml import stage2 as s2
    today = dt.date.today()
    log = lambda m: print(m, flush=True)  # noqa: E731
    os.makedirs(a.data, exist_ok=True)
    stations = load_stations(os.path.join(a.data, "stations.json"), today)
    lats, lons = s2.load_places(stations)
    names = set()
    if a.release:
        got = subprocess.run(["gh", "release", "view", a.release, "--json", "assets"], capture_output=True, text=True)
        names = {x["name"] for x in json.loads(got.stdout or "{}").get("assets", [])}
    by = s2.months(today)
    newest = sorted(by)[-2:]  # these can still grow: look inside them

    def pending(kind, month):
        name = f"{kind}-{month}.npz"
        path = os.path.join(a.data, name)
        if name in names and not os.path.exists(path):
            if month not in newest and kind == "s2":
                return None  # a finished month already in the release
            subprocess.run(["gh", "release", "download", a.release, "-D", a.data, "-p", name, "--clobber"], check=False)
        return path

    t0 = time.time()
    left = 0
    for kind in ("truth", "s2"):
        months = sorted(set(by) | ({(max(by[max(by)]) + dt.timedelta(days=7)).strftime("%Y-%m")} if kind == "truth" else set()), reverse=True)
        for month in months[a.part::a.parts]:
            path = pending(kind, month)
            if path is None:
                continue
            if kind == "truth":
                if s2.truth_done(path, month, today) or (f"truth-{month}.npz" in names and month not in newest and os.path.exists(path)):
                    continue
            elif s2.month_done(path, by[month]):
                continue
            if (time.time() - t0) / 60 > a.max_minutes:
                left += 1
                continue
            if kind == "truth":
                T, unix = s2.build_truth(month, lats, lons, today, log)
                s2.save_truth(path, T, unix)
            else:
                A, days = s2.build_month(month, by[month], lats, lons, old=path, log=log)
                s2.save_month(path, A, days)
                log(f"s2-{month}: {len(days)} runs saved")
            if a.release:
                upload_release(a.release, path)
            os.remove(path)  # the files are big; the release keeps them
    log(f"stage 2: {left} month files left for the next run")
    if a.left_file:
        with open(a.left_file, "w") as f:
            f.write(str(left))


def ensarchive(a):
    """Save ensemble runs that aren't in the archive yet (ml/ensarchive.py), newest first."""
    import json
    from ml import ensarchive as ea
    from ml import stage2 as s2
    log = lambda m: print(m, flush=True)  # noqa: E731
    os.makedirs(a.data, exist_ok=True)
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    lats, lons = s2.load_places(stations)
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    feeds = [f for f in a.feeds.split(",") if f]
    if a.runs:
        todo = [(f, r) for f in feeds for r in a.runs.split(",")]
    else:
        todo = [(f, r) for f in feeds for r in ea.wanted_runs(f, now)]
    have = {}

    def saved(tag):
        if tag not in have:
            got = subprocess.run(["gh", "release", "view", tag, "--json", "assets"], capture_output=True, text=True)
            if got.returncode != 0:
                have[tag] = None  # no release for that month yet
            else:
                have[tag] = {x["name"] for x in json.loads(got.stdout or "{}").get("assets", [])}
        return have[tag] or set()

    if a.upload:
        todo = [(f, r) for f, r in todo if ea.asset_of(f, r) not in saved(ea.release_of(r))]
    todo.sort(key=lambda fr: fr[1], reverse=True)  # newest first: the live runs never wait on the back-fill
    # a run always falls in the same share, so runners working at once never repeat each other
    todo = [fr for fr in todo if ea.share_of(fr[0], fr[1], a.parts) == a.part]
    log(f"ensemble archive: {len(todo)} runs to save in this share")
    t0, left, done, sizes = time.time(), 0, 0, {}
    for feed, run in todo:
        if (time.time() - t0) / 60 > a.max_minutes:
            left += 1
            continue
        path = os.path.join(a.data, ea.asset_of(feed, run))
        t1 = time.time()
        age_h = (now - dt.datetime.strptime(run, "%Y%m%d%H")).total_seconds() / 3600
        # Delayed experimental runs can reappear after a multi-day outage. A missing
        # index costs one probe. Do not make a permanent marker after just three days.
        retry_hours = 168 if feed == "aigefs" else 72
        try:
            data = ea.RUNNERS[feed](run, lats, lons, log)
            if age_h < retry_hours or (feed == "aigefs" and run[:8] >= ea.ARCHIVE_START.strftime("%Y%m%d")):
                from ml.delivery import require_complete
                require_complete(feed, data, len(lats))
            ea.save_run(path, feed, run, data, lats, lons)
        except ea.Missing as e:
            if age_h < retry_hours or feed == "hgefs":
                log(f"::warning::{feed} {run}: not on the server yet ({e}); retry next schedule")
                continue
            ea.save_missing(path, feed, run, str(e))
            log(f"  {feed} {run}: not on the server; marked missing")
        except Exception as e:  # noqa: BLE001  one bad run must not stop the rest
            log(f"::warning::{feed} {run}: failed ({e!r}); retry next schedule")
            continue
        size = os.path.getsize(path)
        sizes.setdefault(feed, []).append(size)
        log(f"  {feed} {run}: saved, {size / 1e6:.1f} MB, {time.time() - t1:.0f} s")
        if a.upload:
            tag = ea.release_of(run)
            saved(tag)
            if have[tag] is None:  # first file of the month: make its release
                subprocess.run(["gh", "release", "create", tag, "--title", f"Ensemble archive {tag[4:]}", "--latest=false",
                                "--notes", "AtmosDays AI stage 3 ensemble archive (ml/ensarchive.py). " + ea.CREDIT], check=False)
                have[tag] = set()
            upload_release(tag, path)
            have[tag].add(ea.asset_of(feed, run))
            os.remove(path)
        done += 1
    for feed, s in sorted(sizes.items()):
        log(f"{feed}: {len(s)} runs, average {sum(s) / len(s) / 1e6:.1f} MB")
    log(f"ensemble archive: {done} saved, {left} left for the next run")
    if a.left_file:
        with open(a.left_file, "w") as f:
            f.write(str(left))


def gctrain(a):
    """Train AtmosDays AI gusts and cloud cover (ml/gustcloud.py) from the stage 2 history in DIR."""
    from ml.gustcloud import train as gc_train
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    gc_train(a.data, stations, a.out, every=a.every, log=lambda m: print(m, flush=True))


def conftrain(a):
    """Train and test the AtmosDays AI ranges and confidence (ml/confidence.py)."""
    from ml.confidence import train as conf_train
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    conf_train(a.data, a.ens, stations, a.out, log=lambda m: print(m, flush=True), keep=a.keep or None, b3=a.b3 or None)
    import resource
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)


def mix3btrain(a):
    """Test and train AtmosDays AI stage 3B (ml/mix3b.py)."""
    from ml.mix3b import train as b3_train
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    b3_train(a.data, a.model, stations, a.out, log=lambda m: print(m, flush=True), keep=a.keep or None)
    import resource
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)


def record(a):
    """Keep each model's recent record at every map cell (ml/record.py): the missing run parts, then the
    records that today's and tomorrow's map runs read."""
    import numpy as np
    from ml import mix3b, mix3b_grid, mix_grid
    from ml import record as rec
    log = lambda m: print(m, flush=True)  # noqa: E731
    os.makedirs(a.data, exist_ok=True)
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    pa = mix_grid.grid_area()
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    corrected = None
    if "ai" in mix3b.VOICES:
        if not mix_grid.load_models():
            raise RuntimeError("record: the place-learning trees are missing, cannot update the record")
        corrected = lambda A, init_h: mix3b_grid.corrected(  # noqa: E731
            dt.datetime.fromtimestamp(int(init_h[0]) * 3600, dt.timezone.utc).strftime("%Y%m%d%H"), A, pa, log)
    upload = (lambda path: upload_release(a.release, path)) if a.release else None
    wrote = rec.daily(a.data, stations, mix_grid.GRID, lat.ravel(), lon.ravel(), corrected, max_parts=a.max_parts, upload=upload, log=log)
    print(f"record: wrote {', '.join(wrote) or 'nothing new'}", flush=True)
    if a.release:
        got = subprocess.run(["gh", "release", "view", a.release, "--json", "assets"], capture_output=True, text=True)
        import json
        names = [x["name"] for x in json.loads(got.stdout or "{}").get("assets", [])]
        for name in rec.outdated(names, dt.date.today()):
            subprocess.run(["gh", "release", "delete-asset", a.release, name, "--yes"], check=False)


def prestrain(a):
    """Collect airport sea-level pressure into DIR (slp-YEAR.npz) and train AtmosDays AI pressure (ml/pressure.py)."""
    from ml import pressure
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    log = lambda m: print(m, flush=True)  # noqa: E731
    pressure.collect(a.data, stations, log=log)
    pressure.train(a.data, stations, a.out, every=a.every, log=log)


def raintrain(a):
    """Train AtmosDays AI rain (ml/rain.py) from the stage 2 history in DIR."""
    from ml.rain import train as rain_train
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    rain_train(a.data, stations, a.out, every=a.every, log=lambda m: print(m, flush=True))


def rainlive(a):
    """Live rain scoreboard (ml/rainlive.py): save yesterday's 12Z AtmosDays AI rain at the places, score what has fallen."""
    from ml.rainlive import run as rain_live
    stations = load_stations(os.path.join(a.data, "stations.json"), dt.date.today())
    for path in rain_live(a.data, stations, log=lambda m: print(m, flush=True)):
        if a.release:
            upload_release(a.release, path)


def agree(a):
    """What model agreement has been worth: gap between models -> how close the measured value came (ml/agree.py)."""
    import json
    from ml.agree import measure
    names = sorted(os.path.basename(p)[3:10] for p in __import__("glob").glob(os.path.join(a.data, "s2-*.npz")))
    res = measure(a.data, set(names[-a.months:]))
    rows = sum(res["fields"][f][s]["rows"] for f in res["fields"] for s in ("days1-2", "days3-7"))
    if rows < 100000:
        raise SystemExit(f"only {rows} rows: not replacing the table")
    with open(a.out, "w") as f:
        json.dump(res, f, separators=(",", ":"))
    print(json.dumps({f: {s: res["fields"][f][s]["all"] for s in ("days1-2", "days3-7")} for f in res["fields"]}, indent=1), flush=True)
    if a.upload:
        if len(os.environ.get("MODELS_UPLOAD_KEY", "")) < 24:
            print("MODELS_UPLOAD_KEY is not set; not uploading")
            return
        from render_models import send
        with open(a.out, "rb") as f:
            send("PUT", "/weather/models/upload/ml/agree-v1.json", f.read(), "application/json")
        print("uploaded the agreement table", flush=True)


def stormscore(a):
    """Score the hourly rain maps of a few past runs against radar rainfall (ml/storm_score.py)."""
    import json
    from ml import storm_score
    prev = None
    if a.prev and os.path.exists(a.prev):
        with open(a.prev) as f:
            prev = json.load(f)
    have = {r["run"] for r in (prev or {}).get("runs", [])}
    runs = [r for r in a.runs.split(",") if r] if a.runs else storm_score.runs_to_score(dt.date.today(), have)
    report = storm_score.update(prev, runs, log=lambda m: print(m, flush=True))
    with open(a.out, "w") as f:
        json.dump(report, f)
    print(f"storm score: {len(runs)} runs asked, {len(report['runs'])} kept; all: {json.dumps(report['all'])}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--max-minutes", type=float, default=300)
    b.add_argument("--release", default="")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--upload", action="store_true")
    v = sub.add_parser("live")
    v.add_argument("--data", required=True)
    v.add_argument("--model", required=True)
    v.add_argument("--mix", default="", help="the AtmosDays AI mix model, once trained")
    v.add_argument("--release", default="")
    v.add_argument("--upload", action="store_true")
    mb = sub.add_parser("mixbuild")
    mb.add_argument("--data", required=True)
    mb.add_argument("--max-minutes", type=float, default=300)
    mb.add_argument("--release", default="")
    mb.add_argument("--newest-first", action="store_true", help="work back from the newest month (a second runner starts at the other end)")
    mt = sub.add_parser("mixtrain")
    mt.add_argument("--data", required=True)
    mt.add_argument("--model", required=True)
    mt.add_argument("--out", required=True)
    mt.add_argument("--partial", action="store_true", help="train even if some months are still missing")
    sb = sub.add_parser("s2build")
    sb.add_argument("--data", required=True)
    sb.add_argument("--max-minutes", type=float, default=300)
    sb.add_argument("--release", default="")
    sb.add_argument("--part", type=int, default=0, help="this runner's share of the months (0 to parts-1)")
    sb.add_argument("--parts", type=int, default=1)
    sb.add_argument("--left-file", default="", help="write how many month files are still to do")
    ea = sub.add_parser("ensarchive")
    ea.add_argument("--data", required=True)
    ea.add_argument("--feeds", default="aifs,ifsgust,gefs,aigefs,hgefs")
    ea.add_argument("--max-minutes", type=float, default=300)
    ea.add_argument("--part", type=int, default=0)
    ea.add_argument("--parts", type=int, default=1)
    ea.add_argument("--runs", default="", help="only these runs (YYYYMMDDHH, comma separated)")
    ea.add_argument("--no-upload", dest="upload", action="store_false", help="keep the files in DIR (a test)")
    ea.add_argument("--left-file", default="")
    rt = sub.add_parser("raintrain")
    rt.add_argument("--data", required=True)
    rt.add_argument("--out", required=True)
    rt.add_argument("--every", type=int, default=1, help="use every Nth run of each month (a quick trial)")
    pt = sub.add_parser("prestrain")
    pt.add_argument("--data", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--every", type=int, default=1)
    gt = sub.add_parser("gctrain")
    gt.add_argument("--data", required=True)
    gt.add_argument("--out", required=True)
    gt.add_argument("--every", type=int, default=1, help="use every Nth run of each month (a quick trial)")
    ct = sub.add_parser("conftrain")
    ct.add_argument("--data", required=True)
    ct.add_argument("--ens", required=True, help="folder with the archive's gefs-RUN.npz files")
    ct.add_argument("--out", required=True)
    ct.add_argument("--keep", default="", help="a folder for the held-back ranges of every row (to draw or re-score them)")
    ct.add_argument("--b3", default="", help="the stage 3B test's forecasts (mix3b-held.npz): also fit and check the ranges around the 3B number")
    b3 = sub.add_parser("mix3btrain")
    b3.add_argument("--data", required=True)
    b3.add_argument("--model", required=True, help="the place-learning model in LightGBM's format (local-v1.native.json)")
    b3.add_argument("--out", required=True)
    b3.add_argument("--keep", default="", help="a folder for the test's forecasts of every row")
    rc = sub.add_parser("record")
    rc.add_argument("--data", required=True)
    rc.add_argument("--release", default="")
    rc.add_argument("--max-parts", type=int, default=24, help="at most this many run parts in one go (each is one run read on the whole grid)")
    rl = sub.add_parser("rainlive")
    rl.add_argument("--data", required=True)
    rl.add_argument("--release", default="")
    ag = sub.add_parser("agree")
    ag.add_argument("--data", required=True)
    ag.add_argument("--out", required=True)
    ag.add_argument("--months", type=int, default=13)
    ag.add_argument("--upload", action="store_true")
    ss = sub.add_parser("stormscore")
    ss.add_argument("--out", required=True)
    ss.add_argument("--prev", default="", help="last week's report, to add to")
    ss.add_argument("--runs", default="", help="runs to score (YYYYMMDDHH, comma separated) instead of the usual four")
    a = p.parse_args()
    {"agree": agree, "mix3btrain": mix3btrain, "record": record, "conftrain": conftrain, "ensarchive": ensarchive, "stormscore": stormscore, "rainlive": rainlive, "raintrain": raintrain, "gctrain": gctrain, "prestrain": prestrain, "s2build": s2build, "build": build, "train": train, "live": live, "mixbuild": mixbuild, "mixtrain": mixtrain}[a.cmd](a)


if __name__ == "__main__":
    main()
