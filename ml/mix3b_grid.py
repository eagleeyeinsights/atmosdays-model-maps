"""Apply the two independently trained 3B forecasts only to validated fields and cells.

The map retains stage 1 unless both sets of trees, the matching range validation,
and a recent record are available. Shadow computes comparisons without changing output.
Uses ECMWF AIFS and IFS open data under the AtmosDays AI credit line.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading

import numpy as np

from ml import mix3b, mix3b_policy
from ml.data import LEADS

MODEL_DIR = os.environ.get("AI_MIX_MODELS", "ml-models")
RECORD_DIR = os.environ.get("AI_RECORD_DIR", "ai-record")
FILE = "mix3b-v1.native.json"
# AI_3B=shadow: 3B is worked out and compared in the log, but the maps keep the stage 1 numbers. off: not worked out.
MODE = os.environ.get("AI_3B", "shadow")
DEWPOINT_ON = os.environ.get("AI_3B_DEWPOINT") == "on"

_model, _runs = {}, {}
_model_lock, _run_lock = threading.Lock(), threading.Lock()


def load_model():
    """Require both models and their exact input layouts. Old single-model files are ineligible."""
    with _model_lock:
        if "m" not in _model:
            _model["m"] = None
            try:
                import lightgbm as lgb
                with open(os.path.join(MODEL_DIR, FILE)) as f:
                    m = json.load(f)
                if (m.get("version") != mix3b.VERSION or not m.get("buildId") or m.get("weights") != mix3b.WEIGHTS
                        or m.get("features") != mix3b.FEATURES or m.get("rawFeatures") != mix3b.RAW_FEATURES
                        or m.get("voices") != mix3b.VOICES):
                    return None

                def trees(key, expected):
                    group = {v: lgb.Booster(model_str=m[key][name]) for v, name in mix3b.TARGETS.items()}
                    if any(b.feature_name() != expected for b in group.values()):
                        raise ValueError("3B tree input order differs from training")
                    return group

                # A compatible pre-policy model can still forecast, but its old
                # published percentages do not describe the guarded selection.
                if m.get("selectionVersion") not in (None, mix3b_policy.VERSION):
                    return None
                test = m.get("test") if m.get("selectionVersion") else None
                _model["m"] = {"buildId": m["buildId"], "trainedThrough": m.get("trainedThrough"),
                               "passes": {v: m["passes"].get(k) is True for v, k in mix3b.TARGETS.items()},
                               "test": test or {}, "siteTuning": m.get("siteTuning", True),
                               "trees": trees("targets", mix3b.FEATURES), "raw": trees("rawTargets", mix3b.RAW_FEATURES)}
            except FileNotFoundError:
                pass
            except Exception as e:
                print(f"3B unavailable, keeping stage 1 ({e!r})", flush=True)
        return _model["m"]


def shown():
    """A weekly range file must have evaluated this exact training build."""
    from ml import conf_grid
    out = dict.fromkeys(mix3b.VARS, False)
    m = load_model() if MODE in ("on", "shadow") else None
    if not m:
        return out
    conf = conf_grid.load_model()
    if not conf or not m.get("buildId") or getattr(conf, "b3_build", None) != m["buildId"]:
        return out
    if not conf.passes.get("gust") or "gust" not in conf.fields:
        return out
    for v in out:
        if v == "td" and not DEWPOINT_ON:
            continue
        offsets = conf.b3.get(v) or {}
        valid = all(np.shape(offsets.get(k)) == (len(LEADS),) and np.isfinite(offsets[k]).all() for k in ("dlo", "dhi"))
        out[v] = bool(valid and m["passes"].get(v) and conf.passes.get(v) and conf.b3_passes.get(v)
                      and v in conf.b3 and v in conf.fields)
    return out


def manifest(bits):
    """Only describe fields actually written to the spot file."""
    if MODE != "on" or not bits:
        return None
    m = load_model()
    last = next(iter(_runs.values()), None) or {}
    if not m or not last.get("record"):
        return None
    fields = [v for i, v in enumerate(mix3b.VARS) if bits & (1 << i)]
    return {"fields": fields, "trainedThrough": m["trainedThrough"], "buildId": m["buildId"], "weights": mix3b.WEIGHTS,
            "test": {v: m["test"][mix3b.TARGETS[v]] for v in fields if mix3b.TARGETS[v] in m["test"]},
            "siteTuning": bool(m["siteTuning"]), "record": last["record"], "against": "NOAA URMA surface analysis"}


def record_summary(rec):
    """{"day", "runs", "miss": {model: {field: average miss}}, "bias": {model: {field: [night, day]}}}: the record pooled
    over the airports' cells, first 48 hours of the runs it holds."""
    if rec is None:
        return None
    r = lambda x: None if not np.isfinite(x) else round(float(x), 2)  # noqa: E731
    srcs = [s for s in mix3b.REC_SRCS if s != "base"]
    return {"day": rec["day"], "runs": len(rec["runs"]),
            "miss": {s: {v: r(rec["nat_miss"][mix3b.REC_SRCS.index(s), vi]) for vi, v in enumerate(mix3b.VARS)} for s in srcs},
            "bias": {s: {v: [r(x) for x in rec["nat_bias"][mix3b.REC_SRCS.index(s), vi]] for vi, v in enumerate(mix3b.VARS)} for s in srcs}}


def corrected(run, A, pa, log=print):
    """The corrected GFS for every lead, {"t","td","ws"} [1, lead, cell]: the place-learning trees on the run's GFS
    with the correction softened over ~15 km, exactly as the stage 1 mix makes it on the map. All NaN when the
    trees are missing or the GFS correction is relearning after a GFS upgrade."""
    from ml.mix import gfs_usable
    from ml.mix_grid import gfs_inputs, load_models, smooth
    from ml.stage2 import C
    shape = A.shape[:3]
    blank = {v: np.full(shape, np.nan, dtype=np.float32) for v in mix3b.VARS}
    models = load_models()
    if not models or not gfs_usable(dt.date(int(run[:4]), int(run[4:6]), int(run[6:8]))):
        return blank
    ny, nx = len(pa.lats), len(pa.lons)
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    try:
        zs = gfs_inputs(run, LEADS[0], pa).get("zs")           # the GFS terrain: the same at every hour
    except Exception as e:  # noqa: BLE001  the trees also learned rows without it
        log(f"  atmosai {run}: GFS terrain not read ({e!r})")
        zs = None
    zs = np.full(lat.size, np.nan) if zs is None else np.asarray(zs).ravel()
    init = _init(run)
    out = dict(blank)
    for li in range(shape[1]):                                  # an hour at a time: the whole run at once is 5 million rows
        one = mix3b.corrected_gfs(models[1], A[:, li:li + 1], [init], lat.ravel(), lon.ravel(), zs, leads=[LEADS[li]])
        for v in mix3b.VARS:
            g = A[0, li, :, C[f"gfs_{v}"]]
            out[v][0, li] = g + smooth(one[v][0, 0] - g, ny, nx)
        out["td"][0, li] = np.minimum(out["td"][0, li], out["t"][0, li])
        out["ws"][0, li] = np.maximum(out["ws"][0, li], 0)
    return out


def _init(run):
    return int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)


def training_cells(pa):
    """Mark precisely the same cells used to pool the station record."""
    from ml import mix_grid, record
    with open(os.path.join(MODEL_DIR, "stations.json")) as f:
        stations = json.load(f)
    grid = mix_grid.GRID
    if len(stations) < 100 or (len(pa.lats), len(pa.lons)) != (grid["ny"], grid["nx"]):
        raise ValueError("incomplete station list or unexpected 3B grid")
    cells = record.airport_cells(stations, grid)
    if np.any(cells < 0):
        raise ValueError("training station outside 3B grid")
    mask = np.zeros((grid["ny"], grid["nx"]), dtype=bool)
    mask.flat[cells] = True
    return mask


def from_inputs(run, A, pa, log=print, rec="fetch"):
    """Work 3B out for a run from the whole-grid read A[1, lead, cell, COLS]; kept for `hour`.
    Called by ml/gc_grid.py while it holds A, so the five models are read once for everything."""
    from ml import record
    from ml.mix_grid import smooth
    _runs.clear()
    on = shown()
    if not any(on.values()):
        return None
    m = load_model()
    ny, nx = len(pa.lats), len(pa.lons)
    n = ny * nx
    if rec == "fetch":
        rec = record.for_run(run, RECORD_DIR, log=log)
    date = dt.datetime.strptime(run, "%Y%m%d%H").date()
    if not record.valid(rec, date, n):
        log(f"  atmosai {run}: no usable 3B record, keeping stage 1")
        return None

    try:
        familiar = training_cells(pa)
    except (OSError, ValueError, TypeError, KeyError) as e:
        log(f"  atmosai {run}: no usable 3B training locations ({e!r}), keeping stage 1")
        return None
    lon = np.tile(pa.lons, ny)
    ai = corrected(run, A, pa, log)
    # A record for a different field or a neighbouring cell cannot qualify this prediction.
    bases = [record.REC_SRCS.index(k) for k in ("base", "rawbase")]
    local = np.isfinite(rec["miss"][:, bases, :]).all(axis=1)
    national = np.isfinite(rec["nat_miss"][bases]).all(axis=0)
    eligible = {v: (rec["n"] > 0) & local[:, i] & national[i] for i, v in enumerate(mix3b.VARS)}
    out = {}
    # Each component has a different base, weather changes and local/national base errors.
    # Work on one schema at a time to bound peak memory on a full US grid.
    for raw, features, trees in ((False, mix3b.FEATURES, m["trees"]), (True, mix3b.RAW_FEATURES, m["raw"])):
        f = mix3b.inputs(A, [_init(run)], lon, None if raw else ai)
        for li, h in enumerate(LEADS):
            fh = {k: x[:, li:li + 1] for k, x in f.items()}
            fh.update(record.record_inputs(rec, fh["solar_hour"], raw=raw))
            X = mix3b.table(fh, features)
            base = {v: fh["base_" + v].ravel() for v in mix3b.VARS}
            residuals = {v: smooth(np.where(np.isfinite(base[v]), b.predict(X), np.nan), ny, nx)
                         for v, b in trees.items() if on[v] or (v == "t" and on["td"])}
            got = mix3b.finish(base, residuals)
            if not raw:
                out[h] = {v: got[v].astype(np.float32) for v in got if on[v]}
            else:
                for v, first in out[h].items():
                    blended = mix3b.combine(first, got[v].astype(np.float32))
                    out[h][v] = np.where(eligible[v], blended, np.nan).reshape(ny, nx)
        del f
    # Determine the moisture signal before selecting any cells or hours.
    # Map tasks can request hours concurrently and in arbitrary order.
    if on["td"]:
        dew = {h: out[h]["td"] for h in LEADS}
        for h in LEADS:
            out[h]["_moist"] = mix3b_policy.moisture_window(h, dew)
    for h in LEADS:
        out[h]["_familiar"] = familiar
    _runs[run] = {"hours": out, "record": record_summary(rec)}
    log(f"  atmosai {run}: 3B for {', '.join(v for v in on if on[v])}; record " + (f"of {rec['day']} ({len(rec['runs'])} runs)" if rec else "missing"))
    return _runs[run]


def hour(run, h, pa, log=print):
    """{"t": (ny, nx), "td": ...} for the fields 3B carries at this hour of the run; {} when there is nothing."""
    if h not in LEADS or not any(shown().values()):
        return {}
    from ml import gc_grid
    try:
        gc_grid.whole_run(run, pa, log)      # reads the run once (kept); it calls from_inputs on the way
    except Exception as e:  # noqa: BLE001  the stage 1 numbers go out as they are
        log(f"  atmosai {run}: no inputs for 3B ({e!r})")
        return {}
    with _run_lock:
        got = _runs.get(run)
    return (got or {}).get("hours", {}).get(h, {})


def replace(g, b3, log=None):
    """The hour's numbers with 3B's put in where it has them (stage 1 stays in cells where 3B is blank).
    Dew point never above temperature. Returns stage 1's own numbers for the fields 3B replaced.
    In shadow mode nothing is put in ({} comes back): only the comparison is logged."""
    was = {}
    if MODE not in ("on", "shadow"):
        return was
    for i, v in enumerate(mix3b.VARS):
        if v == "td" and not DEWPOINT_ON:
            continue
        if b3.get(v) is None or g.get(v) is None:
            continue
        use = mix3b_policy.use_field(v, g[v], b3[v], b3["_familiar"], b3.get("_moist", True))
        if not use.any():
            continue
        was[v] = g[v]
        if log:
            d = np.abs(b3[v][use] - g[v][use])
            log(f"3B {v}: {use.mean():.0%} of cells, differs from stage 1 by {d.mean():.2f} on average, {d.max():.1f} at most")
        if MODE == "on":
            g[v] = np.where(use, b3[v], g[v])
            g["mix3b"] = g.get("mix3b", 0) | (use.astype(np.uint8) << i)
    if MODE == "shadow":
        return {}
    if was and g.get("td") is not None and g.get("t") is not None:
        g["td"] = np.minimum(g["td"], g["t"])
    return was
