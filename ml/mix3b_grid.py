"""AtmosDays AI stage 3B on a map: the trees of ml/mix3b.py at every 0.1 degree spot of the lower 48.

The stage 1 mix (ml/mix_grid.mixed) stays as it is. For a field that passed every 3B gate, this
replaces its number with the 3B one, cell by cell, wherever 3B could be worked out; everywhere else
(no 3B model, a field that failed a gate, a run whose whole-grid read failed) the stage 1 number
stays. Nothing else on the maps changes.

For one run it takes:
  - the five forecasts at every cell from the same whole-grid read the gust and cloud trees use
    (ml/gc_grid.py: the history collector's own reader, so the trees are fed what they learned from);
  - the corrected GFS, worked out the way the stage 1 mix does it on the map;
  - each model's recent record at the cell against NOAA's surface analysis (ml/record.py). With no
    record of the last three days the trees work without it (they learned to).

Uses ECMWF AIFS and IFS open data: the AtmosDays AI credit line covers both.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading

import numpy as np

from ml import mix3b
from ml.data import LEADS

MODEL_DIR = os.environ.get("AI_MIX_MODELS", "ml-models")
RECORD_DIR = os.environ.get("AI_RECORD_DIR", "ai-record")
FILE = "mix3b-v1.native.json"
# AI_3B=shadow: 3B is worked out and compared in the log, but the maps keep the stage 1 numbers. off: not worked out.
MODE = os.environ.get("AI_3B", "on")

_model, _runs = {}, {}
_model_lock, _run_lock = threading.Lock(), threading.Lock()


def load_model():
    """{"features", "voices", "trees": {"t": .., "td": ..}, "passes": {"t": bool, ..}, "trainedThrough"} or None when
    3B is not trained yet."""
    with _model_lock:
        if "m" not in _model:
            _model["m"] = None
            try:
                import lightgbm as lgb
                with open(os.path.join(MODEL_DIR, FILE)) as f:
                    m = json.load(f)
                passes = {v: bool((m.get("passes") or {}).get(name)) for v, name in mix3b.TARGETS.items()}
                _model["m"] = {"features": m["features"], "voices": m["voices"], "passes": passes, "trainedThrough": m.get("trainedThrough"),
                               "test": m.get("test") or {}, "siteTuning": m.get("siteTuning", True),
                               "trees": {v: lgb.Booster(model_str=m["targets"][name]) for v, name in mix3b.TARGETS.items()
                                         if passes[v] and name in m["targets"]}}
            except FileNotFoundError:
                pass
        return _model["m"]


def shown():
    """{"t": bool, "td": bool, "ws": bool}: the fields whose 3B number passed every gate. When the maps carry ranges
    (ml/conf_grid.py), that includes the ranges refitted around the 3B number passing their checks too."""
    m = load_model()
    out = {v: bool(m and m["passes"].get(v) and v in m["trees"]) for v in mix3b.VARS}
    if any(out.values()):
        from ml import conf_grid
        conf = conf_grid.load_model()
        if conf:
            out = {v: ok and bool(getattr(conf, "b3_passes", {}).get(v)) for v, ok in out.items()}
    return out


def delivers():
    """shown(), unless 3B only runs in shadow or is off."""
    return shown() if MODE == "on" else {v: False for v in mix3b.VARS}


def manifest():
    """What the website says about 3B on a run: which fields carry it, how it tested, and each model's record as the
    trees read it (the country-wide numbers: "who has been right lately")."""
    m = load_model()
    on = delivers()
    if not m or not any(on.values()):
        return None
    last = next(iter(_runs.values()), None) or {}
    return {"fields": [v for v in mix3b.VARS if on[v]], "trainedThrough": m["trainedThrough"],
            "test": {v: m["test"].get(mix3b.TARGETS[v]) for v in mix3b.VARS if on[v] and m["test"].get(mix3b.TARGETS[v])},
            "siteTuning": bool(m["siteTuning"]), "record": last.get("record"), "against": "NOAA URMA surface analysis"}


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


def from_inputs(run, A, pa, log=print, rec="fetch"):
    """Work 3B out for a run from the whole-grid read A[1, lead, cell, COLS]; kept for `hour`.
    Called by ml/gc_grid.py while it holds A, so the five models are read once for everything."""
    m = load_model()
    _runs.clear()
    if not m or not any(shown().values()) or MODE == "off":
        return None
    if list(m["voices"]) != list(mix3b.VOICES) or list(m["features"]) != list(mix3b.FEATURES):
        raise RuntimeError("the 3B trees were trained on different inputs than this code builds; retrain")
    from ml import record
    from ml.mix_grid import smooth
    ny, nx = len(pa.lats), len(pa.lons)
    n = ny * nx
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    ai = corrected(run, A, pa, log) if "ai" in mix3b.VOICES else None
    f = mix3b.inputs(A, [_init(run)], lon.ravel(), ai)
    if rec == "fetch":
        rec = record.for_run(run, RECORD_DIR, log=log)
    if rec is not None and len(rec["n"]) != n:
        log(f"  atmosai {run}: the record is for another grid ({len(rec['n'])} cells); the trees work without it")
        rec = None
    col = {k: i for i, k in enumerate(mix3b.FEATURES)}
    on = shown()
    out = {}
    for li, h in enumerate(LEADS):
        fh = {k: f[k][:, li:li + 1] for k in f}
        fh.update(record.record_inputs(rec, fh["solar_hour"]))     # an hour at a time: the record is 79 inputs per cell
        X = mix3b.table(fh, mix3b.FEATURES)
        none = X[:, col["n_src"]] == 0                             # nothing to mix here (outside NBM's grid with nothing else)
        got = {v: X[:, col[f"base_{v}"]] + smooth(np.where(none, np.nan, b.predict(X)), ny, nx) for v, b in m["trees"].items() if on[v]}
        if "ws" in got:
            got["ws"] = np.maximum(got["ws"], 0)
        out[h] = {v: x.reshape(ny, nx).astype(np.float32) for v, x in got.items()}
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
    for v in ("t", "td", "ws"):
        if b3.get(v) is None or g.get(v) is None:
            continue
        was[v] = g[v]
        if log:
            d = np.abs(b3[v] - g[v])
            if np.isfinite(d).any():
                log(f"3B {v}: {np.isfinite(b3[v]).mean():.0%} of cells, differs from stage 1 by {np.nanmean(d):.2f} on average, {np.nanmax(d):.1f} at most")
        if MODE != "shadow":
            g[v] = np.where(np.isfinite(b3[v]), b3[v], g[v])
    if MODE == "shadow":
        return {}
    if was and g.get("td") is not None and g.get("t") is not None:
        g["td"] = np.minimum(g["td"], g["t"])
    return was
