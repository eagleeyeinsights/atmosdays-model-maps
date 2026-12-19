"""AtmosDays AI ranges on the grid: the trees of ml/confidence.py at every 0.1 degree spot of the lower 48.

For each 6-hourly hour of a run this takes the numbers the maps and the spot file already carry
(temperature, wind and gusts), how far the five single forecasts are from each other (the same
whole-grid read the gust and cloud trees use, ml/gc_grid.py) and NOAA's GEFS ensemble average and
spread for the same run, and works out how far below and above each number the 80% range reaches.
The numbers themselves are not touched.

Ranges are left out (the spot file then holds "none" for them, and the website shows the plain
forecast) when the range model is missing or a field did not pass its test, when the GEFS
ensemble for the run is not out, or when gusts are not on the maps (they are one of its inputs).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading

import numpy as np

from ml.data import LEADS

MODEL_DIR = os.environ.get("AI_MIX_MODELS", "ml-models")
# spot-file fields: how far below / above the forecast number the range reaches
OUT = {"t": ("tlo", "thi"), "ws": ("wlo", "whi"), "gust": ("glo", "ghi")}

_model, _gefs = {}, {}
_model_lock, _gefs_lock = threading.Lock(), threading.Lock()


def load_model():
    """ml.confidence.Model, or None when the ranges are not trained yet."""
    with _model_lock:
        if "m" not in _model:
            _model["m"] = None
            try:
                from ml.confidence import Model
                with open(os.path.join(MODEL_DIR, "confidence-v1.native.json")) as f:
                    _model["m"] = Model(json.load(f))
            except FileNotFoundError:
                pass
            except Exception as e:
                print(f"Ranges unavailable, keeping stage 1 ({e!r})", flush=True)
        return _model["m"]


def shown():
    """{"t": bool, "ws": bool, "gust": bool}: the fields whose ranges passed their test."""
    m = load_model()
    return {v: bool(m and m.passes.get(v)) for v in OUT}


def gefs(run, pa, log=print):
    """[LEADS, cell, GEFS_IN] for the run, or None when NOAA's ensemble for it is not out. Kept per run."""
    with _gefs_lock:
        if run not in _gefs:
            _gefs.clear()
            _gefs[run] = None
            try:
                from ml import ensarchive
                from ml.confidence import gefs_inputs
                lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
                z = ensarchive.gefs_run(run, lat.ravel(), lon.ravel(), leads=LEADS)
                _gefs[run] = gefs_inputs(z["P"], z["cols"], z["leads"])
            except Exception as e:  # noqa: BLE001  no ensemble: no ranges, the forecast still goes out
                log(f"  atmosai {run}: no GEFS ensemble, so no ranges ({e!r})")
        return _gefs[run]


def ranges(run, h, g, pa, log=print):
    """{"tlo", "thi", "wlo", "whi", "glo", "ghi"} (ny, nx), each >= 0, for the fields that passed; {} when
    there is nothing to say. g = the hour's delivered numbers {"t", "td", "ws", "gust"} (ny, nx)."""
    m = load_model()
    if not m or not any(m.passes.get(v) for v in OUT) or h not in LEADS:
        return {}
    if any(g.get(k) is None for k in ("t", "td", "ws", "gust")):
        return {}
    from ml import gc_grid
    from ml.confidence import FIELDS, G, features
    from ml.mix_grid import smooth
    ge = gefs(run, pa, log)
    sd = gc_grid.side_inputs(run, pa, log)
    if ge is None or sd is None:
        return {}
    li = LEADS.index(h)
    if not np.isfinite(ge[li][:, G["t_sd"]]).any():
        return {}  # this hour of the ensemble is missing
    ny, nx = len(pa.lats), len(pa.lons)
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    n = ny * nx
    init = int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)
    f = np.column_stack([np.asarray(g[k], dtype=np.float32).ravel() for k in FIELDS])
    # far = 1: a customer's spot is a place the forecast trees never saw
    X = features(sd[li], f, ge[li], np.full(n, h), np.full(n, init), lon.ravel(), 1)
    blank = ~np.isfinite(f).all(axis=1) | ~np.isfinite(ge[li][:, G["t_sd"]])
    out = {}
    from ml import phase3d_grid
    prepared = phase3d_grid.prepared(run, pa, log)
    b3 = set(g.get("stage1") or {})          # the fields whose number is stage 3B's on this run (ml/mix3b_grid.py)
    for v, (lo_name, hi_name) in OUT.items():
        if not m.passes.get(v):
            continue
        if v in b3 and not getattr(m, "b3_passes", {}).get(v):
            continue                         # no ranges proven around a 3B number: none rather than a wrong one
        below, above = m.ranges(v, X, f[:, FIELDS.index(v)], li, b3=True) if v in b3 else m.ranges(v, X, f[:, FIELDS.index(v)], li)
        if v in b3:
            from ml.mix3b import VARS
            use = (g["mix3b"].ravel() & (1 << VARS.index(v))) != 0
            if not use.all():
                original = m.ranges(v, X[~use], f[~use, FIELDS.index(v)], li)
                below[~use], above[~use] = original
        below, above = phase3d_grid.ranges(prepared, h, X, v, below, above, log)
        # trees step from cell to cell: soften the two reaches a little, like the forecast's own corrections
        below, above = smooth(np.where(blank, np.nan, below), ny, nx), smooth(np.where(blank, np.nan, above), ny, nx)
        if v in ("ws", "gust"):
            below = np.minimum(below, np.maximum(np.rint(f[:, FIELDS.index(v)]), 0))  # the stored number is a whole mph
        out[lo_name], out[hi_name] = below.reshape(ny, nx), above.reshape(ny, nx)
    return out


def manifest():
    """What the website needs to read the ranges: the level, which fields carry them, and where High / Moderate / Low are cut."""
    m = load_model()
    if not m:
        return None
    info = {"level": 80, "fields": {v: list(names) for v, names in OUT.items() if m.passes.get(v)},
            "cuts": {v: m.cuts[v] for v in OUT if m.passes.get(v) and v in m.cuts},
            "dayCuts": {v: m.day_cuts[v] for v in OUT if m.passes.get(v) and v in m.day_cuts},
            "trainedThrough": m.trained_through}
    # Keep standard cuts available for cells that fell back on an otherwise valid run.
    for v in info["fields"]:
        if getattr(m, "b3_passes", {}).get(v) and v in m.b3:
            for name in ("cuts", "dayCuts"):
                if m.b3[v].get(name):
                    info.setdefault("b3", {}).setdefault(name, {})[v] = m.b3[v][name]
    return info
