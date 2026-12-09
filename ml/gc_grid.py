"""AtmosDays AI gusts and cloud cover on a map: the trees of ml/gustcloud.py for the whole lower 48.

For one run the history collector itself (ml.stage2.run_block) reads every source at every cell of
the 0.1 degree grid, so the maps are built from exactly the inputs the trees learned from. Each
6-hourly hour then gets NBM plus the learned correction (softened over ~15 km like the mix's).

A field is drawn only if it passed its test against NOAA's blend (`passes` in the model file).
Uses ECMWF AIFS and IFS open data: the AtmosDays AI credit line covers both.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading

import numpy as np

from ml.data import LEADS

MODEL_DIR = os.environ.get("AI_MIX_MODELS", "ml-models")
SMOOTH_CELLS = 1.5

_model, _runs = {}, {}
_model_lock, _run_lock = threading.Lock(), threading.Lock()


def load_model():
    """(features, {"gust": trees, "tcc": trees}, passes) or None when not trained yet."""
    with _model_lock:
        if "m" not in _model:
            _model["m"] = None
            try:
                import lightgbm as lgb
                with open(os.path.join(MODEL_DIR, "gustcloud-v1.native.json")) as f:
                    m = json.load(f)
                _model["m"] = (m["features"], {k: lgb.Booster(model_str=v) for k, v in m["targets"].items()}, m.get("passes") or {})
            except FileNotFoundError:
                pass
        return _model["m"]


def shown():
    """{"gust": bool, "tcc": bool}: what passed its test."""
    m = load_model()
    return {k: bool(m and m[2].get(k)) for k in ("gust", "tcc")}


def inputs(run, pa, log=print):
    """A[1, lead, cell, COLS] for a fresh run, read the way the history was."""
    from render_models import ec_get
    from ml.stage2 import run_block
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    day = dt.date(int(run[:4]), int(run[4:6]), int(run[6:8]))
    return run_block(day, lat.ravel(), lon.ravel(), log=lambda m: log("atmosai gusts/cloud" + m), hh=run[8:10], ec_fetch=ec_get)[None]


def whole_run(run, pa, log=print):
    """{hour: {"gust": mph (ny, nx), "tcc": % (ny, nx)}} for the fields that passed, kept per run."""
    with _run_lock:  # the map job asks from several hours at once: work it out once
        if run not in _runs:
            _runs.clear()
            _runs[run] = _whole_run(run, pa, log)
        return _runs[run]


def _whole_run(run, pa, log):
    from ml.gustcloud import F, FEATURES, features, predict
    from ml.mix_grid import smooth
    feats, boosters, passes = load_model()
    if list(feats) != list(FEATURES):
        raise RuntimeError("the gust and cloud trees were trained on different inputs than this code builds; retrain")
    ny, nx = len(pa.lats), len(pa.lons)
    lat, lon = np.meshgrid(pa.lats, pa.lons, indexing="ij")
    A = inputs(run, pa, log)
    init = int(dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc).timestamp() // 3600)
    X = features(A, [init], lat.ravel(), lon.ravel())
    del A
    n, out = ny * nx, {}
    for li, h in enumerate(LEADS):
        Xh = X[li * n:(li + 1) * n]
        out[h] = {}
        for k, lo, hi in (("gust", 0, 150), ("tcc", 0, 100)):
            if not passes.get(k):
                continue
            base = Xh[:, F[f"base_{k}"]]
            corr = smooth(predict(boosters[k], Xh, k) - base, ny, nx)  # soften the correction, not NBM's detail
            out[h][k] = np.clip(base + corr, lo, hi).reshape(ny, nx)
    return out
