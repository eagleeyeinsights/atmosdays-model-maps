"""Shared opt-in grid adapter for maps, spot bytes, web and iOS.

Requires a same-run full-resolution bundle. A verification-station archive is
never a substitute. The current grid remains intact if any prerequisite fails.
"""
import datetime as dt
from functools import lru_cache
import os
from pathlib import Path

import numpy as np


def prepare_run(run):
    import subprocess
    import sys
    root = os.environ["AI_3D_PACKAGE"]
    os.environ.pop("AI_3D_GRID",None)
    if not run.endswith("00"):
        return
    try:
        subprocess.run([sys.executable, "-m", "ml.phase3d_prepare", "capture", root, run],
                       timeout=1200, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"::warning::No verified Phase 3D inputs for {run}. Retaining existing grid ({type(exc).__name__})")
        return
    os.environ["AI_3D_GRID"] = root


@lru_cache(maxsize=1)
def _load(root, run, lat_axis, lon_axis):
    from ml.phase3d import Frozen, Inputs
    root = Path(root)
    lat, lon = np.meshgrid(lat_axis, lon_axis, indexing="ij")
    inputs = Inputs(root / "inputs", run, lat.ravel(), lon.ravel(), dt.datetime.now(dt.timezone.utc), grid=True)
    return Frozen(root / "models", root / "tables", run), inputs


def prepared(run, pa, log):
    root = os.getenv("AI_3D_GRID")
    if not root or not run.endswith("00"):
        return None
    try:
        return _load(root,run,tuple(pa.lats),tuple(pa.lons))
    except Exception as exc:  # includes corrupt or truncated compressed archives
        log(f"  atmosai {run}: retaining existing guidance ({type(exc).__name__})")
        return None


def ranges(bundle, h, X, v, below, above, log):
    if not bundle or v not in ("t", "ws") or h not in range(6,169,6):
        return below, above
    try:
        from ml import confidence
        from ml.phase3d import features
        model, inputs = bundle
        x = features(h, inputs.lon, inputs.at(h), dict(zip(confidence.FEATURES, X.T)))
        _, a, b = model.band(h, v, x)
        valid = np.isfinite(a+b) & np.isfinite(below+above) & (a>=0) & (b>=0)
        return np.where(valid,a,below), np.where(valid,b,above)
    except Exception as exc:
        log(f"  retaining {v} range at +{h}h ({type(exc).__name__})")
        return below, above


def rain(bundle, h, X, pct, log):
    if not bundle or h not in range(54,121,6):
        return pct
    try:
        from ml import rain as rain_model
        from ml.phase3d import features
        model, inputs = bundle
        x = features(h, inputs.lon, inputs.at(h), dict(zip(rain_model.FEATURES, X.T)))
        if model.shift is None:
            return pct
        return model.rain(h, x, pct/100)*100
    except Exception as exc:
        log(f"  retaining rain probability at +{h}h ({type(exc).__name__})")
        return pct


LONG_HOURS = tuple(range(174, 241, 6))
LONG_FIELDS = ("t", "ws", "tlo", "thi", "wlo", "whi")


def long_points(bundle, grid):
    """Pack only the two validated fields. Do not resize or rewrite the weekly file."""
    from ml.phase3d import features
    model, inputs = bundle
    shape = (grid["ny"], grid["nx"])
    raw = np.empty((*shape, len(LONG_FIELDS), len(LONG_HOURS)), dtype=np.uint8)
    frames = {}
    for j, h in enumerate(LONG_HOURS):
        x = features(h, inputs.lon, inputs.at(h))
        frame = {}
        for v, prefix in (("t","t"),("ws","w")):
            center, below, above = model.band(h, v, x)
            frame[v] = center.reshape(shape)
            frame[prefix+"lo"] = below.reshape(shape)
            frame[prefix+"hi"] = above.reshape(shape)
        for i,k in enumerate(LONG_FIELDS):
            q = np.rint(frame[k] * grid["scales"].get(k,1) + grid["offsets"][k])
            if not np.isfinite(q).all() or (q<0).any() or (q>254).any():
                raise ValueError("invalid extended spot value")
            raw[:,:,i,j] = q
        frames[h] = frame
    meta = {k:grid[k] for k in ("ny","nx","west","south","step","missing","scales","offsets")}
    meta.update(fields=list(LONG_FIELDS), hours=list(LONG_HOURS), conf={"level":.8})
    return meta,raw.tobytes(),frames


def publish_extension(run, out_dir, upload, save, field_hours):
    from ml import mix_grid
    from render_models import send
    bundle = prepared(run, mix_grid.grid_area(), print)
    if bundle is None:
        return None
    meta, data, frames = long_points(bundle,mix_grid.GRID)
    key = f"atmosai/{run}/extended/points.bin"
    fields = ("temp","wind","trange")
    for h,frame in frames.items():
        pictures = mix_grid.draw(frame,h)
        if not all(pictures.get(k) for k in fields):
            raise ValueError("incomplete extended maps")
        save(h,{k:pictures[k] for k in fields})
    if out_dir:
        path = Path(out_dir)/key
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    if upload:
        send("PUT",f"/weather/models/upload/{key}",data,"application/octet-stream")
    for field in fields:
        field_hours.setdefault(field,[]).extend(LONG_HOURS)
    return dict(meta,key=key),data
