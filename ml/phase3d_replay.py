"""Compare the operational adapter with the archived, unmodified historical decisions."""
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
from ml import confidence
from ml.phase3d import Frozen, features


def replay(data, models, tables):
    columns = json.loads((data/"columns.json").read_text())
    sources = {name: np.load(data/(name+".npy"), mmap_mode="r")
               for name in ("range","rain","gefs","aigefs","aifs","chance")}
    with np.load(data/"keys.npz") as keys:
        init, lon, split = keys["init"], keys["lon"], keys["split"]
    expected = {}
    for name in ("week_t_spatial", "long_t_spatial", "week_ws_adaptive",
                 "long_ws_adaptive", "wet_week_feedback"):
        with np.load(data/"seasonal"/(name+".npz")) as z:
            expected[name] = dict(z)
    counts = dict.fromkeys(expected, 0)
    trees = {}
    for i in np.flatnonzero(split==2):
        run = dt.datetime.fromtimestamp(int(init[i])*3600, dt.timezone.utc).strftime("%Y%m%d%H")
        model = Frozen(models,tables,run)
        model.trees = trees
        for j in range(40):
            h = 6*(j+1)
            def row(k):
                return dict(zip(columns[k],sources[k][i,j].T))
            src = {k:row(k) for k in ("gefs","aigefs","aifs","chance")}
            x = features(h,lon,src,row("range") if h<=168 else None)
            for name,z in expected.items():
                if name == "wet_week_feedback" and not 48 < h <= 120:
                    continue
                if name.startswith("long") != (h>168):
                    continue
                use = (z["init"]==init[i]) & (z["lead"]==h)
                site = z["site"][use]
                if not len(site):
                    continue
                if name=="wet_week_feedback":
                    p = model.rain(h,features(h,lon,src,row("rain")),np.zeros(len(lon)))
                    np.testing.assert_allclose(p[site],z["p"][use],atol=1.e-6,rtol=0)
                else:
                    v = name.split("_")[1]
                    center, below, above = model.band(h,v,x)
                    left, right = confidence.shown(below,above,center,v)
                    for key, val in (("lo",left),("hi",right)):
                        np.testing.assert_array_equal(np.rint(center+val)[site],z[key][use])
                counts[name] += len(site)
    if not all(counts.values()):
        raise ValueError("incomplete replay")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data","models","tables"):
        parser.add_argument(arg,type=Path)
    print(replay(**vars(parser.parse_args())))
