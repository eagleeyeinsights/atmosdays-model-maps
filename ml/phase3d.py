"""Inference for frozen Phase 3D fits. No fitting, extrapolation or substitution of sources."""
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
from ml import confidence
from ml.delivery import start, HOUR, require_complete

GROUPS = ("1", "2", "3", "4-5", "4-5", "6-7", "6-7", "8", "9", "10")


def features(h, lon, sources, base=None):
    """Inputs are matched by valid time and coordinates before reaching this function."""
    if not 6 <= h <= 240 or h % 6:
        raise ValueError("unsupported lead")
    solar = (h + lon / 15) % 24
    x = dict(base or {})
    x.update(hours=np.full(len(lon), h), solar=solar, lead_h=np.full(len(lon), h))
    for feed, short in (("gefs", "g"), ("aigefs", "ai"), ("aifs", "ec")):
        for name, a in sources[feed].items():
            key = feed + "_" + name
            if key not in x:
                x[key] = a
            x[short + "_" + name] = a
    x["temp_gap"] = sources["gefs"]["t_mean"] - x["ai_t_mean"]
    x["wind_gap"] = np.hypot(x["g_u_mean"], x["g_v_mean"]) - x["ai_ws_mean"]
    if "f_t" in x:
        for v in ("t", "ws"):
            x["delta_"+v] = x["ai_"+v+"_mean"] - x["f_"+v]
    x.update(sources.get("chance", {}))
    return x


class Frozen:
    def __init__(self, folder, tables, run):
        if not run.endswith("00"):
            raise ValueError("calibration has only been verified at 00Z")
        self.run = run
        self.init = start(run)
        self.folder = Path(folder)
        self.trees = {}
        self.spec = {}
        def read(filename):
            with (Path(tables)/filename).open(encoding="utf-8-sig") as fh:
                return list(csv.DictReader(fh))
        self.factors = {(r["target"], r["group"], int(r["month"])): float(r["factor"])
                        for r in read("season_factors.csv")}
        cutoff = int(self.init.timestamp()/3600)
        self.adj = {}
        for row in read("updates.csv"):
            if row["method"] != ("spatial" if row["target"].endswith("_t") else "adaptive"):
                continue
            key = (row["target"], row["group"])
            t = int(row["init"])
            if cutoff - 42*24 < t <= cutoff and int(row["latest_valid"]) + 120 <= t:
                if key not in self.adj or self.adj[key][0] < t:
                    self.adj[key] = t, float(row["correction"])
        shifts = [(int(r["cutoff"]), float(r["shift"])) for r in read("probability_updates.csv")
                  if r["target"] == "wet_week" and cutoff - 42*24 < int(r["cutoff"]) <= cutoff
                  and int(r["latest_valid"]) + 120 <= int(r["cutoff"])]
        self.shift = max(shifts)[1] if shifts else None

    def spec_for(self, key):
        if key not in self.spec:
            self.spec[key] = json.loads((self.folder/(key+".json")).read_text())
        return self.spec[key]

    def predict(self, key, suffix, x):
        import lightgbm as lgb
        name = key + suffix
        cols = self.spec_for(key)["features"]
        if name not in self.trees:
            tree = lgb.Booster(model_file=str(self.folder/(name+".txt")))
            if tree.feature_name() != cols:
                raise ValueError("unexpected model features")
            self.trees[name] = tree
        X = np.column_stack([x[c] for c in cols]).astype("f4", copy=False)
        return self.trees[name].predict(X, num_threads=2)

    def band(self, h, v, x):
        if v not in ("t", "ws") or h not in range(6,241,6):
            raise ValueError("retain the existing forecast")
        long = h > 168
        tag = ("long_" if long else "week_") + v
        key = tag + "_trial"
        spec = self.spec_for(key)
        li = spec["lead_hours"].index(h)
        group = GROUPS[(h-1)//24]
        month = (self.init + h*HOUR).month
        multiplier = np.clip(self.factors[tag, group, month] * self.adj[tag,group][1], .8, 1.45)
        anchor = x["aigefs_"+v+"_p50" if long else "f_"+v]
        center = anchor.copy()
        if long:
            center += self.predict(key, "50", x)
            if v == "ws":
                center = np.maximum(0, center)
        lo, hi = [(self.predict(key, suffix, x) + anchor - center + offsets[li]) * multiplier
                  for suffix, offsets in zip(("10","90"),spec["offsets"])]
        return (center, *confidence.reaches(lo, hi, center, v))

    def rain(self, h, x, previous):
        # Only days 3â€“5 beat the reference on calibration and the paired loss interval.
        if h not in range(54,121,6) or self.shift is None:
            return previous
        from scipy.special import expit, logit
        mask = (x["n_src"] >= 3) & np.isfinite(x["nbm_pop6"]) & np.isfinite(x["nbm_p6"])
        a, b = self.spec_for("wet_week")["logistic"]
        p = self.predict("wet_week", "_trial", x)
        calibrated = expit(a + b * logit(np.clip(p, 1e-6, 1-1e-6)))
        adjusted = expit(logit(np.clip(calibrated, 1e-6, 1-1e-6)) + self.shift)
        return np.where(mask & np.isfinite(adjusted) & np.isfinite(previous), adjusted, previous)


class Inputs:
    """Read matched forecast points. Never expand an airport sample into grid cells."""
    def __init__(self, folder, run, lat, lon, issued, grid=False):
        self.data = {}
        if start(run) > issued:
            raise ValueError("future initialization")
        for feed in ("gefs", "aigefs", "aifs"):
            with np.load(Path(folder)/f"{feed}-{run}.npz", allow_pickle=False) as data:
                if str(data["run"]) != run or str(data["feed"]) != feed:
                    raise ValueError("wrong ensemble cycle or source")
                stamp = dt.datetime.fromisoformat(str(data["saved"]).replace("Z","+00:00"))
                if not start(run) <= stamp <= issued:
                    raise ValueError("invalid archive time")
                for key, values in (("lats",lat),("lons",lon)):
                    if len(values) != len(data[key]) or not np.allclose(data[key], values, atol=1e-5, rtol=0):
                        raise ValueError("ensemble locations do not match")
                z = dict(data)
                require_complete(feed, z, len(lat), grid_eagle=grid and feed == 'aigefs')
                self.data[feed] = z
        self.lon = lon

    def at(self, h):
        out = {}
        for feed, z in self.data.items():
            li = list(z["leads"]).index(h)
            out[feed] = dict(zip(z["cols"], z["P"][li].T))
            if feed == "aigefs":
                out["chance"] = {k: a.astype("f4") / 100 for k,a in
                                 zip(z["chance_cols"], z["chances"][li].T) if k.startswith("p6_")}
                if any((p > 1).any() for p in out["chance"].values()):
                    raise ValueError("missing chance")
        return out
