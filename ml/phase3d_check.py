"""Rescore locked interval predictions. No fitting or changes to source archives."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ml.station_identity import eligible

BANDS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 7), (8, 8), (9, 9), (10, 10)]


def rescore(root, stations):
    good = np.array([eligible(s) for s in stations])
    with np.load(root / "keys.npz") as keys:
        for key in ("lat", "lon"):
            if not np.allclose(keys[key], [s[key] for s in stations], atol=1e-4, rtol=0):
                raise ValueError("Station inventory must match the frozen archive in order")
        held = keys["held"]
    for name in ("week_t_spatial", "long_t_spatial", "week_ws_adaptive",
                 "long_ws_adaptive", "week_td_adaptive"):
        with np.load(root / "seasonal" / (name + ".npz")) as z:
            site, h, mask = z["site"], z["lead"], z["held"]
            if not np.array_equal(held[site], mask):
                raise ValueError("Inconsistent held-out split")
            inside = (z["lo"] <= z["y"]) & (z["y"] <= z["hi"])
            err = np.abs(z["center"] - z["y"])
            for a, b in BANDS + [(1, 7), (8, 10)]:
                old = mask & (h > 24 * (a - 1)) & (h <= 24 * b)
                if not old.any():
                    continue
                use = old & good[site]
                rate = inside[use].mean()
                yield dict(field=name, days=f"{a}-{b}", pairs=int(use.sum()),
                           excluded=int(old.sum()-use.sum()), original=inside[old].mean(),
                           corrected=rate, mae=err[use].mean(), in_band=bool(.77 <= rate <= .83))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(rescore(args.root, json.loads(args.stations.read_text())))
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("All groups in target:", sorted({row["field"] for row in rows} -
                                          {row["field"] for row in rows if not row["in_band"]}))
