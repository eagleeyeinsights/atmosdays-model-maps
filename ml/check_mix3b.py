"""Verify the staged Weather+ spot file without publishing it or logging values."""
import json
from pathlib import Path
import sys

import numpy as np

from ml import mix_grid, mix3b_grid


def check(folder):
    folder = Path(folder)
    info = json.loads((folder / "manifest.json").read_text())["models"]["atmosai"]["points"]
    b3 = info.get("b3")
    if not b3 or not b3.get("fields") or not b3.get("record") or not info.get("conf"):
        raise ValueError("no 3B forecasts with records and ranges")
    if not mix3b_grid.DEWPOINT_ON and "td" in b3["fields"]:
        raise ValueError("3B dew point is disabled")
    data = np.fromfile(folder / info["key"], dtype=np.uint8).reshape(
        info["ny"], info["nx"], len(info["fields"]), len(info["hours"]))
    familiar = mix3b_grid.training_cells(mix_grid.grid_area())
    for h in (12, 24, 48):
        block = data[:, :, :, info["hours"].index(h)]
        def field(v):
            return block[:, :, info["fields"].index(v)]

        bits = field("mix3b")
        if np.any(bits > 7) or np.any(bits[familiar]):
            raise ValueError(f"unexpected 3B flags at +{h}")
        active = bits != 0
        for k in ("t", "td", "ws", "gust", "tlo", "thi", "wlo", "whi", "glo", "ghi"):
            if np.any(field(k)[active] == info["missing"]):
                raise ValueError(f"missing {k} at +{h}")
        if np.any(active & ((field("td") > field("t")) | (field("ws") > field("gust")))):
            raise ValueError(f"inconsistent forecast at +{h}")
        counts = {v: int(np.count_nonzero(bits & bit)) for v, bit in zip(("t", "td", "ws"), (1, 2, 4))}
        if any((counts[v] > 0) != (v in b3["fields"]) for v in counts):
            raise ValueError(f"manifest does not match selected fields at +{h}")
        print(f"3B dry run +{h}h, cells by field {counts}, record {b3['record']['day']}, build {b3['buildId']}")


if __name__ == "__main__":
    check(sys.argv[1])
