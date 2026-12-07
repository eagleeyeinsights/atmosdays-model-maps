import unittest

import numpy as np

from ml import mix_grid
from ml.mix import F, features, without


def sources(n, t):
    return {"t": np.full(n, t), "td": np.full(n, t - 10.0), "ws": np.full(n, 5.0)}


class MixTests(unittest.TestCase):
    def test_base_is_the_average_of_what_is_there(self):
        n = 3
        nan = {k: np.full(n, np.nan) for k in ("t", "td", "ws")}
        X = features(np.full(n, 24.0), np.full(n, 480000), np.full(n, 32.8), np.full(n, -96.8),
                     sources(n, 50), sources(n, 52), sources(n, 54), nan)
        self.assertTrue(np.allclose(X[:, F["base_t"]], 53))  # AI 52 and AIFS 54; NBM missing
        self.assertTrue(np.all(X[:, F["n_src"]] == 2))
        Z = without(X, "ai")  # the GFS goes too
        self.assertTrue(np.all(np.isnan(Z[:, F["gfs_t"]])))
        self.assertTrue(np.allclose(Z[:, F["base_t"]], 54))
        self.assertTrue(np.all(Z[:, F["n_src"]] == 1))

    def test_points_read_back(self):
        g = mix_grid.GRID
        hours = [6, 12]
        t = np.full((g["ny"], g["nx"]), 40.0)
        t[100, 200] = -20.0
        p = {"t": t, "td": t - 5, "ws": np.full_like(t, np.nan)}
        data = mix_grid.points_bytes({6: p}, hours)
        lat, lon = g["south"] + 100 * g["step"], g["west"] + 200 * g["step"]
        got = mix_grid.read_point(data, lat, lon, hours)
        self.assertEqual(got["t"], [-20, None])
        self.assertEqual(got["td"], [-25, None])
        self.assertEqual(got["ws"], [None, None])


if __name__ == "__main__":
    unittest.main()
