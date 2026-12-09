import unittest

import numpy as np

from ml import mix_grid
from ml.mix import F, LEADS, features, is_test, near_test, passes, without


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

    def test_rain_points_keep_hundredths_and_cap_at_the_top(self):
        g = mix_grid.GRID
        t = np.full((g["ny"], g["nx"]), 40.0)
        rain = np.zeros_like(t)
        rain[10, 20], rain[10, 21] = 0.37, 4.0
        data = mix_grid.points_bytes({6: {"t": t, "td": t, "ws": t, "pop": np.full_like(t, 65.0), "rain": rain}}, [6])
        at = lambda c: mix_grid.read_point(data, g["south"] + 10 * g["step"], g["west"] + c * g["step"], [6])  # noqa: E731
        self.assertEqual(at(20)["pop"], [65])
        self.assertEqual(at(20)["rain"], [0.37])
        self.assertEqual(at(21)["rain"], [2.54])
        self.assertEqual(at(22)["rain"], [0.0])

    def test_no_training_run_shares_measured_hours_with_a_held_back_run(self):
        inits = np.arange(19700, 20500) * 24  # every 00Z run over two years
        test, gap = is_test(inits), near_test(inits)
        self.assertFalse(np.any(test & gap))
        reach = max(LEADS)
        held = [(i, i + reach) for i in inits[test]]
        for i in inits[~test & ~gap]:
            self.assertFalse(any(a <= i + reach and i <= b for a, b in held))

    def test_pass_needs_a_real_margin(self):
        def rep(mix, nbm):
            return {"byLead": {"day 1": {"mix": mix, "nbm": nbm, "n": 500}, "day 2": {"mix": 1.0, "nbm": 9.0, "n": 50}}}
        r = {"t_f": rep(2.24, 2.25), "td_f": rep(2.20, 2.25), "ws_mph": rep(2.30, 2.25)}
        self.assertEqual(passes(r), {"t_f": False, "td_f": True, "ws_mph": False})


if __name__ == "__main__":
    unittest.main()


def test_runs_wait_for_ecmwf_main_model():
    import datetime as dt
    from ml import mix_grid
    run = dt.datetime(2026, 12, 9, 0, tzinfo=dt.timezone.utc)
    assert mix_grid.waits_for_ifs(run + dt.timedelta(hours=6), run)
    assert not mix_grid.waits_for_ifs(run + dt.timedelta(hours=10), run)
