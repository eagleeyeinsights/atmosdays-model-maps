import datetime as dt
import os
import tempfile
import unittest

import numpy as np

from ml import stage2 as s2


class Stage2Tests(unittest.TestCase):
    def test_rain_since_the_start_becomes_rain_per_six_hours(self):
        out = {6: {"tp": np.array([1.0, 0.0])}, 12: {"tp": np.array([4.0, 0.0])}, 24: {"tp": np.array([9.0, 2.0])}}
        s2.running_total(out)
        self.assertTrue(np.allclose(out[6]["p6"], [1, 0]))
        self.assertTrue(np.allclose(out[12]["p6"], [3, 0]))
        self.assertNotIn("p6", out[24])  # hour 18 is missing, so the 6 hours before 24 are unknown
        self.assertNotIn("tp", out[24])

    def test_a_month_is_done_only_with_every_run(self):
        days = [dt.date(2026, 1, 2), dt.date(2026, 1, 5)]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s2-2026-01.npz")
            self.assertFalse(s2.month_done(p, days))
            A = np.zeros((1, len(s2.LEADS), 2, len(s2.COLS)), dtype=np.float32)
            s2.save_month(p, A, ["2026-01-02"])
            self.assertFalse(s2.month_done(p, days))
            s2.save_month(p, np.concatenate([A, A]), ["2026-01-02", "2026-01-05"])
            self.assertTrue(s2.month_done(p, days))

    def test_places_are_airports_then_the_extra_ones(self):
        lats, lons = s2.load_places([{"lat": 32.9, "lon": -97.0}])
        self.assertEqual(len(lats), 1501)
        self.assertEqual(lats[0], 32.9)
        self.assertTrue(np.all((lats[1:] > 24) & (lats[1:] < 50) & (lons[1:] > -125) & (lons[1:] < -66)))


if __name__ == "__main__":
    unittest.main()
