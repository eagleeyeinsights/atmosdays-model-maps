import unittest

import numpy as np

from ml import rain
from ml.stage2 import C, COLS, LEADS


class RainTests(unittest.TestCase):
    def test_features_line_up_with_runs_leads_and_places(self):
        A = np.full((2, len(LEADS), 3, len(COLS)), np.nan, dtype=np.float32)
        A[..., C["gfs_p6"]] = 0.0
        A[0, 1, 2, C["gfs_p6"]] = 4.0     # run 0, lead 12, place 2
        A[0, 1, 2, C["nbm_p6"]] = 1.0
        A[0, 1, 2, C["nbm_pop6"]] = 70
        X = rain.features(A, [490000, 490072], [30.0, 35.0, 40.0], [-90.0, -95.0, -100.0])
        self.assertEqual(X.shape, (2 * len(LEADS) * 3, len(rain.FEATURES)))
        row = X[1 * 3 + 2]
        self.assertEqual(row[rain.F["lead"]], 12)
        self.assertEqual(row[rain.F["lat"]], 40.0)
        self.assertAlmostEqual(float(row[rain.F["gfs_p6"]]), 2.0)   # square root of 4 mm
        self.assertEqual(row[rain.F["n_wet"]], 2)
        self.assertEqual(row[rain.F["n_src"]], 2)
        self.assertEqual(row[rain.F["nbm_pop6"]], 70)
        self.assertAlmostEqual(float(X[0 * 3 + 2][rain.F["gfs_after"]]), 2.0)   # lead 6 sees lead 12 coming
        self.assertAlmostEqual(float(X[2 * 3 + 2][rain.F["gfs_before"]]), 2.0)  # lead 18 sees it behind

    def test_pass_needs_the_chance_to_beat_nbm_at_every_lead(self):
        def rep(mix, nbm):
            return {"byLead": {"day 1": {"n": 9000, "chance": {"mix": mix, "nbm": nbm}, "amountIn": {"mix": 0.08, "nbm": 0.09, "n": 900}},
                               "day 2": {"n": 9000, "chance": {"mix": 0.05, "nbm": 0.07}, "amountIn": {"mix": 0.08, "nbm": 0.09, "n": 900}}}}
        self.assertEqual(rain.passes(rep(0.050, 0.057)), {"chance": True, "amount": True})
        self.assertEqual(rain.passes(rep(0.0569, 0.057)), {"chance": False, "amount": True})

    def test_brier_and_reliability(self):
        p = np.array([0.2] * 1000)
        wet = np.array([1.0] * 200 + [0.0] * 800)
        self.assertAlmostEqual(rain.brier(p, wet), 0.16)
        self.assertEqual(rain.reliability(p, wet)[0]["happened"], 20.0)

    def test_calibration_pulls_overconfident_chances_down(self):
        rng = np.random.default_rng(1)
        said = rng.random(40000)
        wet = (rng.random(40000) < said * 0.9).astype(float)   # it rains a bit less often than said
        cal = rain.calibration(said, wet)
        self.assertTrue(all(b >= a for a, b in zip(cal["happened"], cal["happened"][1:])))
        self.assertAlmostEqual(float(rain.calibrated(np.array([0.6]), cal)[0]), 0.54, delta=0.03)
        self.assertEqual(float(rain.calibrated(np.array([0.6]), None)[0]), 0.6)


if __name__ == "__main__":
    unittest.main()
