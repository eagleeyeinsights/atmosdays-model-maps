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


def test_detail_keeps_our_amount_and_hrrr_shape():
    import numpy as np
    from ml import rain_grid
    ny, nx = 60, 80
    ours = np.full((ny, nx), 0.2)                 # smooth: 0.2 inch everywhere
    hrrr = np.zeros((ny, nx)); hrrr[:, ::4] = 1.6  # HRRR: narrow lines, twice our amount on average
    scale, extra = rain_grid.detail(ours, hrrr, ny, nx)
    mid = (slice(20, 40), slice(20, 60))
    new = hrrr * scale + extra
    assert abs(new[mid].mean() - 0.2) < 0.02       # our amount over the area
    assert new[mid].max() > 0.6 and new[mid].min() < 0.05  # HRRR's lines survive
    # HRRR dry where we expect rain: the amount is kept, without detail
    scale, extra = rain_grid.detail(ours, np.zeros((ny, nx)), ny, nx)
    assert abs(extra[mid].mean() - 0.2) < 0.02
    # No HRRR data: no scale
    scale, _ = rain_grid.detail(ours, np.full((ny, nx), np.nan), ny, nx)
    assert np.isnan(scale).all()


def test_storm_blocks_and_codes():
    import numpy as np
    from ml import mix_grid, storm_grid
    assert [storm_grid.block(h) for h in (1, 6, 7, 12, 48)] == [6, 6, 12, 12, 48]
    assert mix_grid.RUN_HOURS[:3] == [1, 2, 3] and mix_grid.RUN_HOURS[-1] == 168 and 49 not in mix_grid.RUN_HOURS
    rate = np.zeros((4, 4), np.float32); rate[0, 0] = 0.2; rate[1, 1] = 0.005; rate[2, 2] = 0.3
    ptype = np.full((4, 4), np.nan); ptype[0, 0] = 1; ptype[1, 1] = 2; ptype[2, 2] = 2
    lt = np.zeros((4, 4)); lt[0, 0] = 0.5
    for h in range(1, 7):
        storm_grid._once("t", ("hour", h), lambda: {"rate": rate, "ptype": ptype, "ltng": lt if h == 3 else None})
    rows, cols = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    storm_grid.near = lambda m, px=3: m
    c = storm_grid.spot_codes("t", 6, {}, None, None, rows, cols)
    assert c[0, 0] == 9 and c[1, 1] == 0 and c[2, 2] == 2 and c[3, 3] == 0
    data = mix_grid.points_bytes({6: {"wx": np.full((mix_grid.GRID["ny"], mix_grid.GRID["nx"]), 9.0)}})
    assert mix_grid.read_point(data, 35.0, -97.0)["wx"][0] == 9


def test_expected_amount_adds_up():
    import numpy as np
    from ml import rain
    rng = np.random.default_rng(1)
    said = rng.gamma(0.6, 2.0, 80000)
    lead = rng.choice([6, 30, 60, 100, 150], 80000)
    low = np.where(lead > 72, 3.0, 1.5)                  # the trees run lower the further out they look
    fell = said * low * rng.gamma(2.0, 0.5, 80000)
    cal = rain.amount_calibration_by_lead(said, fell, lead)
    assert len(cal["lines"]) == len(cal["leads"]) == 5
    after = rain.expected_amount(said, cal, lead)
    for h in (6, 150):
        k = lead == h
        assert abs(after[k].mean() / fell[k].mean() - 1) < 0.05
    assert all(np.all(np.diff(ln["happened"]) >= 0) for ln in cal["lines"])
    assert rain.expected_amount(np.array([1000.0]), cal, 6)[0] > 1000  # past the last point the last ratio carries on
    assert rain.expected_amount(np.array([1.0]), cal, 240)[0] == rain.expected_amount(np.array([1.0]), cal, 168)[0]
    one = rain.amount_calibration(said, fell)             # a model saved with a single line still reads
    assert abs(rain.expected_amount(said, one).mean() / fell.mean() - 1) < 0.05
    assert rain.expected_amount(said, None) is said
    t = rain.amount_totals(said, fell, fell, rng.integers(0, 5000, 80000), lead)
    assert abs(t["after"] / t["fellIn"] - 1) < 0.05 and set(t["byLead"]) == {b[2] for b in rain.LEAD_BUCKETS}
