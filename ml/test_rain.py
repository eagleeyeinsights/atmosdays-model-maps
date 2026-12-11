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
    hrrr = np.zeros((ny, nx)); hrrr[:, ::4] = 1.2  # HRRR: narrow lines, half again our amount on average (inside the 0.55 floor)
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


def test_delivered_matches_the_maps_rules():
    import numpy as np
    from ml import rain
    c = np.array([0.10, 0.5, 0.9, 0.9])
    raw = np.array([5.0, 5.0, 5.0, 200.0])          # mm, as the trees give them
    pop, amt = rain.delivered(c, raw, None, None, np.array([6, 6, 6, 6]))
    assert list(pop) == [10, 50, 90, 90]
    assert amt[0] == 0                                # under 15%: nothing, as on the maps
    assert amt[1] == round(5 / 25.4, 2)               # hundredths, as the spot file keeps
    assert amt[3] == rain.CAP_IN                      # 7.9 in tops out at the file's 2.54


def test_newest_weeks_totals_need_every_piece():
    import numpy as np
    from ml import rain
    from ml.data import LEADS
    n = len(LEADS)
    init = np.repeat([1000, 1000, 1072], n)
    place = np.repeat([0, 1, 0], n)
    lead = np.tile(np.array(LEADS), 3)
    fell = np.full(3 * n, 0.1)
    ours = np.full(3 * n, 0.09)
    keep = ~((place == 1) & (lead == 30))             # place 1 misses one piece: its week is not added up
    t = rain.totals(ours[keep], fell[keep], fell[keep] * 0.7, init[keep], lead[keep], place[keep])
    assert t["week"]["places"] == 2 and abs(t["week"]["oursVsFell"] - 0.9) < 1e-6
    assert t["day1"]["places"] == 3                   # its first day is whole
    assert abs(t["week"]["fellIn"] - 0.1 * n) < 1e-6


def test_newest_weeks_gate_needs_chance_amount_and_week_totals():
    from ml import rain
    def rep(wk, rm=0.08):
        return {"byLead": {"day 1": {"n": 5000, "chance": {"mix": 0.05, "nbm": 0.06}, "amountRmseIn": {"mix": rm, "nbm": 0.09}}},
                "totals": {"week": {"oursVsFell": wk}}}
    assert rain.later_passes(rep(0.92)) == {"chance": True, "amount": True}
    assert rain.later_passes(rep(0.85))["amount"] is False      # week totals 15% low: no amounts on the site
    assert rain.later_passes(rep(1.0, rm=0.1))["amount"] is False


def test_running_totals_stop_at_a_missing_piece_and_snow_is_noaas_only():
    import numpy as np
    from types import SimpleNamespace
    from ml import rain, rain_grid
    from ml.stage2 import C, COLS, LEADS
    pa = SimpleNamespace(lats=np.array([35.0, 35.1]), lons=np.array([-97.0, -96.9, -96.8]))
    n = 6
    A = np.full((1, len(LEADS), n, len(COLS)), np.nan, dtype=np.float32)
    for s in ("gfs", "nbm", "aifs"):
        A[0, :, :, C[f"{s}_p6"]] = 2.54
    A[0, 2, 0, C["gfs_p6"]] = np.nan                  # cell 0 has only 2 forecasts at 18 hours: no total from then on
    snow = {6: {"asnow": np.full(n, 0.0254)}, 18: {"asnow": np.full(n, 0.0254), "p_snow": np.full(n, 90.0), "slr": np.full(n, 10.0)}}

    class Trees:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)
    rain_grid._runs.clear()
    old = rain_grid.load_model, rain_grid.gather, rain_grid.smooth
    rain_grid.load_model = lambda: (rain.FEATURES, Trees(0.5), Trees(np.sqrt(2.54)), {}, None, None)
    rain_grid.gather = lambda run, pa, log=print: (A, snow)
    rain_grid.smooth = lambda v, ny, nx: v.reshape(ny, nx)
    try:
        out = rain_grid._whole_run("2026121000", pa, log=lambda *a: None)
    finally:
        rain_grid.load_model, rain_grid.gather, rain_grid.smooth = old
    assert abs(out[12]["total"][0, 0] - 0.2) < 1e-6
    assert np.isnan(out[18]["total"][0, 0]) and np.isnan(out[168]["total"][0, 0])
    assert abs(out[168]["total"][1, 2] - 0.1 * len(LEADS)) < 1e-6
    assert abs(out[6]["snow"][0, 0] - 1.0) < 1e-3     # NOAA's snowfall (1 inch), as given
    assert "snow" not in out[12]                      # NOAA has none at 12 hours: no stand-in
    assert np.isnan(out[18]["snow_total"][0, 0])      # and no running total past the gap


def test_live_rain_scoreboard_scores_saved_runs_against_what_fell():
    import numpy as np
    from ml import rainlive
    from ml.data import LEADS
    n = 50
    R = np.zeros((len(LEADS), n, 4), np.float32)
    R[..., 0], R[..., 1], R[..., 2], R[..., 3] = 60, 0.1, 50, 0.05
    i0 = 490000
    truth = {i0 + h: np.full(n, 2.54, np.float32) for h in LEADS}   # 0.1 inch fell every 6 hours
    run = __import__("datetime").datetime.fromtimestamp(i0 * 3600, __import__("datetime").timezone.utc).strftime("%Y%m%d%H")
    rep = rainlive.scoreboard([run], [R], truth, 10)
    assert rep["rows"] == n * len(LEADS)
    assert abs(rep["totals"]["week"]["oursVsFell"] - 1.0) < 1e-3 and abs(rep["totals"]["week"]["nbmVsFell"] - 0.5) < 1e-3
    assert rainlive.scoreboard([run], [R], {}, 10) is None              # nothing measured yet
    assert rainlive.run_to_save(__import__("datetime").date(2026, 12, 11)) == "2026121012"


def test_missing_hrrr_hour_uses_the_run_six_hours_earlier():
    import numpy as np
    from ml import storm_grid
    asked = []

    def fake(run, h, ar):
        asked.append((run, h))
        if run == "2026120512" and h == 5:
            raise OSError("404")
        return {"rate": np.full((2, 2), float(h), np.float32), "ptype": None, "ltng": None}
    old, storm_grid._hrrr_hour = storm_grid._hrrr_hour, fake
    try:
        said = []
        g = storm_grid.hrrr_hour("2026120512", 5, None, log=lambda *a, **k: said.append(a))
        assert g["from"] == "2026120506" and g["rate"][0, 0] == 11      # the 06Z run's hour 11 is the same clock hour
        assert asked[-1] == ("2026120506", 11) and said                  # and the stand-in is logged
        assert storm_grid.hrrr_hour("2026120512", 4, None)["from"] == "2026120512"
        try:                                                              # hour 43 and later: the earlier run doesn't reach
            storm_grid._hrrr_hour = lambda run, h, ar: (_ for _ in ()).throw(OSError("404"))
            storm_grid.hrrr_hour("2026120512", 44, None)
            raise AssertionError("should have failed")
        except OSError:
            pass
    finally:
        storm_grid._hrrr_hour = old
    assert storm_grid.earlier_run("2026120100") == "2026113018"


def test_hrrr_six_hours_from_the_earlier_run():
    import numpy as np
    from ml import rain_grid

    def fake(run, h, pa):
        assert run == "2026120506"
        return {"tp": np.array([float(h)]), "tcc": np.array([50.0])}
    old, rain_grid.hrrr_hour = rain_grid.hrrr_hour, fake
    try:
        g = rain_grid.hrrr_standin("2026120512", 12, None)
        assert g["p6"][0] == 6 and g["tcc"][0] == 50     # hours 12 to 18 of the earlier run
        try:
            rain_grid.hrrr_standin("2026120512", 48, None)
            raise AssertionError("should have failed")
        except LookupError:
            pass
    finally:
        rain_grid.hrrr_hour = old


def test_extra_rain_is_drawn_only_where_likely_and_the_rest_is_striped():
    import numpy as np
    from ml import mix_grid, rain_grid, storm_grid
    pop = np.array([[80.0, 80.0, 30.0, 80.0]])
    extra = np.array([[0.10, 0.02, 0.10, np.nan]])
    sure = rain_grid.sure_extra(pop, extra)
    assert sure[0, 0] == 0.10 and sure[0, 1] == 0 and sure[0, 2] == 0 and np.isnan(sure[0, 3])
    # HRRR's cut stops at 0.55: a storm where we expect little keeps over half its rain
    ny, nx = 60, 80
    hrrr = np.zeros((ny, nx)); hrrr[:, ::4] = 1.6
    scale, _ = rain_grid.detail(np.full((ny, nx), 0.01), hrrr, ny, nx)
    assert abs(scale[30, 40] - rain_grid.DETAIL_FLOOR) < 1e-6 and rain_grid.DETAIL_FLOOR == 0.55
    # the 6-hour map adds the sure part only; "possible" marks every spot with extra rain
    rain = {6: {"scale": np.ones((1, 4)), "extra": extra, "sure": sure}}
    for h in range(1, 7):
        storm_grid._once("s", ("hour", h), lambda: {"rate": np.zeros((1, 4), np.float32), "ptype": None, "ltng": None})
    px = lambda g, ar: g  # noqa: E731
    six = storm_grid.six("s", 6, rain, None, px)
    assert abs(six[0, 0] - 0.10) < 1e-6 and six[0, 1] == 0 and six[0, 2] == 0
    maybe = storm_grid.possible("s", 6, rain, None, px)
    assert maybe.tolist() == [[True, True, True, False]]
    # stripes go only on masked pixels and leave the others alone
    rgba = np.zeros((14, 14, 4), np.uint8)
    mask = np.zeros((14, 14), bool); mask[:, :7] = True
    out = mix_grid.striped(rgba, mask)
    assert out[:, 7:].sum() == 0 and 0 < (out[:, :7, 3] > 0).mean() < 0.5
    assert mix_grid.striped(rgba, np.zeros((14, 14), bool)) is rgba


def test_storm_nearby_chance_reads_how_many_runs_agree():
    import numpy as np
    from ml import storm_grid
    shape = (120, 120)
    storm = np.zeros(shape, np.float32); storm[60, 60] = 0.5
    dry = np.zeros(shape, np.float32)
    weak = np.zeros(shape, np.float32); weak[60, 60] = 0.05        # under 0.1 inch an hour: not a storm
    all4 = storm_grid.near_chance([storm] * 4)
    one = storm_grid.near_chance([storm, dry, dry, dry])
    none = storm_grid.near_chance([dry, weak, dry, dry])
    assert 60 <= all4[60, 60] <= 68 and 15 <= one[60, 60] <= 22    # four runs agreeing: about 2 in 3; one of four: about 1 in 5
    assert none.max() <= 2 and all4[60, 100] <= 2                  # nothing nearby: next to nothing
    assert all4[60, 64] > 50 and all4[60, 60 + 20] < 10            # 4 pixels off is still "nearby", 20 is not
    blank = storm.copy(); blank[:, :10] = np.nan                   # outside HRRR stays blank
    assert np.isnan(storm_grid.near_chance([blank, dry, dry])[5, 5])
    w = storm_grid.within(storm > 0)
    assert w[60, 72] and not w[60, 73] and not storm_grid.within(dry > 0).any()
    # past hour 36 fewer than three runs reach the hour: no map
    assert storm_grid.NEAR_LAST == 36 and storm_grid.nearby("n", 37, {}, None, None) is None
    asked = []
    old = storm_grid._hrrr_hour

    def fake(run, h, ar, rain_only=False):
        asked.append((run, h))
        if run == "2026120500":
            raise OSError("404")
        return {"rate": storm}
    storm_grid._hrrr_hour = fake
    try:
        storm_grid._once("2026120512", ("hour", 30), lambda: {"rate": storm})
        got = storm_grid.nearby("2026120512", 30, {}, None, None, log=lambda *a, **k: None)
    finally:
        storm_grid._hrrr_hour = old
    assert sorted(asked) == [("2026120418", 48), ("2026120500", 42), ("2026120506", 36)]
    assert 40 <= got[60, 60] <= 68                                 # three runs agreed, one was missing
