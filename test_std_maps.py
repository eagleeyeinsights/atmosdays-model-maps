"""Checks for the standard map set: python -m unittest test_std_maps.py"""
import datetime as dt
import os
import sys
import unittest

import numpy as np

import render_models as rm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "clim"))
import build_clim  # noqa: E402


class StdMaps(unittest.TestCase):
    def test_feels_like_matches_nws_tables(self):
        t = np.array([0.0, 30, 90, 100, 80, 60])
        wind = np.array([15.0, 20, 5, 5, 5, 10])
        rh = np.array([50.0, 50, 60, 40, 40, 50])
        # NWS wind chill chart (0°F/15 mph -19, 30°F/20 mph 17) and heat index chart (90°F/60% 100, 100°F/40% 109).
        self.assertEqual(np.round(rm.feels_like(t, wind, rh)).tolist(), [-19, 17, 100, 109, 80, 60])

    def test_climatology_terms_match_the_builder(self):
        for when in (dt.datetime(2026, 1, 1, 0), dt.datetime(2026, 7, 15, 18)):
            np.testing.assert_allclose(rm.clim_terms(when), build_clim.terms(when))

    def test_climatology_is_sane(self):
        ar = rm.area("conus")
        for hour in (0, 6, 12, 18):
            z, t = rm.clim_at(ar, dt.datetime(2026, 1, 15, hour))
            self.assertTrue(500 < np.nanmin(z) and np.nanmax(z) < 595, (hour, np.nanmin(z), np.nanmax(z)))
            self.assertTrue(-40 < np.nanmin(t) and np.nanmax(t) < 30)

    def test_every_map_has_a_name_legend_and_section(self):
        for model in rm.MODELS:
            for k in rm.MODELS[model]["maps"]:
                self.assertIn(k, rm.FIELD_NAMES, k)
                self.assertIn(k, rm.FIELD_GROUPS, k)
                self.assertIn(rm.FIELD_LEGEND.get(k, k), rm.LEGENDS, k)


    def test_accumulations_require_complete_windows(self):
        steps = {h: np.array([h / 100.]) for h in (3, 6, 12, 15, 18)}
        got, hours = {}, {}
        rm.interval_rain(3, steps, ["rain3", "precip", "rain9", "rain12", "qpf"],
                         lambda h, pics: got.update({(h, k): float(v[0]) for k, v in pics.items()}), hours)
        self.assertEqual(hours["qpf"], [3, 6])
        self.assertAlmostEqual(got[6, "qpf"], 0.09)
        self.assertEqual(hours["precip"], [6, 15, 18])
        self.assertEqual(hours["rain9"], [18])
        self.assertAlmostEqual(got[18, "rain9"], 0.45)
        self.assertNotIn("rain12", hours)

    def test_no_resets_and_no_partial_five_day_total(self):
        got, hours = {}, {}
        rm.interval_rain(6, {h: np.array([0.1]) for h in range(6, 127, 6)}, ["rain120", "qpf"],
                         lambda h, pics: got.update({(h, k): float(v[0]) for k, v in pics.items()}), hours)
        self.assertEqual(hours["rain120"], [120, 126])
        self.assertAlmostEqual(got[126, "rain120"], 2.)
        self.assertAlmostEqual(got[126, "qpf"], 2.1)

    def test_source_selection(self):
        want = rm.standard_want(12)
        self.assertTrue(want["z500"]("HGT", "500 mb", "12 hour fcst", "wt ens mean"))
        self.assertFalse(want["z500"]("HGT", "500 mb", "11 hour fcst", ""))
        self.assertFalse(want["t2"]("TMP", "2 m above ground", "12 hour fcst", "ens std dev"))
        self.assertTrue(rm.step_match(12, 3)("APCP", "surface", "9-12 hour acc fcst", ""))
        self.assertFalse(rm.step_match(12, 3)("APCP", "surface", "0-12 hour acc fcst", ""))
        self.assertIsNone(rm.ec_tp("2026121600", 147))

    def test_model_units_and_missing_inputs(self):
        values = dict(t2=273.15, rh2=100, z500=5420., t850=273.15, msl=101250., u10=10., v10=0.,
                      tp_step=25.4, pwat=12.7)
        f = rm.standard_units({k: np.array([v]) for k, v in values.items()})
        for k, expected in dict(t2=32, d2=32, z500=542, t850=0, msl=1012.5, step_inches=1, pwat=0.5).items():
            self.assertAlmostEqual(f[k][0], expected)
        self.assertAlmostEqual(f["b10"][0][0], 10 * rm.KT)
        self.assertNotIn("b500", f)
        self.assertEqual(rm.std_maps(None, {"t500": 2, "z500": 550}, None, {"t500"}), {})

    def test_eps_requires_all_perturbations_for_each_level(self):
        rows = [dict(param="gh", levelist=str(p), type="pf", number=str(m), _offset=m, _length=1)
                for p in (500, 700) for m in range(1, 51)]
        groups = rm.eps_index(rows[:-1] + [rows[0], dict(rows[-1], type="cf")], {"z500", "z700"})
        self.assertEqual(list(groups), ["z500"])
        self.assertEqual(len(groups["z500"]), 50)
        self.assertIsNone(rm.eps_tp("2026121600", 147))
        with self.assertRaises(ValueError):
            rm.eps_mean("unused", {1: (0, 1)})

    def test_eps_means_and_freeze_probability(self):
        from unittest.mock import patch
        class Sample:
            def __init__(self, value):
                self.values = np.array([value], dtype=float)
            def sample(self, ar):
                return self.values
        spans = {m: (m, m) for m in range(1, 51)}
        values = {m: 270 if m <= 10 else 280 for m in spans}
        with patch.object(rm, "ranges_get", return_value=values), patch.object(rm, "decode", side_effect=Sample):
            mean, frozen = rm.eps_mean("unused", spans, freeze=True)
        self.assertEqual(float(mean[0]), 278)
        self.assertEqual(float(frozen[0]), 20)

    def test_menu_coverage(self):
        for model in ("rap", "woofnam", "gfs", "ecmwf", "aigfs", "aifs", "aigefs", "gefs", "icon", "eps"):
            self.assertTrue(set(rm.UPPER) <= set(rm.MODELS[model]["maps"]), model)
        for model in ("hrrr", "hrrr18", "rrfs"):
            self.assertIn("jet300", rm.MODELS[model]["maps"])
            self.assertNotIn("h300", rm.MODELS[model]["maps"])
        self.assertEqual(rm.FIELD_NAMES["jet300"], rm.FIELD_NAMES["h300"])
        self.assertNotIn("rain120", rm.MODELS["rap"]["maps"])
        self.assertNotIn("rain3", rm.MODELS["gefs"]["maps"])

    def test_rain_windows_subtract_run_totals(self):
        ar = rm.area("conus")
        shape = (ar.height, ar.width)
        totals = {0: np.zeros(shape, np.float32), 3: np.full(shape, 0.2, np.float32), 6: np.full(shape, 0.5, np.float32)}
        got = {}
        spec = {"area": "conus", "maps": ["rain3", "precip"], "workers": 1}
        orig = rm.picture
        rm.picture = lambda ar_, fill_, *a, **k: fill_[..., 3].max().tobytes() if fill_ is not None else b""
        try:
            rm.rain_windows(spec, "2026121600", [0, 3, 6], ["rain3", "precip"], totals, {}, {}, __import__("threading").Lock(),
                            lambda h, pics: got.update({(h, k): v for k, v in pics.items()}))
        finally:
            rm.picture = orig
        self.assertEqual(sorted(got), [(3, "rain3"), (6, "precip"), (6, "rain3")])


if __name__ == "__main__":
    unittest.main()
