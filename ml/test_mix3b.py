import datetime as dt
import unittest

import numpy as np

from ml import mix3b as M
from ml.data import LEADS
from ml.stage2 import C, COLS

UTC = dt.timezone.utc


def hours(*d):
    return int(dt.datetime(*d, tzinfo=UTC).timestamp() // 3600)


def history(R=70, P=10, seed=1):
    """A small made-up history: every third day to 1 December 2026; each model has its own steady bias at each place."""
    rng = np.random.default_rng(seed)
    init = np.array([hours(2026, 12, 1) - 72 * k for k in range(R)][::-1], dtype=np.int64)
    truth = 50 + 15 * rng.standard_normal((R, 1, P)) + 5 * rng.standard_normal((R, len(LEADS), P))
    A = np.full((R, len(LEADS), P, len(COLS)), np.nan, dtype=np.float32)
    off = {s: 3 * rng.standard_normal(P) for s in M.SRCS}
    for s in M.SRCS:
        for v in ("t", "td", "ws", "gust", "tcc", "mslp", "p6"):
            A[..., C[f"{s}_{v}"]] = truth + off[s][None, None, :] + rng.standard_normal(truth.shape)
    A[..., C["nbm_pop6"]] = 20
    A[:, 8:, :, [C[f"hrrr_{v}"] for v in ("t", "td", "ws", "gust", "tcc", "mslp", "p6")]] = np.nan
    obs = np.repeat(truth[..., None], 3, -1).astype(np.float32)
    ai = {v: A[..., C[f"gfs_{v}"]] - off["gfs"][None, None, :] * 0.5 for v in M.VARS}
    H = {"A": A, "init": init, "obs": obs, "urma": obs + 0.3, "zs": np.zeros(P), "in_mix": np.ones(R, dtype=bool), "complete": np.ones(R, dtype=bool)}
    H["complete"][-1] = False
    return H, ai, np.linspace(30, 45, P), np.linspace(-120, -75, P)


class Mix3bTests(unittest.TestCase):
    def test_the_recipe_has_no_map_position_or_date(self):
        self.assertEqual(len(M.FEATURES), 117)
        self.assertFalse({"lat", "lon", "doy_sin", "doy_cos"} & set(M.FEATURES))
        self.assertEqual(len(set(M.FEATURES)), len(M.FEATURES))

    def test_inputs_average_the_three_and_know_the_weather(self):
        H, ai, lats, lons = history(R=3, P=4)
        f = M.inputs(H["A"], H["init"], lons, ai)
        want = (ai["t"] + H["A"][..., C["aifs_t"]] + H["A"][..., C["nbm_t"]]) / 3
        self.assertTrue(np.allclose(f["base_t"], want, atol=1e-4))
        self.assertTrue((f["n_src"] == 3).all())
        self.assertTrue(np.isnan(f["dT24"][:, :4]).all() and np.isfinite(f["dT24"][:, 4:]).all())
        self.assertTrue(np.allclose(f["dT24"][:, 4], f["base_t"][:, 4] - f["base_t"][:, 0], atol=1e-4))
        self.assertEqual(set(M.PLAIN + M.WX) - set(f), set())
        part = M.inputs(H["A"][:, :8], H["init"], lons, {v: ai[v][:, :8] for v in M.VARS}, leads=M.REC_LEADS)
        self.assertNotIn("dT24", part)                        # the record job reads 48 hours: no 24-hour changes
        self.assertTrue(np.allclose(part["base_t"], f["base_t"][:, :8]))
        with self.assertRaises(ValueError):
            M.inputs(H["A"][:, :8], H["init"], lons, None)

    def test_independent_raw_component(self):
        H, ai, lats, lons = history(R=20, P=4)
        raw = M.Tables(H, None, lats, lons)
        self.assertEqual(len(M.RAW_FEATURES), 102)
        self.assertFalse(any("ai" in k.split("_") for k in M.RAW_FEATURES))
        for v in M.VARS:
            want = sum(H["A"][..., C[f"{k}_{v}"]] for k in ("gfs", "aifs", "nbm")) / 3
            np.testing.assert_allclose(raw.X[:, raw.col["base_" + v]], want.ravel(), atol=1e-4)
        np.testing.assert_allclose(M.combine(np.array([5, 6, 7]), np.array([10, 11, 12])), [7, 8, 9])

    def test_a_voice_taken_away(self):
        H, ai, lats, lons = history(R=2, P=3)
        A2, ai2 = M.without(H["A"], ai, "ai")
        self.assertTrue(np.isnan(A2[..., C["gfs_t"]]).all() and np.isnan(ai2["t"]).all())      # the correction goes with its GFS
        self.assertTrue(np.isfinite(H["A"][..., C["gfs_t"]]).all() and np.isfinite(ai["t"]).all())  # the originals are untouched
        f = M.inputs(A2, H["init"], lons, ai2)
        self.assertTrue((f["n_src"] == 2).all())
        A3, _ = M.without(H["A"], ai, "nbm")
        self.assertTrue(np.isnan(A3[..., C["nbm_pop6"]]).all() and np.isfinite(A3[..., C["aifs_t"]]).all())

    def test_the_record_is_the_runs_3_to_30_days_back(self):
        H, ai, lats, lons = history(R=20, P=3)
        init = H["init"]
        self.assertEqual(list(M.window(init, init[-1])), list(range(9, 19)))
        self.assertEqual(len(M.window(init, init[-1] + 24)), 0)      # a run a day off the history's rhythm has no record there
        H["A"][..., C["aifs_t"]] = H["urma"][..., 0] + 2             # AIFS always 2 too warm against the analysis
        f = M.inputs(H["A"], init, lons, ai)
        W = M.diary_record(M.run_stats(f, H["urma"]), init)
        bias, miss, n = M.record_values(W)
        a = M.REC_SRCS.index("aifs")
        self.assertTrue(np.allclose(bias[-1, :, a, 0], 2, atol=1e-3) and np.allclose(miss[-1, :, a, 0], 2, atol=1e-3))
        self.assertTrue((n[-1] == 80).all() and (n[0] == 0).all())
        r = M.record_inputs((bias, miss, n), f["solar_hour"])
        self.assertEqual(set(r), set(M.REC))
        self.assertTrue(np.allclose(r["rb_aifs_t"][-1], 2, atol=1e-3) and np.isnan(r["rb_aifs_t"][0]).all())
        nat = M.record_inputs(M.record_values(W.sum(1)), f["solar_hour"], prefix="nat_")
        self.assertEqual(set(nat), set(M.NAT))
        self.assertTrue(np.allclose(nat["nat_rm_aifs_t"][-1], 2, atol=1e-3))

    def test_the_test_windows_are_the_newest_five_two_month_blocks(self):
        w = M.test_windows([hours(2026, 11, 28), hours(2026, 12, 1)], [True, False])
        self.assertEqual([x[2] for x in w], ["2026-03", "2026-05", "2026-07", "2026-09", "2026-11"])
        self.assertEqual((w[0][0], w[-1][1]), (hours(2026, 3, 1), hours(2027, 1, 1)))
        w = M.test_windows([hours(2027, 1, 3)], [True])
        self.assertEqual([x[2] for x in w], ["2026-05", "2026-07", "2026-09", "2026-11", "2027-01"])

    def test_the_gates(self):
        g = lambda gain, lo, hi: {"gain": gain, "lo": lo, "hi": hi}  # noqa: E731
        rep = {"newPlaces": g(4.5, 4.2, 4.8), "knownAirports": g(0.7, 0.4, 1.0), "byLead": {label: g(3, 2, 4) for _, _, label in M.LEAD_GROUPS},
               "sinceModelChange": {"since": g(4.5, 4, 5)}, "newest": {"newPlaces": g(3.5, 2.9, 4.2)},
               "without": {k: {"newPlaces": g(1, -0.2, 2)} for k, _ in M.COPIES}, "siteTuning": {"newPlaces": g(2.4, 2.2, 2.7)}}
        self.assertTrue(all(M.gates(rep).values()))
        self.assertEqual(M.passes({"t_f": {"gates": M.gates(rep)}, "td_f": {"gates": M.gates(rep)}, "ws_mph": {"gates": M.gates(rep)}}),
                         {"t_f": True, "td_f": True, "ws_mph": True})
        self.assertFalse(M.gates({**rep, "newPlaces": g(1.996, 1, 3)})["size"])
        self.assertFalse(M.gates({**rep, "sinceModelChange": {}})["sinceModelChange"])
        self.assertFalse(M.gates({**rep, "byLead": {"day 1": g(8, 7, 9)}})["everyLead"])
        self.assertFalse(M.gates({**rep, "newPlaces": g(0.8, 0.6, 1.0)})["size"])             # ahead, but by less than 2%
        self.assertFalse(M.gates({**rep, "newPlaces": g(2.5, -0.1, 5)})["size"])              # 2%, but it could be nothing
        self.assertFalse(M.gates({**rep, "knownAirports": g(-0.5, -0.8, -0.1)})["knownAirports"])
        self.assertTrue(M.gates({**rep, "knownAirports": g(-0.2, -0.6, 0.2)})["knownAirports"])  # cannot be told from a tie
        self.assertFalse(M.gates({**rep, "byLead": {"day 1": g(8, 7, 9), "days 6-7": g(-1, -2, -0.5)}})["everyLead"])
        self.assertFalse(M.gates({**rep, "newest": {"newPlaces": g(-0.1, -1, 1)}})["newestSixWeeks"])
        bad = dict(rep["without"], nbm={"newPlaces": g(-2, -3, -1)})
        self.assertFalse(M.gates({**rep, "without": bad})["modelMissing"])
        tuned_worse = M.gates({**rep, "siteTuning": {"newPlaces": g(-1, -2, -0.5)}})
        self.assertFalse(tuned_worse["siteTuning"])
        self.assertTrue(M.passes({"t_f": {"gates": tuned_worse}})["t_f"])   # that gate switches the site's tuning, not the field
        self.assertFalse(M.passes({})["t_f"])

    def test_the_sites_tuning_follows_its_rule(self):
        R, P = 14, 2
        init = np.array([hours(2026, 10, 1) + 72 * k for k in range(R)], dtype=np.int64)
        obs = np.full((R, len(LEADS), P), 60.0)
        pred = obs - np.array([3.0, 0.0])[None, None, :]              # place 0 always 3 °F too cold
        tuned = M.site_tuning(pred, obs, init)
        self.assertTrue((tuned[0] == pred[0]).all())                   # no checks yet: untouched
        days = 30                                                      # after a month every day has checks
        self.assertTrue(np.allclose(tuned[-1, :, 0], np.rint(57 + round(3 * days / (days + 14), 1))))
        self.assertTrue((tuned[-1, :, 1] == 60).all())
        far = M.site_tuning(obs - 20, obs, init)
        self.assertTrue((far[-1] == 44).all())                         # never more than 4 °F

    def test_forward_in_time_and_never_a_new_place(self):
        H, ai, lats, lons = history()
        T = M.Tables(H, ai, lats, lons)
        self.assertEqual(T.X.shape, (70 * 28 * 10, len(set(M.STAGE1 + M.FEATURES))))
        seen = []
        real_fit = M.fit

        def spy(T_, arm, runs, places, copies, log=print, rounds=M.ROUNDS):
            seen.append((arm, H["init"][np.asarray(runs)].max(), np.asarray(places).copy()))
            return real_fit(T_, arm, runs, places, copies, log, rounds)
        M.fit = spy
        try:
            ft = M.forward_test(T, log=lambda m: None, rounds=3)
        finally:
            M.fit = real_fit
        wins = M.test_windows(H["init"], H["complete"])
        self.assertEqual([w["label"] for w in ft["windows"]], [w[2] for w in wins][-len(ft["windows"]):])
        self.assertEqual([x[0] for x in seen], ["stage1", "b3", "raw"] * (len(ft["windows"]) + 1))
        for (arm, newest_seen, places), (a, _, _) in zip(seen, [w for w in wins[-len(ft["windows"]):] for _ in range(3)]):
            self.assertLessEqual(newest_seen, a - 8 * 24)              # only runs started 8 days before the window
            self.assertFalse(places[0] or places[5])                   # airports 0 and 5 are the new places
            self.assertTrue(places[1:5].all())
        scored = np.isfinite(ft["pred"]["b3"][:, 0])
        self.assertTrue((H["init"][T.run[scored]] >= wins[-len(ft["windows"])][0]).all())
        self.assertEqual(set(ft["without"]["b3"]), {k for k, _ in M.COPIES})
        self.assertEqual(set(ft["without"]["stage1"]), set(M.STAGE1_COPIES))
        self.assertEqual(ft["newest"]["window"]["to"], "2026-11-28")   # the incomplete last run is not the end of it
        rep = M.score(T, ft)
        self.assertEqual(set(rep), {"t_f", "td_f", "ws_mph"})
        t = rep["t_f"]
        self.assertEqual(t["to"], "2026-11-28")                        # the incomplete run is not scored
        self.assertEqual(set(t["byLead"]), {lab for _, _, lab in M.LEAD_GROUPS})
        self.assertIn("siteTuning", t)
        self.assertNotIn("siteTuning", rep["td_f"])
        self.assertEqual(set(t["gates"]), {"size", "everyLead", "knownAirports", "sinceModelChange", "newestSixWeeks", "modelMissing", "recordMissing", "siteTuning"})
        self.assertLessEqual(t["newPlaces"]["lo"], t["newPlaces"]["gain"])
        self.assertEqual(t["newPlaces"]["rows"] + t["knownAirports"]["rows"], int(scored.sum()) - 28 * 10)

    def test_copies_keep_the_record_and_blank_the_voice(self):
        H, ai, lats, lons = history(R=20, P=4)
        T = M.Tables(H, ai, lats, lons)
        runs = np.array([15, 17])
        Xa = T.copy("aifs", runs)
        rows = T.rows_of(runs)
        self.assertTrue(np.isnan(Xa[:, T.col["aifs_t"]]).all())
        self.assertTrue(np.array_equal(Xa[:, T.col["rb_aifs_t"]], T.X[rows][:, T.col["rb_aifs_t"]], equal_nan=True))
        self.assertTrue((Xa[:, T.col["n_src"]] == 2).all())
        Xn = T.copy("norec", runs)
        self.assertTrue(np.isnan(Xn[:, [T.col[k] for k in M.REC + M.NAT]]).all())
        self.assertTrue(np.array_equal(Xn[:, T.col["aifs_t"]], T.X[rows][:, T.col["aifs_t"]]))


if __name__ == "__main__":
    unittest.main()
