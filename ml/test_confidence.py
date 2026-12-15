import numpy as np

from ml import confidence as cf
from ml.data import LEADS
from ml.stage2 import C, COLS


def _a():
    A = np.full((1, len(LEADS), 2, len(COLS)), np.nan, dtype=np.float32)
    for s, t in (("gfs", 70), ("aifs", 72), ("nbm", 74)):
        A[..., C[f"{s}_t"]] = t
    A[..., C["nbm_gust"]] = 20
    A[..., C["gfs_p6"]], A[..., C["nbm_p6"]] = 1.0, 3.0
    A[..., C["nbm_pop6"]], A[..., C["nbm_tcc"]] = 40, 80
    return A


def test_side_is_how_far_the_single_forecasts_are_apart():
    sd = cf.side(_a())
    assert sd.shape == (1, len(LEADS), 2, len(cf.SIDE))
    assert sd[0, 0, 0, cf.S["dis_t_rng"]] == 4 and abs(sd[0, 0, 0, cf.S["dis_t_sd"]] - np.std([70, 72, 74])) < 1e-5
    assert np.isnan(sd[0, 0, 0, cf.S["dis_gust_sd"]])  # one source only: no spread to speak of
    assert sd[0, 0, 0, cf.S["p6_mean"]] == 2 and sd[0, 0, 0, cf.S["nbm_pop6"]] == 40 and sd[0, 0, 0, cf.S["nbm_tcc"]] == 80


def test_gefs_inputs_pick_the_seven_days_and_join_the_wind_spread():
    cols = ["t_mean", "t_sd", "td_mean", "td_sd", "u_mean", "u_sd", "v_mean", "v_sd", "gust_mean", "gust_sd", "tcc_mean", "tcc_sd",
            "p6_mean", "p6_sd", "mslp_mean", "mslp_sd", "cape_mean", "cape_sd", "pwat_mean", "pwat_sd"]
    leads = list(range(6, 241, 6))
    P = np.zeros((len(leads), 3, len(cols)), dtype=np.float32)
    P[..., cols.index("u_sd")], P[..., cols.index("v_sd")] = 3, 4
    P[:, :, cols.index("t_sd")] = np.array(leads)[:, None]
    g = cf.gefs_inputs(P, cols, leads)
    assert g.shape == (len(LEADS), 3, len(cf.GEFS_IN))
    assert g[0, 0, cf.G["ws_sd"]] == 5 and g[-1, 0, cf.G["t_sd"]] == 168


def test_features_put_the_ensemble_average_against_our_number():
    n = 4
    sd = np.zeros((n, len(cf.SIDE)), dtype=np.float32)
    f = np.tile(np.array([[70, 60, 10, 20]], dtype=np.float32), (n, 1))
    g = np.zeros((n, len(cf.GEFS_IN)), dtype=np.float32)
    g[:, cf.G["t_mean"]], g[:, cf.G["t_sd"]], g[:, cf.G["gust_mean"]] = 73, 2.5, 26
    X = cf.features(sd, f, g, np.full(n, 24), np.full(n, 500000), np.full(n, -90.0), 1)
    assert X.shape == (n, len(cf.FEATURES))
    assert X[0, cf.F["gefs_t_mean_minus_f"]] == 3 and X[0, cf.F["gefs_gust_mean_minus_f"]] == 6 and X[0, cf.F["gefs_t_sd"]] == 2.5
    assert X[0, cf.F["f_dep"]] == 10 and X[0, cf.F["far"]] == 1 and X[0, cf.F["lead"]] == 24
    assert not any(k in cf.FEATURES for k in ("lat", "lon", "doy_sin", "doy_cos"))  # left out on purpose


def test_offsets_move_the_edges_to_ten_percent_each_side():
    rng = np.random.default_rng(0)
    r = rng.normal(1.0, 2.0, 40000).astype(np.float32)          # the forecast runs 1 low and misses by ~2
    lead = np.tile(np.array(LEADS[:2]), 20000)
    lo, hi = np.full(len(r), -1.0, dtype=np.float32), np.full(len(r), 1.0, dtype=np.float32)   # much too narrow
    dlo, dhi = cf.offsets(lo, hi, r, lead)
    li = np.searchsorted(cf.LEADV, lead)
    inside = (r >= lo + dlo[li]) & (r <= hi + dhi[li])
    assert abs(inside.mean() - 0.8) < 0.01
    assert abs((r < lo + dlo[li]).mean() - 0.1) < 0.01
    assert dlo[5] == 0 and dhi[5] == 0   # a lead with no rows is left alone


def test_reaches_keep_the_number_inside_and_wind_above_zero():
    below, above = cf.reaches(np.array([0.5, -3.03, -9.0]), np.array([4.0, -1.0, 80.0]), np.array([50.0, 50.0, 4.0]), "t")
    assert list(np.round(below, 2)) == [0.0, 3.0, 9.0] and list(np.round(above, 2)) == [4.0, 0.0, 50.8]
    below, above = cf.reaches(np.array([-9.0]), np.array([6.0]), np.array([4.3]), "ws")
    assert below[0] == 4.0 and above[0] == 6.0   # the spot file says 4 mph: its range can't reach 9 below it


def test_delivered_is_the_whole_numbers_the_card_prints():
    # 50.4 F is stored as 50; reaches 2.6 below and 3.4 above print as "47 to 53"
    lo, hi = cf.delivered(np.array([-2.6]), np.array([3.4]), np.array([50.4]), "t")
    assert np.allclose(lo + 50.4, 47) and np.allclose(hi + 50.4, 53)
    # a 3.4 mph wind whose range reaches zero prints "0 to 6": a calm reading (0 mph, miss -3.4) is inside it
    lo, hi = cf.delivered(np.array([-5.0]), np.array([3.0]), np.array([3.4]), "ws")
    assert np.allclose(lo + 3.4, 0) and np.allclose(hi + 3.4, 6) and -3.4 >= lo[0]


def test_offsets_straighten_the_printed_range_when_readings_pile_up_at_zero():
    rng = np.random.default_rng(1)
    n = 60000
    f = rng.uniform(1.0, 9.0, n).astype(np.float32)                       # forecast wind
    y = np.maximum(f + rng.normal(0, 2.5, n), 0)
    y = np.where(y < 3, 0, np.rint(y / 1.15) * 1.15).astype(np.float32)    # airports: calm below 3, else whole knots
    r = y - f
    lead = np.full(n, LEADS[0])
    lo, hi = np.full(n, -1.0, dtype=np.float32), np.full(n, 1.0, dtype=np.float32)
    dlo, dhi = cf.offsets(lo, hi, r, lead, f, "ws")
    a, b = cf.delivered(lo + dlo[0], hi + dhi[0], f, "ws")
    # one shift for every row moves the missed share in steps: each side stops at the step with no more than 10% missed
    assert 0.04 < (r > b).mean() <= 0.1 and 0.04 < (r < a).mean() <= 0.1
    plain = cf.offsets(lo, hi, r, lead)                                    # the raw edges straightened, then rounded for the card
    a0, b0 = cf.delivered(lo + plain[0][0], hi + plain[1][0], f, "ws")
    assert ((r < a0) | (r > b0)).mean() > ((r < a) | (r > b)).mean()


def test_interval_score_and_seasons():
    assert cf.interval_score(np.array([-2.0]), np.array([2.0]), np.array([0.0]))[0] == 4
    assert abs(cf.interval_score(np.array([-2.0]), np.array([2.0]), np.array([3.0]))[0] - 14) < 1e-6   # 4 wide + 10 x 1 outside
    h = lambda y, m: int(np.datetime64(f"{y}-{m:02d}-15T00", "h").astype(int))  # noqa: E731
    assert list(cf.season([h(2026, 1), h(2026, 4), h(2026, 7), h(2026, 10), h(2025, 12)])) == [0, 1, 2, 3, 0]


def _held_back(n=240800, seed=1, skew=1.0):
    rng = np.random.default_rng(seed)
    lead = np.tile(np.array(LEADS), n // len(LEADS))
    width = rng.uniform(1.0, 4.0, n)                       # some forecasts are simply harder
    r = (rng.normal(0, 1, n) * width * skew).astype(np.float32)
    lo, hi = (-1.2816 * width).astype(np.float32), (1.2816 * width).astype(np.float32)
    valid = 490000 + rng.integers(0, 8760, n) + lead
    fold = rng.integers(0, 5, n)
    return lo, hi, r, lead, valid, fold, rng.random(n) < 0.2, np.ones(n, dtype=np.int8)


def test_gates_pass_honest_ranges_and_fail_narrow_ones():
    rep = cf.score_ranges(*_held_back())
    assert abs(rep["covers"] - 0.8) < 0.01 and all(cf.gates(rep).values())
    assert rep["tiers"]["miss"][0] < rep["tiers"]["miss"][1] < rep["tiers"]["miss"][2]
    narrow = cf.score_ranges(*_held_back(skew=1.3))        # the misses are 30% bigger than the ranges say
    g = cf.gates(narrow)
    assert narrow["covers"] < 0.72 and not g["everyLead"] and not g["newPlaces"] and g["tiersInOrder"] and not g["recent"]
    assert rep["recent"]["days"] == 90 and abs(rep["recent"]["covers"] - 0.8) < 0.02 and rep["recent"]["runs"] > 100


def test_new_places_on_3b_rows_are_held_against_todays_ranges_on_the_same_rows():
    rep = cf.score_ranges(*_held_back())
    names = list(rep["newPlaces"]["byLead"])
    rep["newPlaces"]["byLead"] = dict.fromkeys(names, 0.79) | {names[-1]: 0.763}
    assert not cf.gates(rep)["newPlaces"]                                               # outside 77-83% and nothing to hold it against
    assert cf.gates(rep, dict.fromkeys(names, 0.80) | {names[-1]: 0.764})["newPlaces"]      # today's ranges are as far off on those rows
    assert not cf.gates(rep, dict.fromkeys(names, 0.80) | {names[-1]: 0.770})["newPlaces"]  # today's are clearly closer: fails
    assert not cf.gates(rep, dict.fromkeys(names, 0.80) | {names[-1]: None})["newPlaces"]   # too few rows to compare: fails
    rep["newPlaces"]["byLead"][names[-1]] = 0.845                                       # too wide counts the same as too narrow
    assert not cf.gates(rep, dict.fromkeys(names, 0.80) | {names[-1]: 0.83})["newPlaces"]


def test_compare_only_matched_run_place_lead_with_finite_ranges_and_truth():
    n = cf.MIN_ROWS + 6
    T = {"r": np.zeros((n, 1)), "lead": np.full(n, 6), "far": np.ones(n),
         "place": np.zeros(n, dtype=int), "run": np.arange(n)}
    E = {k: a.copy() for k, a in T.items()}
    E["lead"][0] = 12
    E["run"][1] = n
    E["place"][2] = 5
    E["r"][3] = np.nan
    E["far"][4] = 0
    fold = np.zeros(n)
    old = {"lo": np.full(n, -1.), "hi": np.ones(n)}
    old["hi"][5] = np.nan
    old["hi"][:5] = -0.5
    new = {"lo": np.full(n, -1.), "hi": np.ones(n)}
    new["hi"][-1] = -0.5
    today, candidate, counts = cf.paired_coverage(T, old, 0, fold, E, new, fold)
    assert counts["day 1"] == cf.MIN_ROWS and today["day 1"] == 1.0
    assert candidate["day 1"] == (cf.MIN_ROWS - 1) / cf.MIN_ROWS
    assert today["days 6-7"] is None and candidate["days 6-7"] is None
    fold[-1] = 1
    assert cf.paired_coverage(T, old, 0, fold, E, new, fold)[1]["day 1"] is None


def test_missing_or_rounded_evidence_cannot_pass_the_range_checks():
    rep = cf.score_ranges(*_held_back())
    rep["recent"]["covers"] = None
    assert not cf.gates(rep)["recent"]
    rep["byLead"]["6"] = 0.76999
    assert not cf.gates(rep)["everyLead"]
    del rep["byLead"]["6"]
    del rep["newPlaces"]["byLead"]["day 1"]
    assert not cf.gates(rep)["everyLead"] and not cf.gates(rep)["newPlaces"]


def test_recent_runs_are_judged_on_their_own():
    lo, hi, r, lead, valid, fold, newp, far = _held_back()
    late = (valid - lead) >= (valid - lead).max() - 90 * 24
    r = np.where(late, r * 1.6, r)                          # the newest three months miss far more than the ranges say
    rep = cf.score_ranges(lo, hi, r, lead, valid, fold, newp, far)
    assert rep["recent"]["covers"] < 0.74 and not cf.gates(rep)["recent"]


def test_gates_fail_when_wide_ranges_do_not_miss_more():
    lo, hi, r, lead, valid, fold, newp, far = _held_back()
    r = np.random.default_rng(3).normal(0, 2.5, len(r)).astype(np.float32)   # the miss has nothing to do with the width
    assert not cf.gates(cf.score_ranges(lo, hi, r, lead, valid, fold, newp, far))["tiersInOrder"]


def test_day_tiers_group_four_six_hourly_forecasts():
    rng = np.random.default_rng(2)
    runs, places = 60, 60
    run = np.repeat(np.arange(runs), len(LEADS) * places)
    lead = np.tile(np.repeat(np.array(LEADS), places), runs)
    place = np.tile(np.arange(places), runs * len(LEADS))
    day_width = rng.uniform(1, 4, (runs, 7, places))
    hw = day_width[run, (lead - 6) // 24, place].astype(np.float32)
    r = (rng.normal(0, 1, len(hw)) * hw).astype(np.float32)
    d = cf.day_tiers(hw, r, run, place, lead, 490000 + run * 72 + lead)
    assert d["days"] == runs * places * 7 and not d["outOfOrderDays"] and not d["outOfOrderSeasons"]
    assert d["miss"][0] < d["miss"][1] < d["miss"][2] and 1.9 < d["cuts"][0] < 2.1 and 2.9 < d["cuts"][1] < 3.1


def test_emos_curve_and_cut_off_at_zero():
    rng = np.random.default_rng(4)
    y = rng.normal(0, 2, 200000)
    assert abs(cf.crps_normal(0.0, 2.0, y).mean() - 2 / np.sqrt(np.pi)) < 0.01   # the known value for a perfect bell curve
    q10, q90 = cf.cut_normal_quantile(np.array([1.0]), np.array([5.0]), 0.1)[0], cf.cut_normal_quantile(np.array([1.0]), np.array([5.0]), 0.9)[0]
    assert 0 < q10 < 1.5 and q90 > 6
    draws = rng.normal(1.0, 5.0, 400000)
    draws = draws[draws >= 0]
    assert abs((draws <= q10).mean() - 0.1) < 0.01 and abs((draws <= q90).mean() - 0.9) < 0.01


def test_spot_file_carries_the_reaches_in_fifths():
    from ml import mix_grid
    g = mix_grid.GRID
    full = lambda x: np.full((g["ny"], g["nx"]), x)  # noqa: E731
    data = mix_grid.points_bytes({6: {"t": full(61.0), "tlo": full(3.4), "thi": full(4.2), "glo": full(60.0)}}, [6])
    got = mix_grid.read_point(data, 35.0, -97.0, [6])
    assert got["t"][0] == 61 and got["tlo"][0] == 3.4 and got["thi"][0] == 4.2
    assert got["glo"][0] == 50.8          # off the top of the byte: the top, not "none"
    assert got["wlo"][0] is None and got["whi"][0] is None   # not sent: none
    assert "conf" not in g                # no range model in the tests: the manifest says nothing about ranges


def test_no_ranges_without_a_model(monkeypatch):
    from ml import conf_grid
    monkeypatch.setattr(conf_grid, "_model", {"m": None})
    assert conf_grid.ranges("2026121300", 6, {"t": 1, "td": 1, "ws": 1, "gust": 1}, None) == {}
    assert conf_grid.shown() == {"t": False, "ws": False, "gust": False} and conf_grid.manifest() is None


class _Area:
    lats = np.linspace(30.0, 30.4, 5)
    lons = np.linspace(-100.0, -99.5, 6)


class _FakeModel:
    passes = {"t": True, "td": True, "ws": True, "gust": False}
    cuts = {"t": [3.5, 4.8], "ws": [3.0, 4.0]}
    day_cuts = {"t": [3.6, 4.6]}
    trained_through = "2026-12-01"

    def ranges(self, v, X, f, li):
        assert X.shape == (30, len(cf.FEATURES)) and X[0, cf.F["far"]] == 1 and X[0, cf.F["lead"]] == LEADS[li]
        return np.full(len(f), 3.0), np.full(len(f), 9.0)


def _grid_setup(monkeypatch, gefs_ok=True):
    from ml import conf_grid, gc_grid
    n = 30
    ge = np.ones((len(LEADS), n, len(cf.GEFS_IN)), dtype=np.float32)
    if not gefs_ok:
        ge[:] = np.nan
    monkeypatch.setattr(conf_grid, "_model", {"m": _FakeModel()})
    monkeypatch.setattr(conf_grid, "gefs", lambda run, pa, log=print: ge)
    monkeypatch.setattr(gc_grid, "side_inputs", lambda run, pa, log=print: np.zeros((len(LEADS), n, len(cf.SIDE)), dtype=np.float32))
    full = lambda x: np.full((5, 6), x, dtype=np.float32)  # noqa: E731
    return conf_grid, {"t": full(70), "td": full(55), "ws": full(2), "gust": full(18)}


def test_grid_ranges_only_for_fields_that_passed(monkeypatch):
    conf_grid, g = _grid_setup(monkeypatch)
    out = conf_grid.ranges("2026121300", 12, g, _Area())
    assert sorted(out) == ["thi", "tlo", "whi", "wlo"]                 # gusts did not pass: no gust range
    assert out["tlo"].shape == (5, 6) and np.allclose(out["tlo"], 3) and np.allclose(out["thi"], 9)
    assert np.allclose(out["wlo"], 2) and np.allclose(out["whi"], 9)   # a 2 mph wind can't reach 3 below itself
    assert conf_grid.manifest() == {"level": 80, "fields": {"t": ["tlo", "thi"], "ws": ["wlo", "whi"]}, "cuts": {"t": [3.5, 4.8], "ws": [3.0, 4.0]},
                                    "dayCuts": {"t": [3.6, 4.6]}, "trainedThrough": "2026-12-01"}
    assert conf_grid.ranges("2026121300", 7, g, _Area()) == {}         # not a 6-hourly hour
    assert conf_grid.ranges("2026121300", 12, {**g, "gust": None}, _Area()) == {}   # an input of the trees is missing


def test_grid_ranges_blank_without_the_ensemble_or_the_number(monkeypatch):
    conf_grid, g = _grid_setup(monkeypatch, gefs_ok=False)
    assert conf_grid.ranges("2026121300", 12, g, _Area()) == {}        # GEFS has nothing for this hour
    conf_grid, g = _grid_setup(monkeypatch)
    g["t"][0, 0] = np.nan                                              # outside the forecast: no number, no range
    out = conf_grid.ranges("2026121300", 12, g, _Area())
    assert np.isnan(out["tlo"][0, 0]) and abs(out["tlo"][2, 3] - 3) < 1e-6
    monkeypatch.setattr(conf_grid, "gefs", lambda run, pa, log=print: None)
    assert conf_grid.ranges("2026121300", 12, g, _Area()) == {}        # the ensemble for the run is not out


def test_spot_file_says_how_to_read_ranges_only_when_it_has_some(monkeypatch):
    from ml import conf_grid, mix_grid
    monkeypatch.setattr(conf_grid, "_model", {"m": _FakeModel()})
    g = mix_grid.GRID
    full = lambda x: np.full((g["ny"], g["nx"]), x)  # noqa: E731
    mix_grid.points_bytes({6: {"t": full(61.0), "tlo": full(3.4), "thi": full(4.2)}}, [6])
    assert g["conf"]["dayCuts"] == {"t": [3.6, 4.6]} and g["conf"]["level"] == 80
    mix_grid.points_bytes({6: {"t": full(61.0)}}, [6])
    assert "conf" not in g
