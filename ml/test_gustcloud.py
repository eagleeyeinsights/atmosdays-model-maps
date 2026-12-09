import numpy as np

from ml import gustcloud
from ml.data import LEADS
from ml.stage2 import C, COLS


def _a():
    A = np.full((1, len(LEADS), 2, len(COLS)), np.nan, dtype=np.float32)
    A[..., C["nbm_gust"]], A[..., C["gfs_gust"]], A[..., C["ifs_gust"]] = 20, 30, 10
    A[..., C["nbm_tcc"]], A[..., C["gfs_tcc"]], A[..., C["aifs_tcc"]] = 50, 90, 30
    A[0, :, 1, C["nbm_gust"]] = np.nan  # the second place has no NBM gust
    A[..., C["gfs_t"]], A[..., C["gfs_td"]] = 70, 60
    return A


def test_features_base_is_nbm_else_the_others():
    X = gustcloud.features(_a(), [500000], [35.0, 40.0], [-97.0, -100.0])
    F = gustcloud.F
    assert X.shape == (len(LEADS) * 2, len(gustcloud.FEATURES))
    assert X[0, F["base_gust"]] == 20 and X[1, F["base_gust"]] == 20  # (30 + 10) / 2 where NBM is missing
    assert X[0, F["gust_max"]] == 30 and X[0, F["gust_n"]] == 3 and X[1, F["gust_n"]] == 2
    assert X[0, F["base_tcc"]] == 50 and X[0, F["tcc_spread"]] == 60 and X[0, F["gfs_dep"]] == 10
    assert np.isnan(X[0, F["hrrr_gust"]])


def test_score_and_margin():
    y = np.array([10.0, 10, 10, 10]); lead = np.array([6, 30, 60, 150])
    rep = gustcloud.score(y + 1, y, y + 2, lead)
    assert rep["mix"] == 1 and rep["nbm"] == 2 and gustcloud.passes(rep, 0.05)
    assert not gustcloud.passes(gustcloud.score(y + 1.98, y, y + 2, lead), 0.05)  # ahead, but by less than the margin
    assert not gustcloud.passes({"byLead": {}}, 0.05)


def test_pressure_reports_and_features():
    from ml import pressure
    text = ("STATION|DATE|sea_level_pressure|sea_level_pressure_Quality_Code\n"
            "X|2024-02-24T05:52:00|1010.1|5\nX|2024-02-24T06:10:00|1011.0|5\nX|2024-02-24T11:55:00|1500|5\n"
            "X|2024-02-24T17:52:00|1008.0|3\nX|2024-02-24T03:00:00|1009.0|5\n")
    got = pressure.slp_hours(text)
    h6 = int(np.datetime64("2024-02-24T06:00").astype("datetime64[h]").astype(int))
    assert got == {h6: 1010.1}  # nearest good report to 06Z; the absurd value, the failed check and 03Z are left out
    A = np.full((1, len(LEADS), 1, len(COLS)), np.nan, dtype=np.float32)
    A[..., C["gfs_mslp"]], A[..., C["ifs_mslp"]] = 1010, 1014
    A[0, 1, 0, C["gfs_mslp"]] = 1006
    X = pressure.features(A, [500000], np.array([35.0]), np.array([-97.0]))
    F = pressure.F
    assert X[0, F["base"]] == 1012 and X[0, F["spread"]] == 4 and X[0, F["n_src"]] == 2 and X[0, F["gfs_off"]] == -2
    assert X[1, F["trend6"]] == -2 and np.isnan(X[0, F["trend6"]])
    assert mix_grid_byte(1013.4) == 1013


def mix_grid_byte(hpa):
    from ml import mix_grid
    g = mix_grid.GRID
    data = mix_grid.points_bytes({6: {"mslp": np.full((g["ny"], g["nx"]), hpa)}})
    return mix_grid.read_point(data, 35.0, -97.0)["mslp"][0]
