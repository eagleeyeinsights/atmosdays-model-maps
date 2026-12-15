"""Guard the delivered numbers, the held-out comparisons and the spot file together."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ml import check_mix3b, confidence, mix_grid, mix3b_grid as grid, mix3b_policy as policy
from ml.data import LEADS


def test_no_lowering_strong_wind_or_moisture_during_surge():
    before = np.array([11.9, 12, 20, 25, 30, 24, 28, np.nan])
    after = np.array([7, 11, 19, 21, 34, 25, np.nan, 30])
    use = policy.use_field("ws", before, after, False, False)
    np.testing.assert_array_equal(use, [True, False, False, False, True, True, False, False])
    y = np.where(use, after, before)
    for threshold in (20, 25, 35):
        assert not np.any((before >= threshold) & (y < threshold))
    chosen = policy.use_field("td", before, after, False, np.arange(8) < 3)
    np.testing.assert_array_equal(chosen, [False, False, False, True, True, True, False, False])


def test_same_run_trailing_day_including_early_and_missing_hours():
    values = {h: np.full(3, 45.) for h in LEADS}
    values[6][:] = [40., 40.1, np.nan]
    assert policy.moisture_window(24, values)
    np.testing.assert_array_equal(policy.moisture_window(30, values), [True, False, True])
    assert not policy.moisture_window(36, values).any()
    values[48][:] = 0
    assert not policy.moisture_window(36, values).any()


def test_replay_matches_grid_in_any_hour_order(monkeypatch):
    monkeypatch.setattr(grid, "DEWPOINT_ON", True)
    rng = np.random.default_rng(79)
    a = rng.uniform([55, 20, 0], [80, 55, 35], (2, len(LEADS), 5, 3)).astype("f4")
    b = a + 3 * rng.normal(size=a.shape).astype("f4")
    b[..., 2] = np.maximum(0, b[..., 2])
    b[0, 1, 2, 1] = np.nan
    familiar = np.array([True, False, False, False, True])
    expected, use = policy.replay(a, b, familiar)
    np.testing.assert_array_equal(expected[:, :, familiar], a[:, :, familiar])
    monkeypatch.setattr(grid, "MODE", "on")
    for run in range(2):
        dew = {h: b[run, i, :, 1] for i, h in enumerate(LEADS)}
        for i in reversed(range(len(LEADS))):
            original = dict(zip(("t", "td", "ws"), a[run, i].T))
            fields = dict(zip(("t", "td", "ws"), b[run, i].T))
            fields.update(_familiar=familiar, _moist=policy.moisture_window(LEADS[i], dew))
            grid.replace(original, fields)
            np.testing.assert_array_equal(original["mix3b"], use[run, i] @ [1, 2, 4])
            np.testing.assert_array_equal(np.stack([original[k] for k in ("t", "td", "ws")], -1), expected[run, i])


def test_disabled_dew_keeps_original_but_respects_temperature(monkeypatch):
    monkeypatch.setattr(grid, "MODE", "on")
    monkeypatch.setattr(grid, "DEWPOINT_ON", False)
    original = dict(t=np.array([65., 65.]), td=np.array([60., 60.]), ws=np.array([8., 12.]))
    fields = dict(t=np.array([57., 62.]), td=np.array([55., 61.]), ws=np.array([9., 8.]),
                  _familiar=False, _moist=False)
    assert set(grid.replace(original, fields)) == {"t", "ws"}
    np.testing.assert_array_equal(original["td"], [57., 60.])
    np.testing.assert_array_equal(original["mix3b"], [5, 1])


def test_missing_source_has_its_own_baseline_and_forecast():
    ref = np.tile([72., 60., 14.], (len(LEADS), 1))
    alt = np.tile([70., 58., 8.], (len(LEADS), 1))
    no_model = np.tile([65., 50., 11.], (len(LEADS), 1))
    pair = dict(stage1=ref, b3=alt)
    ft = dict(pred=pair.copy(), newest=dict(pred=pair.copy()),
              without=dict(stage1=dict(aifs=no_model), b3=dict(aifs=alt, ifs=alt)))
    policy.select_test(ft, 1, np.array([False]))
    np.testing.assert_array_equal(ft["without"]["b3"]["aifs"][0], [70, 58, 8])
    np.testing.assert_array_equal(ft["without"]["b3"]["ifs"][0], [70, 60, 14])
    np.testing.assert_array_equal(alt[0], [70, 58, 8])


def test_station_list_and_staged_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(grid, "MODEL_DIR", str(tmp_path))
    pa = mix_grid.grid_area()
    with pytest.raises(FileNotFoundError):
        grid.training_cells(pa)
    (tmp_path / "stations.json").write_text(json.dumps([dict(lat=35, lon=-97)] * 100))
    mask = grid.training_cells(pa)
    assert mask.sum() == 1 and mask[135, 290]
    monkeypatch.setattr(grid, "training_cells", lambda pa: np.array([[True, False]]))
    info = dict(mix_grid.GRID, ny=1, nx=2, hours=[12, 24, 48], key="spots.bin",
                b3=dict(fields=["t", "td", "ws"], record=dict(day="2026-12-15"), buildId="test"), conf=dict(level=80))
    (tmp_path / "manifest.json").write_text(json.dumps({"models": {"atmosai": {"points": info}}}))
    data = np.ones((1, 2, len(info["fields"]), 3), dtype=np.uint8)
    flags = data[0, :, info["fields"].index("mix3b")]
    flags[0] = 0
    flags[1] = 7
    data.tofile(tmp_path / "spots.bin")
    monkeypatch.setattr(grid, "DEWPOINT_ON", False)
    with pytest.raises(ValueError, match="disabled"):
        check_mix3b.check(tmp_path)
    monkeypatch.setattr(grid, "DEWPOINT_ON", True)
    check_mix3b.check(tmp_path)
    flags[0] = 7
    data.tofile(tmp_path / "spots.bin")
    with pytest.raises(ValueError, match="flags"):
        check_mix3b.check(tmp_path)


def test_ranges_keep_standard_offsets_exactly_where_the_forecast_falls_back():
    table = {"X": np.ones((2, 1)), "lead": np.array([6, 6]), "f": np.full((2, 1), 20.),
             "use": np.array([[True], [False]])}
    tree = SimpleNamespace(predict=lambda x: np.zeros(len(x)))
    out = {key: np.full(2, np.nan) for key in ("below", "above", "rawlo", "lo", "hi")}
    confidence.selected_edges(table, np.ones(2, bool), 0, tree, tree, np.array([[-2.], [3.]]),
                              np.array([[-5.], [6.]]), "ws", out)
    np.testing.assert_array_equal(out["lo"], [-5., -2.])
    np.testing.assert_array_equal(out["hi"], [6., 3.])
