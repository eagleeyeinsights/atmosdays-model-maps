"""Training files, map decisions and the spot bytes read by AtmosDays."""
import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ml import conf_grid, confidence, mix3b as M, mix3b_grid as grid, mix_grid, record
from ml.data import LEADS
from ml.test_mix3b import history

RUN = "2026120112"
PA = SimpleNamespace(lats=np.array([34.]), lons=np.array([-97., -96.]))


def quiet(message):
    pass


def test_train_both_models_and_load_the_same_build(tmp_path, monkeypatch):
    H, ai, lat, lon = history()
    stations = [{"lat": a, "lon": b} for a, b in zip(lat, lon)]
    monkeypatch.setattr(M, "load_history", lambda *args: H)
    monkeypatch.setattr(M, "honest_correction", lambda *args: {})
    monkeypatch.setattr(M, "corrected_gfs", lambda *args: ai)
    native = tmp_path / "local.json"
    native.write_text('{"targets": {}}')
    path = tmp_path / grid.FILE
    report = M.train(tmp_path, native, stations, path, quiet, keep=tmp_path, rounds=2)
    monkeypatch.setattr(grid, "MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(grid, "_model", {})
    model = grid.load_model()
    held = tmp_path / "mix3b-held.npz"
    D, new, build = confidence.load_b3(held, H["init"], len(stations))
    assert build == report["buildId"] == model["buildId"]
    assert set(model["trees"]) == set(model["raw"]) == set(M.VARS)
    assert D.shape == H["obs"].shape and np.isfinite(D[-2, :, new, 2]).all()
    assert np.all(D[-2, :, new, 2] >= 0)
    with pytest.raises(ValueError):
        confidence.load_b3(held, H["init"], len(stations) + 1)
    saved = json.loads(path.read_text())
    for change in ({"version": 1}, {"weights": {"corrected": 1}}, {"rawTargets": {}}, {"buildId": None}):
        path.write_text(json.dumps({**saved, **change}))
        grid._model.clear()
        assert grid.load_model() is None


def test_release_requires_the_same_build_both_gates_and_complete_offsets(monkeypatch):
    monkeypatch.setattr(grid, "MODE", "on")
    model = {"passes": dict.fromkeys(M.VARS, True), "buildId": "new"}
    monkeypatch.setattr(grid, "load_model", lambda: model)
    monkeypatch.setattr(conf_grid, "load_model", lambda: None)
    assert not any(grid.shown().values())
    conf = SimpleNamespace(b3_build="old", fields=set(confidence.FIELDS), passes=dict.fromkeys(confidence.FIELDS, True),
                           b3_passes=dict.fromkeys(M.VARS, True),
                           b3={v: {"dlo": np.zeros(len(LEADS)), "dhi": np.zeros(len(LEADS))} for v in M.VARS})
    monkeypatch.setattr(conf_grid, "load_model", lambda: conf)
    assert not any(grid.shown().values())
    conf.b3_build = "new"
    monkeypatch.setattr(grid, "DEWPOINT_ON", False)
    assert grid.shown() == {"t": True, "td": False, "ws": True}
    monkeypatch.setattr(grid, "DEWPOINT_ON", True)
    assert all(grid.shown().values())
    conf.passes["td"] = False
    conf.b3_passes["t"] = False
    assert grid.shown() == {"t": False, "td": False, "ws": True}
    conf.b3["ws"]["dlo"][0] = np.nan
    assert not any(grid.shown().values())
    conf.b3["ws"]["dlo"][0] = 0
    model["passes"]["ws"] = False
    assert not any(grid.shown().values())
    model["passes"]["ws"] = True
    conf.passes["gust"] = False
    assert not any(grid.shown().values())


def test_two_bases_clip_before_blending_and_require_a_local_record(monkeypatch):
    monkeypatch.setattr(grid, "training_cells", lambda pa: np.zeros((1, 2), dtype=bool))
    H, _, _, _ = history(R=1, P=2)
    H["A"].fill(10)
    day = dt.date(2026, 12, 1)
    shape = (len(record.REC_SRCS), 3)
    rec = {"day": day.isoformat(), "runs": [d.isoformat() for d in record.window_days(day)], "n": np.array([80, 80]),
           "miss": np.ones((2, *shape)), "bias": np.ones((2, *shape, 2)), "nat_miss": np.ones(shape), "nat_bias": np.ones((*shape, 2))}
    rec["miss"][1, record.REC_SRCS.index("rawbase"), 2] = np.nan

    def trees(temp, dew, wind):
        return {v: SimpleNamespace(predict=lambda X, value=d: np.full(len(X), value)) for v, d in zip(M.VARS, (temp, dew, wind))}

    monkeypatch.setattr(grid, "_runs", {})
    monkeypatch.setattr(grid, "shown", lambda: dict.fromkeys(M.VARS, True))
    monkeypatch.setattr(grid, "load_model", lambda: {"trees": trees(0, 6, -20), "raw": trees(0, -5, 0)})
    monkeypatch.setattr(grid, "corrected", lambda *args: {v: np.full((1, len(LEADS), 2), 16.) for v in M.VARS})
    for invalid in [None, dict(rec, day="2026-11-25"), dict(rec, n=np.zeros(2))]:
        assert grid.from_inputs(RUN, H["A"], PA, quiet, invalid) is None
    h = grid.from_inputs(RUN, H["A"], PA, quiet, rec)["hours"][6]
    # Corrected component starts at 12, raw at 10. Clip 18 -> 12 and -8 -> 0 before averaging.
    np.testing.assert_allclose(h["t"], 11.2)
    np.testing.assert_allclose(h["td"], 9.2)
    np.testing.assert_allclose(h["ws"], [[4, np.nan]])


def test_fallback_shadow_and_spot_provenance(monkeypatch):
    monkeypatch.setattr(grid, "DEWPOINT_ON", True)
    g = {v: np.full((1, 2), x) for v, x in zip(confidence.FIELDS, (70., 60., 5., 9.))}
    candidate = {v: np.full((1, 2), x) for v, x in zip(M.VARS, (68., 69., 12.))}
    candidate["_familiar"] = np.zeros((1, 2), dtype=bool)
    monkeypatch.setattr(grid, "hour", lambda *args: candidate)
    monkeypatch.setattr(grid, "MODE", "on")
    monkeypatch.setattr(conf_grid, "ranges", lambda *args: {})
    fallback = mix_grid.with_ranges(RUN, 6, dict(g), PA, quiet)
    assert "mix3b" not in fallback and fallback["ws"][0, 0] == 5

    def ranges(run, h, values, pa, log):
        edges = {k: np.full((1, 2), 3.) for pair in conf_grid.OUT.values() for k in pair}
        if "stage1" in values:
            edges["whi"][0, 1] = np.nan
        return edges

    monkeypatch.setattr(conf_grid, "ranges", ranges)
    p = mix_grid.with_ranges(RUN, 6, dict(g), PA, quiet)
    np.testing.assert_array_equal(p["mix3b"], [[7, 0]])
    np.testing.assert_array_equal(p["td"], [[68, 60]])
    np.testing.assert_array_equal(p["gust"], [[12, 9]])
    np.testing.assert_array_equal(p["whi"], [[3, 3]])
    monkeypatch.setattr(grid, "_runs", {RUN: {"record": {"day": "2026-12-01"}}})
    monkeypatch.setattr(grid, "load_model", lambda: dict(buildId="x", trainedThrough="2026-11-01", test={}, siteTuning=True))
    monkeypatch.setattr(conf_grid, "manifest", lambda: None)
    monkeypatch.setattr(mix_grid, "GRID", dict(mix_grid.GRID, ny=1, nx=2))
    info = mix_grid.GRID
    data = mix_grid.points_bytes({6: p}, [6])
    assert info["b3"]["fields"] == list(M.VARS) and info["b3"]["weights"] == M.WEIGHTS
    for i, mask in enumerate((7, 0)):
        spot = mix_grid.read_point(data, info["south"], info["west"] + i * info["step"], [6])
        assert spot["mix3b"] == [mask] and spot["ws"] == [5 if i else 12]
    monkeypatch.setattr(grid, "DEWPOINT_ON", False)
    mixed = mix_grid.with_ranges(RUN, 6, dict(g), PA, quiet)
    np.testing.assert_array_equal(mixed["td"], [[60, 60]])
    np.testing.assert_array_equal(mixed["mix3b"], [[5, 0]])
    assert "td" not in mixed["stage1"]
    mix_grid.points_bytes({6: mixed}, [6])
    assert info["b3"]["fields"] == ["t", "ws"]
    for mode in ("shadow", "off"):
        monkeypatch.setattr(grid, "MODE", mode)
        old = mix_grid.with_ranges(RUN, 6, dict(g), PA, quiet)
        assert "mix3b" not in old and "stage1" not in old
        mix_grid.points_bytes({6: old}, [6])
        assert "b3" not in info
        np.testing.assert_array_equal(old["ws"], [[5, 5]])
