"""Stage 3C leakage, missing-source and measurement checks."""

import numpy as np
import pytest
from ml import dew_review as dew
from ml import patterns as p
from ml.pattern_review import paired
import itertools


def test_pattern_inputs_use_only_the_same_run_and_spatial_neighbors():
    n = len(p.C.LEADS)
    g = np.ones((n + 1, 5, 5, len(p.AIR)), dtype=float)
    g[..., p.AIR.index("z500_mean")] = np.arange(n + 1)[:, None, None]
    g[:, 2, 2, p.AIR.index("z500_mean")] += 3
    g[..., p.AIR.index("t850_mean")] = np.arange(5)
    g[..., p.AIR.index("mslp_mean")] = 1000 - np.arange(n + 1)[:, None, None]
    z = dict(
        G=g,
        gcols=p.AIR,
        glat=np.arange(26, 36, 2),
        glon=np.arange(-104, -94, 2),
        leads=[0] + list(p.C.LEADS),
        run="2026030300",
    )

    def fields():
        return p.atmosphere(
            z,
            "2026030300",
            np.array([30.0]),
            np.array([-100.0]),
            np.zeros((n, 1, 4)),
            np.zeros((n, 1, len(p.C.GEFS_IN))),
        )

    f = fields()
    assert f.shape == (n, 1, len(p.NAMES))
    assert np.allclose(f[:, :, p.NAMES.index("height_curvature")], 3)
    assert np.isnan(f[:4, :, p.NAMES.index("pressure_change")]).all()
    assert np.allclose(f[4:, :, p.NAMES.index("pressure_change")], -4)
    assert np.allclose(f[:, :, p.NAMES.index("thermal_gradient")], 2 / np.cos(np.deg2rad(30)))
    assert f[0, 0, p.NAMES.index("Southern Plains")] == 1
    g[10:] += 100
    np.testing.assert_equal(fields()[:9], f[:9])
    z["run"] = "2026030312"
    with pytest.raises(ValueError, match="cycle"):
        fields()


def test_weather_blocks_do_not_leak_across_splits():
    init = np.arange("2026-03-03", "2026-11-29", 3, dtype="datetime64[D]").astype("datetime64[h]").astype(int)
    held = np.array([True, False])
    fit, cal, test, group, far = p.partitions(init, held)
    assert not ((fit | cal) & far).any()
    hours = np.repeat(init, 2 * 28)
    times = [hours[fit], hours[cal]] + [hours[test & (group == i)] for i in range(5)]
    assert all(a.max() + 168 < b.min() for a, b in itertools.pairwise(times))
    assert len(np.unique(hours[test])) == 20


def test_dew_event_split_and_temperature_cap():
    i = np.arange("2025-01-01", "2025-05-26", 3, dtype="datetime64[D]").astype("datetime64[h]").astype(int)
    ix, blocks = dew.split(i, np.ones(len(i), bool))
    assert i[ix[0]] > dew.CUTOFF + 168
    assert list(np.bincount(blocks)) == [7, 14, 8]
    with pytest.raises(ValueError):
        dew.split(i, np.zeros(len(i), bool))
    a = np.array([[40, 39], [36, 35]])
    b = np.array([[38, 40], [41, 40]])
    old, new = dew.compare(a, b, np.array([False, True]))
    np.testing.assert_equal(old, [38, 35])
    np.testing.assert_equal(new, [38, 36])


def test_unavailable_inputs_keep_the_original_range(monkeypatch):
    x = np.ones((2, len(p.C.FEATURES) + len(p.NAMES)))
    x[0, len(p.C.FEATURES)] = np.nan
    monkeypatch.setattr(p, "edges", lambda model, data: np.tile([-model, model], (len(data), 1)))
    base, trial, ok = p.predict(2, 5, x)
    np.testing.assert_equal(ok, [False, True])
    np.testing.assert_equal(trial[0], base[0])
    np.testing.assert_equal(trial[1], [-5, 5])


def test_bootstrap_counts_blocks_instead_of_rows():
    a = np.array([2.0, 2.0, 1.0])
    b = np.array([1.0, 1.0, 2.0])
    v = paired(a, b, np.array([1, 1, 2]))
    assert v["blocks"] == 2 and v["gainPct"] == pytest.approx(20)
    assert v["ci90"] == [-100, 50]
