"""Offline checks for the hourly AtmosDays AI computer radar layer."""
import io
from unittest.mock import patch

import numpy as np
from PIL import Image

import render_models as rm
from ml import gc_grid, mix_grid, rain_grid, storm_grid


def test_native_zoom_preserves_grid_types_and_rain_adjustment():
    z = np.array([[25, 25, 25, 25], [60, -10, 0, np.nan]], np.float32)
    grid = rm.LambertGrid(z, 35, -97, 38.5, -97.5, 38.5, 38.5, 3000, 3000, 6371229)
    kind = np.array([[1, 2, 3, 4], [1, 0, 0, 0]], np.uint8)
    meta, raw = storm_grid.native_radar(grid, kind, np.full((290, 600), 2.))
    pixels = np.asarray(Image.open(io.BytesIO(raw)))
    assert (meta["nx"], meta["ny"], meta["dx"]) == (4, 2, 3000)
    np.testing.assert_array_equal(pixels[..., 0], [[90, 82, 82, 82], [152, 12, 32, 0]])
    np.testing.assert_array_equal(pixels[..., 1], kind)
    assert z[0, 0] == 25


def test_zoom_published_separately_from_map_picker(tmp_path):
    ar = rm.area("conus")
    overview = io.BytesIO()
    Image.new("RGBA", (ar.width, ar.height), "blue").save(overview, format="WEBP")
    spec = dict(rm.MODELS["atmosai"], fields=lambda *_: {"native_radar": ({"nx": 4}, b"grid")},
                draw=lambda *_: {"radar": overview.getvalue()})
    grids, fields = {}, {}
    with patch.dict(rm.MODELS, atmosai=spec):
        rm.render_model("atmosai", "2024052506", [1], tmp_path, False, field_hours=fields, radar_grids=grids)
    assert fields == {"radar": [1]} and grids == {1: {"nx": 4}}
    assert (tmp_path / "atmosai/2024052506/radargrid/001.webp").read_bytes() == b"grid"


def test_rain_adjustment_preserves_nonrain_and_strong_echoes():
    raw = np.array([25, 35, 45, 50, 67, -10, 0, np.nan, 25, 25, 25, 25, 25], np.float32)
    kind = np.array([1] * 9 + [2, 3, 4, np.nan])
    scale = np.full_like(raw, 2)
    scale[1], scale[8] = 0.55, np.nan
    result = storm_grid.reflectivity(raw, kind, scale)
    np.testing.assert_allclose(result[:3], raw[:3] + 14 * np.log10([2, 0.55, np.sqrt(2)]), atol=1e-5)
    np.testing.assert_equal(result[3:], raw[3:])
    assert result.dtype == np.float32
    assert storm_grid.reflectivity(raw, None, scale) is raw
    assert storm_grid.reflectivity(raw, kind, None) is raw


def test_radar_uses_valid_time_and_source_of_stand_in_hour():
    idx = (b"1:0:d=2024052506:REFC:entire atmosphere:10-11 hour max fcst:\n"
           b"2:100:d=2024052506:REFC:entire atmosphere:11 hour fcst:\n"
           b"3:200:d=2024052506:APCP:surface:10-11 hour acc fcst:\n")
    url = rm.hrrr_url("2024052506", 11)
    with patch.object(rm, "get", side_effect=[OSError(), idx, idx]), \
         patch.object(rm, "ranges_get", side_effect=[{"tp1": b"a"}, {"refc": b"b"}, {"tp1": b"a"}]) as fetch, \
         patch.object(rm, "decode") as decode:
        decode.return_value.sample.return_value = np.array([[30.]])
        g = storm_grid.hrrr_hour("2024052512", 5, None)
        assert g["from"] == "2024052506"
        fetch.assert_called_once_with(url, {"tp1": (200, "")})
        g["ptype"] = np.array([[1]])
        dbz = storm_grid.radar(g, 5, {6: {"scale": np.array([[2.]])}}, None, lambda v, ar: v)
        fetch.assert_called_with(url, {"refc": (100, 199)})
        np.testing.assert_allclose(dbz, [[30 + 14 * np.log10(2)]])
        assert "radar_source" not in storm_grid._hrrr_hour("2024052506", 11, None, rain_only=True)
        fetch.assert_called_with(url, {"tp1": (200, "")})


def test_radar_is_hourly_and_missing_frames_leave_rain_available():
    ar = rm.Area((-101, 30, -99, 32), 32)
    rate = np.zeros((ar.height, ar.width), np.float32)
    g = {"rate": rate, "ptype": np.ones_like(rate), "ltng": None}
    dbz = np.full_like(rate, 32)
    dbz[:, :12] = -10
    rain = {h: {"pop": rate, "rain": rate, "total": rate} for h in (48, 54)}
    passes = {"chance": True, "amount": True}
    with patch.object(rm, "area", return_value=ar), patch.object(mix_grid, "mixed", return_value={}), \
         patch.object(mix_grid, "load_models", return_value=(None,) * 4 + ({},)), \
         patch.object(gc_grid, "shown", return_value=dict.fromkeys(["gust", "tcc", "mslp"], False)), \
         patch.object(rain_grid, "shown", return_value=passes), patch.object(rain_grid, "whole_run", return_value=rain), \
         patch.object(storm_grid, "hour", return_value=g), patch.object(storm_grid, "nearby", return_value=None), \
         patch.object(storm_grid, "radar", side_effect=[dbz, OSError(), None, dbz]) as read:
        first = mix_grid.draw(mix_grid.fields("sample", 1), 1)
        assert "radar" in rm.MODELS["atmosai"]["maps"]
        assert first["radar"] == rm.ai_radar_pic(dbz, g["ptype"])
        with Image.open(io.BytesIO(first["radar"])) as image:
            assert image.format == "WEBP" and image.getextrema()[3][0] == 0 < image.getextrema()[3][1]
        for h in (2, 3):
            other = mix_grid.draw(mix_grid.fields("sample", h), h)
            assert "radar" not in other and other["rain1"] == first["rain1"]
        assert "refc" in mix_grid.fields("sample", 48)
        assert "refc" not in mix_grid.fields("sample", 54)
        assert read.call_count == 4
        passes["amount"] = False
        assert "radar" not in mix_grid.shown_maps()


def test_types_match_legend_and_survive_webp_at_adjacent_pixels():
    kind = np.array([[1., 2., 3., 4., np.nan, 0., 1., 1.]])
    dbz = np.array([[25., 25., 25., 25., 25., 25., 4., np.nan]])
    colors = [tuple(rm.hexc(t["color"])) for t in rm.LEGENDS["atmosai_radar"]["types"]]
    with Image.open(io.BytesIO(rm.ai_radar_pic(dbz, kind))) as image:
        row = np.asarray(image)[0]
    assert len(set(colors)) == 5
    np.testing.assert_equal(row[:5, :3], colors)
    np.testing.assert_equal(row[4], row[5])
    assert not row[6:, 3].any()
    assert all(tuple(c[:3]) == colors[-1] for c in rm.ai_radar_rgba(dbz, None)[0, :6])
    groups = [{color for _, color in ramp} for _, ramp in rm.AI_RADAR.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
