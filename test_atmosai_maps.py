"""AtmosDays AI guidance stays separate from the calibrated forecast."""
import io
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

import render_models as rm


def test_blend_uses_both_surfaces_and_only_complete_pairs():
    g = {"sp": np.array([96000., 81000., 89000.]), "t850": np.full(3, 268.15),
         "z850": np.full(3, 1500.), "pwat": np.full(3, 25.4), "t500": np.full(3, 200.)}
    a = dict(g, sp=np.array([93000., 90000., 83000.]), t850=np.full(3, 282.15))
    del a["t500"]
    with patch.object(rm.mix_grid, "to_pixels", lambda v, ar: v):
        out = rm.guidance_fields(g, a, None)
        np.testing.assert_allclose(out["t850"], [2, np.nan, np.nan])
        np.testing.assert_allclose(out["z850"], [150, np.nan, np.nan])
        np.testing.assert_allclose(out["pwat"], 1.)
        assert "t500" not in out
        del a["sp"]
        assert set(rm.guidance_fields(g, a, None)) == {"pwat"}


def test_direction_preserves_trained_speed_and_masks_cancellation():
    u, v = rm.directed_wind((np.array([3., 0., 0.]), np.array([4., 0., 0.])), np.array([11.5078, 7., 0.]))
    np.testing.assert_allclose(u, [6, np.nan, 0])
    np.testing.assert_allclose(v, [8, np.nan, 0])


def test_surface_gates_apply_to_combinations_and_no_hourly_guidance():
    f = dict(t=np.array([72.]), td=np.array([63.]), ws=np.array([11.5078]), mslp=np.array([1005.]))
    source = {"b10": (np.array([0.]), np.array([1.])), "z500": np.array([550.])}
    with patch.object(rm, "atmosai_guidance", side_effect=lambda *args: source.copy()) as call, \
            patch.object(rm.mix_grid, "to_pixels", lambda v, ar: v), \
            patch.object(rm.mix_grid, "shown_maps", return_value=["mslp"]):
        assert not rm.atmosai_map_fields("run", 1, None, f, {"temp", "dew", "wind"})
        call.assert_not_called()
        assert set(rm.atmosai_map_fields("run", 6, None, f, set())) == {"z500"}
        out = rm.atmosai_map_fields("run", 12, None, f, {"temp", "dew", "wind"})
        assert set(out) == {"z500", "b10", "t2", "d2", "rh2", "msl"}
        assert out["msl"] == 1005 and out["b10"][1] == 10
        with patch.object(rm.mix_grid, "shown_maps", return_value=[]):
            assert "msl" not in rm.atmosai_map_fields("run", 12, None, f, {"wind"})
        call.side_effect = OSError("missing input")
        assert set(rm.atmosai_map_fields("run", 12, None, f, {"temp", "dew"})) == {"t2", "d2", "rh2"}


def test_atmosai_catalog_and_protected_image_check():
    spec = rm.MODELS["atmosai"]
    assert spec["plan"] == "weatherplus"
    requested = rm.UPPER + rm.SURFACE + ["ptype", "radar", "pwat", "sky", "qpf"] + [
        f"rain{w}" for w in (3, 6, 9, 12, 24, 48, 120)]
    assert len(set(requested)) == 31
    assert set(requested + ["upper", "h500", "h700"]) <= set(spec["maps"])
    b = io.BytesIO()
    Image.new("RGB", (15, 7), "blue").save(b, format="WEBP")
    rm.check_frame(b.getvalue(), (15, 7))
    with pytest.raises(ValueError):
        rm.check_frame(b.getvalue(), (7, 15))
    with pytest.raises(OSError):
        rm.check_frame(b.getvalue()[:12], (15, 7))
