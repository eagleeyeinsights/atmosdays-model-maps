"""Checks for the sharp storm-model maps and the packed files: python -m unittest test_sharp_maps.py"""
import io
import unittest

import numpy as np
from PIL import Image

import render_models as rm


class SharpMaps(unittest.TestCase):
    def test_only_the_sharp_pass_is_bigger(self):
        std = rm.area("conus")
        with rm.sharp_size():
            big = rm.area("conus")
        self.assertEqual((std.width, big.width), (1600, 2400))
        self.assertEqual(std.bbox, big.bbox)
        self.assertAlmostEqual(std.width / std.height, big.width / big.height, places=2)
        self.assertIs(rm.area("conus"), std)

    def test_sharp_maps_are_maps_the_models_have(self):
        for model in rm.SHARP_MODELS:
            self.assertTrue(set(rm.SHARP_MAPS) <= set(rm.MODELS[model]["maps"]), model)

    def test_packed_pictures_come_back_whole(self):
        size, rm.SHARP_PACK = rm.SHARP_PACK, 25
        try:
            pics = {("radar", h): bytes([h]) * 10 for h in range(5)}
            pics["ptype", 3] = b"x" * 40
            files, frames = rm.pack_sharp(pics)
        finally:
            rm.SHARP_PACK = size
        for (field, h), data in pics.items():
            i, at, n = frames[field][str(h)]
            self.assertEqual(files[i][at:at + n], data)
        self.assertTrue(all(files))

    def test_lines_and_colors_match_the_standard_map(self):
        def draw():
            ar = rm.area("conus")
            x = np.linspace(980, 1040, ar.width)[None, :].repeat(ar.height, 0)
            pic = Image.open(io.BytesIO(rm.rain_pic(ar, (x - 1000) / 20, "rain1", x))).convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", pic.size, "white"), pic).convert("RGB")
        std = draw()
        with rm.sharp_size():
            big = draw()
        self.assertEqual((std.width, big.width), (1600, 2400))
        a = np.asarray(std, float)
        b = np.asarray(big.resize(std.size, Image.BILINEAR), float)
        self.assertLess(np.abs(a - b).mean(), 6)

    def test_flat_color_maps_are_saved_exactly(self):
        ar = rm.area("conus")
        rgba = np.zeros((ar.height, ar.width, 4), np.uint8)
        rgba[100:200, 300:500] = (54, 211, 58, 255)
        got = np.asarray(Image.open(io.BytesIO(rm.picture(ar, rgba, sharp=True))).convert("RGBA"))
        self.assertTrue((got == rgba).all())


if __name__ == "__main__":
    unittest.main()
