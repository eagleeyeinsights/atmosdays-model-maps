"""Packed messages (wind parts in one record) must be readable by several hours at once."""
import concurrent.futures as cf
import tempfile
import unittest

import eccodes
import numpy as np

import render_models as rm


def packed():
    """One GRIB2 message holding two fields: mostly 1.0, then mostly 2.0."""
    multi = eccodes.codes_grib_multi_new()
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        size = eccodes.codes_get_size(gid, "values")
        for value in (1.0, 2.0):
            field = np.full(size, value)
            field[0] = 0.0
            eccodes.codes_set_values(gid, field)
            eccodes.codes_grib_multi_append(gid, 4, multi)
        with tempfile.TemporaryFile() as f:
            eccodes.codes_grib_multi_write(multi, getattr(f, "file", f))
            f.seek(0)
            return f.read()
    finally:
        eccodes.codes_release(gid)
        eccodes.codes_grib_multi_release(multi)


class PackedFields(unittest.TestCase):
    def test_hours_side_by_side(self):
        message = packed()

        def read(_):
            spans = rm.Spans()
            spans["v10"] = (0, "")
            spans.parts["v10"] = 2
            raw = rm.unpack_parts({"v10": message}, spans)["v10"]
            gid = eccodes.codes_new_from_message(raw)
            try:
                return round(float(eccodes.codes_get_values(gid)[-1]), 3)
            finally:
                eccodes.codes_release(gid)

        with cf.ThreadPoolExecutor(8) as pool:
            self.assertEqual(set(pool.map(read, range(400))), {2.0})


if __name__ == "__main__":
    unittest.main()
