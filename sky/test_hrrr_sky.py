"""Sky job: a missing NOAA file (404) skips its event; anything else still fails the job.

Run: python -m unittest sky.test_hrrr_sky   (from the repo root)
"""
import datetime as dt
import io
import os
import sys
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import hrrr_sky as sky  # noqa: E402

RUN = sky.Run("GFS", dt.datetime(2026, 12, 8, 0, tzinfo=dt.timezone.utc), 120)
EVENTS = [("sunset", "2026-12-08", RUN), ("sunrise", "2026-12-09", RUN), ("sunset", "2026-12-13", RUN), ("sunrise", "2026-12-14", RUN)]
GONE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20261208/00/atmos/gfs.t00z.pgrb2.0p25.f132"


def fake_build(missing):
    def build(reader, kind, ymd, run):
        if ymd in missing:
            raise sky.MissingFile(GONE + ".idx")
        return np.zeros((2, 2, len(sky.FIELDS)), dtype=np.uint8), {"cells": 4, "first": None, "last": None, "run": "x", "runs": ["x"], "fields": [f[0] for f in sky.FIELDS]}
    return build


class SkyJobTests(unittest.TestCase):
    def run_main(self, missing, put=None):
        puts = []
        with mock.patch.object(sky, "recent_runs", return_value=[RUN]), \
             mock.patch.object(sky, "plan", return_value=EVENTS), \
             mock.patch.object(sky, "build_event", side_effect=fake_build(missing)), \
             mock.patch.object(sky, "CHECKS", []), \
             mock.patch.object(sky, "put", side_effect=put or (lambda path, body, ctype: puts.append(path))), \
             mock.patch.dict(os.environ, {"MODELS_UPLOAD_KEY": "k"}), \
             mock.patch.object(sys, "argv", ["hrrr_sky.py", "--upload"]):
            out = io.StringIO()
            with redirect_stdout(out):
                sky.main()
        return puts, out.getvalue()

    def test_a_404_skips_only_that_event(self):
        puts, log = self.run_main({"2026-12-13"})
        self.assertIn(f"NOAA has no {GONE}.idx (404)", log)
        self.assertEqual(len(puts), 6, "3 events, grid + JSON each")
        self.assertFalse(any("sunset-" in p and "2026-12-13" in p for p in puts))
        # each event's grid goes up before the JSON that points to it
        for i in range(0, 6, 2):
            self.assertTrue(puts[i].endswith(".bin") and puts[i + 1].endswith(".json"))

    def test_every_event_missing_fails(self):
        with self.assertRaises(SystemExit):
            self.run_main({e[1] for e in EVENTS})

    def test_other_errors_still_fail(self):
        def boom(path, body, ctype):
            raise urllib.error.HTTPError(path, 500, "upload failed", {}, None)
        with self.assertRaises(urllib.error.HTTPError):
            self.run_main(set(), put=boom)

    def test_fetch_names_the_missing_file(self):
        err = urllib.error.HTTPError(GONE, 404, "Not Found", {}, None)
        with mock.patch.object(sky, "get", side_effect=err):
            with self.assertRaises(sky.MissingFile) as c:
                sky.fetch(GONE)
        self.assertEqual(c.exception.url, GONE)
        with mock.patch.object(sky, "get", side_effect=urllib.error.HTTPError(GONE, 403, "Forbidden", {}, None)):
            with self.assertRaises(urllib.error.HTTPError):
                sky.fetch(GONE)

    NAMES = [f[0] for f in sky.FIELDS]

    def test_sky_and_sun_side_clouds(self):
        # High cloud only west of 100W, sun due west: a place at 99W has it toward the sun, not overhead.
        glat, glon = sky.target_grid()
        ny, nx = len(glat), len(glon)
        LA, LO = np.meshgrid(glat, glon, indexing="ij")
        v = np.where(LO < -100, 100.0, 0.0).ravel()
        az = np.full(ny * nx, 270.0)
        at = lambda out, lat, lon: out.reshape(ny, nx)[round((lat - sky.LAT0) / sky.STEP), round((lon - sky.LON0) / sky.STEP)]
        near = sky.spot_mean(v, LA.ravel(), LO.ravel(), az, sky.SKY_SPOTS, ny, nx)
        sun = sky.spot_mean(v, LA.ravel(), LO.ravel(), az, [(k, 0, 1) for k in sky.SUN_KM["high"]], ny, nx)
        self.assertEqual((round(at(near, 35, -99)), round(at(near, 35, -101))), (0, 100))
        self.assertGreater(at(sun, 35, -99), 75)
        self.assertEqual((round(at(sun, 35, -95)), round(at(sun, 35, -105))), (0, 100))
        # At the map's west edge nothing toward the sun is on the map.
        self.assertTrue(np.isnan(at(sun, 35, sky.LON0)))
        # Missing cells are skipped, not counted as clear.
        w = np.where(LO < -100.5, np.nan, 50.0).ravel()
        self.assertAlmostEqual(at(sky.box3(w, ny, nx), 35, -100.5), 50)

    def test_each_place_averages_its_newest_runs(self):
        fh, high = self.NAMES.index("fh"), self.NAMES.index("high")
        def g(h, cover, scored=(True, True)):
            a = np.full((1, 2, len(sky.FIELDS)), sky.MISSING, dtype=np.uint8)
            for i in range(2):
                if scored[i]:
                    a[0, i] = 0
                    a[0, i, high], a[0, i, fh] = cover, h
            return a
        n = sky.AVERAGE_RUNS
        out = sky.average_runs([g(2, 90, (False, True))] + [g(3 + i, 10 * i) for i in range(n + 1)])
        self.assertEqual(out[0, 0, high], round(np.mean([10 * i for i in range(n)])))
        self.assertEqual(out[0, 1, high], round(np.mean([90] + [10 * i for i in range(n - 1)])))
        self.assertEqual(out[0, :, fh].tolist(), [3, 2], "the forecast hour of the newest run that scores the place")

    def test_newer_runs_join_and_a_missing_one_is_left_out(self):
        t = lambda h: dt.datetime(2026, 12, 14, h, tzinfo=dt.timezone.utc)
        runs = [sky.Run("HRRR", t(h), sky.run_length(t(h))) for h in (21, 20, 19, 18, 17)]
        def build(reader, kind, ymd, run, lead=1.0):
            if run.time.hour == 20:
                raise sky.MissingFile("x")
            return np.zeros((2, 2, len(sky.FIELDS)), dtype=np.uint8), {"last": "2026-12-15T01:50Z", "run": "x"}
        with mock.patch.object(sky, "build_event", side_effect=build), redirect_stdout(io.StringIO()) as log:
            _, meta = sky.build_latest(lambda r: None, "sunset", "2026-12-14", runs[3], runs)
        self.assertEqual([r[11:13] for r in meta["runs"]], ["21", "19", "18", "17"])
        self.assertEqual(meta["run"][11:13], "21")
        self.assertIn("left out HRRR 2026121420", log.getvalue())


if __name__ == "__main__":
    unittest.main()
