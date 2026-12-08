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
        return np.zeros((2, 2, len(sky.FIELDS)), dtype=np.uint8), {"cells": 4, "first": None, "last": None, "run": "x", "fields": [f[0] for f in sky.FIELDS]}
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


if __name__ == "__main__":
    unittest.main()
