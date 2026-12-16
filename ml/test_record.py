import datetime as dt
import json
import os
import tempfile
import unittest

import numpy as np

from ml import mix3b, record
from ml.data import LEADS
from ml.stage2 import C, COLS

UTC = dt.timezone.utc
GRID = {"west": -100.0, "south": 30.0, "step": 0.1, "nx": 4, "ny": 3}
LATS, LONS = (a.ravel() for a in np.meshgrid(30 + 0.1 * np.arange(3), -100 + 0.1 * np.arange(4), indexing="ij"))
STATIONS = [{"lat": 30.1, "lon": -99.8}, {"lat": 30.2, "lon": -99.7}, {"lat": 45.0, "lon": -80.0}]


def fake_read(off):
    """Every model `off[model]` degrees too warm against an analysis of 50 °F; the HRRR is missing."""
    def read(day, lats, lons, log=print, hh="00", leads=None):
        A = np.full((len(LEADS), len(lats), len(COLS)), np.nan, dtype=np.float32)
        for h in leads:
            for s, d in off.items():
                for v in ("t", "td", "ws"):
                    A[LEADS.index(h), :, C[f"{s}_{v}"]] = 50 + d
        return A
    return read


def fake_truth(when, lats, lons):
    return np.full((len(lats), 3), 50, dtype=np.float32)


class RecordTests(unittest.TestCase):
    def test_the_window_is_the_ten_runs_three_to_thirty_days_back(self):
        days = record.window_days(dt.date(2026, 12, 14))
        self.assertEqual(len(days), 10)
        self.assertEqual((days[0], days[-1]), (dt.date(2026, 12, 11), dt.date(2026, 11, 14)))
        init = [int(dt.datetime.combine(d, dt.time(), UTC).timestamp() // 3600) for d in days]
        r0 = int(dt.datetime(2026, 12, 14, tzinfo=UTC).timestamp() // 3600)
        self.assertEqual(len(mix3b.window(init + [r0 - 24, r0 - 33 * 24], r0)), 10)  # the same rule the history used

    def test_a_run_waits_until_its_48_hours_are_analysed(self):
        d = dt.date(2026, 12, 10)
        self.assertFalse(record.ready(d, dt.datetime(2026, 12, 12, 8, tzinfo=UTC)))
        self.assertTrue(record.ready(d, dt.datetime(2026, 12, 12, 9, tzinfo=UTC)))

    def test_one_runs_part_and_its_file(self):
        S = record.run_part(dt.date(2026, 12, 1), LATS, LONS, read=fake_read({"gfs": 2, "aifs": -1, "nbm": 0.5, "ifs": 1}), truth=fake_truth,
                            log=lambda m: None)
        self.assertEqual(S.shape, (12, len(record.REC_SRCS), 3, 5))
        bias, miss, n = mix3b.record_values(S)
        g, a, h, b = (mix3b.REC_SRCS.index(k) for k in ("gfs", "aifs", "hrrr", "base"))
        self.assertTrue(np.allclose(bias[:, g], 2) and np.allclose(bias[:, a], -1) and np.allclose(miss[:, a], 1))
        self.assertTrue(np.isnan(bias[:, h]).all())                     # no HRRR that day: no record of it
        self.assertTrue(np.isnan(bias[:, mix3b.REC_SRCS.index("ai")]).all())  # no corrected GFS given
        self.assertTrue(np.allclose(bias[:, b], -0.25))                 # the average of AIFS and NBM
        self.assertTrue(np.allclose(bias[:, record.REC_SRCS.index("rawbase")], 0.5))
        self.assertTrue((n == len(mix3b.REC_LEADS)).all())
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.npz")
            record.save_part(p, S)
            self.assertTrue(np.allclose(record.load_part(p), S, atol=0.02))
            self.assertLess(os.path.getsize(p), 20000)

    def test_nothing_read_is_no_part(self):
        self.assertIsNone(record.run_part(dt.date(2026, 12, 1), LATS, LONS, read=fake_read({}), truth=fake_truth, log=lambda m: None))
        blank = lambda when, lats, lons: np.full((len(lats), 3), np.nan, dtype=np.float32)  # noqa: E731
        self.assertIsNone(record.run_part(dt.date(2026, 12, 1), LATS, LONS, read=fake_read({"gfs": 1}), truth=blank, log=lambda m: None))

    def test_the_daily_job_builds_parts_then_the_record_the_map_reads(self):
        now = dt.datetime(2026, 12, 14, 9, 40, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as d:
            sent = []
            kw = dict(read=fake_read({"gfs": 2, "aifs": -1, "nbm": 1, "ifs": 0, "hrrr": 3}), truth=fake_truth, log=lambda m: None,
                      upload=sent.append, have=lambda name: (os.path.join(d, name) if os.path.exists(os.path.join(d, name)) else None))
            wrote = record.daily(d, STATIONS, GRID, LATS, LONS, now=now, max_parts=4, **kw)
            self.assertEqual(sum(n.startswith("recrun-") for n in wrote), 4)   # a first day is cut off...
            self.assertFalse(any(n.startswith("record-2") for n in wrote))     # ...and writes no half record
            wrote = record.daily(d, STATIONS, GRID, LATS, LONS, now=now, **kw)
            self.assertIn("record-20261214.npz", wrote)
            self.assertIn("record-20261215.npz", wrote)                        # tomorrow's: the run of the 12th is analysed by now
            self.assertEqual(len(sent), len(wrote) + 4)
            again = record.daily(d, STATIONS, GRID, LATS, LONS, now=now, **kw)
            self.assertFalse(any(n.startswith("recrun-") for n in again))      # parts are made once
            rec = record.for_run("2026121412", d, getter=None)
            self.assertEqual(rec["day"], "2026-12-14")
            self.assertEqual(len(rec["runs"]), 10)
            g = mix3b.REC_SRCS.index("gfs")
            self.assertTrue(np.allclose(rec["bias"][:, g], 2, atol=0.02) and np.allclose(rec["nat_bias"][g], 2, atol=0.02))
            self.assertTrue((rec["n"] == 80).all())
            with open(os.path.join(d, "record-latest.json")) as f:
                latest = json.load(f)
            self.assertEqual(latest["miss"]["hrrr"]["t"], 3.0)
            # the inputs the trees get on the map: one value per cell, the row's own half of the day
            sun = np.full((1, 2, 12), 3.0, dtype=np.float32)
            f = record.record_inputs(rec, sun)
            raw = record.record_inputs(rec, sun, raw=True)
            self.assertEqual(set(raw), set(mix3b.RAW_REC + mix3b.RAW_NAT))
            np.testing.assert_allclose(raw["rb_base_ws"], 2/3, atol=0.02)
            np.testing.assert_allclose(f["rb_base_ws"], 0, atol=0.02)
            self.assertFalse(record.valid({**rec, "runs": [rec["runs"][0]] * 10}, now.date(), 12))
            self.assertFalse(record.valid(rec, now.date(), 13))
            self.assertEqual(set(f), set(mix3b.REC + mix3b.NAT))
            self.assertTrue(np.allclose(f["rb_gfs_t"], 2, atol=0.02) and np.allclose(f["nat_rm_aifs_td"], 1, atol=0.02))
            self.assertTrue(all(np.isnan(v).all() for v in record.record_inputs(None, sun).values()))

    def test_a_run_reads_a_record_up_to_two_days_old_and_then_none(self):
        with tempfile.TemporaryDirectory() as d:
            S = np.ones((12, len(record.REC_SRCS), 3, 5), dtype=np.float32)
            record.save_record(os.path.join(d, record.record_name(dt.date(2026, 12, 12))), [S] * 5, record.airport_cells(STATIONS, GRID),
                               dt.date(2026, 12, 12), record.window_days(dt.date(2026, 12, 12))[:5])
            none = lambda url, tries=2: (_ for _ in ()).throw(OSError("404"))  # noqa: E731
            self.assertEqual(record.for_run("2026121400", d, getter=none, log=lambda m: None)["day"], "2026-12-12")
            self.assertIsNone(record.for_run("2026121500", d, getter=none, log=lambda m: None))

    def test_airports_outside_the_grid_are_left_out(self):
        self.assertEqual(list(record.airport_cells(STATIONS, GRID)), [1 * 4 + 2, 2 * 4 + 3, -1])


if __name__ == "__main__":
    unittest.main()
