import datetime as dt
from unittest import TestCase, mock

import numpy as np

from ml import operational_aigefs as op


class OperationalTests(TestCase):
    def test_ready_and_distinct(self):
        now = dt.datetime(2026, 12, 18, 19, 29, tzinfo=dt.timezone.utc)
        self.assertEqual(list(op.wanted(now)), ["2026121800", "2026121712", "2026121700"])
        self.assertEqual(next(op.wanted(now + dt.timedelta(minutes=1))), "2026121812")
        self.assertEqual(op.ea.asset_of(op.FEED, "2026121812"), "aigefs_op-2026121812.npz")
        self.assertIn("/aigefs/prod/aigefs.20261218/12/mem030/", op.url("2026121812", 30, 384))

    def test_bad_grib(self):
        for data in (b"", b"GRIB", b"unavailable"):
            with self.assertRaises(ValueError):
                op.read_fields(data, "2026121812", 0, 6, [], [])

    def test_complete_and_missing(self):
        def sample(blob, run, member, lead, lat, lon):
            return np.array([[member + 20], [3], [1000], [member]], dtype=np.float32)

        with mock.patch.object(op.ea, "LEADS_AIGEFS", [6, 12, 18, 24]), \
                mock.patch.object(op.ea, "noaa_get", return_value=b""), \
                mock.patch.object(op, "read_fields", side_effect=sample) as read:
            result = op.collect("2026121812", [30], [-100])
            self.assertEqual(result["members"].tolist(), [31]*4)
            self.assertEqual(result["chances"][0, 0, 8], 42)  # 13/31 at or below freezing
            self.assertEqual(result["chances"][3, 0, 7], 77)  # 24/31 reach 25.4 mm
            self.assertEqual(result["chances"][2, 0, 7], 255)
            self.assertEqual(result["p6_members"][30, :, 0].tolist(), [30]*4)
            read.side_effect = op.ea.Missing("late")
            with self.assertRaises(op.ea.Missing):
                op.collect("2026121812", [30], [-100])

    def test_no_overwrite(self):
        with mock.patch.object(op, "wanted", return_value=["2026121812"]), \
                mock.patch.object(op.Path, "read_text", return_value="[]"), \
                mock.patch.object(op, "load_places", return_value=(range(1906), range(1906))), \
                mock.patch.object(op, "gh", return_value='{"assets":[{"name":"aigefs_op-2026121812.npz"}]}') as gh, \
                mock.patch.object(op, "collect") as collect:
            op.main()
            collect.assert_not_called()
            self.assertEqual(gh.call_count, 1)
