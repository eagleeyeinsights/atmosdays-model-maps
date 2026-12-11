"""Checks for the ensemble archive's own arithmetic (no downloads)."""
import datetime as dt

import numpy as np

from ml import ensarchive as ea


def test_wanted_runs_history_and_live():
    now = dt.datetime(2026, 12, 13, 20)
    runs = ea.wanted_runs("aifs", now)
    assert runs == sorted(runs, reverse=True)
    assert "2026121318" not in runs and "2026121312" in runs  # complete 7 hours after
    assert "2026121306" in runs and "2026121106" in runs
    old = [r for r in runs if r < "20261211"]
    assert all(r.endswith("00") for r in old)
    assert min(old) >= "20250701"
    # history days match the stage 2 days (every third day from 2024-03-01)
    d0 = dt.date(2024, 3, 1)
    assert all((dt.datetime.strptime(r[:8], "%Y%m%d").date() - d0).days % 3 == 0 for r in old)
    assert all(r[:8] >= "20261211" for r in ea.wanted_runs("hgefs", now))
    assert ea.release_of("2025070100") == "ens-2025-07"


def test_member_stats_and_chances():
    M = np.arange(31, dtype=np.float32)[:, None, None, None] * np.ones((31, 4, 4, 3), np.float32)
    M[0, 0, 0, 0] = np.nan
    have = np.isfinite(M[:, :, 0, 0]).sum(0)
    out = ea.aigefs_pack(M, have)
    P = out["P"].reshape(4, 3, 4, 5)  # lead, place, var, stat
    assert abs(P[1, 0, 0, 0] - 15) < 1e-4 and abs(P[1, 0, 0, 3] - 15) < 1e-4
    assert abs(P[1, 0, 0, 1] - np.std(np.arange(31))) < 0.01
    assert out["members"].tolist() == [30, 31, 31, 31]
    ch = out["chances"]
    assert ch.shape == (4, 3, len(ea.AI_CHANCE_COLS))
    # 6-hour rain >= 25.4 mm: members 26..30 of 31 -> 16%
    assert ch[1, 0, 4] == 16
    # 24-hour rain only from the fourth lead on
    assert ch[0, 0, 5] == 255 and ch[3, 0, 5] < 255


def test_window():
    assert ea.window("24-48") == (24, 48) and ea.window("36") == (36, 36)


def test_shares():
    assert ea.share_of("aifs", "2026121100", 3) == 0 and ea.share_of("ifsgust", "2025070400", 3) == 0
    noaa = {ea.share_of(f, r, 3) for f in ("gefs", "aigefs") for r in ea.wanted_runs("gefs")}
    assert noaa == {1, 2}
