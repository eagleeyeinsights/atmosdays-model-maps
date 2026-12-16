"""The agreement table counts what it says it counts (ml/agree.py)."""
import numpy as np

from ml import agree

# The same layout ml/stage2.py saves (the files carry their own column names).
COLS = [f"{s}_{v}" for s in ("gfs", "aifs", "nbm", "ifs", "hrrr") for v in ("t", "td", "ws", "gust", "tcc", "mslp", "p6")] + ["nbm_pop6"]
TRUTH = ["p6", "t", "td", "ws", "gust", "tcc"]


def test_measure_counts_gap_miss_and_inside(tmp_path, monkeypatch):
    monkeypatch.setattr(agree, "MIN_ROWS", 1)
    leads = np.array([24, 96])
    places = 4
    A = np.full((1, 2, places, len(COLS)), np.nan, dtype=np.float32)
    c = {k: i for i, k in enumerate(COLS)}
    # Day 1: GFS 50, European 52, HRRR 51 everywhere (gap 2, middle 51). Day 4: GFS 40, European 47 (gap 7, middle 43.5).
    for m, v in (("gfs", 50), ("ifs", 52), ("hrrr", 51)):
        for k in ("t", "td", "ws"):
            A[0, 0, :, c[f"{m}_{k}"]] = v
    for m, v in (("gfs", 40), ("ifs", 47)):
        for k in ("t", "td", "ws"):
            A[0, 1, :, c[f"{m}_{k}"]] = v
    np.savez_compressed(tmp_path / "s2-2026-01.npz", A=A, days=np.array(["2026-01-01"]), cols=np.array(COLS), leads=leads)
    run = 490896  # hours since 1970 at 2026-01-01 00Z
    T = np.full((2, places, len(TRUTH)), np.nan, dtype=np.float32)
    for k in ("t", "td", "ws"):
        T[0, :, TRUTH.index(k)] = [51, 52, 54, np.nan]   # inside, inside, 3 over; one place not measured
        T[1, :, TRUTH.index(k)] = [43.5, 39, 50, 60]
    np.savez_compressed(tmp_path / "truth-2026-01.npz", T=T, hours=np.array([run + 24, run + 96]), cols=np.array(TRUTH))

    res = agree.measure(str(tmp_path))
    assert res["months"] == ["2026-01"]
    d1 = res["fields"]["temp"]["days1-2"]
    assert d1["models"] == ["gfs", "ifs", "hrrr"] and d1["rows"] == 3
    row = next(r for r in d1["by_gap"] if r["from"] == 2)
    assert row["rows"] == 3 and row["inside"] == round(2 / 3, 3) and row["typical"] == 1.0
    assert all(r["rows"] == 0 for r in d1["by_gap"] if r["from"] != 2)
    d4 = res["fields"]["wind"]["days3-7"]
    assert d4["models"] == ["gfs", "ifs"] and d4["rows"] == 4
    row = next(r for r in d4["by_gap"] if r["from"] == 7)
    assert row["rows"] == 4 and row["inside"] == 0.25   # 43.5 rounds to 44: inside; 39, 50, 60 outside
    assert row["average"] == round((0 + 4.5 + 6.5 + 16.5) / 4, 2)


def test_a_month_without_measured_values_is_skipped(tmp_path):
    A = np.zeros((1, 1, 2, len(COLS)), dtype=np.float32)
    np.savez_compressed(tmp_path / "s2-2026-02.npz", A=A, days=np.array(["2026-02-01"]), cols=np.array(COLS), leads=np.array([24]))
    res = agree.measure(str(tmp_path))
    assert res["months"] == [] and res["fields"]["temp"]["days1-2"]["rows"] == 0
