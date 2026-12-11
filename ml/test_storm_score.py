import datetime as dt

import numpy as np

from ml import storm_score as ss


def _storms(shape=(120, 160), every=20, size=4, amount=0.6):
    f = np.zeros(shape, np.float32)
    for r in range(10, shape[0] - size, every):
        for c in range(10, shape[1] - size, every):
            f[r:r + size, c:c + size] = amount
    return f


def test_cells_and_gaps_tell_storms_from_a_smear():
    storms = _storms(every=12)                                        # storms 4 pixels wide, 8 dry pixels between
    smear = np.full(storms.shape, float(storms.mean()), np.float32)   # the same rain spread evenly
    assert ss.cells(storms) == 9 * 13 and ss.cells(smear) == 0         # the smear never reaches 0.1 in/h
    assert ss.gap_share(storms) > 0.5 and ss.gap_share(smear) < 0.01
    assert ss.gap_share(np.zeros((50, 50))) is None


def test_summary_reads_heavy_area_error_and_placement():
    obs = [_storms()]
    same = ss.score_maps([obs[0].copy()], obs)
    weak = ss.score_maps([obs[0] * 0.5], obs)                          # cores cut in half: 0.3 in/h, under the 0.5 line
    moved = ss.score_maps([np.roll(obs[0], 10, axis=1)], obs)          # every storm 10 pixels off
    runs = [{"run": "2026120112", "hrrr": moved, "ai": weak, "observed": ss.score_maps(obs, None)}]
    s = ss.summary(runs)
    assert s["runs"] == 1 and s["maps"] == 1 and s["observed"]["cells"] == 48
    assert s["ai"]["heavyArea"]["0.5"] == 0 and s["ai"]["heavyArea"]["0.25"] == 1
    assert s["hrrr"]["heavyArea"]["0.5"] == 1                          # moved storms: same areas, worse placement
    assert s["ai"]["placement"]["0.1"] == 1 and s["hrrr"]["placement"]["0.1"] < 0.5
    assert s["ai"]["amountError"] > 0 and ss.summary([{**runs[0], "ai": same}])["ai"]["amountError"] == 0
    two = ss.summary(runs + [{**runs[0], "run": "2026120312"}])
    assert two["runs"] == 2 and two["maps"] == 2 and two["observed"]["cells"] == 48 and two["to"] == "2026120312"
    assert ss.summary([]) == {}


def test_runs_to_score_skips_what_is_done():
    today = dt.date(2026, 12, 11)
    assert ss.runs_to_score(today, set()) == ["2026120812", "2026120612", "2026120412", "2026120212"]
    assert ss.runs_to_score(today, {"2026120612"}) == ["2026120812", "2026120412", "2026120212"]
    assert ss.valid_time("2026123112", 15) == "2027010103"


def test_update_keeps_old_runs_and_adds_new():
    obs = ss.score_maps([_storms()], None)
    rec = lambda run: {"run": run, "hrrr": ss.score_maps([_storms()], [_storms()]), "ai": ss.score_maps([_storms()], [_storms()]), "observed": obs}  # noqa: E731
    old, ss.score_run = ss.score_run, lambda run, log=print: rec(run) if run != "2026120412" else None
    try:
        rep = ss.update({"runs": [rec("2026112812")]}, ["2026120212", "2026120412"], log=lambda m: None)
    finally:
        ss.score_run = old
    assert [r["run"] for r in rep["runs"]] == ["2026112812", "2026120212"]
    assert rep["latest"]["runs"] == 1 and rep["all"]["runs"] == 2 and rep["all"]["ai"]["heavyArea"]["1.0"] is None
