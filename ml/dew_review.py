"""Frozen Stage 3C dew point replay. Offline, no upload and no tuning."""

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
from ml import mix3b as M
from ml.pattern_review import paired

BLOCKS = (("2025-01-01", "2025-01-19"), ("2025-02-21", "2025-04-01"), ("2025-05-04", "2025-05-25"))
CUTOFF = M._hours(dt.date(2025, 1, 1)) - 24 * M.GAP_DAYS


def split(init, complete):
    labels = np.full(len(init), -1)
    for i, (a, b) in enumerate(BLOCKS):
        lo, hi = [M._hours(dt.date.fromisoformat(k)) for k in (a, b)]
        labels[(init >= lo) & (init <= hi) & complete] = i
    test = np.flatnonzero(labels >= 0)
    expected = np.concatenate(
        [
            np.arange(M._hours(dt.date.fromisoformat(a)), M._hours(dt.date.fromisoformat(b)) + 1, 72)
            for a, b in BLOCKS
        ]
    )
    if not np.array_equal(init[test], expected):
        raise ValueError("requires all 29 archived starts")
    return test, labels[test]


def fit(history, data):
    """Rebuild with the repository learners. No archived full-history model is eligible."""
    import gc

    H = history
    train = np.flatnonzero((H["init"] <= CUTOFF) & H["in_mix"])
    p = np.arange(len(H["lats"])) % M.NEW_EVERY != 0
    copies = M.copy_runs(len(H["init"]))
    local = M.honest_correction(str(data), CUTOFF)
    models = {}
    for raw in (True, False):
        sub = {k: H[k][: train[-1] + 1] for k in ("A", "obs", "init", "urma")}
        ai = None if raw else M.corrected_gfs(local, sub["A"], sub["init"], H["lats"], H["lons"], H["zs"])
        T = M.Tables(sub, ai, H["lats"], H["lons"])
        for arm in ["raw"] if raw else ["stage1", "b3"]:
            models[arm] = M.fit(T, arm, train, p, copies)
        del T, ai
        gc.collect()
    return local, models


def predict(history, local, models, test):
    """Replay healthy inputs and all predeclared outages with the original record rules."""
    H = history
    init = H["init"]
    held = np.arange(len(H["lats"])) % M.NEW_EVERY == 0
    keep = np.unique(np.concatenate([test] + [M.window(init, init[i]) for i in test]))
    for i in test:
        prev = M.window(init, init[i])
        if len(prev) != 10 or init[prev].max() + 48 + 9 >= init[i]:
            raise ValueError("incomplete or premature recent record")
    sub = {k: H[k][keep] for k in ("A", "init", "urma", "obs")}
    tests = np.searchsorted(keep, test)
    result = {}
    for raw in (True, False):
        ai = None if raw else M.corrected_gfs(local, sub["A"], sub["init"], H["lats"], H["lons"], H["zs"])
        T = M.Tables(sub, ai, H["lats"], H["lons"])
        for kind in [None] + [k for k, _ in M.COPIES]:
            places = np.ones(len(held), bool) if kind is None else held
            for arm in ["raw"] if raw else ["stage1", "b3"]:
                if kind and arm == "stage1" and kind not in M.STAGE1_COPIES:
                    result[kind, arm] = result[None, arm][:, :, held]
                    continue
                names = M.ARMS[arm][0]
                part = []
                for i in range(0, len(tests), 5):
                    batch = tests[i : i + 5]
                    xx = T.X[T.rows_of(batch)] if kind is None else T.copy(kind, batch)
                    x = xx[np.tile(places, len(batch) * M.NL)][:, [T.col[k] for k in names]]
                    vals = []
                    for v in ("t", "td"):
                        tree = models[arm][v]
                        if tree.feature_name() != list(names) or tree.current_iteration() != M.ROUNDS:
                            raise ValueError("wrong tree inputs")
                        vals.append(x[:, names.index("base_" + v)] + tree.predict(x, num_threads=5))
                    vals[1] = np.minimum(vals[1], vals[0])
                    part.append(np.column_stack(vals).astype("f4").reshape(len(batch), M.NL, -1, 2))
                result[kind, arm] = np.concatenate(part)
        del T, ai
    return result


def compare(a, b, familiar):
    # Compare the direct estimate at familiar airports as a diagnostic only.
    temp = np.where(familiar | ~np.isfinite(b[..., 0]), a[..., 0], b[..., 0])
    return np.minimum(a[..., 1], temp), np.minimum(b[..., 1], temp)


def evaluate(H, test, blocks, pred):
    init = H["init"][test]
    hold = np.arange(len(H["lats"])) % M.NEW_EVERY == 0
    y = H["obs"][test]
    valid = init[:, None] + M.LEADV
    # Previous readings come from the station series, never a forecast or an analysis.
    lookup = {
        int(t + h): row[:, 1]
        for t, obs in zip(H["init"], H["obs"], strict=False)
        for h, row in zip(M.LEADV, obs, strict=False)
    }
    past = np.array([[lookup[v - 24] for v in run] for run in valid])
    change = y[..., 1] - past

    def sample(ref, val, truth, where):
        mask = np.isfinite(ref) & np.isfinite(val) & np.isfinite(truth) & where
        if not mask.any():
            return None
        a, b = [p[mask] - truth[mask] for p in (ref, val)]
        ids = np.where(mask)[0]
        s = paired(abs(a).astype(float), abs(b).astype(float), blocks[ids])
        s.update(
            bias=[float(v.mean()) for v in (a, b)],
            p95=[float(np.percentile(abs(v), 95)) for v in (a, b)],
            starts=len(np.unique(ids)),
        )
        return s

    def points(k):
        return compare(
            pred[k, "stage1"], M.combine(pred[k, "b3"], pred[k, "raw"]), ~hold if k is None else False
        )

    ref, val = points(None)

    def section(mask):
        return sample(ref, val, y[..., 1], hold & mask)

    main = section(True)
    old = sample(ref, val, y[..., 1], ~hold)
    leads = {k: section(((M.LEADV >= a) & (M.LEADV <= b))[None, :, None]) for a, b, k in M.LEAD_GROUPS}
    weather = dict(
        rise20=section(change >= 20), dry20=section(change <= -20), near=section(y[..., 0] - y[..., 1] <= 2)
    )
    newest = section((init >= init.max() - 41 * 24)[:, None, None])
    missing = {k: sample(*points(k), y[:, :, hold, 1], True) for k, _ in M.COPIES}

    def gate(v):
        return None if not v else dict(gain=v["gainPct"], lo=v["ci90"][0], hi=v["ci90"][1])

    checks = M.gates(
        dict(
            newPlaces=gate(main),
            knownAirports=gate(old),
            byLead={k: gate(v) for k, v in leads.items()},
            without={k: dict(newPlaces=gate(v)) for k, v in missing.items()},
            newest=dict(newPlaces=gate(newest)),
        )
    )
    # A missing era is an untested gate, not a measured regression.
    checks.update(
        sinceModelChange=None,
        moisture=all(v is not None and v["gainPct"] >= 0 for v in weather.values()),
        matchedRangeCheck=None,
    )
    return dict(
        withheld=main,
        familiar=old,
        leads=leads,
        weather=weather,
        missing=missing,
        exclusions=int(len(test) * M.NL * hold.sum() - main["n"]),
        newest=newest,
        blocks=[section((blocks == i)[:, None, None]) for i in range(len(BLOCKS))],
        gates=checks,
        decision="retain original dew point",
        limits="Predates the May 2026 model change. No promotion or range refit.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    H = dict(np.load(args.history / "history.npz"))
    H["A"] = np.load(args.history / "A.npy", mmap_mode="r")
    test, blocks = split(H["init"], H["complete"])
    local, models = fit(H, args.data)
    replay = predict(H, local, models, test)
    print(json.dumps(evaluate(H, test, blocks, replay), indent=2, allow_nan=False))
