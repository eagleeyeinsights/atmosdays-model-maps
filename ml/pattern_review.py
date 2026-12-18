"""Reproduce the fixed regional pattern test from local archives."""

import argparse
import json
from pathlib import Path

import numpy as np
from ml import patterns as p
from ml.confidence import FEATURES, LEAD_BUCKETS, F, interval_score


def paired(ref, trial, groups):
    """Use entire periods as the sampling unit. Gains in percent."""
    if not len(ref) or not ref.sum():
        raise ValueError("no paired reference score")
    _, ids = np.unique(groups, return_inverse=True)
    x, y = np.bincount(ids, ref), np.bincount(ids, trial)
    draws = np.random.default_rng(309).integers(0, len(x), (5000, len(x)))
    gain = 100 * (1 - y[draws].sum(1) / x[draws].sum(1))
    return dict(
        n=len(ref),
        blocks=len(x),
        reference=float(ref.mean()),
        candidate=float(trial.mean()),
        gainPct=float(100 * (1 - trial.sum() / ref.sum())),
        ci90=np.percentile(gain, [5, 95]).tolist(),
    )


def report(standard, candidate, X, y, split):
    _, cal, test, group, held = split
    # Tier cutoffs are frozen before the evaluation observations are used.
    cal = cal & np.isfinite(y)
    _, ci, _ = p.predict(standard, candidate, X[cal])
    cuts = np.quantile((ci[:, 1] - ci[:, 0]) / 2, [1 / 3, 2 / 3])
    x, r, g, far = X[test], y[test], group[test], held[test]
    a, b, use = p.predict(standard, candidate, x)
    ok = np.isfinite(r) & np.isfinite(a).all(1) & np.isfinite(b).all(1)
    scores = [interval_score(t[:, 0], t[:, 1], r) for t in (a, b)]

    def sample(mask):
        keep = ok & mask
        if not keep.any():
            return None
        m = paired(scores[0][keep], scores[1][keep], g[keep])
        for k, t in (("ref", a), ("trial", b)):
            m[k + "Coverage"] = float(((r[keep] >= t[keep, 0]) & (r[keep] <= t[keep, 1])).mean())
            m[k + "Width"] = float((t[keep, 1] - t[keep, 0]).mean())
        return m

    lead = x[:, F["lead"]]

    def get(key):
        return x[:, len(FEATURES) + p.NAMES.index(key)]

    by_lead = {name: sample(far & (lead >= lo) & (lead <= hi)) for lo, hi, name in LEAD_BUCKETS}
    regions = {name: sample(far & (get(name) == 1)) for name in p.REGIONS}
    risks = {
        "strongJet": get("ws250_mean") >= 90,
        "lowPressure": get("mslp_mean") <= 1005,
        "thermalContrast": get("thermal_gradient") >= 8,
        "fallingPressure": get("pressure_change") <= -8,
    }
    tiers = np.digitize((b[:, 1] - b[:, 0]) / 2, cuts)
    errors = []
    for i in range(3):
        mask = ok & far & (tiers == i)
        errors.append(float(abs(r[mask]).mean()) if mask.any() else None)
    main = sample(far)
    gates = dict(
        atmosphericData=bool(use[ok & far].any()),
        lowerBound=main["blocks"] == 5 and main["ci90"][0] > 0,
        coverage=all(v and 0.77 <= v["trialCoverage"] <= 0.83 for v in by_lead.values()),
        ordered=all(e is not None for e in errors) and errors[0] < errors[1] < errors[2],
    )
    return dict(
        withheld=main,
        familiar=sample(~far),
        leads=by_lead,
        regions=regions,
        regimes={k: sample(far & v) for k, v in risks.items()},
        missing=int((~ok & far).sum()),
        fallback=int((~use & far).sum()),
        cuts=cuts.tolist(),
        tierMAE=errors,
        gates=gates,
        decision="shadow only" if all(gates.values()) else "retain current ranges",
    )


def run(replay, data, air):
    with np.load(replay) as f:
        split = p.partitions(f["init_utc_hours"], f["held_out"])
        X = np.concatenate(list(p.panel(f, data, air)))
        y = f["observed"][..., 0].ravel() - X[:, F["f_t"]]
    models = [p.train(X, y, *split[:2], names) for names in (list(FEATURES), list(FEATURES) + list(p.NAMES))]
    return report(*models, X, y, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "data", "air"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.replay, args.data, args.air), allow_nan=False, indent=2))
