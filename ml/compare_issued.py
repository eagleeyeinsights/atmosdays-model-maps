"""Offline paired test for 3C. No fitting, publication or automatic promotion."""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from ml.issued import api
from ml.verify import interval, parse


def compare(pairs, field, ranges, group="unfamiliar"):
    """pairs contains (event ID, first receipt, shadow receipt, archived truth) tuples."""
    seen = set()
    sums = collections.defaultdict(lambda: np.zeros(3))
    coverage = collections.defaultdict(lambda: [0, 0, 0])
    counts = collections.Counter()
    for event, baseline, candidate, truth in pairs:
        run = baseline["run"]
        if not event or run in seen or candidate["run"] != run:
            raise ValueError("each start needs exactly one event and a matched shadow run")
        seen.add(run)
        cutoff = max(parse(baseline["issued"]), parse(candidate["issued"]))
        for sid, site in baseline["sites"].items():
            if site["group"] != group:
                continue
            other = candidate["sites"].get(sid, {})
            if other and other["cell"] != site["cell"]:
                raise ValueError("grid mismatch")
            rows = {r["valid"]: r for r in other.get("rows", [])}
            if len(rows) != len(other.get("rows", [])):
                raise ValueError("duplicate valid time")
            for a in site["rows"]:
                valid = a["valid"]
                b = rows.get(valid, {})
                y = truth["sites"].get(sid, {}).get(valid, {}).get(field)
                if parse(valid) <= cutoff:
                    counts["late"] += 1
                    continue
                if y is None:
                    counts["missingTruth"] += 1
                    continue
                if any(r.get(field) is None for r in (a, b)):
                    counts["missingPoint"] += 1
                    continue
                if ranges:
                    if a[field] != b[field]:
                        raise ValueError("range-only test changed the forecast number")
                    if not all(r.get(field+"Range") for r in (a, b)):
                        counts["missingRange"] += 1
                        continue
                    left, right = [interval(r[field+"Range"], y) for r in (a, b)]
                    scores = left[-1], right[-1]
                    lead = coverage[a["lead"]]
                    lead[0] += left[0]
                    lead[1] += right[0]
                    lead[2] += 1
                else:
                    scores = abs(a[field]-y), abs(b[field]-y)
                if not all(math.isfinite(x) for x in scores):
                    raise ValueError("invalid paired score")
                sums[event] += [*scores, 1]
    if not sums:
        raise ValueError("no matched observations")
    totals = np.array(list(sums.values()))
    left, right, n = totals.sum(axis=0)
    ci = None
    if len(totals) > 1 and left > 0:
        # All sites and all overlapping starts in a weather event travel together.
        draws = np.random.default_rng(31).choice(len(totals), (5000, len(totals)))
        samples = totals[draws].sum(axis=1)
        if np.all(samples[:, 0] > 0):
            ci = np.percentile(100*(1-samples[:, 1]/samples[:, 0]), [5,95]).tolist()
    return dict(field=field, metric="interval score" if ranges else "MAE", group=group,
                pairs=int(n), events=len(totals), exclusions=dict(counts),
                baseline=float(left/n), candidate=float(right/n),
                gainPct=float(100*(1-right/left)) if left else None, event90Pct=ci,
                coverageByLead={h:dict(baseline=a/m, candidate=b/m, n=m) for h,(a,b,m) in coverage.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("design", type=Path, help="JSON list of run, event, week and candidate file")
    parser.add_argument("--field", choices=["t","td","ws","gust"], required=True)
    parser.add_argument("--metric", choices=["range","point"], required=True)
    parser.add_argument("--group", choices=["training","unfamiliar"], default="unfamiliar")
    args = parser.parse_args()

    def load():
        last, truth = None, None
        for item in json.loads(args.design.read_text()):
            if item["week"] != last:
                last = item["week"]
                truth = api("truth/"+last)
            source = api("grid/"+item["run"])
            candidate = json.loads((args.design.parent / item["candidate"]).read_text())
            yield item["event"], source, candidate, truth

    print(json.dumps(compare(load(), args.field, args.metric == "range", args.group), indent=2))
