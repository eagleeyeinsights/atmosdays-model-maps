"""Score first-issued forecasts. Only aggregate statistics may leave private storage."""
import argparse
import csv
import datetime as dt
from http.client import IncompleteRead
import io
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

from ml.issued import HOUR, SITES, UTC, api, start

DAY = 24 * HOUR
FIELDS = {"t": ("tempF", "tempRangeF"), "ws": ("windMph", "windRangeMph"),
          "td": ("dewF", None), "gust": ("gustMph", "gustRangeMph")}
parse = dt.datetime.fromisoformat


def readings(text):
    """Closest routine METAR in [-30,+30) minutes. Hour boundaries are UTC."""
    best = {}
    rows = csv.DictReader(io.StringIO(text))
    if not {"station", "valid", "tmpf", "dwpf", "sknt"} <= set(rows.fieldnames or []):
        raise ValueError("invalid IEM response")
    for r in rows:
        stamp = parse(r["valid"]).replace(tzinfo=UTC)
        hour = (stamp + HOUR / 2).replace(minute=0, second=0, microsecond=0)
        sid = r["station"].strip()
        key = ("K"+sid if len(sid) == 3 else sid, hour)
        distance = abs(stamp - hour)
        if key in best and best[key][0] <= distance:
            continue
        obs = {}
        for col, name, a, b in (("tmpf", "t", -120, 150), ("dwpf", "td", -130, 110), ("sknt", "ws", 0, 250)):
            try:
                v = float(r[col])
            except (TypeError, ValueError):
                continue
            if a <= v <= b:
                obs[name] = v * 1.150779448 if col == "sknt" else v
        if obs.get("td", -999) > obs.get("t", 999) + 2:
            del obs["td"]
        best[key] = distance, obs
    return {k: v for k, (_, v) in best.items()}


def airports(sites, begin, end):
    opts = dict(data=["tmpf", "dwpf", "sknt"], tz="Etc/UTC", format="onlycomma", report_type=3)
    for i, day in enumerate([begin, end], 1):
        opts.update({k+str(i): getattr(day, k) for k in ("year", "month", "day")})
    out = {}
    from ml.station_identity import RETIRED
    ids = sorted(set(sites) - RETIRED)
    for i in range(0, len(ids), 24):
        opts["station"] = [s[1:] for s in ids[i:i+24]]
        url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(opts, doseq=True)
        for delay in (4, 15, 45):
            time.sleep(delay)
            try:
                with urllib.request.urlopen(url, timeout=90) as r:
                    batch = readings(r.read().decode())
                if batch:
                    out.update({k: v for k, v in batch.items() if k[0] not in RETIRED})
                    break
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    retry = exc.headers.get("Retry-After", "")
                    time.sleep(int(retry) if retry.isdigit() and int(retry) <= 300 else 60)
            except (OSError, ValueError, IncompleteRead):
                pass
        else:
            print("::warning::Airport observation batch unavailable")
    return out


def add_gusts(obs, sites, times):
    import numpy as np
    from ml.stage2 import TC, truth_hour
    lat, lon = (np.array([s[k] for s in sites.values()]) for k in ("lat", "lon"))
    for when in sorted(times):
        values = truth_hour(when, lat, lon, rain=False)[:, TC["gust"]]
        for sid, v in zip(sites, values):
            if 0 <= v <= 300:
                obs.setdefault((sid, when), {})["gust"] = float(v)


def interval(edges, y):
    lo, hi = edges
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("invalid range")
    distance = max(0, lo-y, y-hi)
    return int(distance == 0), hi-lo, hi-lo + 10 * distance


def metrics(c):
    def mean(key, count):
        return round(c[key]/c[count], 4) if c[count] else None
    return {**{k: c[k] for k in ("scheduled", "alreadyValid", "missingPoint", "missingTruth",
                                 "missingRange", "paired", "scored", "inside")},
            "mae": mean("error", "paired"), "coverage": mean("inside", "scored"),
            "width": mean("width", "scored"), "intervalScore": mean("score", "scored")}


class Report:
    def __init__(self, obs, week="local"):
        self.week = week
        self.obs = obs
        self.stats = defaultdict(Counter)
        self.availability = Counter()
        self.bias = defaultdict(list)
        self.reasons = Counter()
        self.station_stats = defaultdict(Counter)

    def add(self, run, site, issued, when, product, field, value, edges, tier, y, zone=UTC, lead=None):
        counts = Counter(scheduled=1)
        if when <= issued:
            counts["alreadyValid"] = 1
        elif value is None:
            counts["missingPoint"] = 1
        else:
            if edges is None and field != "td":
                counts["missingRange"] = 1
            if y is None:
                counts["missingTruth"] = 1
            else:
                counts.update(paired=1, error=abs(value-y))
                if edges is not None:
                    inside, width, score = interval(edges, y)
                    counts.update(scored=1, inside=inside, width=width, score=score)
        season = ("winter", "spring", "summer", "fall")[when.astimezone(zone).month % 12 // 3]
        if when > issued:
            actual = math.ceil((when - issued)/DAY)
            self.stats[product, field, "dayFromIssue", str(actual)].update(counts)
        lead = lead or int((when - start(run))/HOUR)
        for axis, name in (("total", "all"), ("tier", tier or "unrated"), ("lead", lead),
                           ("cycle", run[-2:]+"Z"), ("season", season), ("group", site["group"]),
                           ("day", min(10, math.ceil(lead/24)))):
            self.stats[product, field, axis, str(name)].update(counts)

    def grid(self, receipt):
        run, issued = receipt["run"], parse(receipt["issued"])
        self.availability["published"] += 1
        from ml.station_identity import RETIRED
        for sid, site in receipt["sites"].items():
            if sid in RETIRED:
                continue
            for row in site["rows"]:
                when = parse(row["valid"])
                obs = self.obs.get((sid, when), {})
                if when > issued and "t" in obs and row["t"] is not None and site["card"]:
                    self.bias[sid, when].append(obs["t"]-row["t"])
                long_range = row.get("product") == "extended"
                for k in (("t","ws") if long_range else FIELDS):
                    if when > issued and row[k] is not None and k in obs:
                        self.station_stats[sid, k]["pairs"] += 1
                        self.station_stats[sid, k]["error"] += abs(row[k] - obs[k])
                        if row.get(k+"Range") is not None:
                            self.station_stats[sid, k]["scored"] += 1
                            self.station_stats[sid, k]["inside"] += interval(row[k+"Range"], obs[k])[0]
                    for name in (k+"Reason", k+"Missing"):
                        if row.get(name):
                            self.reasons[k + "/" + row[name]] += 1
                    self.add(run, site, issued, when, "extended" if long_range else "grid", k, row[k], row.get(k+"Range"),
                             row.get(k+"Tier"), obs.get(k))

    def card(self, snapshot, site):
        card = snapshot["card"]
        sid, run, issued = snapshot["id"], snapshot["run"], parse(snapshot["issued"])
        zone = ZoneInfo(card["timeZone"])
        self.availability["cards"] += 1
        if card.get("timeZoneApprox"):
            self.availability["approximateZone"] += 1

        def point(row, product, fields):
            when = parse(row["time"])
            for k in fields:
                value, edges = FIELDS[k]
                self.add(run, site, issued, when, product, k, row.get(value), row.get(edges),
                         row.get("confidence") if k == "t" else None, self.obs.get((sid, when), {}).get(k), zone)
        for row in card["rows"]:
            point(row, "card", FIELDS)
        for row in card.get("extended", []):
            point(row, "extendedCard", ("t","ws"))
        times = [parse(h["time"]) for d in card["days"] for h in d["hours"]]
        self.availability["missingCardHours"] += sum(
            max(0, int((b-a)/HOUR)-1) for a, b in zip(times, times[1:]))
        for day in card["days"]:
            for h in day["hours"]:
                if not h["anchor"]:
                    point(h, "interpolated", ("t", "td", "ws"))
            for field, code, pick, daylight, value, edges in (
                ("high", "t", max, True, "hiF", "hiRangeF"),
                ("low", "t", min, False, "loF", "loRangeF"),
                ("windMax", "ws", max, day["isDaytime"], "windMph", "windRangeMph"),
                ("gustMax6h", "gust", max, None, "gustMph", "gustRangeMph")):
                if day.get(value) is None:
                    continue
                period = [parse(h["time"]) for h in day["hours"] if daylight is None or h["isDaytime"] == daylight]
                # Require both boundaries, no hourly holes, and the entire forecast still in the future.
                # Use elapsed UTC hours across DST and the exact local day/night flags the card displayed.
                if (not period or period[0] <= issued or period[0]-HOUR not in times or period[-1]+HOUR not in times
                        or any(b-a != HOUR for a, b in zip(period, period[1:]))):
                    self.availability["partial/"+field] += 1
                    continue
                if code == "gust":
                    # The card assigns the 6h piece to the window containing its midpoint.
                    period = [t+3*HOUR for t in period if (t.hour+3) % 6 == 0]
                values = [self.obs.get((sid, t), {}).get(code) for t in period]
                y = pick(values) if values and None not in values else None
                self.add(run, site, issued, period[-1], "daily", field, day[value], day.get(edges),
                         day.get("confidence") if code == "t" else None, y, zone)

    def result(self):
        return dict(availability=dict(self.availability), reasons=dict(self.reasons),
                    stations=[dict(station=sid, field=k, paired=c["pairs"], mae=round(c["error"]/c["pairs"], 4),
                                   scored=c["scored"], coverage=round(c["inside"]/c["scored"], 4) if c["scored"] else None)
                              for (sid, k), c in sorted(self.station_stats.items())],
                    scores=[dict(product=p, field=k, by=axis, group=name, **metrics(c))
                            for (p, k, axis, name), c in sorted(self.stats.items())])

    def tuning(self, previous, now):
        # Aggregate all runs at a valid hour before averaging within a day, as on the website.
        since = (now - 30*DAY).isoformat()
        # Adjacent issue weeks share valid hours. Preserve both contributions on a retry.
        weeks = {week: {k: v for k, v in hours.items() if k[5:] >= since}
                 for week, hours in previous.get("weeks", {}).items()}
        weeks[self.week] = {sid+"/"+t.isoformat(): [sum(values), len(values)]
                            for (sid, t), values in self.bias.items() if now - 30*DAY < t < now}
        weeks = {w: rows for w, rows in weeks.items() if rows}
        hours = defaultdict(lambda: [0, 0])
        for rows in weeks.values():
            for key, (total, count) in rows.items():
                hours[key][0] += total
                hours[key][1] += count
        daily = defaultdict(list)
        for key, (total, count) in hours.items():
            daily[key[:15]].append(total/count)
        sites = {}
        for sid in SITES:
            days = [statistics.mean(v) for k, v in daily.items() if k.startswith(sid+"/")]
            if days:
                sites[sid] = dict(days=len(days), biasF=round(statistics.mean(days), 1))
        return dict(sites=sites, weeks=weeks, asOf=now.isoformat())


def summary(report):
    lines = ["### AtmosDays AI | Issued forecast checks", "",
             "Counts: " + json.dumps(report["availability"]), "",
             "| Product | Field | Pairs | Ranges | Missing ranges | Coverage | Width | Interval score | MAE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["scores"]:
        if r["by"] == "total":
            lines.append("| " + " | ".join(str(r[k]) if r[k] is not None else "–" for k in
                         ("product","field","paired","scored","missingRange","coverage","width","intervalScore","mae")) + " |")
    lines += ["", "Lower interval scores reward useful narrow ranges and penalize misses.",
              "Coverage is a fraction. Temperature uses °F and wind uses mph.",
              "Hourly and daily estimates are scored separately. Dew point has no published range.",
              "Small samples are descriptive only. No model is changed by this check."]
    storm = report.get("storms")
    if storm and "rain" in storm:
        lines += ["", "### Issued hourly storm check", "",
                  f"Run {storm['run']} UTC, {storm['sites']} airport pixels. "
                  f"First full future hour +{storm['firstFullHour']}. "
                  f"{len(storm['absent'])} absent, {len(storm['standIn'])} stand-ins, "
                  f"{len(storm['missingQpe'])} missing rain analyses, {len(storm['missingScan'])} missing scans.",
                  "", "| Lead | Rain pairs | AI / HRRR CSI at 0.1 in | Radar pairs | AI / HRRR CSI at 40 dBZ |",
                  "|---|---:|---|---:|---|"]
        for band in ("1-6", "7-12", "13-24", "25-36", "37-48"):
            cells = [band]
            for key, threshold in (("rain", "0.1"), ("radar", "40")):
                a, b = [storm[key][src][band][threshold] for src in ("ai", "hrrr")]
                values = ["–" if r["csi"] is None else str(r["csi"]) for r in (a, b)]
                cells.extend([str(a["pairs"]), " / ".join(values)])
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "Radar excludes missing and uncovered MRMS pixels. CSI counts hits divided by hits, misses and false alarms combined."]
    return "\n".join(lines)


def verify(begin, now, publish=False):
    if begin + 15*DAY > now:
        raise ValueError("allow seven days of starts, seven days of forecasts and one day for observations")
    receipts, previews, sites, times = [], [], {}, set()
    missing = []
    for i in range(14):
        run = (begin + 12*i*HOUR).strftime("%Y%m%d%H")
        r = api("grid/"+run)
        if r.get("status") != "issued":
            missing.append([run, r.get("status", "no-receipt")])
            continue
        receipts.append(r)
        if run.endswith("00") and "mapCoverage" in r:
            try:
                preview = api("shadow/" + run)
                if (preview.get("mode") == "verification-only" and preview.get("run") == run
                        and preview.get("baselineSha256") == r["sha256"]):
                    times.update(parse(row["valid"]) for site in preview["sites"].values() for row in site["rows"])
                    previews.append(preview)
            except Exception as exc:
                print(f"::warning::Private comparison unavailable ({type(exc).__name__})")
        for sid, site in r["sites"].items():
            sites[sid] = site
            times.update(parse(row["valid"]) for row in site["rows"])
    stop = max(times, default=begin + 14*DAY) + DAY
    if stop > now:
        raise ValueError("extended observations still pending")
    obs = airports(sites, begin, stop) if sites else {}
    if sites:
        add_gusts(obs, sites, times)
    report = Report(obs, begin.date().isoformat())
    report.availability.update(scheduledRuns=14, missingReceipts=len(missing))
    for r in receipts:
        report.grid(r)
        for sid, site in r["sites"].items():
            if site["card"]:
                card = api(f"card/{r['run']}/{sid}")
                if card.get("missing") or card.get("gridSha256") != r["sha256"]:
                    report.availability["missingCard"] += 1
                else:
                    report.card(card, site)
    result = dict(**report.result(), missingRuns=missing, week=begin.date().isoformat(),
                  asOf=now.isoformat(), truth="IEM routine airport METAR, NOAA URMA gust analysis")
    result["delivery"] = [
        dict(run=r["run"], issued=r["issued"], ensembleFiles=r.get("ensembleFiles"),
             spotCoverage=r.get("spotCoverage"), mapCoverage=r.get("mapCoverage"),
             radarCoverage=(r.get("storms") or {}).get("radarCoverage"))
        for r in receipts]
    from ml.storm_verification import issued_rain
    result["issuedRain"] = issued_rain(receipts, now)
    if previews:
        # This independent report has no input into tuning, customer forecasts or live scores.
        check = Report(obs)
        for preview in previews:
            check.grid(preview)
        rain = issued_rain(previews, now)
        for group in rain.values():
            group["candidate"] = group.pop("published")
        result["privatePreview"] = dict(
            runs=[{k: row.get(k) for k in ("run","issued","baselineIssued","packageSha256",
                                             "changedBaselineRows","spotCoverage","mapCoverage")} for row in previews],
            scores=check.result()["scores"], rain=rain)
    # The first available 12Z cycle per week bounds the MRMS download and decode cost.
    sample = next((r for r in receipts if r.get("storms") and r["run"].endswith("12")), None)
    if sample:
        try:
            from ml import storm_verification
            result["storms"] = storm_verification.verify(sample)
        except Exception as exc:
            result["storms"] = dict(run=sample["run"], error=type(exc).__name__)
            print("::warning::Issued storm verification unavailable")
    if publish:
        # Pin the matched values so future pattern comparisons can use exactly the same truth.
        if obs:
            truth = {sid: {} for sid in sites}
            for (sid, when), data in obs.items():
                if sid in truth and (when in times or sites[sid]["card"]):
                    truth[sid][when.isoformat()] = data
            api("truth/"+begin.strftime("%Y%m%d00"), dict(asOf=now.isoformat(), sites=truth))
        api("report/"+begin.strftime("%Y%m%d00"), result)
        if report.bias and now - begin < 30 * DAY:
            api("tuning", report.tuning(api("tuning"), now))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--week", help="first UTC date, YYYY-MM-DD")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    now = dt.datetime.now(UTC)
    latest = now.replace(hour=0, minute=0, second=0, microsecond=0) - 18*DAY
    begin = start(args.week.replace("-", "")+"00") if args.week else latest - latest.weekday()*DAY
    result = verify(begin, now, args.publish)
    Path("verification-report.json").write_text(json.dumps(result, indent=2))
    print(summary(result))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(summary(result))
    if result["availability"].get("missingReceipts") or result["availability"].get("missingCard"):
        print("::warning::Incomplete issuance record. Inspect private report for missing cycles or cards.")
    if not result["scores"] or not any(r["paired"] for r in result["scores"]):
        raise SystemExit("No verified cases yet. Check receipt dates and observation feeds.")
