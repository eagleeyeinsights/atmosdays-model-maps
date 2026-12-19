"""Verify hourly simulation samples at public airport pixels, separately from reconstructed maps."""
import datetime as dt
import gzip
import re
from functools import lru_cache

import numpy as np

from ml import issued, storm_grid, storm_score

COMPOSITE = "MergedReflectivityQCComposite_00.50"
BANDS = [(1, 6), (7, 12), (13, 24), (25, 36), (37, 48)]


def pixels(ar, sites):
    return (np.array([np.abs(ar.lats - site["lat"]).argmin() for site in sites]),
            np.array([np.abs(ar.lons - site["lon"]).argmin() for site in sites]))


def sample(field, ar):
    if field is None or ar is None:
        return None
    return [float(x) if np.isfinite(x) else None for x in field[pixels(ar, issued.SITES.values())]]


def frame(f, pics, ar):
    """Collect only the displayed layers after successful map writes, before palette quantization."""
    g = f["storm"]
    row = dict(source=g["from"], rain=sample(g["rate"], ar), rawRain=g.get("rawRain"))
    if "radar" in pics:
        row.update(radar=sample(f["refc"], ar), rawRadar=f.get("rawRadar"))
    if "stormnear" in pics:
        row["near"] = sample(f["near_px"], ar)
    return row


@lru_cache(maxsize=8)
def scans(day):
    from render_models import get
    base = storm_score.MRMS.removesuffix("/CONUS")
    listing = get(f"{base}/?list-type=2&prefix=CONUS/{COMPOSITE}/{day}/", tries=2)
    return [(dt.datetime.strptime(k.split("_")[-1].split(".")[0], "%Y%m%d-%H%M%S").replace(tzinfo=issued.UTC),
             f"{base}/{k}") for k in re.findall(r"<Key>(.*?)</Key>", listing.decode())]


def radar_truth(valid, ar, indices):
    """Nearest 1 km composite within 60 seconds. Exclude both missing and no-coverage codes."""
    from render_models import decode, get
    t = issued.start(valid)
    days = {(t + dt.timedelta(seconds=s)).strftime("%Y%m%d") for s in (-60, 60)}
    choices = [(abs((v-t).total_seconds()), v, url) for day in days for v, url in scans(day)
               if abs((v-t).total_seconds()) <= 60]
    if not choices:
        raise LookupError("no matching radar scan")
    _, v, url = min(choices)
    z = decode(gzip.decompress(get(url, tries=2))).sample(ar, order=0)[indices]
    return np.where(z <= -99, np.nan, z), int((v-t).total_seconds())


def events(pred, obs, ok):
    hit = int((ok & pred & obs).sum())
    miss = int((ok & ~pred & obs).sum())
    false = int((ok & pred & ~obs).sum())
    n = hit + miss + false
    return dict(pairs=int(ok.sum()), hits=hit, misses=miss, falseAlarms=false,
                csi=round(hit/n, 5) if n else None)


def timing(f, o, ok, threshold=.01):
    """First, strongest and last wet hour in a complete window. Keep misses and false alarms."""
    complete = ok.all(axis=0)
    a, b = f >= threshold, o >= threshold
    r = events(a.any(axis=0), b.any(axis=0), complete)
    both = complete & a.any(axis=0) & b.any(axis=0)
    for name, delta in (
        ("first", a.argmax(axis=0) - b.argmax(axis=0)),
        ("peak", f.argmax(axis=0) - o.argmax(axis=0)),
        ("last", b[::-1].argmax(axis=0) - a[::-1].argmax(axis=0)),
    ):
        d = delta[both]
        r[name] = dict(maeHours=round(float(np.abs(d).mean()), 3),
                       biasHours=round(float(d.mean()), 3),
                       withinOne=int((np.abs(d) <= 1).sum())) if d.size else None
    return r


def evolution(f, o, ok, threshold):
    a, b = f >= threshold, o >= threshold
    good = ok[1:] & ok[:-1]
    return dict(develop=events(~a[:-1] & a[1:], ~b[:-1] & b[1:], good),
                persist=events(a[:-1] & a[1:], b[:-1] & b[1:], good),
                dissipate=events(a[:-1] & ~a[1:], b[:-1] & ~b[1:], good))


def compare(forecasts, obs, thresholds, first=1, rain=True):
    """Arrays are [initialization lead 1..48, sample]. Score all sources on identical pixels."""
    ok = np.isfinite(obs)
    for f in forecasts.values():
        ok &= np.isfinite(f)
    ok[:first-1] = False
    out = {}
    for name, f in forecasts.items():
        scores = {}
        for lo, hi in BANDS:
            s = slice(lo-1, hi)
            row = {str(t): events(f[s] >= t, obs[s] >= t, ok[s]) for t in thresholds}
            if rain and ok[s].any():
                row["maeIn"] = round(float(np.abs(f[s]-obs[s])[ok[s]].mean()), 6)
            scores[f"{lo}-{hi}"] = row
        scores["changes"] = evolution(f, obs, ok, thresholds[1])
        if rain and first <= 48:
            s = slice(first-1, None)
            scores["timing"] = timing(f[s], obs[s], ok[s])
        out[name] = scores
    return out


def nearby_truth(qpe, indices):
    # Require a fully measured neighborhood before counting either a hit or a dry hour.
    mask = storm_grid.within(qpe >= storm_grid.NEAR_RATE)
    missing = storm_grid.within(~np.isfinite(qpe))
    return np.where(missing[indices], np.nan, mask[indices].astype(float))


def reliability(pct, obs):
    ok = np.isfinite(pct) & np.isfinite(obs) & (pct >= 0) & (pct <= 100)
    p, y = pct[ok] / 100, obs[ok]
    bins = []
    index = np.minimum((10*p).astype(int), 9)
    for i in range(10):
        k = index == i
        if k.any():
            bins.append(dict(n=int(k.sum()), forecast=round(float(p[k].mean()), 4),
                             observed=round(float(y[k].mean()), 4)))
    return dict(n=len(p), brier=round(float(np.mean((p-y)**2)), 6) if p.size else None, bins=bins)


def verify(receipt):
    """One first publication. Never grade any part of an accumulation that predates issuance."""
    from render_models import area
    run, record = receipt["run"], receipt["storms"]
    ar = area("conus")
    ids = record["sites"]
    ij = pixels(ar, [receipt["sites"][sid] for sid in ids])
    init = issued.start(run)
    release = dt.datetime.fromisoformat(receipt["issued"])
    age = (release-init).total_seconds()/3600
    if age < 0 or record["version"] != 1:
        raise ValueError("invalid storm receipt")
    first = int(np.ceil(age))+1
    keys = ("rawRain", "rain", "rawRadar", "radar", "near", "truth", "echo", "observedNear")
    a = {k: np.full((48, len(ids)), np.nan) for k in keys}
    result = dict(run=run, issued=receipt["issued"], sites=len(ids), firstFullHour=first,
                  absent=[], standIn=[], missingQpe=[], missingScan=[], scanSeconds={})
    for h in range(1, 49):
        row = record["frames"].get(str(h))
        if not row:
            result["absent"].append(h)
            continue
        if row["source"] != run:
            result["standIn"].append(h)
            continue
        if h <= age:
            continue
        for k in keys[:5]:
            if row.get(k) is not None:
                a[k][h-1] = row[k]
        valid = storm_score.valid_time(run, h)
        if h >= first:
            try:
                qpe = storm_score.observed(valid, ar)
                a["truth"][h-1] = qpe[ij]
                if row.get("near") is not None:
                    a["observedNear"][h-1] = nearby_truth(qpe, ij)
            except Exception:
                result["missingQpe"].append(h)
        if row.get("radar") is not None:
            try:
                z, offset = radar_truth(valid, ar, ij)
                if init + dt.timedelta(hours=h, seconds=offset) > release:
                    a["echo"][h-1] = z
                    result["scanSeconds"][h] = offset
            except Exception:
                result["missingScan"].append(h)
    result["rain"] = compare(dict(ai=a["rain"], hrrr=a["rawRain"]), a["truth"], [.01, .1, .25, .5, 1.], first)
    result["radar"] = compare(dict(ai=a["radar"], hrrr=a["rawRadar"]), a["echo"], [20, 40], rain=False)
    result["nearby"] = {f"{lo}-{hi}": reliability(a["near"][lo-1:hi], a["observedNear"][lo-1:hi])
                        for lo, hi in BANDS if hi <= storm_grid.NEAR_LAST}
    # The six-hour spot forecast has different support from a single radar pixel.
    try:
        result["spot"] = spot_scores(receipt, ids, first)
    except Exception as exc:
        result["spot"] = dict(error=type(exc).__name__)
    return result


def spot_scores(receipt, ids, first):
    from ml.rainlive import truth_at
    init = int(issued.start(receipt["run"]).timestamp() // 3600)
    sites = [receipt["sites"][sid] for sid in ids]
    leads = list(range(6, 49, 6))
    wanted = [init+h for h in leads if h-5 >= first]
    truth = truth_at(wanted, np.array([s["lat"] for s in sites]), np.array([s["lon"] for s in sites]))
    out = {}
    for lo in (1, 25):
        chances, amounts, measured = [], [], []
        for i, site in enumerate(sites):
            for r in site["rows"]:
                h = r["lead"]
                if not lo <= h < lo+24 or init+h not in truth:
                    continue
                mm = truth[init+h][i]
                if np.isfinite(mm) and mm >= 0:
                    chances.append(r.get("pop"))
                    amounts.append(r.get("rain"))
                    measured.append(mm)
        y = np.array(measured)
        q = np.array(amounts, dtype=float)
        ok = np.isfinite(q)
        out[f"{lo}-{lo+23}"] = dict(chance=reliability(np.array(chances, dtype=float), y >= .254),
                            nAmount=int(ok.sum()), maeIn=round(float(np.abs(q[ok]-y[ok]/25.4).mean()), 5)
                            if ok.any() else None)
    return out


def issued_rain(receipts, now):
    """One URMA download per valid time. Use only complete six-hour windows after issue."""
    from ml.rainlive import truth_at
    from ml.station_identity import RETIRED
    samples, places = [], {}
    for receipt in receipts:
        release = dt.datetime.fromisoformat(receipt["issued"])
        init = issued.start(receipt["run"])
        for sid, site in receipt["sites"].items():
            if sid in RETIRED:
                continue
            for r in site["rows"]:
                h = r["lead"]
                if h not in range(54,121,6) or r.get("pop") is None or not 0 <= r["pop"] <= 100:
                    continue
                valid = init + h*issued.HOUR
                if valid > now or valid-6*issued.HOUR < release or dt.datetime.fromisoformat(r["valid"]) != valid:
                    continue
                key = (sid,site["lat"],site["lon"])
                i = places.setdefault(key,len(places))
                samples.append((h,int(valid.timestamp()//3600),i,r))
    if not samples:
        return {}
    hours = sorted({s[1] for s in samples})
    lat,lon = (np.array([k[i] for k in places]) for i in (1,2))
    observed = truth_at(hours,lat,lon)
    result = {}
    for day in (3,4,5):
        current, paired, reference, events, paired_events = [], [], [], [], []
        eligible = 0
        for h,t,i,r in samples:
            if (h-1)//24+1 != day:
                continue
            eligible += 1
            if t not in observed or not 0 <= observed[t][i] < 9999:
                continue
            wet = observed[t][i] >= .254
            current.append(r["pop"])
            events.append(wet)
            if r.get("priorPop") is not None and 0 <= r["priorPop"] <= 100:
                reference.append(r["priorPop"])
                paired.append(r["pop"])
                paired_events.append(wet)
        result[str(day)] = dict(eligible=eligible,
            published=reliability(np.asarray(current),np.asarray(events)),
            paired=reliability(np.asarray(paired),np.asarray(paired_events)),
            prior=reliability(np.asarray(reference),np.asarray(paired_events)))
    return result
