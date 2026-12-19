"""First publication receipts for public airport cells. Never write spot data to Actions logs."""
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path

UTC = dt.timezone.utc
HOUR = dt.timedelta(hours=1)
SITES = json.loads(Path(__file__).with_name("verification_sites.json").read_text())
ROOT = "/weather/models/upload/verification/"


def api(key, body=None, method=None):
    from render_models import send
    data = None if body is None else json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
    return send(method or ("GET" if data is None else "PUT"), ROOT + key, data, "application/json")


def start(run):
    return dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=UTC)


def cell(p, site):
    # JS Math.round, including half-cell boundaries
    y = math.floor((site["lat"] - p["south"]) / p["step"] + .5)
    x = math.floor((site["lon"] - p["west"]) / p["step"] + .5)
    if not (0 <= y < p["ny"] and 0 <= x < p["nx"]):
        raise ValueError("verification airport outside spot file")
    return y * p["nx"] + x


def decode(p, data, index, run, group, reasons, reference=None):
    """Decode final bytes (including selected 3B fields), never the pre-encoding predictions."""
    n = len(p["hours"])
    size = len(p["fields"]) * n
    if len(data) != p["ny"] * p["nx"] * size:
        raise ValueError("wrong spot file size")
    conf = p.get("conf") or {}
    rows = []
    t0 = start(run)
    for i, h in enumerate(p["hours"]):
        vals = {}
        for j, k in enumerate(p["fields"]):
            b = data[index * size + j * n + i]
            if b != p["missing"]:
                vals[k] = (b - p["offsets"].get(k, 0)) / p["scales"].get(k, 1)
        mask = int(vals.get("mix3b", 0))
        row = dict(lead=h, valid=(t0 + h * HOUR).isoformat(), mask=mask)
        row.update({k: vals[k] for k in ("pop", "rain", "wx") if k in vals})
        if h in (reference or {}):
            ba = reference[h].ravel()[index]
            if math.isfinite(ba):
                row["priorPop"] = int(round(float(ba)))
        for k, prefix, bit in (("t", "t", 1), ("ws", "w", 4), ("gust", "g", 0), ("td", "", 2)):
            val = vals.get(k)
            if k == "td" and val is not None and "t" in vals:
                val = min(val, vals["t"])
            row[k] = val
            if bit and not mask & bit:
                reason = reasons.get(h) or "original-selected"
                if val is None:
                    reason = "missing-point"
                elif group == "training":
                    reason = "training-cell"
                elif k == "td" and os.getenv("AI_3B_DEWPOINT") != "on":
                    reason = "dew-paused"
                elif os.getenv("AI_3B", "shadow") != "on":
                    reason = "3b-disabled"
                row[k + "Reason"] = reason
            if not prefix or val is None:
                continue
            lo, hi = vals.get(prefix + "lo"), vals.get(prefix + "hi")
            if not conf or lo is None or hi is None:
                row[k + "Missing"] = "no-calibration" if not conf else "missing-edges"
                continue
            row[k + "Range"] = [max(0 if k != "t" else -math.inf, round(val-lo)), round(val+hi)]
            cuts = (conf.get("b3", {}) if mask & bit else conf).get("cuts", {}).get(k)
            if cuts and len(cuts) == 2:
                half = (lo + hi) / 2
                row[k + "Tier"] = "high" if half < cuts[0] else "moderate" if half < cuts[1] else "low"
        rows.append(row)
    return rows


def build_receipt(entry, data, points, issued, storms=None, extension=None):
    run, p = entry["run"], entry.get("points")
    if run[-2:] not in ("00", "12"):
        return
    receipt = dict(version=1, run=run, issued=issued.isoformat(), revision=os.getenv("GITHUB_SHA"),
                   status="issued" if p else "missing-spot-file", sites={})
    if p:
        from ml import mix_grid
        from ml.record import airport_cells
        path = Path(mix_grid.MODEL_DIR) / "stations.json"
        stations = json.loads(path.read_text()) if path.exists() else []
        known = set(airport_cells(stations, p)) if stations else None
        receipt.update(build=(p.get("b3") or {}).get("buildId"), conf=p.get("conf"),
                       sha256=hashlib.sha256(data).hexdigest(), spotBytes=len(data),
                       layout={k: p[k] for k in ("west","south","step","nx","ny","hours")},
                       selected=p.get("b3", {}).get("fields", []),
                       models={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in Path(mix_grid.MODEL_DIR).glob("*.native.json")})
        reasons = {h: g.get("_fallback") for h, g in points.items() if g}
        reference = {h: g["_priorPop"] for h, g in points.items() if g and "_priorPop" in g}
        receipt["rainComparisonLeads"] = sorted(reference)
        if extension:
            ep, eb = extension
            receipt["extendedSha256"] = hashlib.sha256(eb).hexdigest()
            receipt["extendedHours"] = ep["hours"]
        for sid, site in SITES.items():
            idx = cell(p, site)
            group = ("unknown" if known is None else "training" if idx in known else "unfamiliar")
            receipt["sites"][sid] = dict(site, group=group, cell=idx,
                                         rows=decode(p, data, idx, run, group, reasons, reference))
            if extension:
                more = decode(ep, eb, cell(ep,site), run, group, {})
                for row in more:
                    for k in ("t","ws"):
                        row.pop(k+"Reason",None)
                    row["product"] = "extended"
                receipt["sites"][sid]["rows"].extend(more)
    from ml.delivery import archive_receipt, timing
    if p:
        receipt["spotCoverage"] = timing(run, issued, [h for h in p["hours"]
                                                     if points.get(h) and points[h].get("t") is not None
                                                     and points[h].get("ws") is not None] + receipt.get("extendedHours", []), 6, 240)
    try:
        receipt["ensembleFiles"] = archive_receipt(run, issued)
    except Exception as exc:
        receipt["ensembleFiles"] = {"unverified": type(exc).__name__}
        print("::warning::Could not establish ensemble file availability at issue")
    if storms:
        receipt["storms"] = dict(version=1, sites=list(SITES), frames=storms,
                                 radarCoverage=timing(run, issued, [int(h) for h, row in storms.items()
                                                                  if "radar" in row], 1, 48))
    receipt["mapCoverage"] = {
        k: timing(run, issued, entry.get("fieldHours", {}).get(k, entry.get("hours", [])), step, target)
        for k, step, target in (("temp",6,240),("trange",6,240),("wind",6,240),
                                ("radar",1,48),("stormnear",1,48),("pop6",6,120))
        if k in entry.get("fields", []) or k in entry.get("fieldHours", {})
    }
    return receipt


def capture(entry, data, points, issued, storms=None, extension=None):
    receipt = build_receipt(entry, data, points, issued, storms, extension)
    if receipt is None:
        return
    run, p = entry["run"], entry.get("points")
    result = api("grid/" + run, receipt)
    if not p:
        print("::warning::AtmosDays AI has no spot file to verify")
        return
    if not result.get("created"):
        return
    failed = 0
    for sid, site in SITES.items():
        if site["card"]:
            try:
                api(f"card/{run}/{sid}", {}, "POST")
            except Exception:
                failed += 1
    if failed:
        print(f"::warning::{failed} verification cards unavailable")
