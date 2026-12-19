"""Which horizons are supportable as of publication? Do not mix initialization times."""
import datetime as dt
import json
import urllib.request
import urllib.error

HOUR = dt.timedelta(hours=1)
UTC = dt.timezone.utc
LABEL = dict(gefs="GEFS", aigefs="EAGLE", aifs="AIFS", ifsgust="IFS",
             aigefs_op="AIGEFS", hgefs="HGEFS")
RANGES = ("gefs", "aigefs", "aifs")
DAILY = RANGES + ("ifsgust",)


def start(run):
    return dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=UTC)


def timing(run, issued, hours, step, target):
    """Require every intervening *future* grid point and an endpoint at/after target."""
    age = (issued - start(run)) / HOUR
    if age < 0:
        raise ValueError("future initialization")
    first = int(age // step + 1) * step
    have = set(hours)
    stop = first - step
    while stop + step in have:
        stop += step
    return dict(first=first if stop >= first else None, last=stop if stop >= first else None,
                remainingHours=round(max(0., stop - age), 3), targetHours=target,
                complete=stop >= age + target)


def inventory(run, issued, assets):
    """Release asset upload times are an upper bound on availability, not model skill."""
    ready = {}
    for a in assets:
        # A save_missing marker holds just four scalars, never a forecast grid.
        if a.get("state") != "uploaded" or (a.get("size") or 0) < 4096 or not a.get("updated_at"):
            continue
        name = a["name"]
        if not name.endswith(".npz"):
            continue
        feed, _, cycle = name[:-4].partition("-")
        if feed not in LABEL or len(cycle) != 10 or not cycle.isdigit() or cycle > run:
            continue
        if dt.datetime.fromisoformat(a["updated_at"].replace("Z", "+00:00")) <= issued:
            ready.setdefault(cycle, set()).add(feed)
    same = ready.get(run, set())
    return dict(sameCycle=[LABEL[k] for k in LABEL if k in same],
                missingRanges=[LABEL[k] for k in RANGES if k not in same],
                missingDaily=[LABEL[k] for k in DAILY if k not in same],
                latestCommon=max((c for c, f in ready.items() if f.issuperset(RANGES)), default=None),
                checkedAt=issued.isoformat())


def archive_receipt(run, issued):
    base = "https://api.github.com/repos/eagleeyeinsights/atmosdays-model-maps/releases"
    def read(url):
        with urllib.request.urlopen(url, timeout=6) as response:
            return json.load(response)
    assets = []
    for month in sorted({start(run).strftime("%Y-%m"), (start(run)-72*HOUR).strftime("%Y-%m")}):
        try:
            release = read(base + "/tags/ens-" + month)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            continue
        assets.extend(release["assets"])
    # Historic .npz missing markers carry no forecasts. Report filenames only.
    return inventory(run, issued, assets)


def require_complete(feed, data, n, grid_eagle=False):
    """Check model fields before publishing a new live file under its final archive key."""
    import numpy as np
    if feed in ("ifsgust", "aifs"):
        for field in ["tpg1", "tpg5", "tpg10", "tpg20", "tpg25", "tpg50"] + (
                ["10fgg10", "10fgg15", "10fgg25"] if feed == "ifsgust" else []):
            key = "ep_" + field
            steps = list(data[key+"_steps"])
            for h in range(24, 241, 24):
                values = data[key][steps.index(f"{h-24}-{h}")]
                if values.shape != (n,) or not np.isfinite(values).all() or (values > 100).any() or (values < 0).any():
                    raise ValueError(f"incomplete {key} at {h}")
    if feed == "ifsgust":
        return
    from ml import ensarchive as ea
    leads = {"aifs": ea.LEADS_EC, "gefs": ea.LEADS_GEFS, "hgefs": ea.LEADS_GEFS,
             "aigefs": ea.LEADS_AIGEFS, "aigefs_op": ea.LEADS_AIGEFS}[feed]
    if grid_eagle and feed == "aigefs":
        leads = list(range(6,241,6))
        if (list(data["chance_cols"]) != ea.AI_CHANCE_COLS[:3] or
                data["chances"].shape != (40,n,3) or not np.all(data["chances"] <= 100)):
            raise ValueError("invalid grid EAGLE probabilities")
    if not np.array_equal(data["leads"], leads):
        raise ValueError(f"wrong {feed} leads")
    cols = list(data["cols"])
    p = data["P"]
    if p.shape != (len(leads), n, len(cols)) or len(set(cols)) != len(cols):
        raise ValueError("invalid point archive")
    expected = {"aigefs": ea.AI_COLS, "aigefs_op": ea.AI_COLS, "aifs": ea.EC_POINT_COLS}.get(feed)
    if expected is None:
        names = ea.GEFS_VARS if feed == "gefs" else ea.HGEFS_VARS
        expected = [f"{name}_{stat}" for name in names for stat in ("mean","sd")]
    if cols != list(expected):
        raise ValueError("missing or reordered ensemble fields")
    values = p[1:] if feed == "aifs" else p
    if not np.isfinite(values).all() or any((values[:, :, i] < 0).any() for i, c in enumerate(cols) if c.endswith("_sd")):
        raise ValueError(f"incomplete {feed} statistics")
    if feed in ("aigefs", "aigefs_op"):
        if np.shape(data["members"]) != (len(leads),) or not np.all(data["members"] == ea.AIGEFS_MEMBERS):
            raise ValueError(f"incomplete {feed} members")
