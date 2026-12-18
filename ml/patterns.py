"""Stage 3C. Offline regional uncertainty experiment, no publication path."""

import numpy as np
from ml import confidence as C
from ml import mix3b, mix3b_policy, stage2

REGIONS = (
    "Pacific",
    "Interior West",
    "Southern Plains",
    "Northern Plains",
    "Great Lakes",
    "Southeast",
    "Northeast",
)
AIR = (
    "ws250_mean",
    "ws250_sd",
    "z500_mean",
    "z500_sd",
    "t500_mean",
    "t850_mean",
    "t850_sd",
    "mslp_mean",
    "ws850_mean",
)
EXTRA = (
    "height_curvature",
    "height_dx",
    "height_dy",
    "height_change",
    "pressure_change",
    "thermal_change",
    "thermal_gradient",
    "jet_change",
    "moisture_change",
    "dew_change",
    "surface_aloft_contrast",
    "jet_front",
)
NAMES = AIR + EXTRA + REGIONS


def regions(lat, lon):
    """Broad geographic strata, not station IDs or a climatology."""
    return np.select(
        [lon < -115, lon < -104, (lon < -94) & (lat < 38), lon < -94, (lon < -82) & (lat >= 38), lat < 38],
        np.arange(6),
        6,
    )


def change(x):
    """Same-run 24-hour change. Early leads have no full history."""
    out = np.full_like(x, np.nan, dtype=float)
    out[4:] = x[4:] - x[:-4]
    return out


def atmosphere(z, run, lat, lon, surface, gefs):
    """One row per six-hour lead and airport, using no verifying observations."""
    if str(z["run"]) != run:
        raise ValueError("wrong atmospheric cycle")
    heads = list(z["leads"])
    if len(set(heads)) != len(heads):
        raise ValueError("ambiguous lead")
    rows = [heads.index(h) for h in C.LEADS]
    grid = z["G"][rows].astype("f4")
    y, x = z["glat"], z["glon"]
    if not (np.allclose(np.diff(y), 2) and np.allclose(np.diff(x), 2)):
        raise ValueError("expected two-degree archive")
    j = np.abs(lat[:, None] - y).argmin(1)
    i = np.abs(lon[:, None] - x).argmin(1)
    if np.any((j < 1) | (i < 1) | (j >= len(y) - 1) | (i >= len(x) - 1)):
        raise ValueError("need all four neighbors")
    cols = list(z["gcols"])

    def sample(key, dy=0, dx=0):
        return grid[:, j + dy, i + dx, cols.index(key)]

    a = {k: sample(k) for k in AIR}
    height, jet, temp = a["z500_mean"], a["ws250_mean"], a["t850_mean"]

    def spatial(key):
        w, e, s, n = (sample(key, dy, dx) for dy, dx in [(0, -1), (0, 1), (-1, 0), (1, 0)])
        return (e - w) / np.cos(np.deg2rad(lat)), n - s, (w + e + s + n) / 4

    hx, hy, surround = spatial("z500_mean")
    tx, ty, _ = spatial("t850_mean")
    front = np.hypot(tx, ty)
    a.update(
        height_curvature=height - surround,
        height_dx=hx,
        height_dy=hy,
        height_change=change(height),
        pressure_change=change(a["mslp_mean"]),
        thermal_change=change(temp),
        thermal_gradient=front,
        jet_change=change(jet),
        moisture_change=change(gefs[..., C.G["pwat_mean"]]),
        dew_change=change(surface[..., 1]),
        surface_aloft_contrast=(surface[..., 0] - 32) / 1.8 - temp,
        jet_front=jet * front,
    )
    region = regions(lat, lon)
    a.update({k: np.broadcast_to(region == n, jet.shape) for n, k in enumerate(REGIONS)})
    return np.stack([a[k] for k in NAMES], -1).astype("f4")


def panel(f, data, air):
    """Build matched 3B replays from the acceptance archive and same-cycle inputs."""
    lat, lon = f["lat"], f["lon"]
    held = f["held_out"].astype(bool)
    if not np.array_equal(f["lead_hours"], C.LEADV) or not np.array_equal(
        held, np.arange(len(lat)) % mix3b.NEW_EVERY == 0
    ):
        raise ValueError("unexpected airport split or lead order")
    init = f["init_utc_hours"]
    if (
        len(init) != 91
        or np.any(np.diff(init) != 72)
        or np.any(init % 24)
        or str(mix3b._date(init[0])) != "2026-03-03"
    ):
        raise ValueError("expected the 91 ordered 00 UTC runs")
    if list(f["fields"]) != ["temperature_F", "dew_point_F", "wind_mph"]:
        raise ValueError("unexpected field order or units")
    old, blend = f["stage1"], f["blend"]
    chosen, _ = mix3b_policy.replay(old, blend, ~held)
    chosen[..., 1] = np.minimum(chosen[..., 0], old[..., 1])
    files = {}
    for path in air.rglob("aifs-*.npz"):
        key = path.stem[5:]
        if key in files:
            raise ValueError("ambiguous AIFS archive")
        files[key] = path
    if not files:
        raise ValueError("no upper-air archive")
    month = None
    for n, t in enumerate(init):
        date = mix3b._date(t).isoformat()
        run = date.replace("-", "") + "00"
        if date[:7] != month:
            month = date[:7]
            with np.load(data / ("s2-" + month + ".npz")) as s:
                if list(s["cols"]) != stage2.COLS or list(s["leads"]) != list(C.LEADS):
                    raise ValueError("unexpected stage 2 layout")
                days, values = list(s["days"]), s["A"][:, :, : len(lat)].copy()
        A = values[days.index(date)]
        with np.load(data / ("gefs-" + run + ".npz")) as z:
            if (
                str(z["run"]) != run
                or not np.allclose(z["lats"][: len(lat)], lat)
                or not np.allclose(z["lons"][: len(lat)], lon)
            ):
                raise ValueError("GEFS cycle or station mismatch")
            g = C.gefs_inputs(z["P"][:, : len(lat)], z["cols"], z["leads"])
        point = np.dstack((chosen[n], A[..., stage2.C["nbm_gust"]]))
        shape = point.shape[:2]
        lead = np.broadcast_to(C.LEADV[:, None], shape)
        base = C.features(
            C.side(A).reshape(-1, len(C.SIDE)),
            point.reshape(-1, 4),
            g.reshape(-1, len(C.GEFS_IN)),
            lead.ravel(),
            t,
            np.broadcast_to(lon, shape).ravel(),
            np.broadcast_to(held, shape).ravel(),
        )
        extra = np.full(shape + (len(NAMES),), np.nan, "f4")
        if run in files:
            with np.load(files[run]) as z:
                extra = atmosphere(z, run, lat, lon, point, g)
        yield np.column_stack((base, extra.reshape(-1, len(NAMES))))


def partitions(init, held):
    dates = np.asarray(init).astype("datetime64[h]").astype("datetime64[D]")
    days = (dates - np.datetime64("2026-09-02")).astype(int)
    fit = dates <= np.datetime64("2026-07-13")
    cal = (dates >= np.datetime64("2026-07-22")) & (dates <= np.datetime64("2026-08-24"))
    test = (days >= 0) & (days < 90) & (days % 18 <= 9)
    if not fit.any() or not cal.any() or not test.any():
        raise ValueError("incomplete time split")

    def expand(a):
        return np.repeat(a, len(held) * len(C.LEADS))

    far = np.tile(held, len(init) * len(C.LEADS))
    return expand(fit) & ~far, expand(cal) & ~far, expand(test), expand(days // 18), far


def train(X, y, train_mask, calibration, names):
    import lightgbm as lgb

    x = X[:, : len(names)]
    valid = np.isfinite(y) & np.isfinite(x[:, C.F["f_t"]])
    train_rows = valid & train_mask
    cal = valid & calibration
    if np.any(train_rows & cal) or not train_rows.any() or not cal.any():
        raise ValueError("independent fit and calibration samples required")
    ds = lgb.Dataset(x[train_rows], y[train_rows], feature_name=names, free_raw_data=False)
    models = [lgb.train(dict(C.QP, alpha=q), ds, C.ROUNDS) for q in (0.1, 0.9)]
    pred = [tree.predict(x[cal], num_threads=4) for tree in models]
    offsets = C.offsets(*pred, y[cal], x[cal, C.F["lead"]], x[cal, C.F["f_t"]], "t")
    return models, offsets


def edges(fit, x):
    trees, offsets = fit
    li = np.searchsorted(C.LEADV, x[:, C.F["lead"]])
    if np.any(li >= len(C.LEADV)) or np.any(C.LEADV[li] != x[:, C.F["lead"]]):
        raise ValueError("outside six-hour forecast grid")
    raw = [
        tree.predict(x[:, : tree.num_feature()], num_threads=4) + off[li]
        for tree, off in zip(trees, offsets, strict=False)
    ]
    return np.column_stack(C.delivered(*raw, x[:, C.F["f_t"]], "t"))


def predict(standard, candidate, x):
    """Return both displayed intervals, relative to the same point, and an availability flag."""
    fallback = edges(standard, x)
    usable = np.isfinite(x[:, len(C.FEATURES) : len(C.FEATURES) + len(AIR)]).all(axis=1)
    trial = fallback.copy()
    if usable.any():
        trial[usable] = edges(candidate, x[usable])
    return fallback, trial, usable
