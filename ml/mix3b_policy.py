"""Select between two validated forecasts using only information at issue time.

Leave the original forecast at training sites, where stage 1 already learns
the local correction. Elsewhere protect stronger winds and moisture increases.
Neither observations nor a previous map run are needed.
"""
import numpy as np

from ml.data import LEADS

VERSION = 1


def moisture_window(hour, previous):
    """True for a rise of at least 5 F from any forecast in the previous 24 hours.

    Before a full day is available, or with an incomplete history, err on the
    moist side. All values must come from the same run, before replacement.
    """
    if hour <= 24:
        return True
    now = previous[hour]
    prior = [previous[hour - lag] for lag in (6, 12, 18, 24)]
    low = np.minimum.reduce(prior)
    return ~np.isfinite(low) | (now - low >= 5.0)


def use_field(field, original, candidate, familiar, moist):
    use = np.isfinite(original) & np.isfinite(candidate) & ~np.asarray(familiar, dtype=bool)
    if field == "ws":
        # Avoid suppressing wind peaks, including forecasts crossing a threshold.
        use &= ~((original >= 12.0) & (candidate < original))
    elif field == "td":
        use &= ~(moist & (candidate < original))
    return use


def replay(original, candidate, familiar):
    """Apply the map rules to [run, lead, place, field] backtest arrays."""
    out = original.copy()
    use = np.zeros_like(out, dtype=bool)
    values = {}
    for li, hour in enumerate(LEADS[:out.shape[1]]):
        values[hour] = candidate[:, li, :, 1]
        moist = moisture_window(hour, values)
        for j, field in enumerate(("t", "td", "ws")):
            a, b = original[:, li, :, j], candidate[:, li, :, j]
            mask = use_field(field, a, b, familiar, moist)
            use[:, li, :, j] = mask
            out[:, li, :, j] = np.where(mask, b, a)
    out[..., 1] = np.minimum(out[..., 1], out[..., 0])
    return out, use


def select_test(ft, places, familiar):
    """Apply the same decision to the main, newest and missing-input tests in place.

    Run after the unmodified scores and calibration inputs have been saved. Each
    missing-source case gets its own reference forecast and moisture trajectory.
    """
    def route(a, b):
        def physical(x):
            y = x.reshape(-1, len(LEADS), places, 3).copy()
            y[..., 1] = np.minimum(y[..., 0], y[..., 1])
            y[..., 2] = np.maximum(y[..., 2], 0)
            return y
        return replay(physical(a), physical(b), familiar)[0].reshape(-1, 3)

    for group in [ft["pred"], ft["newest"]["pred"]]:
        group["b3"] = route(group["stage1"], group["b3"])
    wo = ft["without"]
    for kind, pred in wo["b3"].items():
        wo["b3"][kind] = route(wo["stage1"].get(kind, ft["pred"]["stage1"]), pred)
