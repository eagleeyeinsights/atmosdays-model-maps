"""Keep forecast coordinates and valid station identities paired without reindexing archives."""

# NWS Service Change Notice 24-46. The USW00003929 header still places offshore
# KGVW readings at Richards-Gebaur, MO. Neither is an active land-airport pairing.
# https://www.weather.gov/media/notification/pdf_2023_24/scn24-46_nbm_update_station_locations.pdf
RETIRED = frozenset({"KGVW"})


def eligible(station):
    return station.get("icao") not in RETIRED and station.get("id") != "72446603929"


def usable_rows(rows, stations):
    """Cached O rows carry positional indices into the matching stations.json."""
    import numpy as np
    ids = rows[:, 0].astype(int)
    if len(ids) and (ids.min() < 0 or ids.max() >= len(stations) or (ids != rows[:, 0]).any()):
        raise ValueError("Observation index outside station inventory")
    return rows[np.array([eligible(s) for s in stations], dtype=bool)[ids]]
