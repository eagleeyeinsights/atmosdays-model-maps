"""Draw forecast model maps for AtmosDays Weather (/weather/models).

Downloads the newest NOAA GFS and ECMWF open-data runs (North America, 10
days) and the NOAA HRRR and HREF short-range storm models (lower 48, 2 days)
from their free public copies (no key needed; only the few fields the maps
use, by byte range), draws one picture per map and forecast hour in the same
Mercator projection as the site's maps, and uploads them to the website,
which keeps them in Cloudflare R2 storage.

  python render_models.py --out out            # draw only, into ./out
  python render_models.py --upload             # draw and upload (needs
      MODELS_UPLOAD_KEY and optionally MODELS_SITE in the environment)

Data: NOAA NCEP GFS, HRRR and HREF (public domain) and ECMWF open data (CC BY 4.0).
Runs from .github/workflows/model-maps.yml a few times a day.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import sys
import random
import tempfile
import threading
import time
import urllib.error
import urllib.request

import eccodes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
# ECMWF open data has identical copies on Google Cloud and AWS. The AWS copy
# often answers 503 "Slow Down" to everyone, so Google goes first and AWS is
# the backup.
ECMWF_MIRRORS = ["https://storage.googleapis.com/ecmwf-open-data", "https://ecmwf-forecasts.s3.amazonaws.com"]
HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
HREF = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/href/prod"
UA = "AtmosDays-Weather-Models/0.1 (contact@eagleeyeinsightsllc.com)"

# Map areas: (west, south, east, north) and picture width in pixels.
AREAS = {
    "na": ((-135.0, 15.0, -55.0, 60.0), 1400),     # North America, Caribbean and the Gulf
    "conus": ((-126.0, 21.5, -66.0, 50.5), 1600),  # lower 48 (HRRR and HREF cover this)
}
BBOX = AREAS["na"][0]
HOURS = list(range(0, 241, 6))
FIELDS = ["temp", "precip", "wind", "upper"]
# Runs kept per model for the website's "Run" picker (newest plus older ones).
# Older runs keep only their map pictures; the website deletes their sounding and
# wind grids, which are the big files. 4 runs = the last day of HRRR runs (every
# 6 hours) and the last 2 days of the 12-hour models.
KEEP_RUNS = 4

# HRRR wind at every spot in the lower 48, for the website's "wind at crane
# height" on each job: a 0.1 degree grid, one byte (mph) per field and hour,
# stored cell by cell so the website reads one spot with a single small read.
POINTS = {"west": -126.0, "south": 21.5, "step": 0.1, "nx": 600, "ny": 290,
          "fields": ["w10", "w80", "gust"], "missing": 255}


# ---- colors -------------------------------------------------------------------

def hexc(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


PROB_STOPS = [[10, "#d9f99d"], [20, "#86efac"], [30, "#22c55e"], [40, "#facc15"], [50, "#fb923c"], [60, "#ef4444"],
              [70, "#dc2626"], [80, "#be185d"], [90, "#7e22ce"]]
WIND_STOPS = [[5, "#d8ecf3"], [10, "#9fd3e6"], [20, "#5ab4d6"], [30, "#3b8f4f"], [40, "#e8d54a"], [50, "#f08a2a"],
              [60, "#d7301f"], [75, "#8c1d6e"]]

# Jet stream speed in knots, the unit weather maps use for winds aloft. Goes past
# 200 kt so a strong winter jet still shows its fastest core.
# Jet stream colors in NOAA's steps (its official 250 mb map at mag.ncep.noaa.gov): nothing
# under 70 knots, then 70-90 light blue, 90-110 blue, 110-130 purple, 130-150 magenta,
# 150+ red, with orange and yellow for the rare 190+ cores.
JET_STOPS = [[70, "#7dd3fc"], [90, "#2f7fe0"], [110, "#6d28d9"], [130, "#c026d3"], [150, "#dc2626"],
             [190, "#f59e0b"], [210, "#fde047"]]
# Pivotal Weather's 500 mb wind colors, read off its color bar (2026-11-22); the 700 and
# 850 mb wind maps use them too, like Pivotal's.
WIND500_STOPS = [
    [20, "#e8f4fe"], [25, "#c6e7fd"], [30, "#92d2fb"], [35, "#7ba0e8"], [40, "#6d66d2"], [45, "#9c72d2"], [50, "#da90db"],
    [55, "#ad67a6"], [60, "#ad53a5"], [65, "#ab35a2"], [70, "#9c1493"], [75, "#b40a5f"], [80, "#c80028"], [90, "#dc283c"],
    [100, "#f05050"], [105, "#f5a05a"], [110, "#d5cd58"], [120, "#c1a53e"], [130, "#bb8725"], [140, "#ac6e16"]]
# Rain and melted snow over a few hours (the 6-hour map's colors) and over a day or more
# (the run-total colors).
RAIN_SHORT = [[0.01, "#bdf0b5"], [0.1, "#4cc94c"], [0.25, "#1e9e2a"], [0.5, "#f2e33b"], [0.75, "#f39c1f"],
              [1.0, "#e2321e"], [1.5, "#b0157f"], [2.5, "#7a2fbf"]]
RAIN_LONG = [[0.01, "#bdf0b5"], [0.25, "#4cc94c"], [0.5, "#1e9e2a"], [1.0, "#f2e33b"], [1.5, "#f39c1f"], [2.0, "#e2321e"],
             [3.0, "#b0157f"], [5.0, "#7a2fbf"], [8.0, "#c4b5fd"]]

LEGENDS = {
    "temp": {"label": "Temperature", "unit": "°F", "stops": [
        [-30, "#e9dcf5"], [-10, "#8c6bb1"], [0, "#4a3fa8"], [10, "#2c5bc9"], [20, "#3d8fe0"], [32, "#9bd6f2"],
        [33, "#b4e3a8"], [45, "#5cb85c"], [55, "#c6db58"], [65, "#f5e050"], [75, "#f6a838"], [85, "#ef6a2a"],
        [95, "#d42a2a"], [105, "#9c0f3f"], [115, "#5e0a2e"]], "note": "Blue line: freezing"},
    "precip": {"label": "Rain and melted snow, 6 hours", "unit": "in", "stops": [
        [0.01, "#bdf0b5"], [0.1, "#4cc94c"], [0.25, "#1e9e2a"], [0.5, "#f2e33b"], [0.75, "#f39c1f"],
        [1.0, "#e2321e"], [1.5, "#b0157f"], [2.5, "#7a2fbf"]], "note": "Lines: sea-level pressure, mb"},
    "wind": {"label": "Wind at 10 m", "unit": "mph", "stops": [
        [5, "#d8ecf3"], [10, "#9fd3e6"], [20, "#5ab4d6"], [30, "#3b8f4f"], [40, "#e8d54a"], [50, "#f08a2a"],
        [60, "#d7301f"], [75, "#8c1d6e"]]},
    "upper": {"label": "Jet stream (250 mb wind, about 34,000 ft)", "unit": "kt", "steps": True, "stops": JET_STOPS,
        "note": "Barbs: wind in knots. Lines: 250 mb height, dam"},
    "radar": {"label": "Computer radar (what the model expects radar to show)", "unit": "dBZ", "steps": True, "stops": [
        [5, "#9be7f5"], [10, "#3fb7ee"], [15, "#2b6fe0"], [20, "#36d33a"], [25, "#20a72b"], [30, "#147a1d"],
        [35, "#f5ea2c"], [40, "#e7b81b"], [45, "#f58a12"], [50, "#e8221b"], [55, "#c01414"], [60, "#9b0c0c"],
        [65, "#f02df0"], [70, "#9a4fd0"]], "note": "Rain is green through red, snow blue, sleet and freezing rain pink. AtmosDays AI shows sleet in purple and unknown types in gray."},
    "rain1": {"label": "Rain and melted snow, 1 hour", "unit": "in", "stops": [
        [0.01, "#bdf0b5"], [0.05, "#4cc94c"], [0.1, "#1e9e2a"], [0.25, "#f2e33b"], [0.5, "#f39c1f"],
        [0.75, "#e2321e"], [1.0, "#b0157f"], [2.0, "#7a2fbf"]], "note": "Lines: sea-level pressure, mb"},
    "rain6": {"label": "Rain and melted snow, 6 hours", "unit": "in", "stops": [
        [0.01, "#bdf0b5"], [0.1, "#4cc94c"], [0.25, "#1e9e2a"], [0.5, "#f2e33b"], [0.75, "#f39c1f"],
        [1.0, "#e2321e"], [1.5, "#b0157f"], [2.5, "#7a2fbf"]]},
    "gust": {"label": "Wind gusts", "unit": "mph", "stops": [
        [10, "#d8ecf3"], [20, "#9fd3e6"], [30, "#5ab4d6"], [40, "#3b8f4f"], [50, "#e8d54a"], [60, "#f08a2a"],
        [70, "#d7301f"], [85, "#8c1d6e"]]},
    "uh": {"label": "Storm rotation (updraft helicity, 1-hour max)", "unit": "m²/s²", "stops": [
        [25, "#fde68a"], [50, "#f59e0b"], [75, "#ef4444"], [100, "#b91c1c"], [150, "#a21caf"], [250, "#4c1d95"]],
        "note": "Streaks show where the model makes rotating storms"},
    "dew": {"label": "Dew point (how humid it feels)", "unit": "°F", "stops": [
        [-10, "#6b4f3a"], [20, "#8b6b4a"], [30, "#b89a6a"], [40, "#d6c79a"], [50, "#9ed79a"], [55, "#4cbb5c"],
        [60, "#1f9a4b"], [65, "#16a3a3"], [70, "#1f6fd1"], [75, "#5b3fc4"], [80, "#9b2fae"]], "note": "60°F and up feels muggy"},
    "cape": {"label": "Storm fuel (CAPE)", "unit": "J/kg", "stops": [
        [100, "#e0f2fe"], [500, "#a7f3d0"], [1000, "#fde047"], [2000, "#fb923c"], [3000, "#ef4444"], [4000, "#be185d"],
        [5000, "#7e22ce"]], "note": "More fuel means stronger updrafts if storms form"},
    "qpf": {"label": "Total rain and melted snow since the run started", "unit": "in", "stops": [
        [0.01, "#bdf0b5"], [0.25, "#4cc94c"], [0.5, "#1e9e2a"], [1.0, "#f2e33b"], [1.5, "#f39c1f"], [2.0, "#e2321e"],
        [3.0, "#b0157f"], [5.0, "#7a2fbf"], [8.0, "#c4b5fd"]]},
    "snow": {"label": "Total snowfall since the run started", "unit": "in", "stops": [
        [0.1, "#dbeafe"], [1, "#93c5fd"], [2, "#60a5fa"], [4, "#2563eb"], [6, "#1e3a8a"], [8, "#7c3aed"], [12, "#c026d3"],
        [18, "#f472b6"], [24, "#fecdd3"]], "note": "ECMWF: 10 inches of snow per inch of water"},
    "hail": {"label": "Biggest hail in the hour", "unit": "in", "stops": [
        [0.25, "#a7f3d0"], [0.5, "#facc15"], [0.75, "#fb923c"], [1.0, "#ef4444"], [1.5, "#be123c"], [2.0, "#a21caf"],
        [3.0, "#4c1d95"]], "note": "1 inch (quarter size) and up is severe"},
    "ltng": {"label": "Lightning", "unit": "flashes/km² per 5 min", "stops": [
        [0.05, "#fef9c3"], [0.25, "#fde047"], [0.5, "#f59e0b"], [1, "#ef4444"], [2, "#b91c1c"], [4, "#7e22ce"]]},
    # Pivotal Weather's 500 mb wind colors, read off its color bar (2026-11-22).
    "wind500": {"label": "500 mb wind (about 18,000 ft): the storm track", "unit": "kt", "stops": WIND500_STOPS,
        "note": "Lines: 500 mb height every 3 dam. Barbs: wind in knots"},
    "jet200": {"label": "200 mb wind (about 39,000 ft): the jet stream", "unit": "kt", "steps": True, "stops": JET_STOPS,
        "note": "Barbs: wind in knots. Lines: 200 mb height, dam"},
    "jet300": {"label": "300 mb wind (about 30,000 ft): the jet stream", "unit": "kt", "steps": True, "stops": JET_STOPS,
        "note": "Barbs: wind in knots. Lines: 300 mb height, dam"},
    "jet250": {"label": "250 mb wind (about 34,000 ft): the jet stream", "unit": "kt", "steps": True, "stops": JET_STOPS,
        "note": "Barbs: wind in knots. Lines: 250 mb height, dam"},
    "jet300d": {"label": "300 mb wind (about 30,000 ft): the jet stream", "unit": "kt", "steps": True, "stops": JET_STOPS,
        "note": "Barbs: wind in knots. Lines: 300 mb height, dam"},
    # Pressure map: colored by wind speed at 33 ft (the "wind" colors), pressure lines on top.
    "mslp": {"label": "Wind at 33 ft (color) and sea-level pressure (lines)", "unit": "mph", "alpha": 170, "stops": [
        [5, "#d8ecf3"], [10, "#9fd3e6"], [20, "#5ab4d6"], [30, "#3b8f4f"], [40, "#e8d54a"], [50, "#f08a2a"],
        [60, "#d7301f"], [75, "#8c1d6e"]],
        "note": "Lines: pressure every 4 mb (H high, L low). Barbs: wind in knots"},
    "t3h": {"label": "Temperature change, last 3 hours", "unit": "°F", "stops": [
        [-15, "#1e3a8a"], [-10, "#2563eb"], [-5, "#60a5fa"], [-2, "#bfdbfe"], [0, "#f8fafc"], [2, "#fecaca"], [5, "#f87171"],
        [10, "#dc2626"], [15, "#7f1d1d"]], "note": "Blue: cooling (a cold front or storm outflow). Red: warming"},
    "td3h": {"label": "Dew point change, last 3 hours", "unit": "°F", "stops": [
        [-15, "#78350f"], [-10, "#b45309"], [-5, "#f59e0b"], [-2, "#fde68a"], [0, "#f8fafc"], [2, "#bbf7d0"], [5, "#4ade80"],
        [10, "#16a34a"], [15, "#14532d"]], "note": "Green: moisture flowing in. Brown: drying (a dry line or front)"},
    "cape3h": {"label": "Storm fuel change, last 3 hours (MLCAPE)", "unit": "J/kg", "stops": [
        [-2000, "#1e3a8a"], [-1000, "#3b82f6"], [-250, "#bfdbfe"], [0, "#f8fafc"], [250, "#fde68a"], [1000, "#f97316"],
        [2000, "#b91c1c"]], "note": "Red: fuel building (often daytime heating). Blue: fuel used up or cut off"},
    "shear1": {"label": "Wind change, ground to 3,300 ft (0-1 km bulk shear)", "unit": "kt", "stops": [
        [10, "#e0f2fe"], [15, "#7dd3fc"], [20, "#22c55e"], [25, "#facc15"], [30, "#f97316"], [40, "#dc2626"], [50, "#86198f"]],
        "note": "Barbs: the shear, knots. 20 kt and up with storm fuel and low cloud bases favors tornadoes"},
    "shear5": {"label": "Wind change, ground to 18,000 ft (surface to 500 mb bulk shear)", "unit": "kt", "stops": [
        [20, "#e0f2fe"], [30, "#7dd3fc"], [40, "#22c55e"], [50, "#facc15"], [60, "#f97316"], [80, "#dc2626"]],
        "note": "Barbs: the shear, knots. 40 kt and up: storms can organize and rotate"},
    "vort": {"label": "500 mb spin (absolute vorticity, about 18,000 ft)", "unit": "x10⁻⁵/s", "stops": [
        [12, "#fff7bc"], [16, "#fee391"], [20, "#fec44f"], [24, "#fe9929"], [28, "#ec7014"], [32, "#cc4c02"], [40, "#8c2d04"]],
        "note": "Lines: 500 mb height, dam. Spin moving in often sets off storms"},
    "rh700": {"label": "700 mb humidity (about 10,000 ft)", "unit": "%", "stops": [
        [50, "#e5f5e0"], [70, "#a1d99b"], [80, "#74c476"], [90, "#31a354"], [100, "#006d2c"]],
        "note": "Lines: 700 mb height, dam. Green = moist mid levels, clouds and rain likely"},
    "t850": {"label": "850 mb temperature (about 5,000 ft)", "unit": "°C", "stops": [
        [-30, "#e9dcf5"], [-20, "#8c6bb1"], [-10, "#2c5bc9"], [-5, "#3d8fe0"], [0, "#9bd6f2"], [1, "#b4e3a8"], [8, "#5cb85c"],
        [14, "#f5e050"], [20, "#f6a838"], [26, "#d42a2a"], [32, "#7a0c3a"]],
        "note": "Blue line: 0°C, the usual rain/snow dividing line. Black lines: 850 mb height, dam"},
    "mlcape": {"label": "Storm fuel, mixed layer (MLCAPE)", "unit": "J/kg", "stops": [
        [100, "#e0f2fe"], [500, "#a7f3d0"], [1000, "#fde047"], [2000, "#fb923c"], [3000, "#ef4444"], [4000, "#be185d"]]},
    "cin": {"label": "The lid on storms (CIN, mixed layer)", "unit": "J/kg", "stops": [
        [25, "#e0e7ff"], [50, "#a5b4fc"], [100, "#6366f1"], [200, "#3730a3"], [300, "#1e1b4b"]], "note": "Darker = stronger lid"},
    "shear6": {"label": "Wind change, ground to 20,000 ft (0-6 km shear)", "unit": "kt", "stops": [
        [20, "#e0f2fe"], [30, "#7dd3fc"], [40, "#22c55e"], [50, "#facc15"], [60, "#f97316"], [80, "#dc2626"]], "note": "Barbs: the shear, knots. 40 kt and up: supercells possible"},
    "srh1": {"label": "Low-level spin (0-1 km helicity)", "unit": "m²/s²", "stops": [
        [50, "#e0f2fe"], [100, "#93c5fd"], [150, "#facc15"], [250, "#f97316"], [400, "#dc2626"], [600, "#86198f"]], "note": "150 and up with storm fuel: tornado red flag"},
    "lapse": {"label": "How fast air cools with height (700-500 mb lapse rate)", "unit": "°C/km", "stops": [
        [6, "#e0f2fe"], [6.5, "#bae6fd"], [7, "#fde68a"], [7.5, "#fb923c"], [8, "#ef4444"], [9, "#86198f"]], "note": "7.5 and up: steep, bigger hail"},
    "pwat": {"label": "Water in the air (precipitable water)", "unit": "in", "stops": [
        [0.25, "#8b6b4a"], [0.5, "#d6c79a"], [0.75, "#d9f99d"], [1.0, "#86efac"], [1.25, "#22c55e"], [1.5, "#16a3a3"], [1.75, "#1f6fd1"],
        [2.0, "#5b3fc4"], [2.5, "#9b2fae"]]},
    "stp": {"label": "Tornado ingredients (significant tornado parameter)", "unit": "", "stops": [
        [0.5, "#fde68a"], [1, "#fb923c"], [2, "#ef4444"], [4, "#b91c1c"], [6, "#86198f"], [10, "#4c1d95"]], "note": "Over 1: ingredients for strong tornadoes together"},
    "scp": {"label": "Supercell ingredients (supercell composite)", "unit": "", "stops": [
        [1, "#bae6fd"], [2, "#22c55e"], [4, "#facc15"], [8, "#f97316"], [12, "#dc2626"], [20, "#86198f"]], "note": "Over 1: rotating storms favored"},
    "prob": {"label": "Chance among the model runs", "unit": "%", "stops": PROB_STOPS},
    "chance": {"label": "Chance", "unit": "%", "stops": PROB_STOPS},
    "trange": {"label": "Likely temperature range width", "unit": "°F",
               "stops": [[0, "#173b70"], [4, "#238992"], [8, "#92d2b1"], [12, "#f9d870"],
                         [16, "#f18542"], [22, "#ad3053"]],
               "note": "Wider means less certain. Blank areas have no range. Before local adjustments."},
    "spread": {"label": "How much the GEFS runs disagree at 500 mb (spread)", "unit": "m", "stops": [
        [10, "#e0f2fe"], [20, "#93c5fd"], [30, "#facc15"], [45, "#f97316"], [60, "#dc2626"], [90, "#86198f"]],
        "note": "Lines: average 500 mb height, dam. More spread = less certain"},
    "smoke": {"label": "Wildfire smoke near the ground", "unit": "µg/m³", "stops": [
        [5, "#f5f0dc"], [12, "#e6d3a3"], [35, "#d9a066"], [55, "#b5651d"], [150, "#7f1d1d"], [250, "#4a044e"]],
        "note": "35 and up is unhealthy for sensitive groups (like PM2.5)"},
    "ptype": {"label": "Rain, snow, sleet or freezing rain", "unit": "", "steps": True, "min": "Rain", "max": "Freezing rain",
              "stops": [[1, "#22c55e"], [2, "#3b82f6"], [3, "#f97316"], [4, "#ec4899"]],
              "note": "Green: rain. Blue: snow. Orange: sleet. Pink: freezing rain. Darker = falling harder. "
                      "Gray lines: sea-level pressure. Dashed: 1000-500 mb thickness (blue 540 and below, snow likely)"},
    "snow6": {"label": "Snowfall, 6 hours", "unit": "in", "stops": [
        [0.1, "#dbeafe"], [0.5, "#93c5fd"], [1, "#60a5fa"], [2, "#2563eb"], [4, "#1e3a8a"], [6, "#7c3aed"], [8, "#c026d3"],
        [12, "#f472b6"]]},
    "ice": {"label": "Ice buildup from freezing rain, 6 hours", "unit": "in", "stops": [
        [0.01, "#fbcfe8"], [0.05, "#f472b6"], [0.1, "#db2777"], [0.25, "#9d174d"], [0.5, "#581c87"], [1, "#1e1b4b"]],
        "note": "0.25 inch and up brings down limbs and power lines"},
    "sky": {"label": "Cloud cover", "unit": "%", "alpha": 170, "stops": [
        [10, "#f1f5f9"], [25, "#cbd5e1"], [50, "#94a3b8"], [75, "#64748b"], [100, "#334155"]]},
    "wind80": {"label": "Wind at 260 ft (80 m)", "unit": "mph", "stops": WIND_STOPS},
    "wind100": {"label": "Wind at 330 ft (100 m, wind-farm hub height)", "unit": "mph", "stops": WIND_STOPS},
    # The standard map set (std_maps): every model gets these where its free data allows.
    "wind700": {"label": "700 mb wind (about 10,000 ft)", "unit": "kt", "stops": WIND500_STOPS,
                "note": "Lines: 700 mb height every 3 dam. Barbs: wind in knots"},
    "wind850": {"label": "850 mb wind (about 5,000 ft): the low-level jet", "unit": "kt", "stops": WIND500_STOPS,
                "note": "Lines: 850 mb height every 3 dam. Barbs: wind in knots"},
    "t500": {"label": "500 mb temperature (about 18,000 ft)", "unit": "°C", "stops": [
        [-50, "#e9dcf5"], [-44, "#8c6bb1"], [-38, "#4a3fa8"], [-32, "#2c5bc9"], [-26, "#3d8fe0"], [-20, "#9bd6f2"],
        [-16, "#b4e3a8"], [-12, "#5cb85c"], [-8, "#f5e050"], [-4, "#f6a838"], [0, "#d42a2a"], [4, "#7a0c3a"]],
        "note": "Lines: 500 mb height every 6 dam. Barbs: wind in knots. -20°C and colder over storms helps hail"},
    "t700": {"label": "700 mb temperature (about 10,000 ft)", "unit": "°C", "stops": [
        [-30, "#e9dcf5"], [-24, "#8c6bb1"], [-18, "#4a3fa8"], [-12, "#2c5bc9"], [-6, "#3d8fe0"], [0, "#9bd6f2"],
        [1, "#b4e3a8"], [5, "#5cb85c"], [9, "#f5e050"], [12, "#f6a838"], [15, "#d42a2a"], [20, "#7a0c3a"]],
        "note": "Lines: 700 mb height every 3 dam. Barbs: wind in knots. 12°C and warmer is a strong cap on storms"},
    "z500a": {"label": "500 mb height compared with normal", "unit": "dam", "stops": [
        [-30, "#312e81"], [-24, "#1e3a8a"], [-18, "#1d4ed8"], [-12, "#3b82f6"], [-6, "#93c5fd"], [-3, "#dbeafe"],
        [3, "#fee2e2"], [6, "#fca5a5"], [12, "#ef4444"], [18, "#b91c1c"], [24, "#7f1d1d"], [30, "#581c87"]],
        "note": "Blue: lower than normal (troughs, often stormy or cold). Red: higher (ridges, often warm and dry). "
                "Lines: 500 mb height, dam. Normal = 2000-2019 average from NOAA's GEFS reforecast"},
    "t850a": {"label": "850 mb temperature compared with normal", "unit": "°C", "stops": [
        [-20, "#312e81"], [-15, "#1e3a8a"], [-10, "#1d4ed8"], [-6, "#3b82f6"], [-3, "#93c5fd"], [-1, "#dbeafe"],
        [1, "#fee2e2"], [3, "#fca5a5"], [6, "#ef4444"], [10, "#b91c1c"], [15, "#7f1d1d"], [20, "#581c87"]],
        "note": "Blue: colder than normal about 5,000 ft up. Red: warmer. Lines: 850 mb height, dam. "
                "Normal = 2000-2019 average from NOAA's GEFS reforecast"},
    "rh2": {"label": "Relative humidity near the ground", "unit": "%", "stops": [
        [0, "#7c2d12"], [10, "#a16207"], [20, "#ca8a04"], [30, "#e6c27a"], [40, "#f1e4c3"], [50, "#f1f5f9"],
        [60, "#cdeccd"], [70, "#8fd694"], [80, "#3fae5a"], [90, "#1b7f3b"], [100, "#0b4d24"]],
        "note": "Under 15% with wind is fire weather. 90% and up: fog or rain likely"},
    **{f"rain{n}": {"label": f"Rain and melted snow, {n} hours", "unit": "in", "stops": stops}
       for n, stops in ((3, RAIN_SHORT), (9, RAIN_SHORT), (12, RAIN_SHORT), (24, RAIN_LONG), (48, RAIN_LONG),
                        (120, RAIN_LONG))},
}

# Picture name -> label for the map list on the page.
FIELD_NAMES = {
    "temp": "Temperature", "precip": "Rain and snow, with pressure", "wind": "Wind", "upper": "250 mb: jet stream (34,000 ft)",
    "radar": "Computer radar", "rain1": "Rain, 1 hour", "rain6": "Rain, 6 hours", "gust": "Wind gusts",
    "uh": "Storm rotation tracks", "storms40": "Chance of strong storms", "rotation": "Chance of rotating storms",
    "heavy": "Chance of 1 inch of rain in 3 hours",
    "dew": "Dew point (humidity)", "cape": "Storm fuel (CAPE)", "qpf": "Total rain since the run started",
    "snow": "Total snowfall", "hail": "Hail size", "ltng": "Lightning",
    "h200": "200 mb: jet stream (39,000 ft)", "h300": "300 mb: jet stream (30,000 ft)", "h500": "500 mb: heights and spin (18,000 ft)",
    "h500w": "500 mb: heights and wind (18,000 ft)", "h700": "700 mb: mid-level moisture (10,000 ft)", "h850": "850 mb: temperature (5,000 ft)",
    "mlcape": "Storm fuel, mixed layer (MLCAPE)", "cin": "Lid on storms (CIN)", "shear6": "Wind change to 20,000 ft (0-6 km shear)",
    "srh1": "Low-level spin (0-1 km helicity)", "lapse": "Mid-level lapse rate", "pwat": "Water in the air (precipitable water)",
    "stp": "Tornado ingredients (STP)", "scp": "Supercell ingredients (SCP)",
    "shear1": "Wind change to 3,300 ft (0-1 km bulk shear)", "shear": "Wind change to 18,000 ft (bulk shear)",
    "mslp": "Sea-level pressure and wind", "t3h": "Temperature change, 3 hours", "td3h": "Dew point change, 3 hours",
    "cape3h": "Storm fuel change, 3 hours", "jet250": "250 mb: jet stream (34,000 ft)", "jet300": "300 mb: jet stream (30,000 ft)",
    # Chance maps (GEFS and REFS), the blend (NBM) and the new storm model (RRFS).
    "rain24half": "Chance of 1/2 inch of rain in 24 hours", "rain24one": "Chance of 1 inch of rain in 24 hours",
    "freeze": "Chance of freezing (below 32°F)", "wind25": "Chance of wind over 25 mph", "spread500": "500 mb: average and spread",
    "pfrzra": "Chance of freezing rain", "wind34": "Chance of wind over 34 mph at 260 ft", "fog": "Chance of dense fog (under 1/4 mile)",
    "smoke": "Wildfire smoke near the ground", "ptype": "Rain, snow, sleet or freezing rain",
    "pop6": "Chance of rain or snow, 6 hours", "tstm": "Chance of thunder, 6 hours", "snow6": "Snowfall, 6 hours",
    "ice6": "Ice buildup, 6 hours", "sky": "Cloud cover", "wind80": "Wind at 260 ft (80 m)",
    "wind100": "Wind at 330 ft (100 m, wind farms)", "feels": "Feels like",
    "stormnear": "Chance of a storm within 25 miles, 1 hour",
    # The standard map set (std_maps and the rain totals in render_model).
    "h700w": "700 mb: heights and wind (10,000 ft)", "h850w": "850 mb: heights and wind (5,000 ft)",
    "t500": "500 mb: temperature, heights and wind", "t700": "700 mb: temperature, heights and wind",
    "z500a": "500 mb height anomaly (vs. normal)", "t850a": "850 mb temperature anomaly (vs. normal)",
    "rh2": "Relative humidity", "tempw": "Temperature and wind", "tempwp": "Temperature, wind and pressure",
    "deww": "Dew point and wind", "rain3": "Rain, 3 hours", "rain9": "Rain, 9 hours", "rain12": "Rain, 12 hours",
    "rain24": "Rain, 24 hours", "rain48": "Rain, 48 hours", "rain120": "Rain, 5 days (120 hours)",
}
# Names that read better with the full set next to them (precip and NBM's rain6 are both
# the 6-hour total, so switching between them keeps the map).
FIELD_NAMES.update({
    "trange": "Temperature uncertainty (range width)",
    "h200": "200 mb: heights and wind", "h300": "300 mb: heights and wind",
    "jet300": "300 mb: heights and wind", "gust": "10 m wind gusts",
    "precip": "Rain, 6 hours", "rain6": "Rain, 6 hours", "qpf": "Rain, total since the run started",
    "h850": "850 mb: temperature, heights and wind", "feels": "Wind chill and heat index (feels like)",
    "mslp": "Wind and sea-level pressure", "radar": "Computer radar (composite reflectivity)",
})
# Legend used by each picture.
FIELD_LEGEND = {"precip": "precip", "storms40": "prob", "rotation": "prob", "heavy": "prob",
                "h200": "jet200", "h300": "jet300", "h500": "vort", "h500w": "wind500", "h700": "rh700", "h850": "t850",
                "h700w": "wind700", "h850w": "wind850", "tempw": "temp", "tempwp": "temp", "deww": "dew",
                "jet300": "jet300d", "shear": "shear5",
                **{k: "prob" for k in ("rain24half", "rain24one", "freeze", "wind25", "pfrzra", "wind34", "fog")},
                "pop6": "chance", "tstm": "chance", "stormnear": "chance", "spread500": "spread", "ice6": "ice", "feels": "temp"}

# Below these values the map stays see-through.
FADE = {"trange": None, "temp": None, "precip": (0.005, 0.02), "wind": (5, 15), "upper": (66, 70), "radar": (4, 6),
        "rain1": (0.005, 0.015), "rain6": (0.005, 0.02), "gust": (10, 20), "uh": (15, 30), "prob": (5, 12),
        "dew": None, "cape": (100, 300), "qpf": (0.005, 0.03), "snow": (0.05, 0.3), "hail": (0.2, 0.3), "ltng": (0.02, 0.08),
        "jet200": (66, 70), "jet300": (66, 70), "wind500": (15, 22), "vort": (10, 14), "rh700": (60, 75), "t850": None,
        "mlcape": (100, 300), "cin": (15, 35), "shear6": (15, 25), "srh1": (40, 80), "lapse": (5.8, 6.3), "pwat": None,
        "stp": (0.2, 0.6), "scp": (0.5, 1.2), "jet250": (66, 70), "jet300d": (66, 70), "mslp": (8, 14),
        "shear1": (8, 14), "shear5": (15, 25),
        "chance": (5, 12), "spread": (5, 12), "smoke": (3, 8), "ptype": (0.5, 0.6), "snow6": (0.05, 0.2),
        "ice": (0.005, 0.01), "sky": (5, 30), "wind80": (5, 15), "wind100": (5, 15),
        "wind700": (15, 22), "wind850": (15, 22), "t500": None, "t700": None, "rh2": None,
        **{f"rain{n}": (0.005, 0.02) for n in (3, 9, 12, 24, 48, 120)},
        # Changes and anomalies: see-through near zero, either way.
        "t3h": ("abs", 1, 3), "td3h": ("abs", 1, 3), "cape3h": ("abs", 100, 300),
        "z500a": ("abs", 1.5, 3), "t850a": ("abs", 0.5, 1)}


# Color bands, like the filled maps on NOAA and most weather sites: every value
# in a band gets one color, so edges are crisp instead of a soft blend. A number
# is the band width (temperature every 2 °F); "stops" means one band per legend
# stop (rain 0.1, 0.25, 0.5 inch ...).
BANDS = {
    "temp": 2, "dew": 2, "t850": 1, "t3h": 1, "td3h": 1,
    "t500": 1, "t700": 1, "z500a": 3, "t850a": 1, "rh2": 5, "wind700": 5, "wind850": 5,
    **{f"rain{n}": "stops" for n in (3, 9, 12, 24, 48, 120)},
    "wind": 5, "gust": 5, "wind80": 5, "wind100": 5, "upper": "stops", "jet200": "stops", "jet250": "stops", "jet300": "stops",
    "jet300d": "stops", "wind500": 5, "shear1": 5, "shear5": 5, "shear6": 5,
    "cape": 250, "mlcape": 250, "cape3h": 250, "cin": 25, "srh1": 25, "lapse": 0.25, "pwat": 0.1,
    "vort": 2, "rh700": 5, "spread": 5, "sky": 10, "stp": 0.5, "scp": 1, "mslp": 5,
    **{k: "stops" for k in ("precip", "rain1", "rain6", "qpf", "snow", "snow6", "ice", "hail", "ltng", "uh",
                            "prob", "chance", "smoke")},
}
# How solid the colors are (0-255). Full strength, so a color means the same
# value it does on other weather sites; the page itself lets a little map show through.
SOLID = 250


def colorize(values, field):
    leg = LEGENDS[field]
    stops = leg["stops"]
    xs = np.array([s[0] for s in stops], float)
    cols = np.array([hexc(s[1]) for s in stops], float)
    v = np.nan_to_num(values, nan=-9999)
    rgba = np.zeros(values.shape + (4,), np.uint8)
    raw = v
    band = BANDS.get(field)
    if isinstance(band, (int, float)):
        # Color each band by its middle, so 32-33.9 °F is one shade (above freezing).
        v = np.floor(v / band) * band + band / 2
    if leg.get("steps") or band == "stops":
        idx = np.clip(np.searchsorted(xs, v, side="right") - 1, 0, len(xs) - 1)
        rgba[..., :3] = cols[idx].astype(np.uint8)
    else:
        for c in range(3):
            rgba[..., c] = np.interp(v, xs, cols[:, c]).astype(np.uint8)
    fade = FADE[field]
    top = leg.get("alpha", SOLID)
    if fade is None:
        alpha = np.full(values.shape, float(top))
    elif fade[0] == "abs":
        alpha = np.clip((np.abs(raw) - fade[1]) / (fade[2] - fade[1]), 0, 1) * top
    else:
        alpha = np.clip((raw - fade[0]) / (fade[1] - fade[0]), 0, 1) * top
    alpha[np.isnan(values)] = 0
    rgba[..., 3] = alpha.astype(np.uint8)
    return rgba


# ---- projection ---------------------------------------------------------------

def merc_y(lat):
    s = np.sin(np.radians(lat))
    return 0.5 - np.log((1 + s) / (1 - s)) / (4 * np.pi)


class Area:
    """Latitude and longitude of every output pixel (Mercator) for one map area."""

    def __init__(self, bbox, width):
        w, s, e, n = bbox
        y0, y1 = merc_y(n), merc_y(s)
        self.bbox, self.width = bbox, width
        self.height = int(round(width * (y1 - y0) / ((e - w) / 360)))
        ys = y0 + (np.arange(self.height) + 0.5) / self.height * (y1 - y0)
        self.lats = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ys))))
        self.lons = w + (np.arange(width) + 0.5) / width * (e - w)


class PointArea:
    """A regular latitude/longitude grid (south to north), for sampling model fields at spots."""

    def __init__(self, spec):
        st = spec["step"]
        self.lats = spec["south"] + np.arange(spec["ny"]) * st
        self.lons = spec["west"] + np.arange(spec["nx"]) * st


_areas = {}

# Sharp pictures for zooming in: the storm models' main maps again at 1.5 times the
# width (2400 pixels, about 2.2 km each at 40°N), so NOAA's whole 3 km grid shows. The
# standard pictures are a bit coarser than that grid. While a thread is inside sharp(),
# area(), smooth(), pressure_centers() and picture() all work at the bigger size, so the
# same drawing code makes the same map with the same look.
SHARP = 1.5
_sharp = threading.local()


def scale():
    return getattr(_sharp, "scale", 1)


class sharp_size:
    """with sharp_size(): draw at the sharp size, reading only the fields those maps need."""

    def __enter__(self):
        _sharp.scale = SHARP

    def __exit__(self, *_):
        _sharp.scale = 1


def area(name):
    k = scale()
    if (name, k) not in _areas:
        bbox, width = AREAS[name]
        _areas[name, k] = Area(bbox, round(width * k))
    return _areas[name, k]


class Grid:
    """A regular lat/lon field; .sample(area) resamples it onto the output pixels."""

    def __init__(self, values, lat0, dlat, lon0, dlon):
        self.values, self.lat0, self.dlat, self.lon0, self.dlon = values, lat0, dlat, lon0, dlon

    def sample(self, ar, order=1):
        """order 1 blends neighbors; order 0 takes the nearest (for type codes, which can't be blended)."""
        lon = ar.lons.copy()
        if self.lon0 >= 0:
            lon = np.where(lon < 0, lon + 360, lon)
        rows = (ar.lats - self.lat0) / self.dlat
        cols = (lon - self.lon0) / self.dlon
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        return map_coordinates(self.values, [rr, cc], order=order, mode="nearest")


class LambertGrid:
    """A Lambert conformal field (HRRR, HREF) on a sphere; pixels outside it come out blank."""

    def __init__(self, values, lat0, lon0, lad, lov, latin1, latin2, dx, dy, radius):
        r = np.radians
        self.values, self.dx, self.dy, self.radius = values, dx, dy, radius
        self.lov = r(((lov + 180) % 360) - 180)
        p1, p2 = r(latin1), r(latin2)
        if abs(latin1 - latin2) < 1e-6:
            self.n = np.sin(p1)
        else:
            self.n = np.log(np.cos(p1) / np.cos(p2)) / np.log(np.tan(np.pi / 4 + p2 / 2) / np.tan(np.pi / 4 + p1 / 2))
        self.f = np.cos(p1) * np.tan(np.pi / 4 + p1 / 2) ** self.n / self.n
        self.rho0 = self._rho(r(lad))
        self.x0, self.y0 = self.xy(lat0, ((lon0 + 180) % 360) - 180)

    def _rho(self, phi):
        return self.radius * self.f / np.tan(np.pi / 4 + phi / 2) ** self.n

    def xy(self, lat, lon):
        rho = self._rho(np.radians(lat))
        dl = np.radians(lon) - self.lov
        dl = (dl + np.pi) % (2 * np.pi) - np.pi
        t = self.n * dl
        return rho * np.sin(t), self.rho0 - rho * np.cos(t)

    def rotation(self, ar):
        """Angle (radians) that turns this grid's winds into true east/north winds at each output pixel."""
        dl = np.radians(ar.lons)[None, :] - self.lov
        dl = (dl + np.pi) % (2 * np.pi) - np.pi
        return np.broadcast_to(self.n * dl, (len(ar.lats), len(ar.lons)))

    def sample(self, ar):
        la, lo = np.meshgrid(ar.lats, ar.lons, indexing="ij")
        x, y = self.xy(la, lo)
        cols, rows = (x - self.x0) / self.dx, (y - self.y0) / self.dy
        ny, nx = self.values.shape
        out = map_coordinates(np.nan_to_num(self.values, nan=0), [rows, cols], order=1, mode="nearest")
        bad = map_coordinates(np.isnan(self.values).astype(np.float32), [rows, cols], order=1, mode="nearest") > 0.5
        out[bad | (rows < -0.5) | (cols < -0.5) | (rows > ny - 0.5) | (cols > nx - 0.5)] = np.nan
        return out


def earth_wind(gu, gv, ar):
    """u and v on the output pixels as true east/north winds (HRRR and HREF give them along their own grid)."""
    u, v = gu.sample(ar), gv.sample(ar)
    if not hasattr(gu, "rotation"):
        return u, v
    a = gu.rotation(ar)
    c, s = np.cos(a), np.sin(a)
    return c * u + s * v, -s * u + c * v


R_EARTH = 6371000.0


def kinematics(u, v, ar):
    """Divergence and relative vorticity (1/s) of an east/north wind on a map area."""
    lat = np.radians(ar.lats)
    lon = np.radians(ar.lons)
    cos, tan = np.cos(lat)[:, None], np.tan(lat)[:, None]
    du_x, dv_x = np.gradient(u, lon, axis=1), np.gradient(v, lon, axis=1)
    du_y, dv_y = np.gradient(u, lat, axis=0), np.gradient(v, lat, axis=0)
    div = du_x / (R_EARTH * cos) + dv_y / R_EARTH - v * tan / R_EARTH
    vort = dv_x / (R_EARTH * cos) - du_y / R_EARTH + u * tan / R_EARTH
    return div, vort


def decode(msg_bytes):
    gid = eccodes.codes_new_from_message(msg_bytes)
    try:
        g = lambda k: eccodes.codes_get(gid, k)  # noqa: E731
        vals = eccodes.codes_get_values(gid)
        missing = g("missingValue")
        if g("bitmapPresent") or (eccodes.codes_is_defined(gid, "missingValueManagementUsed") and g("missingValueManagementUsed")):
            vals = np.where(vals == missing, np.nan, vals)
        if g("gridType") == "lambert":
            nx, ny = g("Nx"), g("Ny")
            vals = vals.reshape(ny, nx)
            if eccodes.codes_is_defined(gid, "alternativeRowScanning") and g("alternativeRowScanning"):
                # Every other row is stored right to left (NBM).
                vals[1::2] = vals[1::2, ::-1]
            if not g("jScansPositively"):
                vals = vals[::-1]
            lat0 = g("latitudeOfFirstGridPointInDegrees")
            if not g("jScansPositively"):
                lat0 = g("latitudeOfLastGridPointInDegrees") if eccodes.codes_is_defined(gid, "latitudeOfLastGridPointInDegrees") else lat0
            try:
                radius = g("radius")
            except Exception:  # noqa: BLE001
                radius = 6371229.0
            return LambertGrid(vals, lat0, g("longitudeOfFirstGridPointInDegrees"), g("LaDInDegrees"), g("LoVInDegrees"),
                               g("Latin1InDegrees"), g("Latin2InDegrees"), g("DxInMetres"), g("DyInMetres"), radius)
        ni, nj = g("Ni"), g("Nj")
        lat0, lat1 = g("latitudeOfFirstGridPointInDegrees"), g("latitudeOfLastGridPointInDegrees")
        lon0, dlon = g("longitudeOfFirstGridPointInDegrees"), g("iDirectionIncrementInDegrees")
        vals = vals.reshape(nj, ni)
    finally:
        eccodes.codes_release(gid)
    if lon0 > 180:
        lon0 -= 360
    dlat = (lat1 - lat0) / (nj - 1)
    return Grid(vals, lat0, dlat, lon0, dlon)


# ---- downloads ----------------------------------------------------------------

_nomads_lock = threading.Lock()
_nomads_last = [0.0]


def polite(url):
    """NOMADS allows about 120 requests a minute; stay well under it."""
    if "nomads.ncep.noaa.gov" not in url:
        return
    with _nomads_lock:
        wait = _nomads_last[0] + 0.7 - time.time()
        if wait > 0:
            time.sleep(wait)
        _nomads_last[0] = time.time()


def get(url, headers=None, tries=6):
    kept = getattr(_sharp, "kept", None)
    if kept is not None and not headers and url.endswith(".idx"):
        if url not in kept:
            kept[url] = download(url, headers, tries)
        return kept[url]
    return download(url, headers, tries)


def download(url, headers=None, tries=6):
    for i in range(tries):
        polite(url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            err = e
            if e.code in (429, 503):  # "Slow Down": back off longer, with jitter so threads spread out
                time.sleep(min(60, 4 * 2 ** i) + random.random() * 3)
                continue
        except Exception as e:  # noqa: BLE001
            err = e
        time.sleep(2 ** i)
    raise err


def exists(url):
    polite(url)
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def ranges_get(url, spans, gap=1 << 20, fetch=None):
    """Fetch byte ranges, joining ones less than `gap` apart into one request
    (fewer requests keeps S3 from answering 503 Slow Down)."""
    kept = getattr(_sharp, "kept", None)
    if kept is not None and scale() != 1:
        # The sharp pass reads the bytes the standard pass just downloaded.
        return {k: kept[url, *span] for k, span in spans.items() if (url, *span) in kept}
    # The last field in a file has no end offset (""): it runs to the end of the file.
    order = sorted(spans.items(), key=lambda kv: kv[1][0])
    groups = []
    for k, (a, b) in order:
        if groups and groups[-1][1] != "" and a - groups[-1][1] <= gap:
            groups[-1][1] = "" if b == "" else max(groups[-1][1], b)
            groups[-1][2].append((k, a, b))
        else:
            groups.append([a, b, [(k, a, b)]])
    out = {}
    for a0, b0, parts in groups:
        raw = (fetch or get)(url, {"Range": f"bytes={a0}-{b0}"})
        for k, a, b in parts:
            out[k] = raw[a - a0:] if b == "" else raw[a - a0:b - a0 + 1]
            if kept is not None and k in SHARP_NEEDS:
                kept[url, a, b] = out[k]
    return out


def idx_spans(text, want):
    """Byte ranges from a NOAA .idx listing. want: {name: test(var, level, fcst, rest)}."""
    if scale() != 1:
        want = {k: v for k, v in want.items() if k in SHARP_NEEDS}
    rows = [line.split(":") for line in text.splitlines() if line.strip()]
    offs = [int(r[1]) for r in rows]
    spans = Spans()
    for i, r in enumerate(rows):
        # Some files (NAM) pack u and v wind in one message, listed as 624.1 and 624.2
        # with the same offset: the message ends where the next offset starts.
        nxt = next((o for o in offs[i + 1:] if o > offs[i]), None)
        end = nxt - 1 if nxt is not None else ""
        var, level, fcst, rest = r[3], r[4], r[5] if len(r) > 5 else "", ":".join(r[6:])
        for name, test in want.items():
            if name not in spans and test(var, level, fcst, rest):
                spans[name] = (offs[i], end)
                if "." in r[0]:
                    spans.parts[name] = int(r[0].split(".")[1])
    return spans


class Spans(dict):
    """Byte ranges by name; .parts gives the field number inside a packed message."""

    def __init__(self):
        super().__init__()
        self.parts = {}


# eccodes has one on/off switch for packed messages, shared by every thread. Hours are
# drawn side by side, so without this lock one hour can switch it off while another is reading.
PACKED_LOCK = threading.Lock()


def unpack_parts(raw, spans):
    """Turn packed messages (several fields in one) into the one wanted field each."""
    for name, part in spans.parts.items():
        if part > 1 and name in raw:
            with PACKED_LOCK:
                eccodes.codes_grib_multi_support_on()
                try:
                    with tempfile.TemporaryFile() as f:  # eccodes reads packed fields from a real file
                        f.write(raw[name])
                        f.seek(0)
                        gid = None
                        for _ in range(part):
                            if gid is not None:
                                eccodes.codes_release(gid)
                            gid = eccodes.codes_grib_new_from_file(getattr(f, "file", f))
                        raw[name] = eccodes.codes_get_message(gid)
                        eccodes.codes_release(gid)
                finally:
                    eccodes.codes_grib_multi_support_off()
    return raw


def k_to_f(k):
    return (k - 273.15) * 9 / 5 + 32


# GFS: the .idx file lists each field with its byte offset.
GFS_WANT = {
    "t2": "TMP:2 m above ground:", "msl": "PRMSL:mean sea level:", "u10": "UGRD:10 m above ground:",
    "v10": "VGRD:10 m above ground:", "z500": "HGT:500 mb:", "z250": "HGT:250 mb:", "u250": "UGRD:250 mb:", "v250": "VGRD:250 mb:",
    "d2": "DPT:2 m above ground:", "cape": "CAPE:surface:",
    "u500": "UGRD:500 mb:", "v500": "VGRD:500 mb:",
    # Upper-air maps.
    "z200": "HGT:200 mb:", "u200": "UGRD:200 mb:", "v200": "VGRD:200 mb:",
    "z300": "HGT:300 mb:", "u300": "UGRD:300 mb:", "v300": "VGRD:300 mb:", "av500": "ABSV:500 mb:",
    "z700": "HGT:700 mb:", "rh700": "RH:700 mb:", "z850": "HGT:850 mb:", "t850": "TMP:850 mb:",
    "u700": "UGRD:700 mb:", "v700": "VGRD:700 mb:", "u850": "UGRD:850 mb:", "v850": "VGRD:850 mb:",
    # Gusts and wind at 100 m (330 ft, wind-farm hub height), like the other big models.
    "gust": "GUST:surface:", "u100": "UGRD:100 m above ground:", "v100": "VGRD:100 m above ground:",
    # Rain, snow, sleet or freezing rain right at the map time (the first listing; the
    # 6-hour averages come after it).
    "crain": "CRAIN:surface:", "csnow": "CSNOW:surface:", "cicep": "CICEP:surface:", "cfrzr": "CFRZR:surface:",
    # How hard it's falling right then (shades the type map) and the 1000 mb height for thickness.
    "prate": "PRATE:surface:", "z1000": "HGT:1000 mb:",
    # The standard map set (see std_maps): 500 and 700 mb temperature, humidity at 2 m,
    # computer radar, water in the air and cloud cover (the map-time values, listed first).
    "t500": "TMP:500 mb:", "t700": "TMP:700 mb:", "rh2": "RH:2 m above ground:", "refc": "REFC:entire atmosphere:",
    "pwat": "PWAT:entire atmosphere (considered as a single layer):", "tcc": "TCDC:entire atmosphere:",
}


def gfs_url(run, h):
    return f"{GFS}/gfs.{run[:8]}/{run[8:]}/atmos/gfs.t{run[8:]}z.pgrb2.0p25.f{h:03d}"


# Only the 00 and 12 UTC GFS runs are drawn (like ECMWF): this keeps the job
# inside GitHub's free 2,000 minutes a month.
def gfs_latest(now):
    t = now.replace(minute=0, second=0, microsecond=0)
    t -= dt.timedelta(hours=t.hour % 6)
    for _ in range(4):
        run = t.strftime("%Y%m%d%H")
        if exists(gfs_url(run, HOURS[-1]) + ".idx"):
            return run
        t -= dt.timedelta(hours=6)
    return None


def gfs_fields(run, h):
    idx = get(gfs_url(run, h) + ".idx").decode().splitlines()
    rows = [line.split(":") for line in idx]
    offs = [int(r[1]) for r in rows]
    spans = {}
    for i, r in enumerate(rows):
        key = ":".join(r[3:5]) + ":"
        end = offs[i + 1] - 1 if i + 1 < len(rows) else ""
        for name, want in GFS_WANT.items():
            if key == want and name not in spans:
                spans[name] = (offs[i], end)
        if h >= 6 and r[3] == "APCP" and r[5] == f"{h - 6}-{h} hour acc fcst" and "tp6" not in spans:
            spans["tp6"] = (offs[i], end)
        # Total since the run started: "0-30 hour acc fcst", or "0-2 day acc fcst" on whole days.
        if h >= 6 and r[3] == "APCP" and r[5] in (f"0-{h} hour acc fcst", f"0-{h // 24} day acc fcst") and "tpt" not in spans:
            spans["tpt"] = (offs[i], end)
    raw = ranges_get(gfs_url(run, h), spans)
    ar = area("na")
    g = {k: decode(v).sample(ar) for k, v in raw.items()}
    out = {
        "t2": (g["t2"] - 273.15) * 9 / 5 + 32, "msl": g["msl"] / 100,
        "w10": np.hypot(g["u10"], g["v10"]) * 2.23694, "z500": g["z500"] / 10,
        **jet(g, 250),
        "tp6": g["tp6"] / 25.4 if "tp6" in g else None,  # kg/m2 = mm
        "d2": k_to_f(g["d2"]) if "d2" in g else None, "cape": g.get("cape"),
        "qpf": g["tpt"] / 25.4 if "tpt" in g else None,
        **surface_wind(g),
        **upper_air(g, lambda: g["av500"] * 1e5),
        "gust": g["gust"] * 2.23694 if "gust" in g else None,
        "w100": np.hypot(g["u100"], g["v100"]) * 2.23694 if "u100" in g and "v100" in g else None,
        "snow": gfs_snow_total(run, h) if h >= 6 else None,
        "ptype": ptype_from(g) if h > 0 else None,
        **rate_thick(g, "prate"),
        **std_fields(g),
        "refc": g.get("refc"),
    }
    return out


def std_fields(g):
    """The extra fields behind the standard map set, in map units, from raw grids
    (K, %, kg/m2) on the map pixels: 500/700 mb temperature (C), 2 m humidity (%),
    water in the air (in) and cloud cover (%). Missing ones are left out."""
    out = {}
    for p in (500, 700):
        if f"t{p}" in g:
            out[f"t{p}"] = g[f"t{p}"] - 273.15
    if "rh2" in g:
        out["rh2"] = np.clip(g["rh2"], 0, 100)
    elif "t2" in g and "d2" in g:
        out["rh2"] = rh_from(g["t2"], g["d2"])
    if "pwat" in g:
        out["pwat"] = g["pwat"] / 25.4  # kg/m2 = mm -> in
    if "tcc" in g:
        # ECMWF gives cloud cover as 0-1, NOAA as percent.
        out["sky"] = np.clip(g["tcc"] * (100 if np.nanmax(g["tcc"]) <= 1.01 else 1), 0, 100)
    return out


def gfs_tpt(run, h):
    """GFS rain and melted snow since the run started (inches) at any hour it has a file for
    (hourly to 120, every 3 hours after), for the 3- and 9-hour totals between the drawn hours."""
    if h <= 0:
        return np.zeros((area("na").height, area("na").width), np.float32)
    want = {"tpt": lambda v, lv, f, r: v == "APCP" and lv == "surface" and f in (f"0-{h} hour acc fcst", f"0-{h // 24} day acc fcst")}
    spans = idx_spans(get(gfs_url(run, h) + ".idx").decode(), want)
    return decode(ranges_get(gfs_url(run, h), spans)["tpt"]).sample(area("na")) / 25.4


def rate_thick(g, rate_key):
    """Rain/snow rate (inches of water an hour, from kg/m2/s) and 1000-500 mb thickness (dam)."""
    out = {}
    if rate_key in g:
        out["prate"] = g[rate_key] * 3600 / 25.4
    if "z1000" in g and "z500" in g:
        out["thick"] = (g["z500"] - g["z1000"]) / 10
    return out


_gfs_snow = {}


def gfs_snow6(run, h):
    """10:1 snowfall (inches) in the 6 hours ending at hour h: the rain-and-melted-snow
    amount times the share of those 6 hours GFS calls it snow, times 10. The GFS files
    have no snowfall total of their own (ECMWF and the storm models do)."""
    win = f"{h - 6}-{h} hour"
    want = {"tp6": lambda v, lv, f, r: v == "APCP" and lv == "surface" and f == f"{win} acc fcst",
            "csnow": lambda v, lv, f, r: v == "CSNOW" and lv == "surface" and f == f"{win} ave fcst"}
    spans = idx_spans(get(gfs_url(run, h) + ".idx").decode(), want)
    if len(spans) < 2:
        raise KeyError(f"GFS +{h}h has no 6-hour rain or snow share")
    g = {k: decode(v).sample(area("na")) for k, v in ranges_get(gfs_url(run, h), spans).items()}
    return (g["tp6"] / 25.4 * np.clip(g["csnow"], 0, 1) * 10).astype(np.float32)


def gfs_snow_total(run, h):
    """10:1 snowfall since the run started (inches), adding up the 6-hour pieces."""
    if h < 6:
        return None
    key = (run, h)
    if key not in _gfs_snow:
        before = gfs_snow_total(run, h - 6)
        piece = gfs_snow6(run, h)
        _gfs_snow[key] = piece if before is None else before + piece
    return _gfs_snow[key]


KT = 1.94384  # m/s -> knots


def surface_wind(g):
    """10 m wind and the ground-to-500 mb bulk shear (knots), for the pressure and shear maps."""
    out = {"u10kt": g["u10"] * KT, "v10kt": g["v10"] * KT}
    if "u500" in g and "v500" in g:
        out["shr_u"], out["shr_v"] = (g["u500"] - g["u10"]) * KT, (g["v500"] - g["v10"]) * KT
    return out


def coriolis(ar):
    return (2 * 7.2921e-5 * np.sin(np.radians(ar.lats)))[:, None] * np.ones((1, ar.width))


def jet(g, lv):
    """Wind at one pressure level in knots: speed w<lv> and barbs b<lv>, plus height z<lv> (dam) when there."""
    u, v = g[f"u{lv}"] * KT, g[f"v{lv}"] * KT
    out = {f"w{lv}": np.hypot(u, v), f"b{lv}": (u, v)}
    if f"z{lv}" in g:
        out[f"z{lv}"] = g[f"z{lv}"] / 10
    return out


def upper_air(g, vort):
    """Upper-air fields in map units: heights in dam, wind in mph, vorticity x1e-5/s, RH %, temperature C."""
    out = {}
    try:
        for lv in (500, 700, 850):  # barbs on the 500, 700 and 850 mb maps, like the HRRR and RRFS
            if f"u{lv}" in g and f"v{lv}" in g:
                out.update({k: v for k, v in jet(g, lv).items() if not k.startswith("z")})
        for lv in (200, 300):
            out[f"z{lv}"] = g[f"z{lv}"] / 10
            out.update(jet(g, lv))
        out["av500"] = vort()
        out["z700"], out["rh700"] = g["z700"] / 10, g["rh700"]
        out["z850"], out["t850"] = g["z850"] / 10, g["t850"] - 273.15
    except KeyError as e:  # a missing field just leaves those maps out
        print(f"  upper air: missing {e}", flush=True)
        return {}
    return out


# ECMWF open data: a JSON-lines .index file with byte offsets.
EC_WANT = {("2t", None): "t2", ("msl", None): "msl", ("10u", None): "u10", ("10v", None): "v10",
           ("gh", "500"): "z500", ("gh", "250"): "z250", ("u", "250"): "u250", ("v", "250"): "v250", ("tp", None): "tp",
           ("2d", None): "d2", ("mucape", None): "cape", ("sf", None): "sf",
           ("gh", "200"): "z200", ("u", "200"): "u200", ("v", "200"): "v200", ("gh", "300"): "z300", ("u", "300"): "u300",
           ("v", "300"): "v300", ("vo", "500"): "vo500", ("gh", "700"): "z700", ("r", "700"): "rh700", ("gh", "850"): "z850",
           ("t", "850"): "t850", ("u", "500"): "u500", ("v", "500"): "v500",
           # Gusts (the strongest in the last few hours) and wind at 100 m (330 ft).
           ("10fg", None): "gust", ("100u", None): "u100", ("100v", None): "v100", ("ptype", None): "ptype",
           # The rain/snow rate right now: ECMWF gives a type even where almost nothing falls.
           ("tprate", None): "tprate",
           ("u", "700"): "u700", ("v", "700"): "v700", ("u", "850"): "u850", ("v", "850"): "v850",
           ("gh", "1000"): "z1000",
           # The standard map set: 500/700 mb temperature, water in the air, cloud cover.
           ("t", "500"): "t500", ("t", "700"): "t700", ("tcwv", None): "pwat", ("tcc", None): "tcc"}
# ECMWF precipitation type codes -> our 1 rain, 2 snow, 3 sleet or mix, 4 freezing rain.
EC_PTYPE = {1: 1, 5: 2, 6: 2, 7: 3, 8: 3, 3: 4, 12: 4}


def ec_ptype(code, rate=None):
    """Our type codes from ECMWF's, left blank where less than 0.1 mm (0.004 inch) an hour falls."""
    out = np.full(code.shape, np.nan)
    c = np.rint(code)
    for k, v in EC_PTYPE.items():
        out = np.where(c == k, v, out)
    if rate is not None:
        out = np.where(rate * 3600 >= 0.1, out, np.nan)  # kg/m2/s -> mm/h
    return out


def ec_url(run, h, src="ifs"):
    """Path of one forecast hour, without the mirror in front. src: "ifs" (the regular
    ECMWF model) or "aifs-single" (ECMWF's AI model, same files and names)."""
    return f"/{run[:8]}/{run[8:]}z/{src}/0p25/oper/{run}0000-{h}h-oper-fc"


def ec_get(path, headers=None):
    """Download from the first ECMWF mirror that answers."""
    err = None
    for base in ECMWF_MIRRORS:
        try:
            return get(base + path, headers, tries=3)
        except Exception as e:  # noqa: BLE001  try the next copy
            err = e
    raise err


def ec_exists(path):
    return any(exists(base + path) for base in ECMWF_MIRRORS)


def ec_latest(now, src="ifs", last=HOURS[-1]):
    t = now.replace(minute=0, second=0, microsecond=0)
    t -= dt.timedelta(hours=t.hour % 12)
    for _ in range(4):
        run = t.strftime("%Y%m%d%H")
        if ec_exists(ec_url(run, last, src) + ".index"):
            return run
        t -= dt.timedelta(hours=12)
    return None


_ec_tp = {}


def ec_tp(run, h, src="ifs"):
    """Total precipitation since the start of the run (inches)."""
    if h == 0 or (src == "ifs" and h > 144 and h % 6):
        return None
    key = (src, run, h)
    if key not in _ec_tp:
        idx = [json.loads(x) for x in ec_get(ec_url(run, h, src) + ".index").decode().splitlines() if x.strip()]
        r = next(x for x in idx if x["param"] == "tp")
        raw = ec_get(ec_url(run, h, src) + ".grib2", {"Range": f"bytes={r['_offset']}-{r['_offset'] + r['_length'] - 1}"})
        # The regular model gives meters of water; the AI model gives kg/m2 (= mm).
        _ec_tp[key] = decode(raw).sample(area("na")) * (1000 if src == "ifs" else 1) / 25.4  # -> in
    return _ec_tp[key]


def ec_grids(run, h, src, want, ar=None):
    """The wanted ECMWF fields of one hour on the specified grid (default North America)."""
    idx = [json.loads(x) for x in ec_get(ec_url(run, h, src) + ".index").decode().splitlines() if x.strip()]
    spans = {}
    for r in idx:
        name = want.get((r["param"], r.get("levelist")))
        if name and name != "tp" and name not in spans:
            spans[name] = (r["_offset"], r["_offset"] + r["_length"] - 1)
    raw = ranges_get(ec_url(run, h, src) + ".grib2", spans, fetch=ec_get)
    if ar is None:
        ar = area("na")
    return {k: decode(v).sample(ar, order=0 if k == "ptype" else 1) for k, v in raw.items()}


def ec_tp6(run, h, src="ifs"):
    if h < 6:
        return None
    now_tp, before = ec_tp(run, h, src), ec_tp(run, h - 6, src)
    return np.clip(now_tp - (before if before is not None else 0), 0, None)


def ec_fields(run, h):
    g = ec_grids(run, h, "ifs", EC_WANT)
    tp6 = None
    if h >= 6:
        now_tp, before = ec_tp(run, h), ec_tp(run, h - 6)
        tp6 = np.clip(now_tp - (before if before is not None else 0), 0, None)
    return {
        "t2": (g["t2"] - 273.15) * 9 / 5 + 32, "msl": g["msl"] / 100,
        "w10": np.hypot(g["u10"], g["v10"]) * 2.23694, "z500": g["z500"] / 10,
        **jet(g, 250), "tp6": tp6,
        "d2": k_to_f(g["d2"]) if "d2" in g else None, "cape": g.get("cape"),
        "qpf": ec_tp(run, h) if h >= 6 else None,
        # Snowfall comes as meters of melted water; 10 inches of snow per inch of water.
        "snow": g["sf"] * 39.37 * 10 if h >= 6 and "sf" in g else None,
        "gust": g["gust"] * 2.23694 if h >= 3 and "gust" in g else None,
        # Without the rate to say where it's really falling, no rain-or-snow map for that hour.
        "ptype": ec_ptype(g["ptype"], g["tprate"]) if h > 0 and "ptype" in g and "tprate" in g else None,
        "w100": np.hypot(g["u100"], g["v100"]) * 2.23694 if "u100" in g and "v100" in g else None,
        **rate_thick(g, "tprate"),
        **surface_wind(g),
        **std_fields(g),
        # ECMWF gives relative vorticity; add the Earth's spin to match GFS's absolute vorticity.
        **upper_air(g, lambda: (g["vo500"] + coriolis(area("na"))) * 1e5),
    }


# HRRR: NOAA's hourly-updated 3 km storm model; the 00/06/12/18 UTC runs go out
# 48 hours. Same .idx style as GFS.
def hrrr_url(run, h):
    return f"{HRRR}/hrrr.{run[:8]}/conus/hrrr.t{run[8:]}z.wrfsfcf{h:02d}.grib2"


def short_latest(url, last_hour, every=6):
    def latest(now):
        t = now.replace(minute=0, second=0, microsecond=0)
        t -= dt.timedelta(hours=t.hour % every)
        for _ in range(4):
            run = t.strftime("%Y%m%d%H")
            if exists(url(run, last_hour) + ".idx"):
                return run
            t -= dt.timedelta(hours=every)
        return None
    return latest


def hour_window(h, n):
    return f"{h - n}-{h} hour"


def hrrr_fields(run, h):
    win = hour_window(h, 1)
    # Totals since the run started: "0-12 hour acc fcst", or "0-1 day acc fcst" on whole days.
    total = (f"0-{h} hour acc fcst", f"0-{h // 24} day acc fcst")
    want = {
        "refc": lambda v, lv, f, r: v == "REFC" and lv == "entire atmosphere",
        "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground",
        "gust": lambda v, lv, f, r: v == "GUST" and lv == "surface",
        "msl": lambda v, lv, f, r: v == "MSLMA" and lv == "mean sea level",
        "tp1": lambda v, lv, f, r: h >= 1 and v == "APCP" and lv == "surface" and f == f"{win} acc fcst",
        "uh": lambda v, lv, f, r: h >= 1 and v == "MXUPHL" and lv == "5000-2000 m above ground" and f == f"{win} max fcst",
        "d2": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground",
        "cape": lambda v, lv, f, r: v == "CAPE" and lv == "surface",
        "tpt": lambda v, lv, f, r: h >= 1 and v == "APCP" and lv == "surface" and f in total,
        "snow": lambda v, lv, f, r: h >= 1 and v == "ASNOW" and lv == "surface" and f in total,
        # Hail at the ground (the "entire atmosphere" one counts hail aloft that melts on the way down).
        "hail": lambda v, lv, f, r: h >= 1 and v == "HAIL" and lv == "surface" and f == f"{win} max fcst",
        "ltng": lambda v, lv, f, r: v == "LTNG" and lv == "entire atmosphere",
        # Wind at 10 m (33 ft) and 80 m (about 260 ft, crane and lift height) for the job pages.
        "u10": lambda v, lv, f, r: v == "UGRD" and lv == "10 m above ground",
        "v10": lambda v, lv, f, r: v == "VGRD" and lv == "10 m above ground",
        "u80": lambda v, lv, f, r: v == "UGRD" and lv == "80 m above ground",
        "v80": lambda v, lv, f, r: v == "VGRD" and lv == "80 m above ground",
        # Storm ingredients for the mesoanalysis page.
        "mlcape": lambda v, lv, f, r: v == "CAPE" and lv == "90-0 mb above ground",
        "mlcin": lambda v, lv, f, r: v == "CIN" and lv == "90-0 mb above ground",
        "mucape": lambda v, lv, f, r: v == "CAPE" and lv == "255-0 mb above ground",
        "srh1": lambda v, lv, f, r: v == "HLCY" and lv == "1000-0 m above ground",
        "srh3": lambda v, lv, f, r: v == "HLCY" and lv == "3000-0 m above ground",
        "shu": lambda v, lv, f, r: v == "VUCSH" and lv == "0-6000 m above ground",
        "shv": lambda v, lv, f, r: v == "VVCSH" and lv == "0-6000 m above ground",
        "lcl": lambda v, lv, f, r: v == "HGT" and lv == "level of adiabatic condensation from sfc",
        "t500": lambda v, lv, f, r: v == "TMP" and lv == "500 mb",
        "t700": lambda v, lv, f, r: v == "TMP" and lv == "700 mb",
        "z500": lambda v, lv, f, r: v == "HGT" and lv == "500 mb",
        "z700": lambda v, lv, f, r: v == "HGT" and lv == "700 mb",
        "pwat": lambda v, lv, f, r: v == "PWAT" and lv.startswith("entire atmosphere"),
        "sh1u": lambda v, lv, f, r: v == "VUCSH" and lv == "0-1000 m above ground",
        "sh1v": lambda v, lv, f, r: v == "VVCSH" and lv == "0-1000 m above ground",
        **STD_WANT,
        # Upper air: the jet stream and the 500, 700 and 850 mb maps.
        **{f"{c}{p}": (lambda c, p: lambda v, lv, f, r: v == {"u": "UGRD", "v": "VGRD"}[c] and lv == f"{p} mb")(c, p)
           for c in "uv" for p in (250, 300, 500, 700, 850)},
        "z850": lambda v, lv, f, r: v == "HGT" and lv == "850 mb",
        # 1000 mb height for the 1000-500 mb thickness on the rain/snow type map.
        "z1000": lambda v, lv, f, r: v == "HGT" and lv == "1000 mb",
        "t850": lambda v, lv, f, r: v == "TMP" and lv == "850 mb",
        "d700": lambda v, lv, f, r: v == "DPT" and lv == "700 mb",
        # Wildfire smoke 8 m above the ground and rain/snow/sleet/freezing rain, like the RRFS maps.
        "smoke": lambda v, lv, f, r: v == "MASSDEN" and lv == "8 m above ground" and "ave" not in f,
        **PTYPE_WANT,
    }
    spans = idx_spans(get(hrrr_url(run, h) + ".idx").decode(), want)
    raw = ranges_get(hrrr_url(run, h), spans)
    # The 250 and 300 mb heights for the jet stream maps are only in the pressure-level file.
    try:
        purl = snd_url("hrrr", run, h)
        zs = {f"z{p}": (lambda lvl: lambda v, lv, f, r: v == "HGT" and lv == lvl)(f"{p} mb") for p in (200, 250, 300)}
        # 200 mb wind too (the 2-D file stops at 250 mb).
        zs.update({f"{c}200": (lambda var: lambda v, lv, f, r: v == var and lv == "200 mb")(var)
                   for c, var in (("u", "UGRD"), ("v", "VGRD"))})
        raw.update(ranges_get(purl, idx_spans(get(purl + ".idx").decode(), zs)))
    except Exception as e:  # noqa: BLE001  the jet maps just go without height lines
        print(f"  hrrr +{h}h 250/300 mb heights not available: {e!r}", flush=True)
    ar = area("conus")
    grids = {k: decode(v) for k, v in raw.items()}
    pts = None
    if scale() == 1 and all(k in grids for k in ("u10", "v10", "u80", "v80", "gust")):
        pa = PointArea(POINTS)
        at = {k: grids[k].sample(pa) for k in ("u10", "v10", "u80", "v80", "gust")}
        # Speed doesn't depend on the grid's wind direction convention, so no rotation is needed.
        pts = {"w10": np.hypot(at["u10"], at["v10"]) * 2.23694, "w80": np.hypot(at["u80"], at["v80"]) * 2.23694,
               "gust": at["gust"] * 2.23694}
    winds = {}
    for a, b in (("u10", "v10"), ("shu", "shv"), ("sh1u", "sh1v"), *((f"u{p}", f"v{p}") for p in (200, 250, 300, 500, 700, 850))):
        if a in grids and b in grids:
            winds[a] = earth_wind(grids[a], grids[b], ar)
    skip = {"u80", "v80", "u10", "v10", "sh1u", "sh1v", *(f"{c}{p}" for c in "uv" for p in (200, 250, 300, 500, 700, 850))}
    g = {k: v.sample(ar) for k, v in grids.items() if k not in skip}
    del grids
    before = hrrr_before(run, h) if scale() == 1 else None
    change = {}
    if before:
        if "t2" in before:
            change["t3h"] = k_to_f(g["t2"]) - before["t2"]
        if "d2" in before and "d2" in g:
            change["td3h"] = k_to_f(g["d2"]) - before["d2"]
        if "mlcape" in before and "mlcape" in g:
            change["cape3h"] = g["mlcape"] - before["mlcape"]
    return {
        "refc": g["refc"], "t2": k_to_f(g["t2"]), "gust": g["gust"] * 2.23694 if "gust" in g else None, "msl": g["msl"] / 100,
        "tp1": g["tp1"] / 25.4 if "tp1" in g else None, "uh": g.get("uh"),
        "d2": k_to_f(g["d2"]) if "d2" in g else None, "cape": g.get("cape"),
        "qpf": g["tpt"] / 25.4 if "tpt" in g else None,
        "snow": g["snow"] * 39.37 if "snow" in g else None,  # m -> in
        "hail": g["hail"] * 39.37 if "hail" in g else None,  # m -> in
        "ltng": g.get("ltng"),
        "smoke": g["smoke"] * 1e9 if "smoke" in g else None,  # kg/m3 -> micrograms/m3
        "ptype": ptype_from(g),
        "pts": pts,
        "meso": meso_fields(g),
        "change": change,
        "winds": {k: (u * KT, v * KT) for k, (u, v) in winds.items()},
        "z500": g["z500"] / 10 if "z500" in g else None, "z700": g["z700"] / 10 if "z700" in g else None,
        "z850": g["z850"] / 10 if "z850" in g else None, "t850": g["t850"] - 273.15 if "t850" in g else None,
        "rh700": rh_from(g["t700"], g["d700"]) if "t700" in g and "d700" in g else None,
        "z250": g["z250"] / 10 if "z250" in g else None, "z300": g["z300"] / 10 if "z300" in g else None,
        "z200": g["z200"] / 10 if "z200" in g else None,
        **rate_thick(g, None),
        **std_fields(g),
    }


# Humidity at 2 m and cloud cover for the standard map set (HRRR and RRFS; the map-time
# cloud cover, not the hour's average).
STD_WANT = {
    "rh2": lambda v, lv, f, r: v == "RH" and lv == "2 m above ground",
    "tcc": lambda v, lv, f, r: v == "TCDC" and lv.startswith("entire atmosphere") and "ave" not in f,
}


def rh_from(t_k, td_k):
    """Relative humidity (%) from temperature and dew point (Kelvin)."""
    t, td = t_k - 273.15, td_k - 273.15
    return np.clip(100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * t / (243.04 + t)), 0, 100)


def hrrr_before(run, h):
    """Temperature, dew point (F) and MLCAPE three hours before the map time. For the
    first hours of a run this comes from an earlier hourly HRRR run's starting hour."""
    if h >= 3:
        r2, h2 = run, h - 3
    else:
        t = dt.datetime.strptime(run, "%Y%m%d%H") + dt.timedelta(hours=h - 3)
        r2, h2 = t.strftime("%Y%m%d%H"), 0
    want = {
        "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground",
        "d2": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground",
        "mlcape": lambda v, lv, f, r: v == "CAPE" and lv == "90-0 mb above ground",
    }
    try:
        spans = idx_spans(get(hrrr_url(r2, h2) + ".idx").decode(), want)
        raw = ranges_get(hrrr_url(r2, h2), spans)
    except Exception as e:  # noqa: BLE001  the change maps are just left out
        print(f"  hrrr 3-hour change for +{h}h not available: {e!r}", flush=True)
        return None
    ar = area("conus")
    out = {k: decode(v).sample(ar) for k, v in raw.items()}
    for k in ("t2", "d2"):
        if k in out:
            out[k] = k_to_f(out[k])
    return out


def meso_fields(g):
    """Storm ingredients (SPC mesoanalysis style) from HRRR fields; missing ones are left out."""
    out = {}
    if "mlcape" in g:
        out["mlcape"] = g["mlcape"]
    if "mlcin" in g:
        out["cin"] = -g["mlcin"]  # shown as a positive "lid" strength
    if "srh1" in g:
        out["srh1"] = g["srh1"]
    if "shu" in g and "shv" in g:
        out["shear6"] = np.hypot(g["shu"], g["shv"]) * 1.94384  # m/s -> kt
    if all(k in g for k in ("t500", "t700", "z500", "z700")):
        with np.errstate(invalid="ignore", divide="ignore"):
            out["lapse"] = (g["t700"] - g["t500"]) / ((g["z500"] - g["z700"]) / 1000)
    if "pwat" in g:
        out["pwat"] = g["pwat"] / 25.4  # kg/m2 = mm -> in
    if all(k in g for k in ("mlcape", "mlcin", "srh1", "shu", "shv", "lcl")):
        # Significant tornado parameter (fixed layer, Thompson et al. 2003/2012), mixed-layer version.
        shr = np.hypot(g["shu"], g["shv"])
        lcl_t = np.clip((2000 - g["lcl"]) / 1000, 0, 1)
        shr_t = np.where(shr < 12.5, 0, np.clip(shr / 20, 0, 1.5))
        cin_t = np.clip((200 + g["mlcin"]) / 150, 0, 1)
        out["stp"] = np.clip(g["mlcape"] / 1500 * lcl_t * (g["srh1"] / 150) * shr_t * cin_t, 0, None)
    if all(k in g for k in ("mucape", "srh3", "shu", "shv")):
        # Supercell composite parameter (Thompson et al.), with 0-6 km shear and 0-3 km helicity.
        shr = np.hypot(g["shu"], g["shv"])
        shr_t = np.where(shr < 10, 0, np.clip(shr / 20, 0, 1))
        out["scp"] = np.clip(g["mucape"] / 1000 * (g["srh3"] / 50) * shr_t, 0, None)
    return out


# HREF: NOAA's storm-model ensemble (several 3 km models blended), out to 48 hours,
# from NOMADS. Only the 00 and 12 UTC runs are drawn (free Actions minutes). pmmn = blended amounts, mean = average,
# prob = chance among the members (neighborhood probability).
def href_url(run, h, product="pmmn"):
    return f"{HREF}/href.{run[:8]}/ensprod/href.t{run[8:]}z.conus.{product}.f{h:02d}.grib2"


def prob_over(rest, x):
    return f"prob >{x}:" in rest + ":"


def href_fields(run, h):
    w1, w3 = hour_window(h, 1), hour_window(h, 3)
    parts = {
        "pmmn": {
            "refc": lambda v, lv, f, r: v == "REFC" and lv.startswith("entire atmosphere"),
            "tp1": lambda v, lv, f, r: v == "APCP" and f == f"{w1} acc fcst",
        },
        "mean": {
            "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground",
            "msl": lambda v, lv, f, r: v == "MSLET" and lv == "mean sea level",
        },
        "prob": {
            "p40": lambda v, lv, f, r: v == "REFC" and prob_over(r, 40),
            "puh": lambda v, lv, f, r: v == "MXUPHL" and lv == "5000-2000 m above ground" and prob_over(r, 75),
            "prain": lambda v, lv, f, r: h >= 3 and v == "APCP" and f == f"{w3} acc fcst" and prob_over(r, 25.4),
        },
    }
    ar = area("conus")
    g = {}
    for product, want in parts.items():
        url = href_url(run, h, product)
        spans = idx_spans(get(url + ".idx").decode(), want)
        for k, v in ranges_get(url, spans).items():
            g[k] = decode(v).sample(ar)

    def pct(a):
        if a is None:
            return None
        return a * 100 if np.nanmax(a) <= 1.0 else a
    return {
        "refc": g.get("refc"), "tp1": g["tp1"] / 25.4 if "tp1" in g else None, "t2": k_to_f(g["t2"]),
        "msl": g["msl"] / 100 if "msl" in g else None,
        "p40": pct(g.get("p40")), "puh": pct(g.get("puh")), "prain": pct(g.get("prain")),
    }


# ---- more models (added October 2026) ------------------------------------------
#
# All from free public copies on Amazon (NOAA Open Data Dissemination) or ECMWF
# open data, so they work without NOMADS. NOAA data is public domain; ECMWF open
# data (including the AIFS AI model) is CC BY 4.0.

RRFS_OPS = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
GEFS = "https://noaa-gefs-pds.s3.amazonaws.com"
NBM = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
AIGFS = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"


def prob_under(rest, x):
    return f"prob <{x}:" in rest + ":"


# REFS: NOAA's new storm-model ensemble (RRFS members plus two HRRR runs). It
# replaces the HREF, which NOAA is retiring along with the NAM and HiResW. Hourly
# to 60 hours over the lower 48; only the 00 and 12 UTC runs are drawn.
def refs_url(run, h, product="pmmn"):
    return f"{RRFS_OPS}/refs.{run[:8]}/{run[8:]}/ensprod/refs.t{run[8:]}z.{product}.f{h:02d}.conus.grib2"


def refs_fields(run, h):
    w1, w3 = hour_window(h, 1), hour_window(h, 3)
    parts = {
        "pmmn": {
            "refc": lambda v, lv, f, r: v == "REFC" and lv.startswith("entire atmosphere"),
            "tp1": lambda v, lv, f, r: v == "APCP" and f == f"{w1} acc fcst",
        },
        "mean": {
            **standard_want(h),
            "tp_step": step_match(h, 1),
        },
        "prob": {
            "p40": lambda v, lv, f, r: v == "REFC" and prob_over(r, 40),
            "puh": lambda v, lv, f, r: v == "MXUPHL" and lv == "5000-2000 m above ground" and prob_over(r, 75),
            "prain": lambda v, lv, f, r: h >= 3 and v == "APCP" and f == f"{w3} acc fcst" and prob_over(r, 25.4),
            "pfreeze": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground" and prob_under(r, 273.15),
            "pfrzra": lambda v, lv, f, r: v == "CFRZR" and r.startswith("prob >=1"),
            # 15.4 m/s = 34 mph at 80 m (about 260 ft, crane height).
            "pwind": lambda v, lv, f, r: v == "WIND" and lv == "80 m above ground" and prob_over(r, 15.4),
            # Under 400 m (1/4 mile): dense fog.
            "pfog": lambda v, lv, f, r: v == "VIS" and prob_under(r, 400),
        },
    }
    ar = area("conus")
    g = {}
    for product, want in parts.items():
        url = refs_url(run, h, product)
        spans = idx_spans(get(url + ".idx").decode(), want)
        raw = unpack_parts(ranges_get(url, spans), spans)
        g.update(sampled({k: decode(v) for k, v in raw.items()}, ar))

    def pct(a):
        if a is None:
            return None
        return a * 100 if np.nanmax(a) <= 1.0 else a
    return {
        "refc": g.get("refc"), "tp1": g["tp1"] / 25.4 if "tp1" in g else None, "t2": k_to_f(g["t2"]),
        "msl": g["msl"] / 100 if "msl" in g else None,
        **standard_units(g),
        **{k: pct(g.get(k)) for k in ("p40", "puh", "prain", "pfreeze", "pfrzra", "pwind", "pfog")},
    }


def draw_refs(f, h):
    out = draw_href(f, h)
    ar = area("conus")
    for key, name in (("pfreeze", "freeze"), ("pfrzra", "pfrzra"), ("pwind", "wind34"), ("pfog", "fog")):
        out[name] = picture(ar, fill(f.get(key), "prob"))
    return out


# RRFS: NOAA's new 3 km model for North America. It replaces the NAM (and NAM
# 3 km) and HiResW. The 00/06/12/18 UTC runs go out 84 hours; we draw every hour
# to 48 hours, then every 3 hours, from the 00 and 12 UTC runs.
def rrfs_url(run, h):
    return f"{RRFS_OPS}/rrfs.{run[:8]}/{run[8:]}/rrfs.t{run[8:]}z.2dfld.3km.f{h:03d}.conus.grib2"


RRFS_HOURS = list(range(0, 49)) + list(range(51, 85, 3))


def rrfs_fields(run, h):
    win = hour_window(h, 1)
    total = (f"0-{h} hour acc fcst", f"0-{h // 24} day acc fcst")
    want = {
        "refc": lambda v, lv, f, r: v == "REFC" and lv.startswith("entire atmosphere"),
        "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground",
        "d2": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground",
        "gust": lambda v, lv, f, r: v == "GUST" and lv == "surface",
        "msl": lambda v, lv, f, r: v == "MSLET" and lv == "mean sea level",
        "u10": lambda v, lv, f, r: v == "UGRD" and lv == "10 m above ground",
        "v10": lambda v, lv, f, r: v == "VGRD" and lv == "10 m above ground",
        "cape": lambda v, lv, f, r: v == "CAPE" and lv == "surface",
        "tp1": lambda v, lv, f, r: h >= 1 and v == "APCP" and f == f"{win} acc fcst",
        "tpt": lambda v, lv, f, r: h >= 1 and v == "APCP" and f in total,
        "snow": lambda v, lv, f, r: h >= 1 and v == "ASNOW" and f in total,
        "uh": lambda v, lv, f, r: h >= 1 and v == "MXUPHL" and lv == "5000-2000 m above ground" and f == f"{win} max fcst",
        "hail": lambda v, lv, f, r: h >= 1 and v == "HAIL" and lv == "surface" and f == f"{win} max fcst",
        # Smoke: organic particles (from fires) 8 m above the ground.
        "smoke": lambda v, lv, f, r: v == "MASSDEN" and lv == "8 m above ground" and "Particulate organic matter" in r
                                       and "ave" not in f,
        **{k: (lambda name: lambda v, lv, f, r: v == name and lv == "surface" and f.endswith(" fcst") and "-" not in f)(k.upper())
           for k in ("crain", "csnow", "cicep", "cfrzr")},
        # Lightning and the storm ingredients, the same ones the HRRR maps use.
        "ltng": lambda v, lv, f, r: h >= 1 and v == "LTNG" and lv == "entire atmosphere" and f == f"{win} max fcst",
        "mlcape": lambda v, lv, f, r: v == "CAPE" and lv == "90-0 mb above ground",
        "mlcin": lambda v, lv, f, r: v == "CIN" and lv == "90-0 mb above ground",
        "mucape": lambda v, lv, f, r: v == "CAPE" and lv == "255-0 mb above ground",
        "srh1": lambda v, lv, f, r: v == "HLCY" and lv == "1000-0 m above ground",
        "srh3": lambda v, lv, f, r: v == "HLCY" and lv == "3000-0 m above ground",
        "shu": lambda v, lv, f, r: v == "VUCSH" and lv == "0-6000 m above ground",
        "shv": lambda v, lv, f, r: v == "VVCSH" and lv == "0-6000 m above ground",
        "sh1u": lambda v, lv, f, r: v == "VUCSH" and lv == "0-1000 m above ground",
        "sh1v": lambda v, lv, f, r: v == "VVCSH" and lv == "0-1000 m above ground",
        "lcl": lambda v, lv, f, r: v == "HGT" and lv == "level of adiabatic condensation from sfc",
        "pwat": lambda v, lv, f, r: v == "PWAT" and lv.startswith("entire atmosphere"),
        **STD_WANT,
    }
    spans = idx_spans(get(rrfs_url(run, h) + ".idx").decode(), want)
    raw = ranges_get(rrfs_url(run, h), spans)
    # The jet stream and the 200, 500, 700 and 850 mb maps come from the pressure-level file
    # (the 2-D file the other maps use has no upper air; that is why RRFS had no jet map).
    upper = {
        **{f"{c}{p}": (lambda var, lvl: lambda v, lv, f, r: v == var and lv == lvl)({"u": "UGRD", "v": "VGRD"}[c], f"{p} mb")
           for c in "uv" for p in (200, 250, 300, 500, 700, 850)},
        **{f"z{p}": (lambda lvl: lambda v, lv, f, r: v == "HGT" and lv == lvl)(f"{p} mb") for p in (200, 250, 300, 500, 700, 850, 1000)},
        "t500": lambda v, lv, f, r: v == "TMP" and lv == "500 mb",
        "t700": lambda v, lv, f, r: v == "TMP" and lv == "700 mb",
        "d700": lambda v, lv, f, r: v == "DPT" and lv == "700 mb",
        "t850": lambda v, lv, f, r: v == "TMP" and lv == "850 mb",
    }
    try:
        purl = snd_url("rrfs", run, h)
        raw.update(ranges_get(purl, idx_spans(get(purl + ".idx").decode(), upper)))
    except Exception as e:  # noqa: BLE001  the surface maps still go up without the upper air
        print(f"  rrfs +{h}h upper air not available: {e!r}", flush=True)
    ar = area("conus")
    grids = {k: decode(v) for k, v in raw.items()}
    winds = {}
    for a, b in (("u10", "v10"), ("shu", "shv"), ("sh1u", "sh1v"), *((f"u{p}", f"v{p}") for p in (200, 250, 300, 500, 700, 850))):
        if a in grids and b in grids:
            u, v = earth_wind(grids.pop(a), grids.pop(b), ar)
            winds[a] = (u * KT, v * KT)
    g = {k: v.sample(ar) for k, v in grids.items()}
    del grids
    # meso_fields wants the 0-6 km shear components in m/s, as HRRR gives them.
    if "shu" in winds:
        g["shu"], g["shv"] = winds["shu"][0] / KT, winds["shu"][1] / KT
    before = rrfs_before(run, h) if scale() == 1 else None
    change = {}
    if before:
        if "t2" in before:
            change["t3h"] = k_to_f(g["t2"]) - before["t2"]
        if "d2" in before and "d2" in g:
            change["td3h"] = k_to_f(g["d2"]) - before["d2"]
        if "mlcape" in before and "mlcape" in g:
            change["cape3h"] = g["mlcape"] - before["mlcape"]
    ptype = ptype_from(g)
    return {
        "refc": g.get("refc"), "t2": k_to_f(g["t2"]), "d2": k_to_f(g["d2"]) if "d2" in g else None,
        "gust": g["gust"] * 2.23694 if "gust" in g else None, "msl": g["msl"] / 100 if "msl" in g else None,
        "cape": g.get("cape"), "tp1": g["tp1"] / 25.4 if "tp1" in g else None,
        "qpf": g["tpt"] / 25.4 if "tpt" in g else None, "snow": g["snow"] * 39.37 if "snow" in g else None,
        "uh": g.get("uh"), "hail": g["hail"] * 39.37 if "hail" in g else None,
        "smoke": g["smoke"] * 1e9 if "smoke" in g else None,  # kg/m3 -> micrograms/m3
        "ptype": ptype, "winds": winds, "ltng": g.get("ltng"),
        "meso": meso_fields(g), "change": change,
        "z500": g["z500"] / 10 if "z500" in g else None, "z700": g["z700"] / 10 if "z700" in g else None,
        "z850": g["z850"] / 10 if "z850" in g else None, "t850": g["t850"] - 273.15 if "t850" in g else None,
        "rh700": rh_from(g["t700"], g["d700"]) if "t700" in g and "d700" in g else None,
        "z250": g["z250"] / 10 if "z250" in g else None, "z300": g["z300"] / 10 if "z300" in g else None,
        "z200": g["z200"] / 10 if "z200" in g else None,
        **rate_thick(g, None),
        **std_fields(g),
    }


PTYPE_WANT = {k: (lambda name: lambda v, lv, f, r: v == name and lv == "surface" and f.endswith(" fcst") and "-" not in f)(k.upper())
              for k in ("crain", "csnow", "cicep", "cfrzr")}


def ptype_from(g):
    """Rain (1), snow (2), sleet (3) or freezing rain (4) from the yes/no type fields."""
    if not all(k in g for k in ("crain", "csnow", "cicep", "cfrzr")):
        return None
    # Worst type wins: freezing rain, then sleet, snow, rain. Blank where none falls.
    ptype = np.full(g["crain"].shape, np.nan)
    for k, code in (("crain", 1), ("csnow", 2), ("cicep", 3), ("cfrzr", 4)):
        ptype = np.where(g[k] >= 0.5, code, ptype)
    return ptype


def rrfs_before(run, h):
    """Temperature, dew point (F) and MLCAPE three hours earlier in the same RRFS run
    (the change maps start at hour 3)."""
    if h < 3:
        return None
    want = {
        "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground",
        "d2": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground",
        "mlcape": lambda v, lv, f, r: v == "CAPE" and lv == "90-0 mb above ground",
    }
    try:
        url = rrfs_url(run, h - 3)
        raw = ranges_get(url, idx_spans(get(url + ".idx").decode(), want))
    except Exception as e:  # noqa: BLE001  the change maps are just left out
        print(f"  rrfs 3-hour change for +{h}h not available: {e!r}", flush=True)
        return None
    ar = area("conus")
    out = {k: decode(v).sample(ar) for k, v in raw.items()}
    for k in ("t2", "d2"):
        if k in out:
            out[k] = k_to_f(out[k])
    return out


# Rain, snow, sleet and freezing rain each go from light to dark as more falls, like the
# precip-type maps on Pivotal Weather: under 0.02, 0.02-0.05, 0.05-0.1, 0.1-0.25 and
# 0.25+ inches of water an hour.
PTYPE_RAMPS = {
    1: ["#a7f3a0", "#4ade80", "#16a34a", "#eab308", "#dc2626"],
    2: ["#bfdbfe", "#60a5fa", "#2563eb", "#1e3a8a", "#7c3aed"],
    # Ice matters most, so even light sleet and freezing rain stand out.
    3: ["#fdba74", "#fb923c", "#ea580c", "#c2410c", "#9a3412"],
    4: ["#f9a8d4", "#f472b6", "#db2777", "#be185d", "#9d174d"],
}
PTYPE_RATE_STEPS = np.array([0.02, 0.05, 0.1, 0.25])
THICK_COLD = np.arange(474, 541, 6)  # 1000-500 mb thickness, dam: 540 is the old rain/snow line
THICK_WARM = np.arange(546, 601, 6)


def ptype_rgba(ptype, rate):
    """Type colors, darker where it falls harder (flat type colors when the rate is unknown)."""
    if rate is None:
        return fill(ptype, "ptype")
    out = np.zeros(ptype.shape + (4,), np.uint8)
    r = np.nan_to_num(rate, nan=0.0)
    step = np.digitize(r, PTYPE_RATE_STEPS)
    # Under 0.01 inch an hour is left clear (like Pivotal): otherwise the models' trace
    # amounts speckle Mexico, the oceans and the desert with light green dots.
    falling = r >= 0.01
    for code, ramp in PTYPE_RAMPS.items():
        rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in ramp], np.uint8)
        here = (ptype == code) & falling
        out[here, :3] = rgb[step[here]]
        out[here, 3] = SOLID
    return out


def ptype_pic(ar, ptype, rate=None, msl=None, thick=None, n=8, every=4):
    """The main map on most weather model sites: what's falling and how hard, with
    sea-level pressure lines, H and L centers and the 1000-500 mb thickness (dashed,
    blue at 540 and below where snow is likely, red above). Storm models (HRRR, RRFS)
    get pressure lines every 2 mb and less smoothing, like Pivotal's maps of them."""
    if ptype is None:
        return picture(ar, None)
    lines, centers = [], None
    if thick is not None:
        t = smooth(thick, 6)  # smoothed enough that the mountains don't make little loops
        lines += [(t, THICK_COLD, "#1d4ed8", 0.9, True, True), (t, THICK_WARM, "#dc2626", 0.9, True, True)]
    if msl is not None:
        s = smooth(msl, n)
        lines.append((s, np.arange(940, 1068, every), "#334155", 0.9, True, False))
        if n >= 8:
            centers = pressure_centers(s)
        else:
            # Find the centers on a smoother field (no small bumps over the mountains),
            # but print the pressure from the lines' field so it matches the closed lines.
            centers = [(x, y, k, f"{s[int(y), int(x)]:.0f}", c) for x, y, k, _, c in pressure_centers(smooth(msl, 14))]
    return picture(ar, ptype_rgba(ptype, rate), lines, sharp=True, centers=centers)


# Computer radar where it's snowing or icing, like Tropical Tidbits' "Radar (Rain/Frozen)"
# and the future radar on TV and weather apps: rain in the usual radar colors, snow in
# blues and sleet/freezing rain in pinks, each darker as the echo gets stronger.
RADAR_SNOW = [(5, "#cfe6ff"), (15, "#93c5fd"), (20, "#60a5fa"), (25, "#3b82f6"), (30, "#1d4ed8"), (35, "#1e3a8a"), (45, "#312e81")]
RADAR_RAIN = [(5, "#b9efb2"), (10, "#7fdc78"), (15, "#3fbf4a"), (20, "#36d33a"), (25, "#20a72b"), (30, "#147a1d"),
              (35, "#f5ea2c"), (40, "#e7b81b"), (45, "#f58a12"), (50, "#e8221b"), (55, "#c01414"), (60, "#9b0c0c"),
              (65, "#f02df0"), (70, "#9a4fd0")]
RADAR_MIX = [(5, "#fbcfe8"), (15, "#f9a8d4"), (25, "#f472b6"), (30, "#ec4899"), (35, "#db2777"), (45, "#9d174d")]

# AtmosDays AI uses disjoint color families. An elevated echo without a
# surface type must never pick up the default radar's light blues.
AI_RADAR = {
    1: ("Rain", RADAR_RAIN[:-2] + [(65, "#810c0c"), (70, "#660808")]),
    2: ("Snow", [(5, "#b4e8ff"), (15, "#75d2ff"), (20, "#35baff"), (25, "#1295fa"), (30, "#0871fa"), (35, "#1255dc"), (45, "#143fae")]),
    3: ("Sleet", [(5, "#dec2ff"), (15, "#c599ff"), (20, "#b27aff"), (25, "#a455ff"), (30, "#912aff"), (35, "#7814db"), (45, "#600fac")]),
    4: ("Freezing rain", [(5, "#ffb5d5"), (15, "#ff85bf"), (20, "#ff5cab"), (25, "#ff359b"), (30, "#fa0885"), (35, "#d60071"), (45, "#af005a")]),
    0: ("Unknown type", [(5, "#818c98"), (15, "#97a2ad"), (25, "#b0bac4"), (35, "#c8d0d8"), (45, "#e0e6ec")]),
}
LEGENDS["atmosai_radar"] = {
    "label": "Rain intensity", "unit": "dBZ", "steps": True, "stops": AI_RADAR[1][1],
    "types": [{"label": name, "color": dict(ramp)[25]} for name, ramp in AI_RADAR.values()],
}


def ai_radar_rgba(refc, ptype):
    """Discrete colors keep adjacent precipitation types distinct at storm edges."""
    rgba = np.zeros(refc.shape + (4,), np.uint8)
    visible = np.isfinite(refc) & (refc >= 5)
    kinds = np.zeros(refc.shape, np.uint8)
    if ptype is not None:
        known = np.isin(ptype, (1, 2, 3, 4))
        kinds[known] = ptype[known]
    for code, (_, ramp) in AI_RADAR.items():
        here = visible & (kinds == code)
        if here.any():
            levels, colors = zip(*ramp)
            idx = np.searchsorted(levels, refc[here], side="right") - 1
            rgba[here, :3] = np.array([hexc(c) for c in colors], np.uint8)[idx]
    rgba[visible, 3] = SOLID
    return rgba


def ai_radar_pic(refc, ptype):
    # Lossy WebP blends neighboring colors, especially on narrow bands of ice.
    out = io.BytesIO()
    Image.fromarray(ai_radar_rgba(refc, ptype)).save(out, format="WEBP", lossless=True, method=4)
    return out.getvalue()


def radar_pic(ar, refc, ptype=None):
    rgba = fill(refc, "radar")
    if rgba is None or ptype is None:
        return picture(ar, rgba, sharp=True)
    r = np.nan_to_num(refc, nan=-99)
    # Light rain in greens (the plain radar colors start in light blue, which would read as snow here).
    for codes, ramp in (((1,), RADAR_RAIN), ((2,), RADAR_SNOW), ((3, 4), RADAR_MIX)):
        here = np.isin(ptype, codes) & (rgba[..., 3] > 0)
        if not here.any():
            continue
        xs = np.array([s for s, _ in ramp], float)
        cols = np.array([hexc(c) for _, c in ramp], np.uint8)
        idx = np.clip(np.searchsorted(xs, r[here], side="right") - 1, 0, len(xs) - 1)
        rgba[here, :3] = cols[idx]
    return picture(ar, rgba, sharp=True)


def draw_rrfs(f, h):
    ar = area("conus")
    out = {
        "ltng": picture(ar, fill(f.get("ltng"), "ltng")),
        **{k: picture(ar, fill(v, k)) for k, v in (f.get("meso") or {}).items()},
        **(draw_hrrr_extra(ar, f) if f["msl"] is not None else draw_hrrr_upper(ar, f)),
        "radar": radar_pic(ar, f["refc"], f.get("ptype")),
        "temp": temp_pic(ar, f["t2"]),
        "rain1": rain_pic(ar, f["tp1"], "rain1", f["msl"], 14),
        "gust": picture(ar, fill(f["gust"], "gust")),
        "uh": picture(ar, fill(f["uh"], "uh"), sharp=True),
        "dew": picture(ar, fill(f["d2"], "dew")),
        "cape": picture(ar, fill(f["cape"], "cape")),
        "qpf": picture(ar, fill(f["qpf"], "qpf")),
        "snow": picture(ar, fill(f["snow"], "snow")),
        "hail": picture(ar, fill(f["hail"], "hail"), sharp=True),
        "smoke": picture(ar, fill(f["smoke"], "smoke")),
        "ptype": ptype_pic(ar, f["ptype"], f.get("tp1"), f.get("msl"), f.get("thick"), n=6, every=2),
    }
    return out


# GEFS: NOAA's global ensemble, 31 runs (a control run and 30 with small changes)
# out to 16 days. We count how many runs show each event at each spot. 00 and 12
# UTC runs, every 6 hours, from the 0.5 degree files.
GEFS_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
GEFS_HOURS = list(range(6, 385, 6))


def gefs_url(run, h, member):
    return f"{GEFS}/gefs.{run[:8]}/{run[8:]}/atmos/pgrb2ap5/{member}.t{run[8:]}z.pgrb2a.0p50.f{h:03d}"


def gefs_latest(now):
    t = now.replace(minute=0, second=0, microsecond=0)
    t -= dt.timedelta(hours=t.hour % 6)
    for _ in range(4):
        run = t.strftime("%Y%m%d%H")
        if all(exists(gefs_url(run, GEFS_HOURS[-1], m) + ".idx") for m in (GEFS_MEMBERS[0], GEFS_MEMBERS[-1])):
            return run
        t -= dt.timedelta(hours=6)
    return None


def gefs_member(run, h, member):
    """One member's fields on GEFS's own 0.5 degree grid (small; the chances are
    worked out on this grid and only the results are put on the map pixels)."""
    want = {
        "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground",
        "u10": lambda v, lv, f, r: v == "UGRD" and lv == "10 m above ground",
        "v10": lambda v, lv, f, r: v == "VGRD" and lv == "10 m above ground",
        "z500": lambda v, lv, f, r: v == "HGT" and lv == "500 mb",
        "tp6": lambda v, lv, f, r: v == "APCP" and f == f"{hour_window(h, 6)} acc fcst",
    }
    url = gefs_url(run, h, member)
    spans = idx_spans(get(url + ".idx").decode(), want)
    return {k: decode(v) for k, v in ranges_get(url, spans).items()}


class GefsRun:
    """Downloads every member hour by hour, in order (24-hour rain adds up each
    member's last four 6-hour amounts), and turns them into chances."""

    def __init__(self, run):
        self.run, self.recent = run, {}

    def fields(self, h):
        n = 0
        freeze = wind = zsum = zsq = None
        rain_half = rain_one = None
        n_rain = 0
        geo = None
        with cf.ThreadPoolExecutor(max_workers=8) as pool:
            for m, g in zip(GEFS_MEMBERS, pool.map(lambda m: gefs_member(self.run, h, m), GEFS_MEMBERS)):
                geo = geo or g["t2"]
                t2 = k_to_f(g["t2"].values)
                w = np.hypot(g["u10"].values, g["v10"].values) * 2.23694
                z = g["z500"].values / 10
                if n == 0:
                    freeze, wind = np.zeros_like(t2), np.zeros_like(t2)
                    zsum, zsq = np.zeros_like(t2), np.zeros_like(t2)
                    rain_half, rain_one = np.zeros_like(t2), np.zeros_like(t2)
                freeze += t2 < 32
                wind += w > 25
                zsum += z
                zsq += z * z
                n += 1
                tp6 = g["tp6"].values.astype(np.float32) if "tp6" in g else None
                last = (self.recent.get(m) or [])[-3:] + [tp6]
                self.recent[m] = last
                if h >= 24 and len(last) == 4 and all(x is not None for x in last):
                    r24 = sum(last) / 25.4  # mm -> in
                    rain_half += r24 >= 0.5
                    rain_one += r24 >= 1.0
                    n_rain += 1
        ar = area("na")
        on_map = lambda a: Grid(a, geo.lat0, geo.dlat, geo.lon0, geo.dlon).sample(ar)  # noqa: E731
        mean = zsum / n
        out = {
            "freeze": on_map(freeze * 100 / n), "wind25": on_map(wind * 100 / n),
            "z500": on_map(mean), "spread": on_map(np.sqrt(np.clip(zsq / n - mean * mean, 0, None)) * 10),  # dam -> m
        }
        if n_rain >= n * 0.8:
            out["rain24half"] = on_map(rain_half * 100 / n_rain)
            out["rain24one"] = on_map(rain_one * 100 / n_rain)
        return out


def draw_gefs(f, h):
    ar = area("na")
    out = {
        "freeze": picture(ar, fill(f["freeze"], "prob")),
        "wind25": picture(ar, fill(f["wind25"], "prob")),
        "spread500": picture(ar, colorize(smooth(f["spread"], 2), "spread"),
                             [(smooth(f["z500"], 3), np.arange(480, 612, 6), "#111827", 1.0, True, False)]),
    }
    for k in ("rain24half", "rain24one"):  # blank for the first day
        out[k] = picture(ar, fill(f.get(k), "prob"))
    return out


_gefs_runs = {}


def gefs_fields(run, h):
    out = _gefs_runs.setdefault(run, GefsRun(run)).fields(h)
    out.update(mean_fields(gefs_url(run, h, "geavg"), h))
    return out


# NBM: the National Blend of Models, the starting point for the National Weather
# Service's own forecasts. Lower 48 at 2.5 km; drawn every 6 hours to 11 days.
NBM_HOURS = list(range(6, 265, 6))


def nbm_url(run, h):
    return f"{NBM}/blend.{run[:8]}/{run[8:]}/core/blend.t{run[8:]}z.core.f{h:03d}.co.grib2"


def nbm_fields(run, h):
    w6, now = f"{hour_window(h, 6)} acc fcst", f"{h} hour fcst"
    want = {
        "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground" and f == now and r == "",
        "gust": lambda v, lv, f, r: v == "GUST" and lv == "10 m above ground" and f == now and r == "",
        "sky": lambda v, lv, f, r: v == "TCDC" and lv == "surface" and f == now and r == "",
        "d2": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground" and f == now and not r,
        "rh2": lambda v, lv, f, r: v == "RH" and lv == "2 m above ground" and f == now and not r,
        "pwat": lambda v, lv, f, r: v == "PWAT" and lv.startswith("entire atmosphere") and f == now and not r,
        "speed": lambda v, lv, f, r: v == "WIND" and lv == "10 m above ground" and f == now and not r,
        "dir": lambda v, lv, f, r: v == "WDIR" and lv == "10 m above ground" and f == now and not r,
        "w80": lambda v, lv, f, r: v == "WIND" and lv == "80 m above ground" and f == now and r == "",
        "tp6": lambda v, lv, f, r: v == "APCP" and lv == "surface" and f == w6 and r == "",
        "pop6": lambda v, lv, f, r: v == "APCP" and lv == "surface" and f == w6 and r.startswith("prob >0.254"),
        "tstm": lambda v, lv, f, r: v == "TSTM" and f == w6,
        "snow6": lambda v, lv, f, r: v == "ASNOW" and lv == "surface" and f == w6 and r == "",
        "ice6": lambda v, lv, f, r: v == "FICEAC" and lv == "surface" and f == w6 and r == "",
    }
    spans = idx_spans(get(nbm_url(run, h) + ".idx").decode(), want)
    raw = ranges_get(nbm_url(run, h), spans)
    ar = area("conus")
    # Interpolate vector components so that 359 and 1 degrees average to north.
    if "speed" in raw and "dir" in raw:
        speed, direction = decode(raw.pop("speed")), decode(raw.pop("dir"))
        angle = np.radians(direction.values)
        speed.values, direction.values = -speed.values * np.sin(angle), -speed.values * np.cos(angle)
        u, v = speed.sample(ar), direction.sample(ar)
    else:
        u = v = None
    g = {k: decode(v).sample(ar) for k, v in raw.items()}
    if u is not None:
        g.update(u10=u, v10=v)
    mph = lambda k: g[k] * 2.23694 if k in g else None  # noqa: E731
    return {
        **standard_units(g),
        "step_inches": g["tp6"] / 25.4 if "tp6" in g else None,
        "t2": k_to_f(g["t2"]), "gust": mph("gust"), "w80": mph("w80"), "sky": g.get("sky"),
        "tp6": g["tp6"] / 25.4 if "tp6" in g else None, "pop6": g.get("pop6"), "tstm": g.get("tstm"),
        "snow6": g["snow6"] * 39.37 if "snow6" in g else None,  # m -> in
        "ice6": g["ice6"] / 25.4 if "ice6" in g else None,  # kg/m2 = mm of ice -> in
    }


def draw_nbm(f, h):
    ar = area("conus")
    return {
        "temp": temp_pic(ar, f["t2"]),
        "pop6": picture(ar, fill(f["pop6"], "chance")),
        "tstm": picture(ar, fill(f["tstm"], "chance")),
        "rain6": picture(ar, fill(f["tp6"], "rain6")),
        "snow6": picture(ar, fill(f["snow6"], "snow6")),
        "ice6": picture(ar, fill(f["ice6"], "ice")),
        "gust": picture(ar, fill(f["gust"], "gust")),
        "sky": picture(ar, fill(f["sky"], "sky")),
        "wind80": picture(ar, fill(f["w80"], "wind80")),
    }


# The AI models: NOAA's AIGFS (built on Google DeepMind's GraphCast, run and
# published by NOAA) and ECMWF's AIFS. Both every 6 hours; 00 and 12 UTC runs.
AI_HOURS = list(range(0, 361, 6))
AI_MAPS = ["temp", "precip", "wind", "upper", "dew", "qpf", "mslp", "wind100", "shear", "h200", "h300", "h500w", "h500",
           "h700", "h850"]
# Upper-air levels read from the AI models (both publish these 13 standard levels).
AI_LEVELS = {"z": (200, 250, 300, 500, 700, 850), "u": (200, 250, 300, 500, 700, 850), "v": (200, 250, 300, 500, 700, 850),
             "t": (500, 700, 850), "q": (300, 400, 500, 600, 700, 850, 925, 1000)}


def rh_from_q(q, t_k, p_mb):
    """Relative humidity (%) from specific humidity (kg/kg), temperature (K) and pressure (mb)."""
    e = q * p_mb / (0.622 + 0.378 * q)
    tc = t_k - 273.15
    es = 6.112 * np.exp(17.67 * tc / (tc + 243.5))
    return np.clip(100 * e / es, 0, 100)


def aigfs_url(run, h, part):
    return f"{AIGFS}/aigfs.{run[:8]}/{run[8:]}/model/atmos/grib2/aigfs.t{run[8:]}z.{part}.f{h:03d}.grib2"


def aigfs_fields(run, h):
    total = (f"0-{h} hour acc fcst", f"0-{h // 24} day acc fcst")
    sfc = {
        "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground",
        "d2": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground",
        "msl": lambda v, lv, f, r: v == "PRMSL",
        "u10": lambda v, lv, f, r: v == "UGRD" and lv == "10 m above ground",
        "v10": lambda v, lv, f, r: v == "VGRD" and lv == "10 m above ground",
        "u100": lambda v, lv, f, r: v == "UGRD" and lv == "100 m above ground",
        "v100": lambda v, lv, f, r: v == "VGRD" and lv == "100 m above ground",
        "tp6": lambda v, lv, f, r: h >= 6 and v == "APCP" and f == f"{hour_window(h, 6)} acc fcst",
        "tpt": lambda v, lv, f, r: h >= 6 and v == "APCP" and f in total,
        "ps": lambda v, lv, f, r: v == "PRES" and lv == "surface",
    }
    # Heights, wind, temperature and moisture at the upper-air levels (same maps as the GFS).
    names = {"z": "HGT", "u": "UGRD", "v": "VGRD", "t": "TMP", "q": "SPFH"}
    pres = {f"{k}{p}": (lambda var, lvl: lambda v, lv, f, r: v == var and lv == lvl)(var, f"{p} mb")
            for k, var in names.items() for p in AI_LEVELS[k]}
    ar = area("na")
    g = {}
    for part, want in (("sfc", sfc), ("pres", pres)):
        url = aigfs_url(run, h, part)
        spans = idx_spans(get(url + ".idx").decode(), want)
        for k, v in ranges_get(url, spans).items():
            g[k] = decode(v).sample(ar)
    return ai_out(g, g["tp6"] / 25.4 if "tp6" in g else None, g["tpt"] / 25.4 if "tpt" in g else None)


AIFS_WANT = {("2t", None): "t2", ("2d", None): "d2", ("msl", None): "msl", ("10u", None): "u10", ("10v", None): "v10",
             ("100u", None): "u100", ("100v", None): "v100", ("sf", None): "sf",
             # Cloud cover and the total water in the air (vapor plus cloud water and ice).
             ("tcc", None): "tcc", ("tcw", None): "pwat",
             **{({"z": "gh"}.get(k, k), str(p)): f"{k}{p}" for k in AI_LEVELS for p in AI_LEVELS[k]}}


def aifs_fields(run, h):
    g = ec_grids(run, h, "aifs-single", AIFS_WANT)
    out = ai_out(g, ec_tp6(run, h, "aifs-single"), ec_tp(run, h, "aifs-single") if h >= 6 else None)
    # Snowfall comes as kg/m2 (mm) of melted water; 10 inches of snow per inch of water.
    out["snow"] = g["sf"] / 25.4 * 10 if h >= 6 and "sf" in g else None
    return out


def ai_out(g, tp6, qpf):
    """Map fields shared by the two AI models (same units as the GFS maps)."""
    out = {
        "t2": k_to_f(g["t2"]), "msl": g["msl"] / 100, "w10": np.hypot(g["u10"], g["v10"]) * 2.23694,
        "z500": g["z500"] / 10, **jet(g, 250), "tp6": tp6, "qpf": qpf,
        "d2": k_to_f(g["d2"]) if "d2" in g else None,
        "u10kt": g["u10"] * KT, "v10kt": g["v10"] * KT,
    }
    if "u100" in g and "v100" in g:
        out["w100"] = np.hypot(g["u100"], g["v100"]) * 2.23694
    # Ground-to-500 mb shear and the 200-850 mb maps, like the GFS and ECMWF.
    out.update(surface_wind(g))
    if all(k in g for k in ("q700", "t700")):
        g["rh700"] = rh_from_q(g["q700"], g["t700"], 700)
    ar = area("na")
    out.update(upper_air(g, lambda: (kinematics(g["u500"], g["v500"], ar)[1] + coriolis(ar)) * 1e5))
    if "pwat" not in g and "ps" in g:
        g["pwat"] = pwat_from_q(g, g["ps"] / 100)
    out.update(std_fields(g))
    return out


def pwat_from_q(g, ps_mb):
    """Water in the air (kg/m2 = mm) added up from the humidity at the pressure levels
    (NOAA's AIGFS has no total of its own): 1/g times the sum of q dp from the ground up
    to 300 mb, leaving out the part of each layer under the ground. Above 300 mb there
    is almost no water."""
    levels = sorted((p for p in AI_LEVELS["q"] if f"q{p}" in g), reverse=True)  # bottom up
    total = np.zeros_like(ps_mb)
    for lo, hi in zip(levels, levels[1:]):
        dp = np.clip(np.minimum(ps_mb, lo) - hi, 0, None)  # the part of the layer above the ground
        q_lo = np.where(ps_mb >= lo, g[f"q{lo}"], g[f"q{hi}"])  # under-ground values aren't used
        total += (q_lo + g[f"q{hi}"]) / 2 * dp * 100 / 9.80665
    return total


def draw_ai(f, h):
    ar = area("na")
    out = {
        "temp": temp_pic(ar, f["t2"]),
        "wind": picture(ar, colorize(f["w10"], "wind")),
        "upper": upper_pic(ar, f),
        "mslp": mslp_pic(ar, f["msl"], f["u10kt"], f["v10kt"], 6),
        "precip": rain_pic(ar, f.get("tp6"), "precip", f["msl"]),
        "dew": picture(ar, fill(f.get("d2"), "dew")),
        "qpf": picture(ar, fill(f.get("qpf"), "qpf")),
        "wind100": picture(ar, fill(f.get("w100"), "wind100")),
    }
    if "snow" in f:  # ECMWF's AIFS has snowfall; NOAA's AIGFS doesn't
        out["snow"] = picture(ar, fill(f["snow"], "snow"))
    if "shr_u" in f:
        out["shear"] = shear_pic(ar, f["shr_u"], f["shr_v"], "shear5")
    out.update(draw_upper(ar, f))
    return out


# NAM 3 km and the HiResW (HRW) models: NOAA is retiring them (with HREF) once
# RRFS and REFS take over. They stay on the page until NOAA stops making them;
# after SUNSET_DAYS with no new run, the job takes them off the page.
NAM = "https://noaa-nam-pds.s3.amazonaws.com"
HIRESW = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/hiresw/prod"
SUNSET = {"href", "nam", "hrwarw", "hrwarw2", "hrwfv3"}
SUNSET_DAYS = 3


def nam_url(run, h):
    return f"{NAM}/nam.{run[:8]}/nam.t{run[8:]}z.conusnest.hiresf{h:02d}.tm00.grib2"


def hiresw_url(kind):
    """kind: arw, arw2 (ARW member 2) or fv3, lower-48 files on NOMADS (2.5 km; ARW
    member 2 only comes at 5 km)."""
    core, tail = {"arw": ("arw_2p5km", "conus"), "arw2": ("arw_5km", "conusmem2"), "fv3": ("fv3_2p5km", "conus")}[kind]

    def url(run, h):
        return f"{HIRESW}/hiresw.{run[:8]}/hiresw.t{run[8:]}z.{core}.f{h:02d}.{tail}.grib2"
    return url


LEVELS = (200, 300, 500, 700, 850)


def standard_want(h, guidance=False):
    """Instantaneous fields, excluding probabilities, earlier hours and layer averages."""
    names = {("TMP", "2 m above ground"): "t2", ("DPT", "2 m above ground"): "d2",
             ("RH", "2 m above ground"): "rh2", ("UGRD", "10 m above ground"): "u10",
             ("VGRD", "10 m above ground"): "v10", ("GUST", "surface"): "gust",
             ("PRMSL", "mean sea level"): "msl", ("MSLMA", "mean sea level"): "msla",
             ("MSLET", "mean sea level"): "mslet", ("PRATE", "surface"): "prate",
             ("HGT", "1000 mb"): "z1000"}
    if guidance:
        names["PRES", "surface"] = "sp"
        names["RH", "700 mb"] = "rh700"
    for p in ((250, *LEVELS) if guidance else LEVELS):
        for var, key in (("HGT", "z"), ("UGRD", "u"), ("VGRD", "v"), ("TMP", "t")):
            if key != "t" or p >= 500:
                names[var, f"{p} mb"] = f"{key}{p}"

    def now(f, r):
        return (f == f"{h} hour fcst" or (h == 0 and f == "anl")) and (not r or "ens mean" in r)

    want = {key: (lambda v, lv, f, r, pair=pair: (v, lv) == pair and now(f, r)) for pair, key in names.items()}
    for var, key in (("PWAT", "pwat"), ("TCDC", "tcc")):
        want[key] = lambda v, lv, f, r, var=var: v == var and lv.startswith("entire atmosphere") and now(f, r)
    return want


def sampled(grids, ar):
    """Rotate vector pairs on projected grids before converting to map units."""
    g = {}
    for p in (10, *LEVELS):
        u, v = f"u{p}", f"v{p}"
        if u in grids and v in grids:
            g[u], g[v] = earth_wind(grids.pop(u), grids.pop(v), ar)
    g.update({k: grid.sample(ar) for k, grid in grids.items()})
    return g


def standard_units(g):
    """Convert a partial set of raw SI fields independently. Never fill a missing level."""
    out = std_fields(g)
    for p in (10, *LEVELS):
        if f"u{p}" in g and f"v{p}" in g:
            out[f"b{p}"] = (g[f"u{p}"] * KT, g[f"v{p}"] * KT)
        if f"z{p}" in g:
            out[f"z{p}"] = g[f"z{p}"] / 10
    if "t850" in g:
        out["t850"] = g["t850"] - 273.15
    if "t2" in g:
        out["t2"] = k_to_f(g["t2"])
    if "d2" in g:
        out["d2"] = k_to_f(g["d2"])
    elif "t2" in g and "rh2" in g:
        out["d2"] = k_to_f(dew_from_rh(g["t2"] - 273.15, g["rh2"]) + 273.15)
    if "gust" in g:
        out["gust"] = g["gust"] * 2.23694
    for k in ("msl", "mslet", "msla"):
        if k in g:
            out["msl"] = g[k] / 100
            break
    out.update(rate_thick(g, "prate"))
    if "tp_step" in g:
        out["step_inches"] = g["tp_step"] / 25.4
    return out


def step_match(h, step):
    return lambda v, lv, f, r: (h >= step and v == "APCP" and lv == "surface"
                               and f == f"{hour_window(h, step)} acc fcst" and (not r or "ens mean" in r))


def storm_model_fields(url, step=None):
    """Common maps from a single 3 km-class storm model (NAM 3 km, HiResW). Fields a
    model doesn't have come out blank."""
    def fields(run, h):
        win, now = hour_window(h, 1), (f"{h} hour fcst", "anl")
        total = (f"0-{h} hour acc fcst", f"0-{h // 24} day acc fcst")
        # HiResW files also hold the two hours before (e.g. 2 m temperature at 11 and
        # 10 hours in the 12-hour file), so instant fields must match the hour.
        want = {
            "refc": lambda v, lv, f, r: v == "REFC" and lv.startswith("entire atmosphere") and f in now,
            "t2": lambda v, lv, f, r: v == "TMP" and lv == "2 m above ground" and f in now,
            "d2": lambda v, lv, f, r: v == "DPT" and lv == "2 m above ground" and f in now,
            "gust": lambda v, lv, f, r: v == "GUST" and lv == "surface" and f in now,
            "msl": lambda v, lv, f, r: v in ("MSLET", "PRMSL") and lv == "mean sea level" and f in now,
            "u10": lambda v, lv, f, r: v == "UGRD" and lv == "10 m above ground" and f in now,
            "v10": lambda v, lv, f, r: v == "VGRD" and lv == "10 m above ground" and f in now,
            "cape": lambda v, lv, f, r: v == "CAPE" and lv == "surface" and f in now,
            "uh": lambda v, lv, f, r: h >= 1 and v == "MXUPHL" and lv == "5000-2000 m above ground" and f == f"{win} max fcst",
            "tpt": lambda v, lv, f, r: h >= 1 and v == "APCP" and f in total,
        }
        if step:
            want.update(standard_want(h))
            want.update(PTYPE_WANT)
            want["tp_step"] = step_match(h, step)
            del want["tpt"]  # Some runs reset their totals every 12 hours.
        u = url(run, h)
        text = get(u + ".idx").decode()
        spans = idx_spans(text, want)
        if "t2" not in spans:
            print(f"  {u.rsplit('/', 1)[-1]}: no 2 m temperature; fields: "
                  + "; ".join(":".join(x.split(":")[3:6]) for x in text.splitlines()[:40]), flush=True)
        grids = {k: decode(v) for k, v in unpack_parts(ranges_get(u, spans), spans).items()}
        ar = area("conus")
        winds = {}
        if "u10" in grids and "v10" in grids:
            uu, vv = earth_wind(grids.pop("u10"), grids.pop("v10"), ar)
            winds["u10"] = (uu * KT, vv * KT)
        g = sampled(grids, ar)
        extra = standard_units(g) if step else {}
        if step:
            extra["ptype"] = ptype_from(g)
        return {
            "refc": g.get("refc"), "t2": k_to_f(g["t2"]) if "t2" in g else None, "d2": k_to_f(g["d2"]) if "d2" in g else None,
            "gust": g["gust"] * 2.23694 if "gust" in g else None, "msl": g["msl"] / 100 if "msl" in g else None,
            "cape": g.get("cape"), "uh": g.get("uh"), "qpf": g["tpt"] / 25.4 if "tpt" in g else None, "winds": winds, **extra,
        }
    return fields


def draw_storm_model(f, h):
    ar = area("conus")
    out = {
        "radar": radar_pic(ar, f["refc"], f.get("ptype")),
        "temp": temp_pic(ar, f["t2"]) if f["t2"] is not None else picture(ar, None),
        "dew": picture(ar, fill(f["d2"], "dew")),
        "gust": picture(ar, fill(f["gust"], "gust")),
        "cape": picture(ar, fill(f["cape"], "cape")),
        "uh": picture(ar, fill(f["uh"], "uh"), sharp=True),
        "qpf": picture(ar, fill(f["qpf"], "qpf")),
    }
    if f["msl"] is not None and "u10" in f["winds"]:
        out["mslp"] = mslp_pic(ar, f["msl"], *f["winds"]["u10"], 16)
    else:
        out["mslp"] = picture(ar, None)
    if f["qpf"] is None:
        del out["qpf"]
    return out


STORM_MAPS = ["radar", "temp", "dew", "gust", "cape", "uh", "qpf", "mslp"]


# ---- drawing ------------------------------------------------------------------

def pressure_centers(msl, n_px=90):
    """Highs and lows on a smoothed sea-level pressure field, as Pivotal-style labels:
    a big H (blue) or L (red) with the pressure under it. A center must be the highest
    or lowest spot within n_px pixels and stand out from its surroundings by 2 mb."""
    from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
    if msl is None or not np.isfinite(msl).any():
        return []
    n_px = round(n_px * scale())
    a = np.where(np.isfinite(msl), msl, np.nanmean(msl))
    size = 2 * n_px + 1
    around = uniform_filter(a, size=size, mode="nearest")
    # Not next to the edge of the model's area (blank there), where the filled-in values aren't real.
    # (a small margin only: a high or low right inside the model's edge is still labelled)
    ok = uniform_filter((~np.isfinite(msl)).astype(np.float32), size=41, mode="nearest") < 1e-6
    out = []
    edge = 20  # labels right at the picture's edge get cut off
    edge = round(edge * scale())
    for kind, peak, color, test in (("H", maximum_filter(a, size=size, mode="nearest"), "#1d4ed8", lambda v, m: v - m >= 2),
                                    ("L", minimum_filter(a, size=size, mode="nearest"), "#dc2626", lambda v, m: m - v >= 2)):
        ys, xs = np.nonzero((a == peak) & ok)
        taken = []
        for y, x in zip(ys, xs):
            if not (edge < x < a.shape[1] - edge and edge < y < a.shape[0] - edge) or not test(a[y, x], around[y, x]):
                continue
            if any(abs(x - tx) < n_px and abs(y - ty) < n_px for tx, ty in taken):
                continue  # a flat center gives several equal pixels: label it once
            taken.append((x, y))
            out.append((x + 0.5, y + 0.5, kind, f"{a[y, x]:.0f}", color))
    return out


NO_PICTURE = b""


def picture(ar, fill_rgba, contours=None, sharp=False, barbs=None, centers=None):
    """RGBA image with optional contour lines [(field, levels, color, width, labels, dashed)],
    wind barbs (u_kt, v_kt, spacing_px, color) and H/L pressure centers [(x, y, letter, value, color)]."""
    width, height = ar.width, ar.height
    k = scale()
    if not contours and barbs is None and not centers and fill_rgba is not None and fill_rgba.shape[:2] == (height, width):
        # No lines to draw: skip matplotlib (much faster, same picture). Maps with a few flat
        # colors (radar, storm rotation, hail) are saved exactly: that keeps their edges crisp,
        # and they come out smaller than with quality 80. The rest use quality 80.
        out = io.BytesIO()
        img = Image.fromarray(fill_rgba, "RGBA")
        if sharp:
            img.save(out, format="WEBP", lossless=True, method=4)
        else:
            img.save(out, format="WEBP", quality=80, method=4)
        return out.getvalue()
    if fill_rgba is None and not contours and barbs is None and not centers:
        # No data for this map and hour (not the same as data showing nothing, like
        # no snow anywhere): no picture, so that hour is left out of this map.
        return NO_PICTURE
    # A sharp picture has more dots per inch, so its lines, labels and barbs keep the same look.
    dpi = 100 * k
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    if fill_rgba is not None:
        ax.imshow(fill_rgba, extent=(0, width, height, 0), interpolation="nearest" if sharp else "bilinear")
    xs, ys = np.arange(width) + 0.5, np.arange(height) + 0.5
    for field, levels, color, width_, labels, dashed in contours or []:
        if field is None or not np.isfinite(field).any():
            continue
        lo, hi = np.nanmin(field), np.nanmax(field)
        levels = [x for x in levels if lo < x < hi]
        if not levels:
            continue
        cs = ax.contour(xs, ys, field, levels=levels, colors=color, linewidths=width_, linestyles="dashed" if dashed else "solid")
        if labels:
            texts = ax.clabel(cs, fmt="%d", fontsize=11, inline=True, inline_spacing=3)
            # A line's number right on top of an H or L and its value is dropped; the rest get
            # a white edge so they read over any color, like the labels on Pivotal and Tropical Tidbits.
            import matplotlib.patheffects as pe
            for t in texts or []:
                tx, ty = t.get_position()
                if any(abs(tx - cx) < 30 * k and -14 * k < ty - cy < 36 * k for cx, cy, *_ in centers or []):
                    t.remove()
                else:
                    t.set_fontweight("bold")
                    t.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
    import matplotlib.patheffects as pe
    if barbs is not None:
        bu, bv, step, color, *bold = barbs
        step = round(step * k)
        o = step // 2
        bu, bv = bu[o::step, o::step], bv[o::step, o::step]
        bx, by = np.meshgrid(xs[o::step], ys[o::step])
        ok = np.isfinite(bu) & np.isfinite(bv)
        if ok.any():
            # Barbs point into the wind: the staff runs toward where the wind comes from.
            if bold and bold[0]:
                # Jet stream maps: bigger, thicker barbs with a thin white edge so they
                # stand out over the dark purples and blues of a strong jet (and stay
                # readable in dark mode and when the map is shrunk to fit a phone or iPad).
                ax.barbs(bx[ok], by[ok], bu[ok], bv[ok], length=7.0, linewidth=1.05, color=color,
                         sizes={"emptybarb": 0.14, "spacing": 0.15, "height": 0.4, "width": 0.25},
                         path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
            else:
                ax.barbs(bx[ok], by[ok], bu[ok], bv[ok], length=6.2, linewidth=0.75, color=color,
                         sizes={"emptybarb": 0.12, "spacing": 0.14, "height": 0.38, "width": 0.25})
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for x, y, letter, value, color in centers or []:
        ax.text(x, y, letter, color=color, fontsize=22, fontweight="bold", ha="center", va="center", path_effects=halo)
        ax.text(x, y + 21 * k, value, color=color, fontsize=11, fontweight="bold", ha="center", va="center", path_effects=halo)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=dpi)
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    out = io.BytesIO()
    img.save(out, format="WEBP", quality=80, method=4)
    return out.getvalue()


def smooth(a, n=2):
    """A light box blur so contour lines come out smooth (blank areas stay blank)."""
    from scipy.ndimage import uniform_filter
    n = round(n * scale())
    ok = np.isfinite(a)
    if ok.all():
        return uniform_filter(a, size=2 * n + 1, mode="nearest")
    num = uniform_filter(np.where(ok, a, 0.0), size=2 * n + 1, mode="nearest")
    den = uniform_filter(ok.astype(float), size=2 * n + 1, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


MSL_LEVELS = np.arange(940, 1068, 4)


def fill(values, legend):
    return colorize(values, legend) if values is not None else None


def temp_pic(ar, t2):
    return picture(ar, colorize(t2, "temp"), [(smooth(t2, 3), [32], "#1d4ed8", 1.4, False, True)])


def rain_pic(ar, tp, legend, msl, n=8):
    if tp is None:  # a run's first hour has no rain yet: left out instead of a map of pressure lines only
        return picture(ar, None)
    lines = [(smooth(msl, n), MSL_LEVELS, "#334155", 0.9, True, False)] if msl is not None else []
    return picture(ar, fill(tp, legend), lines, centers=pressure_centers(smooth(msl, n)) if msl is not None else None)


def draw(fields, h):
    ar = area("na")
    out = {}
    out["temp"] = temp_pic(ar, fields["t2"])
    out["precip"] = rain_pic(ar, fields["tp6"], "precip", fields["msl"])
    out["wind"] = picture(ar, colorize(fields["w10"], "wind"))
    out["upper"] = upper_pic(ar, fields)
    out["dew"] = picture(ar, fill(fields.get("d2"), "dew"))
    out["cape"] = picture(ar, fill(fields.get("cape"), "cape"))
    out["qpf"] = picture(ar, fill(fields.get("qpf"), "qpf"))
    if "snow" in fields:
        out["snow"] = picture(ar, fill(fields["snow"], "snow"))
    if "gust" in fields:
        out["gust"] = picture(ar, fill(fields["gust"], "gust"))
    if "w100" in fields:
        out["wind100"] = picture(ar, fill(fields["w100"], "wind100"))
    if "ptype" in fields:
        # Extra smoothing: the global models' sea-level pressure squiggles over the Rockies.
        out["ptype"] = ptype_pic(ar, fields["ptype"], fields.get("prate"), fields["msl"], fields.get("thick"), n=12)
    out["mslp"] = mslp_pic(ar, fields["msl"], fields.get("u10kt"), fields.get("v10kt"), 6)
    if "shr_u" in fields:
        out["shear"] = shear_pic(ar, fields["shr_u"], fields["shr_v"], "shear5")
    out.update(draw_upper(ar, fields))
    return out


BARB_GAP = 46  # pixels between wind barbs
Z250_LEVELS = np.arange(900, 1140, 12)  # 250 mb height lines, dam
Z300_LEVELS = np.arange(840, 1000, 12)


def upper_pic(ar, f):
    """Jet stream: 250 mb wind (kt) with barbs and 250 mb height lines (500 mb if a run lacks 250)."""
    u, v = f["b250"]
    return jet_map(ar, u, v, "upper", f.get("z250"), Z250_LEVELS)


def mslp_pic(ar, msl, u, v, n):
    """Pressure and wind, like Tropical Tidbits' "MSLP & 10m Wind": the color is wind
    speed at 33 ft, dark pressure lines every 4 mb (smoothed so the mountains don't
    make little loops) with labels, big H and L, and gray wind barbs."""
    s = smooth(msl, int(n * 2.2))
    lines = [(s, MSL_LEVELS, "#111827", 1.1, True, False)]
    fill_ = colorize(np.hypot(u, v) * 1.15078, "mslp") if u is not None else None  # kt -> mph
    return picture(ar, fill_, lines, barbs=(u, v, MSLP_BARB_GAP, "#475569") if u is not None else None,
                   centers=pressure_centers(s))


MSLP_BARB_GAP = 58


def shear_pic(ar, u, v, legend):
    return picture(ar, colorize(np.hypot(u, v), legend), barbs=(u, v, BARB_GAP, "#111827"))


JET_BARB_GAP = 60  # jet maps: a bit more spread out than other maps so the wind colors and height lines read


def jet_map(ar, u, v, legend, z=None, zlevels=None, n=3):
    """One look for every jet stream map (all models, 200/250/300 mb), like the 250 mb maps
    on Pivotal Weather: wind speed colored from 50 knots up, the level's height lines
    (dam, labeled) and wind barbs in knots. The storm models (3 km) are smoothed a bit more."""
    lines = [(smooth(z, n), zlevels, "#111827", 1.0, True, False)] if z is not None else []
    speed = np.hypot(u, v)
    if n > 3:
        speed = smooth(speed, 2)
    return picture(ar, colorize(speed, legend), lines, barbs=(u, v, JET_BARB_GAP, "#0f172a", True))


def jet_pic(ar, u, v, legend, z=None, zlevels=None):
    """Storm-model (HRRR, RRFS) jet stream map."""
    return jet_map(ar, u, v, legend, z, zlevels, n=10)


def draw_hrrr_upper(ar, f):
    """HRRR jet stream (250, 300 mb) and 500, 700, 850 mb maps, with barbs."""
    w = f.get("winds") or {}
    out = {}
    black, bar = "#111827", lambda k: (w[k][0], w[k][1], BARB_GAP, black) if k in w else None
    if "u250" in w:
        out["jet250"] = jet_pic(ar, *w["u250"], "jet250", f.get("z250"), Z250_LEVELS)
    if "u300" in w:
        out["jet300"] = jet_pic(ar, *w["u300"], "jet300d", f.get("z300"), Z300_LEVELS)
    if "u500" in w and f.get("z500") is not None:
        u, v = w["u500"]
        out["h500w"] = h500w_pic(ar, {"w500": np.hypot(u, v), "b500": (u, v), "z500": f["z500"]}, n=10)
        _, vort = kinematics(smooth(smooth(u, 8), 8) / KT, smooth(smooth(v, 8), 8) / KT, ar)
        av = (vort + coriolis(ar)) * 1e5
        out["h500"] = picture(ar, colorize(smooth(av, 3), "vort"), [(smooth(f["z500"], 4), np.arange(480, 612, 6), black, 1.0, True, False)], barbs=bar("u500"))
    if f.get("rh700") is not None and f.get("z700") is not None:
        out["h700"] = picture(ar, colorize(f["rh700"], "rh700"), [(smooth(f["z700"], 4), np.arange(240, 336, 3), black, 0.9, True, False)], barbs=bar("u700"))
    if f.get("t850") is not None and f.get("z850") is not None:
        out["h850"] = picture(ar, colorize(f["t850"], "t850"), [(smooth(f["t850"], 3), [0], "#1d4ed8", 1.6, False, True),
                                                             (smooth(f["z850"], 4), np.arange(105, 171, 3), black, 0.9, True, False)], barbs=bar("u850"))
    return out


H500_BARB_GAP = 72  # 500 mb map keeps its thin, spread-out barbs


def h500w_pic(ar, f, n=3):
    """500 mb heights with wind speed shading and barbs (kt), drawn like Pivotal Weather's
    500 mb map: its colors, a height line every 3 dam (labeled), thin gray barbs."""
    speed = f["w500"] if n <= 3 else smooth(f["w500"], 2)
    z = [(smooth(f["z500"], n), np.arange(480, 612, 3), "#111827", 0.8, True, False)]
    return picture(ar, colorize(speed, "wind500"), z, barbs=(*f["b500"], H500_BARB_GAP, "#374151"))


def draw_upper(ar, f):
    """The 200, 300, 500, 700 and 850 mb maps (empty if the model run lacks them)."""
    if "z200" not in f:
        return {}
    black = "#111827"
    bar = lambda k: (*f[k], BARB_GAP, black) if f.get(k) is not None else None  # noqa: E731
    return {
        "h200": jet_map(ar, *f["b200"], "jet200", f["z200"], np.arange(1080, 1290, 12)),
        "h300": jet_map(ar, *f["b300"], "jet300", f["z300"], Z300_LEVELS),
        **({"h500w": h500w_pic(ar, f)} if "w500" in f else {}),
        "h500": picture(ar, colorize(smooth(f["av500"], 2), "vort"), [(smooth(f["z500"], 3), np.arange(480, 612, 6), black, 1.0, True, False)]),
        "h700": picture(ar, colorize(f["rh700"], "rh700"), [(smooth(f["z700"], 3), np.arange(240, 336, 3), black, 0.9, True, False)],
                        barbs=bar("b700")),
        "h850": picture(ar, colorize(f["t850"], "t850"), [(smooth(f["t850"], 3), [0], "#1d4ed8", 1.6, False, True),
                                                       (smooth(f["z850"], 3), np.arange(105, 171, 3), black, 0.9, True, False)],
                        barbs=bar("b850")),
    }


# ---- the standard map set ------------------------------------------------------
#
# Every model gets the same list of maps where its free data has the fields (owner's
# list, 2026-12-16): heights and wind at 200-850 mb, temperature with heights and wind
# at 500/700/850 mb, 500 mb height and 850 mb temperature anomalies, the surface maps
# (temperature with wind and pressure, humidity, feels like, dew point with wind) and
# rain totals over 3 hours to 5 days. std_maps draws whichever of these a model's own
# draw function didn't; a map a model has no data for gets no picture and is left off
# its list.

def level_wind(f, p):
    """Wind (u, v in knots) at a pressure level, or 10 m for p=10, from either field style."""
    if p == 10 and f.get("u10kt") is not None:
        return f["u10kt"], f["v10kt"]
    w = f.get(f"b{p}")
    return w if w is not None else (f.get("winds") or {}).get(f"u{p}")


def feels_like(t_f, wind_mph, rh):
    """NWS wind chill (50°F or colder with wind over 3 mph) and heat index (80°F and up,
    the Rothfusz regression with NWS's adjustments); the temperature in between."""
    out = np.array(t_f, dtype=float)
    if wind_mph is not None:
        v = np.maximum(wind_mph, 0) ** 0.16
        wc = 35.74 + 0.6215 * t_f - 35.75 * v + 0.4275 * t_f * v
        out = np.where((t_f <= 50) & (wind_mph > 3), np.minimum(wc, t_f), out)
    if rh is not None:
        t, r = t_f, rh
        simple = 0.5 * (t + 61 + (t - 68) * 1.2 + r * 0.094)
        hi = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r - 6.83783e-3 * t * t
              - 5.481717e-2 * r * r + 1.22874e-3 * t * t * r + 8.5282e-4 * t * r * r - 1.99e-6 * t * t * r * r)
        with np.errstate(invalid="ignore"):
            dry = (r < 13) & (t >= 80) & (t <= 112)
            hi = np.where(dry, hi - (13 - r) / 4 * np.sqrt(np.clip((17 - np.abs(t - 95)) / 17, 0, None)), hi)
        hi = np.where((r > 85) & (t >= 80) & (t <= 87), hi + (r - 85) / 10 * (87 - t) / 5, hi)
        hi = np.where((simple + t) / 2 >= 80, hi, simple)
        out = np.where(t_f >= 80, np.maximum(hi, t_f), out)
    return out


# The normal (climatology) for the anomaly maps: clim/clim_na.npz, made once by
# clim/build_clim.py from NOAA's GEFSv12 reforecast (2000-2019).
CLIM_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clim", "clim_na.npz")
_clim = {}
_clim_lock = threading.Lock()


def clim_terms(when):
    """The yearly (3 harmonics) and daily (1 harmonic) cycle terms; the same as clim/build_clim.py."""
    d = (when.timetuple().tm_yday - 1 + when.hour / 24) / 365.25 * 2 * np.pi
    hr = when.hour / 24 * 2 * np.pi
    return np.array([1, np.cos(d), np.sin(d), np.cos(2 * d), np.sin(2 * d), np.cos(3 * d), np.sin(3 * d),
                     np.cos(hr), np.sin(hr)])


def clim_at(ar, when):
    """Normal 500 mb height (dam) and 850 mb temperature (C) on a map's pixels at a valid time, or None."""
    key = (ar.width, ar.height, when)
    with _clim_lock:
        if "data" not in _clim:
            _clim["data"] = dict(np.load(CLIM_FILE)) if os.path.exists(CLIM_FILE) else None
        c = _clim["data"]
        if c is None:
            return None
        if key not in _clim:
            x = clim_terms(when)
            rows = (ar.lats - float(c["south"])) / float(c["step"])
            cols = (ar.lons - float(c["west"])) / float(c["step"])
            rr, cc = np.meshgrid(rows, cols, indexing="ij")
            z = map_coordinates(np.tensordot(x, c["z500"], 1), [rr, cc], order=1, mode="nearest") / 10
            t = map_coordinates(np.tensordot(x, c["t850"], 1), [rr, cc], order=1, mode="nearest") - 273.15
            # A full 16-day run does not need every previous normal in memory.
            if len(_clim) > 8:
                del _clim[next(k for k in _clim if k != "data")]
            _clim[key] = (z.astype(np.float32), t.astype(np.float32))
        return _clim[key]


Z200_LEVELS = np.arange(1080, 1290, 12)
Z500_LINES, Z700_LINES, Z850_LINES = np.arange(480, 612, 6), np.arange(240, 336, 3), np.arange(105, 171, 3)


def std_maps(ar, f, valid, want, storm=False):
    """The standard maps in `want` that can be drawn from a model's fields (see above)."""
    n = 10 if storm else 3  # 3 km storm models get smoother height lines
    black, gray = "#111827", "#374151"
    out = {}
    z = {p: f.get(f"z{p}") for p in (200, 300, 500, 700, 850)}
    w = {p: level_wind(f, p) for p in (10, *z)}

    def barbs(p, gap=BARB_GAP, color=black):
        return (*w[p], gap, color) if w[p] is not None else None

    if "upper" in want and f.get("b250") is not None and f.get("z250") is not None:
        out["upper"] = upper_pic(ar, f)
    if "h500" in want and f.get("av500") is not None and z[500] is not None:
        out["h500"] = picture(ar, colorize(smooth(f["av500"], 3), "vort"),
                              [(smooth(z[500], n), Z500_LINES, black, 1.0, True, False)], barbs=barbs(500))
    if "h700" in want and f.get("rh700") is not None and z[700] is not None and w[700] is not None:
        out["h700"] = picture(ar, colorize(f["rh700"], "rh700"),
                              [(smooth(z[700], n), Z700_LINES, black, 0.9, True, False)], barbs=barbs(700))
    if "h200" in want and z[200] is not None and w[200] is not None:
        out["h200"] = jet_map(ar, *w[200], "jet200", z[200], Z200_LEVELS, n=n)
    if "h300" in want and z[300] is not None and w[300] is not None:
        out["h300"] = jet_map(ar, *w[300], "jet300", z[300], Z300_LEVELS, n=n)
    if "h500w" in want and z[500] is not None and w[500] is not None:
        out["h500w"] = h500w_pic(ar, {"w500": np.hypot(*w[500]), "b500": w[500], "z500": z[500]}, n=n)
    if "h850" in want and f.get("t850") is not None and z[850] is not None and w[850] is not None:
        out["h850"] = picture(ar, colorize(f["t850"], "t850"),
                              [(smooth(f["t850"], 3), [0], "#1d4ed8", 1.6, False, True),
                               (smooth(z[850], n), Z850_LINES, black, 0.9, True, False)], barbs=barbs(850))
    for p, lines, legend in ((700, Z700_LINES, "wind700"), (850, Z850_LINES, "wind850")):
        if f"h{p}w" in want and z[p] is not None and w[p] is not None:
            speed = np.hypot(*w[p])
            out[f"h{p}w"] = picture(ar, colorize(smooth(speed, 2) if storm else speed, legend),
                                    [(smooth(z[p], n), lines, black, 0.8, True, False)], barbs=barbs(p, H500_BARB_GAP, gray))
    for p, lines in ((500, Z500_LINES), (700, Z700_LINES)):
        t = f.get(f"t{p}")
        if f"t{p}" in want and t is not None and z[p] is not None and w[p] is not None:
            out[f"t{p}"] = picture(ar, colorize(t, f"t{p}"), [(smooth(z[p], n), lines, black, 0.9, True, False)], barbs=barbs(p))
    if ("z500a" in want or "t850a" in want) and valid is not None:
        normal = clim_at(ar, valid)
        if normal is not None:
            if "z500a" in want and z[500] is not None:
                out["z500a"] = picture(ar, colorize(smooth(z[500] - normal[0], 2), "z500a"),
                                       [(smooth(z[500], n), Z500_LINES, black, 0.9, True, False)])
            if "t850a" in want and f.get("t850") is not None:
                # 3 km models are speckled where 850 mb is under the mountains: smooth those more.
                anom = smooth(f["t850"] - normal[1], 6 if storm else 2)
                lines = [(smooth(z[850], n), Z850_LINES, black, 0.8, True, False)] if z[850] is not None else None
                out["t850a"] = picture(ar, colorize(anom, "t850a"), lines)
    t2, d2 = f.get("t2"), f.get("d2")
    if "temp" in want and t2 is not None:
        out["temp"] = temp_pic(ar, t2)
    if "dew" in want and d2 is not None:
        out["dew"] = picture(ar, colorize(d2, "dew"))
    if "gust" in want and f.get("gust") is not None:
        out["gust"] = picture(ar, colorize(f["gust"], "gust"))
    if "ptype" in want and f.get("ptype") is not None:
        out["ptype"] = ptype_pic(ar, f["ptype"], f.get("prate"), f.get("msl"), f.get("thick"))
    if "qpf" in want and f.get("qpf") is not None:
        out["qpf"] = picture(ar, colorize(f["qpf"], "qpf"))
    if "rh2" in want and f.get("rh2") is not None:
        out["rh2"] = picture(ar, colorize(f["rh2"], "rh2"))
    freeze = [(smooth(t2, 3), [32], "#1d4ed8", 1.4, False, True)] if t2 is not None else []
    if "tempw" in want and t2 is not None and w[10] is not None:
        out["tempw"] = picture(ar, colorize(t2, "temp"), freeze, barbs=barbs(10))
    if "tempwp" in want and t2 is not None and w[10] is not None and f.get("msl") is not None:
        s = smooth(f["msl"], 35 if storm else 13)
        out["tempwp"] = picture(ar, colorize(t2, "temp"), freeze + [(s, MSL_LEVELS, black, 1.1, True, False)],
                                barbs=barbs(10, MSLP_BARB_GAP, gray), centers=pressure_centers(s))
    if "feels" in want and t2 is not None and f.get("rh2") is not None and (w[10] is not None or f.get("w10") is not None):
        mph = np.hypot(*w[10]) * 1.15078 if w[10] is not None else f.get("w10")
        out["feels"] = picture(ar, colorize(feels_like(t2, mph, f.get("rh2")), "temp"), freeze)
    if "deww" in want and d2 is not None and w[10] is not None:
        out["deww"] = picture(ar, colorize(d2, "dew"), barbs=barbs(10))
    if "radar" in want and f.get("refc") is not None:
        out["radar"] = radar_pic(ar, f["refc"], f.get("ptype"))
    for k, legend in (("sky", "sky"), ("pwat", "pwat")):
        if k in want and f.get(k) is not None:
            out[k] = picture(ar, colorize(f[k], legend))
    if "mslp" in want and f.get("msl") is not None and w[10] is not None:
        out["mslp"] = mslp_pic(ar, f["msl"], *w[10], 16 if storm else 6)
    return out


# Rain totals over a window (key -> hours), from the run totals: hour h minus hour h-N.
RAIN_WINDOWS = {"rain3": 3, "precip": 6, "rain9": 9, "rain12": 12, "rain24": 24, "rain48": 48, "rain120": 120}


def draw_hrrr(f, h):
    ar = area("conus")
    return {
        "radar": radar_pic(ar, f["refc"], f.get("ptype")),
        "temp": temp_pic(ar, f["t2"]),
        "rain1": rain_pic(ar, f["tp1"], "rain1", f["msl"], 14),
        "gust": picture(ar, colorize(f["gust"], "gust")),
        "uh": picture(ar, fill(f["uh"], "uh"), sharp=True),
        "dew": picture(ar, fill(f["d2"], "dew")),
        "cape": picture(ar, fill(f["cape"], "cape")),
        "qpf": picture(ar, fill(f["qpf"], "qpf")),
        "snow": picture(ar, fill(f["snow"], "snow")),
        "hail": picture(ar, fill(f["hail"], "hail"), sharp=True),
        "ltng": picture(ar, fill(f["ltng"], "ltng")),
        "smoke": picture(ar, fill(f.get("smoke"), "smoke")),
        "ptype": ptype_pic(ar, f.get("ptype"), f.get("tp1"), f.get("msl"), f.get("thick"), n=6, every=2),
        **{k: picture(ar, fill(v, k)) for k, v in (f.get("meso") or {}).items()},
        **draw_hrrr_extra(ar, f),
    }


# The storm models' maps that also get a sharp picture, and the fields they are drawn from.
SHARP_MODELS = ("hrrr", "hrrr18", "rrfs")
SHARP_MAPS = ["ptype", "radar", "rain1", "precip", "rain24", "qpf", "snow", "temp", "dew", "cape", "mlcape", "stp"]
SHARP_NEEDS = {"refc", "t2", "d2", "msl", "tp1", "tpt", "snow", "cape", "mlcape", "mlcin", "srh1", "shu", "shv", "lcl",
               "z500", "z1000", "crain", "csnow", "cicep", "cfrzr"}
SHARP_RAIN = ("precip", "rain24")  # drawn from the run totals once every hour is in


def draw_sharp(f):
    """The sharp pictures of one hour (call inside sharp_size())."""
    ar = area("conus")
    meso = f.get("meso") or {}
    return {
        "ptype": ptype_pic(ar, f.get("ptype"), f.get("tp1"), f.get("msl"), f.get("thick"), n=6, every=2),
        "radar": radar_pic(ar, f["refc"], f.get("ptype")),
        "rain1": rain_pic(ar, f.get("tp1"), "rain1", f.get("msl"), 14),
        "qpf": picture(ar, fill(f.get("qpf"), "qpf")),
        "snow": picture(ar, fill(f.get("snow"), "snow")),
        "temp": temp_pic(ar, f["t2"]),
        "dew": picture(ar, fill(f.get("d2"), "dew")),
        "cape": picture(ar, fill(f.get("cape"), "cape")),
        "mlcape": picture(ar, fill(meso.get("mlcape"), "mlcape")),
        "stp": picture(ar, fill(meso.get("stp"), "stp")),
    }


SHARP_PACK = 24_000_000  # bytes in one packed file, about 12 hours of maps


def pack_sharp(pics):
    """Put one run's sharp pictures {(field, hour): webp} into a few big files, a map's hours
    side by side, so a run is a handful of uploads instead of hundreds. Returns the files and
    where each picture sits: {field: {hour: [file, offset, length]}}. The website reads one
    picture with a small ranged read."""
    files, frames = [bytearray()], {}
    for (field, h), data in sorted(pics.items(), key=lambda kv: (SHARP_MAPS.index(kv[0][0]), kv[0][1])):
        if len(files[-1]) and len(files[-1]) + len(data) > SHARP_PACK:
            files.append(bytearray())
        frames.setdefault(field, {})[str(h)] = [len(files) - 1, len(files[-1]), len(data)]
        files[-1] += data
    return [bytes(f) for f in files if f], frames


def draw_hrrr_extra(ar, f):
    """Bulk shear with barbs, sea-level pressure, 3-hour changes and the upper air (HRRR)."""
    w = f.get("winds") or {}
    out = {}
    if "shu" in w:
        out["shear6"] = shear_pic(ar, *w["shu"], "shear6")
    if "sh1u" in w:
        out["shear1"] = shear_pic(ar, *w["sh1u"], "shear1")
    if "u10" in w:
        out["mslp"] = mslp_pic(ar, f["msl"], *w["u10"], 16)
    for k, v in (f.get("change") or {}).items():
        out[k] = picture(ar, colorize(smooth(v, 4), k))
    out.update(draw_hrrr_upper(ar, f))
    return out


def draw_href(f, h):
    ar = area("conus")
    return {
        "radar": radar_pic(ar, f["refc"], f.get("ptype")),
        "temp": temp_pic(ar, f["t2"]),
        "rain1": rain_pic(ar, f["tp1"], "rain1", f["msl"], 14),
        "storms40": picture(ar, fill(f["p40"], "prob")),
        "rotation": picture(ar, fill(f["puh"], "prob")),
        "heavy": picture(ar, fill(f["prain"], "prob")),
    }


# ---- model soundings (click anywhere on the website) -----------------------------
#
# For every spot on a grid, the temperature, moisture and wind at each pressure
# level, so the website can draw a sounding for any spot with one small read.
# One file per forecast hour; each spot is SND_BYTES bytes in a row:
#   surface: pressure, ground height, 2 m temperature, 2 m dew point gap, 10 m wind u, v
#   then per level (1000 mb up): height, temperature, dew point gap, wind u, v
# Each value is one byte (255 = missing); the scales are in the manifest.

def std_atmos(p_mb):
    """Standard-atmosphere height (m) and temperature (C) at a pressure, for byte offsets."""
    p = np.asarray(p_mb, dtype=float)
    z = 44330.8 * (1 - (p / 1013.25) ** 0.190263)
    z = np.where(p < 226.32, 11000 + 6341.6 * np.log(226.32 / p), z)
    t = np.where(z < 11000, 15 - 0.0065 * z, -56.5)
    return z, t


SND_SCALE = {
    # value = base + byte * step (base per level for z and t)
    "ps": [500.0, 2.5], "zs": [0.0, 20.0], "t2": [-60.0, 0.5], "dd": [0.0, 0.4], "uv": [-127.0, 1.0],
    "z": {"below": 640.0, "step": 5.0}, "t": {"below": 60.0, "step": 0.5},
}
HRRR_SND_LEVELS = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 725, 700, 650, 600, 550, 500, 450,
                   400, 350, 300, 250, 200, 150, 100]
GFS_SND_LEVELS = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100]
EC_SND_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
SND = {
    "hrrr": {"grid": {"west": -126.0, "south": 21.5, "step": 0.125, "nx": 480, "ny": 233},
             "levels": HRRR_SND_LEVELS, "hours": list(range(0, 19)) + list(range(21, 49, 3)), "dew": "DPT"},
    "gfs": {"grid": {"west": -135.0, "south": 15.0, "step": 0.25, "nx": 321, "ny": 181},
            "levels": GFS_SND_LEVELS, "hours": list(range(0, 241, 6)), "dew": "RH"},
    # RRFS: NOAA's new 3 km model (taking over from the RAP and NAM). Levels come from
    # its pressure-level file, ground values from its 2-D file; every 3 hours to
    # 2 days, then every 6 hours to 3.5 days.
    "rrfs": {"grid": {"west": -126.0, "south": 21.5, "step": 0.125, "nx": 480, "ny": 233},
             "levels": GFS_SND_LEVELS, "hours": list(range(0, 49, 3)) + list(range(54, 85, 6)), "dew": "DPT"},
    # ECMWF open data (CC BY 4.0): 12 pressure levels. The open files have no ground
    # height, so it is worked out from the ground pressure and the level heights.
    "ecmwf": {"grid": {"west": -135.0, "south": 15.0, "step": 0.25, "nx": 321, "ny": 181},
              "levels": EC_SND_LEVELS, "hours": list(range(0, 241, 6)), "dew": "RH", "src": "ecmwf"},
}


def snd_info(model):
    spec = SND[model]
    zb, tb = std_atmos(spec["levels"])
    return {"version": 1, **spec["grid"], "levels": spec["levels"],
            "zbase": [round(float(z) - SND_SCALE["z"]["below"]) for z in zb],
            "tbase": [round(float(t) - SND_SCALE["t"]["below"], 1) for t in tb],
            "scale": {k: v for k, v in SND_SCALE.items() if k not in ("z", "t")},
            "zstep": SND_SCALE["z"]["step"], "tstep": SND_SCALE["t"]["step"],
            "bytes": 6 + 5 * len(spec["levels"]), "missing": 255}


def snd_url(model, run, h, part="levels"):
    """The NOAA file with a model's pressure levels (part "levels") or its ground values ("ground")."""
    if model == "hrrr":
        return f"{HRRR}/hrrr.{run[:8]}/conus/hrrr.t{run[8:]}z.wrfprsf{h:02d}.grib2"
    if model == "rrfs":
        kind = "prslev" if part == "levels" else "2dfld"
        return f"{RRFS_OPS}/rrfs.{run[:8]}/{run[8:]}/rrfs.t{run[8:]}z.{kind}.3km.f{h:03d}.conus.grib2"
    return gfs_url(run, h)


class Sampler:
    """Samples model fields at the sounding grid's spots; the spot positions are worked out once per model grid."""

    def __init__(self, grid):
        self.lats = grid["south"] + np.arange(grid["ny"]) * grid["step"]
        self.lons = grid["west"] + np.arange(grid["nx"]) * grid["step"]
        self.cache = {}

    def coords(self, g):
        key = (type(g).__name__, g.values.shape, getattr(g, "x0", None), getattr(g, "lat0", None), getattr(g, "lon0", None))
        if key not in self.cache:
            la, lo = np.meshgrid(self.lats, self.lons, indexing="ij")
            if isinstance(g, LambertGrid):
                x, y = g.xy(la, lo)
                rows, cols = (y - g.y0) / g.dy, (x - g.x0) / g.dx
                ny, nx = g.values.shape
                out = (rows < -0.5) | (cols < -0.5) | (rows > ny - 0.5) | (cols > nx - 0.5)
                # Grid winds point along the grid; this angle turns them to true north.
                dl = np.radians(lo) - g.lov
                ang = g.n * ((dl + np.pi) % (2 * np.pi) - np.pi)
            else:
                lon = np.where(lo < 0, lo + 360, lo) if g.lon0 >= 0 else lo
                rows, cols = (la - g.lat0) / g.dlat, (lon - g.lon0) / g.dlon
                out, ang = np.zeros(la.shape, bool), None
            self.cache[key] = (rows, cols, out, ang)
        return self.cache[key]

    def sample(self, g):
        rows, cols, out, _ = self.coords(g)
        v = map_coordinates(g.values, [rows, cols], order=1, mode="nearest")
        v[out] = np.nan
        return v

    def wind(self, gu, gv):
        u, v = self.sample(gu), self.sample(gv)
        ang = self.coords(gu)[3]
        if ang is None:
            return u, v
        c, s = np.cos(ang), np.sin(ang)
        return c * u + s * v, -s * u + c * v


def dew_from_rh(t_c, rh):
    rh = np.clip(rh, 1, 100)
    a = np.log(rh / 100) + 17.625 * t_c / (243.04 + t_c)
    return 243.04 * a / (17.625 - a)


def snd_grids_noaa(model, run, h):
    """Decoded fields for one hour from NOAA files (.idx byte ranges). Each field is
    fetched when first used, so only a few are held in memory at a time."""
    spec = SND[model]
    ground = {
        "ps": lambda v, l, f, r: v == "PRES" and l == "surface",
        "zs": lambda v, l, f, r: v == "HGT" and l == "surface",
        "t2": lambda v, l, f, r: v == "TMP" and l == "2 m above ground",
        "d2": lambda v, l, f, r: v == "DPT" and l == "2 m above ground",
        "u10": lambda v, l, f, r: v == "UGRD" and l == "10 m above ground",
        "v10": lambda v, l, f, r: v == "VGRD" and l == "10 m above ground",
    }
    levels = {}
    for name, var in (("z", "HGT"), ("t", "TMP"), ("d", spec["dew"]), ("u", "UGRD"), ("v", "VGRD")):
        for p in spec["levels"]:
            levels[f"{name}{p}"] = (lambda var, lvl: lambda v, l, f, r: v == var and l == lvl)(var, f"{p} mb")
    lv_url, gr_url = snd_url(model, run, h, "levels"), snd_url(model, run, h, "ground")
    parts = [(lv_url, {**levels, **ground})] if gr_url == lv_url else [(lv_url, levels), (gr_url, ground)]
    where = {}
    for url, want in parts:
        spans = idx_spans(get(url + ".idx").decode(), want)
        missing = [k for k in want if k not in spans]
        if missing:
            raise RuntimeError(f"{model} +{h}h missing {missing[:5]}")
        for k in want:
            where[k] = (url, spans[k])
    return lambda k: decode(get(where[k][0], {"Range": f"bytes={where[k][1][0]}-{where[k][1][1]}"}))


def snd_grids_ecmwf(run, h):
    """The same fields from ECMWF open data (.index JSON byte ranges). There is no ground height ("zs")."""
    spec = SND["ecmwf"]
    want = {("sp", None): "ps", ("2t", None): "t2", ("2d", None): "d2", ("10u", None): "u10", ("10v", None): "v10"}
    for name, par in (("z", "gh"), ("t", "t"), ("d", "r"), ("u", "u"), ("v", "v")):
        for p in spec["levels"]:
            want[(par, str(p))] = f"{name}{p}"
    path = ec_url(run, h)
    idx = [json.loads(x) for x in ec_get(path + ".index").decode().splitlines() if x.strip()]
    spans = {}
    for r in idx:
        name = want.get((r["param"], r.get("levelist")))
        if name and name not in spans:
            spans[name] = (r["_offset"], r["_offset"] + r["_length"] - 1)
    missing = [k for k in want.values() if k not in spans]
    if missing:
        raise RuntimeError(f"ecmwf +{h}h missing {missing[:5]}")
    raw = ranges_get(path + ".grib2", spans, fetch=ec_get)

    def grid(k):
        if k not in raw:
            raise KeyError(k)
        return decode(raw[k])
    return grid


def ground_height(ps, levels, z_levels):
    """Ground height (m) from the ground pressure (mb) and the heights of the pressure
    levels (bottom up), by interpolating in log pressure. Below the lowest level it
    extends the slope of the lowest two."""
    lp = np.log(np.asarray(levels, dtype=float))
    lps = np.log(np.clip(ps, 1, None))
    out = np.full(ps.shape, np.nan)
    for i in range(len(levels) - 1):
        lo, hi = lp[i], lp[i + 1]
        inside = (lps >= hi) & ((lps <= lo) if i else True)
        f = (lps - lo) / (hi - lo)
        out = np.where(inside & np.isnan(out), z_levels[i] + f * (z_levels[i + 1] - z_levels[i]), out)
    return out


def snd_hour(model, run, h, sampler):
    """The packed sounding grid for one forecast hour (bytes)."""
    spec = SND[model]
    levels, dew = spec["levels"], spec["dew"]
    grid = snd_grids_ecmwf(run, h) if spec.get("src") == "ecmwf" else snd_grids_noaa(model, run, h)
    info = snd_info(model)
    ny, nx = spec["grid"]["ny"], spec["grid"]["nx"]
    out = np.full((ny, nx, info["bytes"]), 255, dtype=np.uint8)

    def put(i, vals, base, step):
        q = np.rint((vals - base) / step)
        ok = np.isfinite(q)
        out[:, :, i] = np.where(ok, np.clip(np.nan_to_num(q), 0, 254), 255).astype(np.uint8)

    sc = SND_SCALE
    t2 = sampler.sample(grid("t2")) - 273.15
    d2 = sampler.sample(grid("d2")) - 273.15
    ps = sampler.sample(grid("ps")) / 100
    if spec.get("src") == "ecmwf":
        zs = ground_height(ps, levels, [sampler.sample(grid(f"z{p}")) for p in levels])
    else:
        zs = sampler.sample(grid("zs"))
    put(0, ps, *sc["ps"])
    put(1, zs, *sc["zs"])
    put(2, t2, *sc["t2"])
    put(3, np.maximum(t2 - d2, 0), *sc["dd"])
    u, v = sampler.wind(grid("u10"), grid("v10"))
    put(4, u, *sc["uv"])
    put(5, v, *sc["uv"])
    for li, p in enumerate(levels):
        b = 6 + 5 * li
        t = sampler.sample(grid(f"t{p}")) - 273.15
        dv = sampler.sample(grid(f"d{p}"))
        d = dew_from_rh(t, dv) if dew == "RH" else dv - 273.15
        put(b, sampler.sample(grid(f"z{p}")), info["zbase"][li], info["zstep"])
        put(b + 1, t, info["tbase"][li], info["tstep"])
        put(b + 2, np.maximum(t - d, 0), *sc["dd"])
        u, v = sampler.wind(grid(f"u{p}"), grid(f"v{p}"))
        put(b + 3, u, *sc["uv"])
        put(b + 4, v, *sc["uv"])
    return out.tobytes()


def snd_check(model, data, lat=32.9, lon=-97.0):
    """One spot (Dallas-Fort Worth) read back from the packed bytes, for the job log."""
    info = snd_info(model)
    row, col = round((lat - info["south"]) / info["step"]), round((lon - info["west"]) / info["step"])
    b = np.frombuffer(data, np.uint8).reshape(info["ny"], info["nx"], info["bytes"])[row, col]
    sc = info["scale"]
    val = lambda i, k: None if b[i] == 255 else round(sc[k][0] + int(b[i]) * sc[k][1], 1)  # noqa: E731
    out = [f"ground {val(0, 'ps')} mb {val(1, 'zs')} m {val(2, 't2')} C"]
    for li, p in enumerate(info["levels"]):
        if p in (850, 500, 250):
            o = 6 + 5 * li
            z = None if b[o] == 255 else info["zbase"][li] + int(b[o]) * info["zstep"]
            t = None if b[o + 1] == 255 else round(info["tbase"][li] + int(b[o + 1]) * info["tstep"], 1)
            out.append(f"{p} mb {z} m {t} C wind {val(o + 3, 'uv')},{val(o + 4, 'uv')} m/s")
    return "; ".join(out)


def render_soundings(model, run, out_dir, upload, pick=None):
    """Packs and uploads every hour; returns the manifest entry, or None if no hour worked."""
    spec = SND[model]
    hours = [h for h in spec["hours"] if h in pick] if pick else spec["hours"]
    sampler = Sampler(spec["grid"])
    lock = threading.Lock()
    done = []

    def one(h):
        data = snd_hour(model, run, h, sampler)
        if h == hours[0]:
            print(f"  {model} +{h}h check: {snd_check(model, data)}", flush=True)
        key = f"{model}/{run}/snd/{h:03d}.bin"
        if out_dir:
            p = os.path.join(out_dir, key)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(data)
        if upload:
            send("PUT", f"/weather/models/upload/{key}", data, "application/octet-stream")
        with lock:
            done.append(h)
        return len(data)

    size = 0
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(one, h): h for h in hours}
        for fu in cf.as_completed(futs):
            try:
                size = fu.result()
            except Exception as e:  # noqa: BLE001  a missing hour just isn't offered
                print(f"  {model} sounding +{futs[fu]}h failed: {e!r}", flush=True)
    if not done:
        return None
    print(f"{model}: soundings for {len(done)} hours ({size / 1e6:.1f} MB each)", flush=True)
    return {**snd_info(model), "prefix": f"{model}/{run}/snd/", "hours": sorted(done)}


# ---- upload -------------------------------------------------------------------

def site():
    return os.environ.get("MODELS_SITE", "https://atmosdays.eagleeyeinsightsllc.com").rstrip("/")


def send(method, path, body, content_type):
    key = os.environ["MODELS_UPLOAD_KEY"]
    req = urllib.request.Request(f"{site()}{path}", data=body, method=method, headers={
        "Authorization": f"Bearer {key}", "Content-Type": content_type, "User-Agent": UA})
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        time.sleep(2 ** i)
    raise err


def past_runs(old, run, keep_runs):
    """Older runs still in storage, newest first, for the website's run picker:
    the run being replaced plus the ones it already listed, up to keep_runs in all."""
    out, seen = [], {run}
    prev = [{"run": old.get("run"), "hours": old.get("hours"), "fields": old.get("fields"),
             "fieldHours": old.get("fieldHours"), "radarGrid": old.get("radarGrid")}] + list(old.get("past") or [])
    for p in prev:
        r = p.get("run")
        if not r or r in seen or not p.get("hours"):
            continue
        seen.add(r)
        out.append({"run": r, "hours": p["hours"], "fields": p.get("fields") or [], "fieldHours": p.get("fieldHours") or {}})
        if p.get("radarGrid"):
            out[-1]["radarGrid"] = p["radarGrid"]
    # Older manifests only listed run names in "keep", without hours: those runs can't be picked.
    return out[: max(0, keep_runs - 1)]


def current_manifest():
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{site()}/weather/api/models", headers={"User-Agent": UA}), timeout=30) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return {"models": {}}


def retire(model, manifest):
    """Take a model NOAA no longer makes off the website's map list (and delete its pictures)."""
    part = {k: v for k, v in manifest.items() if k != "models"}
    part.update({"retired": [model], "order": list(MODELS)})
    print(send("POST", "/weather/models/upload/manifest-part", json.dumps(part).encode(), "application/json"))


def publish(model, manifest):
    """Add one model's run to the website's map list. Other model groups run as
    separate jobs at the same time, so the website merges this one model into its
    own copy of the list."""
    part = {k: v for k, v in manifest.items() if k != "models"}
    part.update({"model": model, "entry": manifest["models"][model], "retired": sorted(RETIRED), "order": list(MODELS)})
    # A website without manifest-part answers 404 and this job stops with an error,
    # leaving the map list alone: sending the whole list from parallel jobs could put
    # back older runs and delete newer ones.
    print(send("POST", "/weather/models/upload/manifest-part", json.dumps(part).encode(), "application/json"))


# ---- main ---------------------------------------------------------------------

UPPER_MAPS = ["h200", "h300", "h500w", "h500", "h700", "h850"]
HRRR_MESO = ["mlcape", "cin", "shear6", "shear1", "srh1", "lapse", "pwat", "stp", "scp", "mslp", "t3h", "td3h", "cape3h",
             "jet250", "jet300", "h500", "h700", "h850"]

# The storm models (HRRR and RRFS) share one list of maps, and the big global models
# (GFS, ECMWF and the two AI models) share another, so switching models keeps the
# same maps wherever the free data has them.
# The standard set every main model tries to have (owner's list, 2026-12-16; std_maps and
# rain_windows draw what a model's own draw function doesn't). Maps a model's free data
# can't make get no pictures and are left off that model's list.
STD_SET = ["h200", "h300", "h500w", "h700w", "h850w", "t500", "t700", "h850", "z500a", "t850a",
           "gust", "rh2", "temp", "tempw", "tempwp", "feels", "dew", "deww", "mslp",
           "ptype", "rain3", "precip", "rain9", "rain12", "rain24", "rain48", "rain120", "qpf", "sky", "pwat", "radar"]
STORM_FULL = ["radar", "ptype", "temp", "rain1", "gust", "uh", "dew", "cape", "qpf", "snow", "hail", "ltng", "smoke", "h500w"] + HRRR_MESO + [k for k in STD_SET if k != "h300"]  # jet300 already shows this level
GLOBAL_FULL = FIELDS + ["ptype", "dew", "cape", "qpf", "snow", "gust", "wind100", "mslp", "shear"] + UPPER_MAPS + STD_SET

# One order for every model's map list (the first is the one a model opens on: what's
# falling with pressure and thickness lines, the main map on Pivotal Weather too).
# The list is grouped (the website and app show the groups as sections of the map menu).
MAP_GROUPS = [
    ("Rain and snow", ["ptype", "radar", "rain1", "rain3", "precip", "rain6", "rain9", "rain12", "rain24", "rain48", "rain120",
                       "qpf", "snow", "snow6", "ice6", "pop6", "tstm"]),
    ("Surface", ["temp", "tempw", "tempwp", "feels", "t3h", "mslp", "smoke"]),
    ("Thermodynamics", ["cape", "mlcape", "cin", "cape3h", "lapse", "h850", "t700", "t500"]),
    ("Moisture", ["dew", "deww", "td3h", "rh2", "pwat", "h700", "sky"]),
    ("Kinematics (wind and lift)", ["wind", "gust", "wind80", "wind100", "h850w", "h700w", "h500"]),
    ("Shear and helicity", ["shear", "shear6", "shear1", "srh1", "uh"]),
    ("Jet stream and upper air", ["upper", "jet250", "h200", "h300", "jet300", "h500w"]),
    ("Severe storms", ["stp", "scp", "hail", "ltng"]),
    ("Compared with normal", ["z500a", "t850a"]),
    ("Chances", ["trange", "stormnear", "storms40", "rotation", "heavy", "rain24half", "rain24one", "freeze", "pfrzra", "wind25",
                 "wind34", "fog", "spread500"]),
]
MAP_ORDER = [k for _, keys in MAP_GROUPS for k in keys]
FIELD_GROUPS = {k: label for label, keys in MAP_GROUPS for k in keys}


def ordered(maps):
    seen = []
    for m in sorted(maps, key=lambda k: MAP_ORDER.index(k) if k in MAP_ORDER else len(MAP_ORDER)):
        if m not in seen:
            seen.append(m)
    return seen


NCEP = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"


def rap_url(run, h):
    return f"https://noaa-rap-pds.s3.amazonaws.com/rap.{run[:8]}/rap.t{run[8:]}z.awp130pgrbf{h:02d}.grib2"


def woof_url(run, h):
    root = "https://woof-nam.recastsystems.com/woof-nam/12km"
    return f"{root}/{run[:8]}/{run[8:]}z/woof-nam.t{run[8:]}z.awphys{h:02d}.tm00.grib2"


def aigefs_url(run, h):
    return (f"{NCEP}/aigefs/prod/aigefs.{run[:8]}/{run[8:]}/ensstat/products/atmos/grib2/"
            f"aigefs.t{run[8:]}z.sfc.avg.f{h:03d}.grib2")


def mean_fields(url, h):
    """NOAA ensemble means only. Use the companion pressure file for AIGEFS."""
    want = standard_want(h)
    want["tp_step"] = step_match(h, 6)
    want["tcc"] = lambda v, lv, f, r: v == "TCDC" and lv.startswith("entire atmosphere")
    ar = area("na")
    g = {}
    for source in dict.fromkeys([url, url.replace(".sfc.", ".pres.")]):
        spans = idx_spans(get(source + ".idx").decode(), {
            k: (lambda v, lv, f, r, test=test: r == "ens mean" and test(v, lv, f, r)) for k, test in want.items()})
        raw = unpack_parts(ranges_get(source, spans), spans)
        g.update(sampled({k: decode(v) for k, v in raw.items()}, ar))
    return standard_units(g)


def surface_fields(url, h):
    out = mean_fields(url, h)
    u, v = out["b10"]
    return {**out, "temp": out["t2"], "wind": np.hypot(u, v) * 1.15078, "pressure": (out["msl"], u, v)}


def draw_surface(f, h):
    ar = area("na")
    out = {"temp": temp_pic(ar, f["temp"])}
    if "pressure" in f:
        out["wind"] = picture(ar, fill(f["wind"], "wind"))
        out["mslp"] = mslp_pic(ar, *f["pressure"], 6)
    if "freeze" in f:
        out["freeze"] = picture(ar, fill(f["freeze"], "prob"))
    return out


def eps_path(run, h):
    return f"/{run[:8]}/{run[8:]}z/ifs/0p25/enfo/{run}0000-{h}h-enfo-ef"


def latest_file(check, every=12):
    def latest(now):
        t = now - dt.timedelta(hours=now.hour % every)
        for i in range(4):
            run = (t - dt.timedelta(hours=i * every)).strftime("%Y%m%d%H")
            if check(run):
                return run
        return None
    return latest


# A mean needs the same 50 perturbations for each variable. Use only
# continuous quantities. An average of precipitation-type codes has no meaning.
EPS_FIELDS = {key: name for key, name in EC_WANT.items()
              if name in {"t2", "d2", "u10", "v10", "msl", "pwat", "gust", "tcc", "tp"}
              or name in {f"{var}{p}" for p in LEVELS for var in ("z", "u", "v")}
              or name in {"t500", "t700", "t850"}}


def eps_index(rows, wanted):
    """Group by variable, level and member. Never replace a missing member with a duplicate."""
    grouped = {}
    for row in rows:
        key = EPS_FIELDS.get((row["param"], row.get("levelist")))
        if key not in wanted or row.get("type") != "pf":
            continue
        start = row["_offset"]
        grouped.setdefault(key, {})[int(row["number"])] = (start, start + row["_length"] - 1)
    return {k: spans for k, spans in grouped.items() if set(spans) == set(range(1, 51))}


def eps_mean(path, spans, freeze=False):
    # Process one variable at a time per worker and sample after accumulating.
    # A global 50-member stack of all fields would exceed the runner's memory.
    total, frozen = 0, 0
    if set(spans) != set(range(1, 51)):
        raise ValueError("Incomplete ECMWF ensemble")
    for raw in ranges_get(path + ".grib2", spans, gap=65536, fetch=ec_get).values():
        grid = decode(raw)
        total = total + grid.values
        if freeze:
            frozen = frozen + (grid.values < 273.15)
    grid.values = total / 50
    mean = grid.sample(area("na"))
    if freeze:
        grid.values = frozen * 2.0
        return mean, grid.sample(area("na"))
    return mean


def eps_grids(run, h, wanted):
    path = eps_path(run, h)
    rows = (json.loads(line) for line in ec_get(path + ".index").splitlines() if line.strip())
    groups = eps_index(rows, wanted)
    # Fetch just the selected GRIB ranges. Each field has an independent accumulator.
    def read(key):
        return key, eps_mean(path, groups[key], key == "t2")

    with cf.ThreadPoolExecutor(max_workers=5) as pool:
        return dict(pool.map(read, groups))


def eps_fields(run, h):
    g = eps_grids(run, h, set(EPS_FIELDS.values()))
    if "t2" not in g:
        raise ValueError("Incomplete ECMWF ensemble temperature")
    g["t2"], frozen = g["t2"]
    out = standard_units(g)
    if "tp" in g:
        out["qpf"] = g["tp"] * 1000 / 25.4
    return {**out, "temp": out["t2"], "freeze": frozen}


def eps_tp(run, h):
    if h > 144 and h % 6:
        return None
    g = eps_grids(run, h, {"tp"})
    return g["tp"] * 1000 / 25.4 if "tp" in g else None


def icon_url(run, h, field="T_2M"):
    cycle = dt.datetime.strptime(run, "%Y%m%d%H").strftime("%Y-%m-%dT%H") + "%3A00"
    return f"https://opendata.dwd.de/weather/nwp/v1/m/icon/p/{field}/r/{cycle}/s/PT{h:03d}H00M.grib2"


def grib_values(raw):
    gid = eccodes.codes_new_from_message(raw)
    try:
        return eccodes.codes_get_values(gid)
    finally:
        eccodes.codes_release(gid)


_icon_index = {}


def icon_fields(run, h):
    # Native triangular cells. Build one spherical nearest-cell lookup per run.
    if run not in _icon_index:
        from scipy.spatial import cKDTree
        lat, lon = (grib_values(get(icon_url(run, 0, key))) for key in ("CLAT", "CLON"))
        if np.max(np.abs(lat)) > np.pi:
            lat, lon = np.radians(lat), np.radians(lon)
        lon = (lon + np.pi) % (2 * np.pi) - np.pi
        ar = area("na")
        west, south, east, north = np.radians(AREAS["na"][0])
        cells = np.flatnonzero((lon > west - .02) & (lon < east + .02) & (lat > south - .02) & (lat < north + .02))

        def xyz(y, x):
            return np.stack([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)], axis=-1)
        tree = cKDTree(xyz(lat[cells], lon[cells]))
        pixels = xyz(*np.meshgrid(np.radians(ar.lats), np.radians(ar.lons), indexing="ij"))
        _icon_index[run] = cells[tree.query(pixels)[1]]
    index = _icon_index[run]
    fields = {"t2": "T_2M", "d2": "TD_2M", "u10": "U_10M", "v10": "V_10M", "msl": "PMSL",
              "tcc": "CLCT", "pwat": "TQV"}
    if h:
        fields.update(gust="VMAX_10M", total="TOT_PREC")
    for p in LEVELS:
        for key, param in (("z", "FI"), ("u", "U"), ("v", "V"), ("t", "T")):
            if key != "t" or p >= 500:
                fields[f"{key}{p}"] = f"{param}/lvt1/100/lv1/{p * 100}"
    g = {}
    for key, param in fields.items():
        try:
            values = grib_values(get(icon_url(run, h, param)))[index]
            # FI is geopotential (m²/s²). The map expects geopotential height (m).
            g[key] = values / 9.80665 if key.startswith("z") else values
        except urllib.error.HTTPError as e:
            if key == "t2" or e.code != 404:
                raise
    out = standard_units(g)
    if "total" in g:
        out["qpf"] = g["total"] / 25.4
    return {**out, "temp": out["t2"]}


def icon_tp(run, h):
    # ICON's global forecast files are at most three hours apart through day 7.
    raw = get(icon_url(run, h, "TOT_PREC"))
    return grib_values(raw)[_icon_index[run]] / 25.4


def cfs_hours(run):
    # Use the 15th at 12 UTC as the stable comparison time for each full calendar month.
    start = dt.datetime.strptime(run, "%Y%m%d%H")
    months = [divmod(start.year * 12 + start.month - 1 + i, 12) for i in range(1, 10)]
    return [int((dt.datetime(y, m + 1, 15, 12) - start).total_seconds() / 3600) for y, m in months]


def cfs_url(run, h):
    month = (dt.datetime.strptime(run, "%Y%m%d%H") + dt.timedelta(hours=h)).strftime("%Y%m")
    return (f"{NCEP}/cfs/prod/cfs.{run[:8]}/{run[8:]}/monthly_grib_01/"
            f"flxf.01.{run}.{month}.avrg.grib.grb2")


def cfs_fields(run, h):
    url = cfs_url(run, h)
    variables = {"t2": ("TMP", "2 m above ground"), "q2": ("SPFH", "2 m above ground"),
                 "ps": ("PRES", "surface"), "u10": ("UGRD", "10 m above ground"),
                 "v10": ("VGRD", "10 m above ground"), "tcc": ("TCDC", "entire atmosphere"),
                 "pwat": ("PWAT", "entire atmosphere")}
    spans = idx_spans(get(url + ".idx").decode(), {
        k: (lambda v, lv, f, r, pair=pair: v == pair[0] and lv.startswith(pair[1]) and "month ave" in f)
        for k, pair in variables.items()})
    g = {}
    for k, raw in unpack_parts(ranges_get(url, spans), spans).items():
        gid = eccodes.codes_new_from_message(raw)
        try:
            # CFS uses Gaussian latitudes, which are unevenly spaced.
            ys = eccodes.codes_get_array(gid, "distinctLatitudes")
            xs = eccodes.codes_get_array(gid, "distinctLongitudes")
            values = eccodes.codes_get_values(gid).reshape(len(ys), len(xs))
            if ys[0] > ys[-1]:
                ys, values = ys[::-1], values[::-1]
            ar = area("na")
            y = np.interp(ar.lats, ys, np.arange(len(ys)))
            x = np.interp(ar.lons % 360, xs, np.arange(len(xs)))
            g[k] = map_coordinates(values, np.meshgrid(y, x, indexing="ij"), order=1)
        finally:
            eccodes.codes_release(gid)
    if "q2" in g and "ps" in g:
        g["rh2"] = rh_from_q(g["q2"], g["t2"], g["ps"] / 100)
    out = standard_units(g)
    return {**out, "temp": out["t2"]}


MODELS = {
    "gfs": {"name": "GFS", "latest": gfs_latest, "fields": gfs_fields, "draw": draw, "area": "na",
            "hours": HOURS, "maps": GLOBAL_FULL, "std": True, "qpf_at": gfs_tpt,
            "note": "No hail or storm-rotation maps: at about 17 miles the GFS is too coarse to draw single storms "
                    "(the HRRR and RRFS have them), so its computer radar shows rain areas, not single storms. "
                    "Snowfall is figured at 10 inches of snow per inch of water."},
    "ecmwf": {"name": "European", "latest": ec_latest, "fields": ec_fields, "draw": draw, "area": "na",
              "hours": HOURS, "maps": GLOBAL_FULL, "std": True, "qpf_at": ec_tp,
              "note": "No computer radar, hail or storm-rotation maps: ECMWF's free data doesn't include them. "
                      "The 3- and 9-hour rain maps stop after hour 144, where its free files go to every 6 hours."},
    "aigfs": {"name": "AI GFS", "latest": short_latest(lambda r, h: aigfs_url(r, h, "sfc"), AI_HOURS[-1], every=6),
              "fields": aigfs_fields, "draw": draw_ai, "area": "na", "hours": AI_HOURS,
              "maps": AI_MAPS + STD_SET, "std": True,
              "note": "An AI model: it only forecasts temperature, wind, pressure, humidity and rain, so there are no "
                      "storm fuel (CAPE), gust, snowfall, rain-or-snow, cloud or radar maps. Its files come every 6 hours, "
                      "so there are no 3- or 9-hour rain maps. Water in the air is added up from its humidity at each level."},
    "aifs": {"name": "European AI", "latest": lambda now: ec_latest(now, "aifs-single", AI_HOURS[-1]),
             "fields": aifs_fields, "draw": draw_ai, "area": "na", "hours": AI_HOURS, "maps": AI_MAPS + ["snow"] + STD_SET,
             "std": True,
             "note": "An AI model: it forecasts temperature, wind, pressure, humidity, cloud, rain and snow, so there are "
                     "no storm fuel (CAPE), gust, rain-or-snow or radar maps. Its files come every 6 hours, so there are "
                     "no 3- or 9-hour rain maps. Water in the air includes cloud water."},
    "gefs": {"name": "GEFS chances", "latest": gefs_latest, "fields": gefs_fields, "draw": draw_gefs,
             "area": "na", "hours": GEFS_HOURS, "workers": 1,
             "maps": ["rain24half", "rain24one", "freeze", "wind25", "spread500"],
             "note": "Chances worked out from 31 GFS runs. For one run's temperature, jet stream and so on, pick GFS."},
    "nbm": {"name": "NBM blend", "latest": short_latest(nbm_url, NBM_HOURS[-1], every=6), "fields": nbm_fields,
            "draw": draw_nbm, "area": "conus", "hours": NBM_HOURS,
            "maps": ["temp", "pop6", "tstm", "rain6", "snow6", "ice6", "gust", "sky", "wind80"],
            "note": "A blend of many models at the ground, so it has no jet stream, upper-air or storm-ingredient maps."},
    "rap": {"name": "RAP", "latest": short_latest(rap_url, 18, every=1), "fields": storm_model_fields(rap_url, 1),
            "draw": draw_storm_model, "area": "conus", "hours": list(range(19)),
            "maps": ["temp", "dew", "radar", "cape", "gust", "mslp"]},
    "woofnam": {"name": "WOOF-NAM", "latest": short_latest(woof_url, 84), "fields": storm_model_fields(woof_url, 3),
                "draw": draw_storm_model, "area": "conus", "hours": list(range(0, 85, 3)),
                "maps": ["temp", "dew", "radar", "cape", "mslp"],
                "note": "WOOF-NAM by Recast, CC BY 4.0. Resampled and colored by AtmosDays."},
    "icon": {"name": "ICON", "latest": latest_file(lambda r: exists(icon_url(r, 180))),
             "fields": icon_fields, "draw": draw_surface, "area": "na", "hours": list(range(0, 181, 6)),
             "maps": ["temp"], "workers": 1, "note": "Source: DWD ICON. Resampled and colored by AtmosDays."},
    "eps": {"name": "ECMWF EPS", "latest": latest_file(lambda r: ec_exists(eps_path(r, 360) + ".index")),
            "fields": eps_fields, "draw": draw_surface, "area": "na", "hours": list(range(12, 361, 12)),
            "maps": ["temp", "freeze"], "workers": 2,
            "note": "Mean temperature and freezing probability from 50 perturbed ECMWF ENS members."},
    "aigefs": {"name": "AIGEFS", "latest": short_latest(aigefs_url, 384),
               "fields": lambda r, h: surface_fields(aigefs_url(r, h), h), "draw": draw_surface,
               "area": "na", "hours": list(range(6, 385, 6)), "maps": ["temp", "wind", "mslp"],
               "note": "NOAA AI ensemble mean. Wind shows the speed of the mean wind vector."},
    "cfsv2": {"name": "CFSv2 monthly", "latest": latest_file(lambda r: exists(cfs_url(r, cfs_hours(r)[-1]) + ".idx")),
              "fields": cfs_fields, "draw": draw_surface, "area": "na", "hours": cfs_hours,
              "maps": ["temp"], "note": "Monthly mean temperature from NOAA CFSv2 member 01. One seasonal scenario, not a daily forecast."},
    "hrrr18": {"name": "HRRR hourly", "latest": short_latest(hrrr_url, 18, every=1),
               "fields": hrrr_fields, "draw": draw_hrrr, "area": "conus", "hours": list(range(19)), "maps": STORM_FULL,
               "std": True, "note": "Runs every hour out to 18 hours, so rain maps go up to 12 hours."},
    "hrrr": {"name": "HRRR", "latest": short_latest(hrrr_url, 48), "fields": hrrr_fields, "draw": draw_hrrr,
             "area": "conus", "hours": list(range(0, 49)), "maps": STORM_FULL, "points": True, "std": True,
             "note": "Goes out 48 hours, so there is no 5-day rain map."},
    "rrfs": {"name": "RRFS", "latest": short_latest(rrfs_url, RRFS_HOURS[-1], every=12), "fields": rrfs_fields,
             "draw": draw_rrfs, "area": "conus", "hours": RRFS_HOURS, "maps": STORM_FULL, "std": True,
             "note": "Goes out 84 hours, so there is no 5-day rain map."},
    "refs": {"name": "REFS chances", "latest": short_latest(refs_url, 60, every=12), "fields": refs_fields,
             "draw": draw_refs, "area": "conus", "hours": list(range(1, 61)),
             "maps": ["radar", "temp", "rain1", "storms40", "rotation", "heavy", "freeze", "pfrzra", "wind34", "fog"],
             "note": "Chances from NOAA's storm-model group. Its free files hold blended radar, rain and temperature "
                     "plus chances, not upper air; for the jet stream and storm ingredients pick RRFS or HRRR."},
    # Being retired by NOAA (see SUNSET): shown until NOAA stops making them.
    "href": {"name": "HREF", "latest": short_latest(href_url, 48, every=12), "fields": href_fields, "draw": draw_href,
             "area": "conus", "hours": list(range(1, 49)), "maps": ["radar", "temp", "rain1", "storms40", "rotation", "heavy"],
             "note": "NOAA is retiring the HREF for the REFS, so only its basic chance maps are drawn until it stops."},
    "nam": {"name": "NAM 3 km", "latest": short_latest(nam_url, 60, every=12), "fields": storm_model_fields(nam_url),
            "draw": draw_storm_model, "area": "conus", "hours": list(range(0, 61)),
            "maps": [m for m in STORM_MAPS if m != "qpf"],  # NAM rain comes in 3-hour pieces, not run totals
            "note": "NOAA is retiring the NAM for the RRFS, so only the basic storm maps are drawn until it stops. "
                    "For the full set pick RRFS or HRRR."},
    **{f"hrw{k}": {"name": name, "latest": short_latest(hiresw_url(k), 48, every=12), "fields": storm_model_fields(hiresw_url(k)),
                   "draw": draw_storm_model, "area": "conus", "hours": list(range(0, 49)), "maps": STORM_MAPS,
                   "note": "NOAA is retiring the HiResW models for the RRFS, so only the basic storm maps are drawn "
                           "until they stop. For the full set pick RRFS or HRRR."}
       for k, name in (("arw", "HRW ARW"), ("arw2", "HRW ARW2"), ("fv3", "HRW FV3"))},
}
# AtmosDays AI: a Weather+ model, so the website shows it only to Weather+ members. Its code is in
# the private atmosdays-ai repository, which the workflow checks out into ml/ for the AI jobs only.
# Every other map draws without it.
try:
    from ml import mix_grid  # noqa: E402
except ModuleNotFoundError as e:
    if e.name not in ("ml", "ml.mix_grid"):  # the AI code is here, but something it needs isn't
        raise
    mix_grid = None

if mix_grid:
    MODELS["atmosai"] = {"name": "AtmosDays AI", "latest": mix_grid.latest, "fields": mix_grid.fields, "draw": mix_grid.draw,
                         "area": "conus", "hours": mix_grid.RUN_HOURS, "maps": mix_grid.MAPS, "points": True,
                         "points_hours": mix_grid.HOURS,  # the spot numbers stay 6-hourly; hours 1-48 add hourly storm maps
                         "points_writer": mix_grid.points_bytes, "points_spec": mix_grid.GRID, "points_name": "mix",
                         "plan": "weatherplus", "credit": mix_grid.CREDIT, "note": mix_grid.NOTE,
                         # shown on the rain maps' hours past the storm detail (website and app read this from the list)
                         "outlook": {"after": mix_grid.DETAIL_THROUGH, "fields": ["rain6", "qpf"], "note": mix_grid.OUTLOOK_NOTE}}
for _spec in MODELS.values():
    _spec["maps"] = ordered(_spec["maps"])

# Interval totals are summed separately from run totals. Restrict the available
# periods to the native cadence so empty maps never appear in a picker.
def extend_maps(model, fields, note, step=None):
    spec = MODELS[model]
    spec.update(std=True, maps=ordered(spec["maps"] + fields), note=note)
    if step:
        spec["rain_step"] = step


UPPER = ["h200", "h300", "h500w", "h700w", "h850w", "t500", "t700", "h850", "z500a", "t850a"]
SURFACE = ["gust", "rh2", "temp", "tempw", "tempwp", "feels", "dew", "deww", "mslp"]
MOISTURE = ["sky", "pwat"]


def rain_keys(step, end):
    return ["qpf", *(k for k, n in RAIN_WINDOWS.items() if n <= end and n % step == 0)]


extend_maps("rap", UPPER + SURFACE + MOISTURE + ["ptype"] + rain_keys(1, 18),
            "Hourly RAP forecasts through 18 hours. The longest rain window is 12 hours.", 1)
extend_maps("woofnam", UPPER + SURFACE + MOISTURE + ["ptype"] + rain_keys(3, 84),
            "WOOF-NAM by Recast, CC BY 4.0. Resampled and colored by AtmosDays. Three-hour steps through 84 hours.", 3)
extend_maps("refs", UPPER[2:] + SURFACE[1:] + MOISTURE + rain_keys(1, 60),
            "NOAA ensemble means and probabilities. Radar uses the probability-matched mean. "
            "Upper-air maps start at 500 mb. Rain totals use hourly ensemble means through 60 hours.", 1)
extend_maps("gefs", UPPER + SURFACE[1:] + MOISTURE + rain_keys(6, 384),
            "NOAA ensemble means and chances from 31 runs. Cloud cover is a six-hour average. "
            "Dew point and feels-like values use mean conditions. Rain comes in six-hour steps.", 6)
extend_maps("aigefs", UPPER + ["tempw", "tempwp"] + rain_keys(6, 384),
            "NOAA AI ensemble means every six hours. Wind is the mean vector. No 2 m humidity, gusts, "
            "cloud cover, precipitation type or radar in these means.", 6)
extend_maps("nbm", ["rh2", "dew", "deww", "tempw", "feels", "pwat", "rain12", "rain24", "rain48", "rain120", "qpf"],
            "National Blend of Models. Surface forecasts and six-hour rain amounts. No pressure-level forecasts.", 6)
extend_maps("eps", UPPER + SURFACE + MOISTURE + rain_keys(3, 360),
            "Means of 50 ECMWF ensemble members. Freezing probability counts members below freezing. "
            "Wind barbs show the mean vector. Humidity and feels-like values use the mean conditions. "
            "No composite radar or single precipitation type. Short rain windows depend on the available start time.")
MODELS["eps"]["qpf_at"] = eps_tp
MODELS["icon"]["qpf_at"] = icon_tp
extend_maps("icon", UPPER + SURFACE + MOISTURE + rain_keys(3, 180),
            "DWD ICON, resampled and colored by AtmosDays. Maps every six hours through 180 hours.")
extend_maps("cfsv2", ["rh2", "tempw", "dew", "deww", "sky", "pwat"],
            "CFSv2 member 01 monthly averages. Humidity and dew point are estimated from monthly means. "
            "Barbs show the mean wind vector. No hourly rain or storm forecasts.")
AI_GUIDANCE = UPPER + ["upper", "h500", "h700", "pwat", "tempw", "tempwp", "deww", "mslp", "rh2"]
if mix_grid:
    extend_maps("atmosai", AI_GUIDANCE + ["rain3", "rain9", "rain12", "rain24", "rain48", "rain120"],
                mix_grid.NOTE)

# AtmosDays AI runs only when asked for by name (its own group in the workflow).
DEFAULT_MODELS = [k for k in MODELS if k != "atmosai"]
# Taken off the page by hand: dropped from the map list the next time any model uploads.
RETIRED = set()


def points_bytes(by_hour, hours):
    """Pack {hour: {field: array(ny, nx)}} as uint8 mph, laid out [cell][field][hour]."""
    ny, nx, nf, nh = POINTS["ny"], POINTS["nx"], len(POINTS["fields"]), len(hours)
    out = np.full((ny, nx, nf, nh), POINTS["missing"], dtype=np.uint8)
    for hi, h in enumerate(hours):
        p = by_hour.get(h)
        if not p:
            continue
        for fi, name in enumerate(POINTS["fields"]):
            v = p[name]
            q = np.clip(np.rint(np.nan_to_num(v, nan=-1)), -1, 254)
            out[:, :, fi, hi] = np.where(q < 0, POINTS["missing"], q).astype(np.uint8)
    return out.tobytes()


def map_list(maps, done, field_hours):
    """The maps that got pictures (in the model's order) and, for each map whose hours
    differ from the run's, the hours it has."""
    hours = sorted(done)
    fields = [m for m in maps if field_hours.get(m)]
    fhours = {m: sorted(field_hours[m]) for m in fields if sorted(field_hours[m]) != hours}
    return fields, fhours


def city_grid(model, f):
    """Lossless whole °F on the same Mercator pixels as the map. Zero means missing."""
    temp, dew = f.get("t2", f.get("temp")), f.get("d2")
    if model == "atmosai" and f.get("t") is not None:
        temp, dew = (mix_grid.to_pixels(f[k], area("conus")) for k in ("t", "td"))
    if temp is None:
        return None
    rgb = np.zeros(temp.shape + (3,), dtype=np.uint8)
    for channel, values in enumerate((temp, dew)):
        if values is not None:
            good = np.isfinite(values) & (values >= -120) & (values <= 134)
            rgb[..., channel][good] = (np.rint(values[good]) + 121).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="WEBP", lossless=True, method=2)
    return out.getvalue()


def backfill_numbers(model, entry):
    """Add numbers to the currently published frames without replacing the manifest."""
    if not entry or "temp" not in entry.get("fields", []):
        return
    spec, run = MODELS[model], entry["run"]

    def one(h):
        key = f"{model}/{run}/numbers/{h:03d}.webp"
        if exists(f"{site()}/weather/models/img/{key}"):
            return
        data = city_grid(model, spec["fields"](run, h))
        if data:
            send("PUT", f"/weather/models/upload/{key}", data, "image/webp")
            print(f"{model} {run} +{h}h numbers", flush=True)

    hours = entry.get("fieldHours", {}).get("temp") or entry["hours"]
    with cf.ThreadPoolExecutor(max_workers=spec.get("workers", 4)) as pool:
        list(pool.map(one, hours))


def interval_rain(step, amounts, windows, save, field_hours):
    """Sum only consecutive native steps. A missing step breaks run totals,
    but later complete rolling windows can still be published."""
    longest = max((RAIN_WINDOWS[k] for k in windows if k != "qpf"), default=0)
    for h in sorted(amounts):
        total = None
        pics = {}
        for n in range(step, (h if "qpf" in windows else min(h, longest)) + 1, step):
            part = amounts.get(h - n + step)
            if part is None:
                break
            total = part.copy() if total is None else total + part
            for key in windows:
                if (key == "qpf" and n == h) or RAIN_WINDOWS.get(key) == n:
                    pics[key] = total.copy()
        if pics:
            save(h, pics)
            if field_hours is not None:
                for key in pics:
                    field_hours.setdefault(key, []).append(h)


def check_frame(data, size):
    """Validate private frames on the renderer, without exposing them as test artifacts."""
    with Image.open(io.BytesIO(data)) as frame:
        if frame.format != "WEBP" or frame.size != size:
            raise ValueError("Unexpected map format or dimensions")
        frame.load()


def guidance_mean(gfs, aifs):
    """Same run and lead, on the same grid. Never pass off one source as a blend."""
    keys = gfs.keys() & aifs.keys()
    return {k: (gfs[k] + aifs[k]) * 0.5 for k in keys}


def atmosai_guidance(run, h, ar):
    """Map-only GFS/AIFS guidance. Keep it out of the trained point forecasts."""
    pa = mix_grid.grid_area()
    levels = (250, *LEVELS)
    keys = {f"{var}{p}" for p in levels for var in ("z", "u", "v")}
    keys.update(("t500", "t700", "t850", "u10", "v10"))
    want = {k: test for k, test in standard_want(h, guidance=True).items()
            if k in keys or k in ("pwat", "sp", "rh700")}
    url = gfs_url(run, h)
    spans = idx_spans(get(url + ".idx").decode(), want)
    gfs = {k: decode(data).sample(pa) for k, data in ranges_get(url, spans).items()}

    # TCW includes condensate. Integrate AIFS vapor alone before averaging
    # with GFS precipitable water, including the thin layer below 1000 mb.
    qkeys = {f"q{p}" for p in AI_LEVELS["q"]}
    request = {pair: k for pair, k in AIFS_WANT.items() if k in keys or k in qkeys}
    request["sp", None] = "sp"
    ai = ec_grids(run, h, "aifs-single", request, ar=pa)
    if qkeys <= ai.keys() and "sp" in ai:
        ps = ai["sp"] / 100
        ai["pwat"] = pwat_from_q(ai, ps) + np.maximum(ps - 1000, 0) * ai["q1000"] * 100 / 9.80665
    if "q700" in ai and "t700" in ai:
        ai["rh700"] = np.clip(rh_from_q(ai["q700"], ai["t700"], 700), 0, 100)
    return guidance_fields(gfs, ai, ar)


def guidance_fields(gfs, ai, ar):
    """Mask a pressure surface wherever it is underground in either model."""
    mean = guidance_mean(gfs, ai)
    mean.pop("sp", None)
    g = {k: mix_grid.to_pixels(v, ar) for k, v in mean.items()}
    if "sp" in gfs and "sp" in ai:
        above = mix_grid.to_pixels(np.minimum(gfs["sp"], ai["sp"]), ar) / 100
    else:
        # Keep the surface direction and column water even if terrain is unavailable.
        return standard_units({k: v for k, v in g.items() if k in ("u10", "v10", "pwat")})
    for p in (250, *LEVELS):
        for var in ("z", "u", "v", "t", "rh"):
            key = f"{var}{p}"
            if key in g:
                g[key] = np.where(above >= p, g[key], np.nan)
    out = standard_units(g)
    if {"u250", "v250", "z250"} <= g.keys():
        out["b250"] = (g["u250"] * KT, g["v250"] * KT)
        out["z250"] = g["z250"] / 10
    if "rh700" in g:
        out["rh700"] = g["rh700"]
    if "b500" in out:
        out["av500"] = (kinematics(g["u500"], g["v500"], ar)[1] + coriolis(ar)) * 1e5
    return out


def directed_wind(vector, mph):
    """Preserve trained speed. Where the mean direction cancels, leave the barb out."""
    u, v = vector
    speed = np.hypot(u, v)
    scale = np.divide(mph / 1.15078, speed, out=np.full_like(speed, np.nan),
                      where=(speed >= 0.1) & (mph >= 0))
    scale = np.where(mph == 0, 0, scale)
    return u * scale, v * scale


def atmosai_map_fields(run, h, ar, f, pics):
    if h not in mix_grid.HOURS:
        return {}
    out = {}
    if "temp" in pics:
        out["t2"] = mix_grid.to_pixels(f["t"], ar)
    if "dew" in pics:
        out["d2"] = mix_grid.to_pixels(f["td"], ar)
    if "t2" in out and "d2" in out:
        out["rh2"] = rh_from((out["t2"] - 32) / 1.8 + 273.15, (out["d2"] - 32) / 1.8 + 273.15)
    try:
        guidance = atmosai_guidance(run, h, ar)
    except Exception as e:  # the original trained forecast still works if either feed is late
        print(f"  atmosai {run} +{h}h: no GFS/AIFS guidance ({e!r})", flush=True)
        return out
    vector = guidance.pop("b10", None)
    out.update(guidance)
    if vector is not None and "wind" in pics:
        out["b10"] = directed_wind(vector, mix_grid.to_pixels(f["ws"], ar))
        if f.get("mslp") is not None and "mslp" in mix_grid.shown_maps():
            out["msl"] = mix_grid.to_pixels(f["mslp"], ar)
    return out


class SharpRun:
    """Collects the sharp pictures of one storm-model run while its hours are drawn. A sharp
    picture that fails is left out: the website and app keep showing the standard one."""

    def __init__(self, spec, run):
        self.spec, self.run = spec, run
        self.pics, self.totals, self.pressure = {}, {}, {}
        self.lock = threading.Lock()

    def hour(self, h):
        try:
            with sharp_size():
                f = self.spec["fields"](self.run, h)
                pics = draw_sharp(f)
                ar = area("conus")
            with self.lock:
                self.pics.update({(k, h): v for k, v in pics.items() if v})
                if f.get("qpf") is not None or h == 0:
                    self.totals[h] = (f["qpf"] if h else np.zeros((ar.height, ar.width))).astype(np.float32)
                if f.get("msl") is not None:
                    self.pressure[h] = f["msl"].astype(np.float32)
        except Exception as e:  # noqa: BLE001
            print(f"  +{h}h sharp maps skipped: {e!r}", flush=True)

    def rain(self, job):
        k, h = job
        before = self.totals.get(h - RAIN_WINDOWS[k])
        if before is None:
            return
        with sharp_size():
            ar = area("conus")
            amount = np.clip(self.totals[h] - before, 0, None)
            pic = rain_pic(ar, amount, "precip", self.pressure.get(h), 16) if k == "precip" else picture(ar, colorize(amount, k))
        with self.lock:
            self.pics[k, h] = pic

    def finish(self, model, out_dir, upload, shown):
        """Draws the rain windows, packs and uploads. Returns the manifest's "hd" entry."""
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.rain, [(k, h) for k in SHARP_RAIN for h in sorted(self.totals)]))
        pics = {(k, h): v for (k, h), v in self.pics.items() if h in shown.get(k, ())}
        if not pics:
            return None
        files, frames = pack_sharp(pics)
        keys = [f"{model}/{self.run}/hd/{i:03d}.bin" for i in range(len(files))]
        for key, data in zip(keys, files):
            if out_dir:
                p = os.path.join(out_dir, key)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as fh:
                    fh.write(data)
            if upload:
                send("PUT", f"/weather/models/upload/{key}", data, "application/octet-stream")
        with sharp_size():
            ar = area("conus")
        print(f"{model}: {len(pics)} sharp maps in {len(files)} files ({sum(map(len, files)) / 1e6:.0f} MB)", flush=True)
        return {"size": [ar.width, ar.height], "files": keys, "frames": frames}


def render_model(model, run, hours, out_dir, upload, points=None, field_hours=None, radar_grids=None, storms=None, sharp=None):
    """Draws and uploads every hour. field_hours collects, per map, the hours that have a
    picture: a map with nothing to show for an hour (rain totals at hour 0, a field a
    file lacks) gets no picture, so the website and app skip that hour instead of
    showing a blank map."""
    spec = MODELS[model]
    lock = threading.Lock()
    std = spec.get("std", False)
    ar = area(spec["area"])
    start = dt.datetime.strptime(run, "%Y%m%d%H")
    # Run totals (and pressure, for the 6-hour map's lines) by hour, for the rain totals
    # over 3 hours to 5 days that are drawn once every hour is in.
    totals, pressure, hourly = {}, {}, {}
    step = spec.get("rain_step")
    windows = [k for k in RAIN_WINDOWS if std and k in spec["maps"]]
    if step and "qpf" in spec["maps"]:
        windows.append("qpf")

    def save(h, pics):
        for field, data in pics.items():
            if model == "atmosai" and field in spec["maps"]:
                check_frame(data, (ar.width, ar.height))
            key = f"{model}/{run}/{field}/{h:03d}.webp"
            if out_dir:
                p = os.path.join(out_dir, key)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as fh:
                    fh.write(data)
            if upload:
                send("PUT", f"/weather/models/upload/{key}", data, "image/webp")

    def one(h):
        # Keeps this hour's downloaded fields so the sharp maps don't fetch them again.
        _sharp.kept = {} if sharp else None
        try:
            draw_hour(h)
            if sharp:
                sharp.hour(h)
        finally:
            _sharp.kept = None
        return h

    def draw_hour(h):
        f = spec["fields"](run, h)
        if points is not None and f.get("pts") is not None:
            points[h] = f["pts"]
        pics = {k: v for k, v in spec["draw"](f, h).items() if k in spec["maps"] and v}
        if std:
            if model == "atmosai":
                f.update(atmosai_map_fields(run, h, ar, f, pics))
                if "rain1" in pics and f.get("storm") is not None:
                    with lock:
                        hourly[h] = f["storm"]["rate"]
                if "qpf" in pics:
                    f["qpf"] = mix_grid.detailed(f.get("total_px"), f.get("total"), ar)
            want = set(spec["maps"]) - set(pics) - set(RAIN_WINDOWS)
            if model == "atmosai":
                # Do not redraw a surface layer that failed its held-back test.
                want.intersection_update(AI_GUIDANCE)
            pics.update({k: v for k, v in std_maps(ar, f, start + dt.timedelta(hours=h), want,
                                                     spec["area"] == "conus").items() if v})
            if windows:
                with lock:
                    if step:
                        if f.get("step_inches") is not None:
                            totals[h] = f["step_inches"].astype(np.float32)
                    elif f.get("qpf") is not None or h == 0:
                        totals[h] = (f["qpf"] if h else np.zeros((ar.height, ar.width))).astype(np.float32)
                    if f.get("msl") is not None and "precip" in windows:
                        pressure[h] = f["msl"].astype(np.float32)
        if field_hours is not None:
            with lock:
                for k in pics:
                    field_hours.setdefault(k, []).append(h)
        # The numeric grid uses the same access rules and retention as its map.
        # Add after collecting the picker fields so it never appears as a layer.
        if "temp" in pics:
            numbers = city_grid(model, f)
            if numbers:
                pics["numbers"] = numbers
        save(h, pics)
        if storms is not None and "rain1" in pics and f.get("storm") is not None:
            try:
                from ml.storm_verification import frame
                snapshot = frame(f, pics, ar)
                with lock:
                    storms[str(h)] = snapshot
            except Exception as exc:
                print(f"::warning::Storm verification sample +{h} unavailable ({type(exc).__name__})")
        # Same protected path and retention as radar. Keep the data layer
        # out of the map picker and advertise only successful frame uploads.
        if "radar" in pics and f.get("native_radar") and radar_grids is not None:
            projection, data = f["native_radar"]
            key = f"{model}/{run}/radargrid/{h:03d}.webp"
            try:
                if out_dir:
                    p = os.path.join(out_dir, key)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p, "wb") as fh:
                        fh.write(data)
                if upload:
                    send("PUT", f"/weather/models/upload/{key}", data, "image/webp")
                with lock:
                    radar_grids[h] = projection
            except Exception as e:  # noqa: BLE001
                print(f"  {key}: using radar overview ({e!r})", flush=True)

    done = []
    # ECMWF precipitation needs the hour before, so its hours go in order per worker.
    # GEFS adds up 24-hour rain from the hours before, so it draws one hour at a time
    # (each hour downloads its 31 members side by side).
    with cf.ThreadPoolExecutor(max_workers=spec.get("workers", 4)) as pool:
        for h in pool.map(one, hours):
            done.append(h)
            print(f"  {model} {run} +{h}h", flush=True)
    if step:
        def save_amounts(h, amounts):
            save(h, {k: rain_pic(ar, v, k, pressure.get(h) if k == "precip" else None)
                     for k, v in amounts.items()})
        interval_rain(step, totals, windows, save_amounts, field_hours)
    elif windows:
        if hourly:
            # Short windows use only the hours actually drawn by the storm model.
            def save_short(h, amounts):
                save(h, {k: picture(ar, colorize(v, k)) for k, v in amounts.items()})
            interval_rain(1, hourly, ["rain3", "rain9"], save_short, field_hours)
            windows = [k for k in windows if k not in ("rain3", "rain9")]
        rain_windows(spec, run, done, windows, totals, pressure, field_hours, lock, save)
    return done


def rain_windows(spec, run, done, windows, totals, pressure, field_hours, lock, save):
    """Rain and melted snow over 3, 6, 9, 12, 24, 48 and 120 hours ending at each drawn hour:
    the run total at the hour minus the run total N hours before. A start hour the run
    didn't draw (3 hours before a 6-hourly GFS map) is read with the model's "qpf_at"
    when it has one; a window the model can't fill (it starts before hour 0, or the model
    has no file then) gets no picture for that hour."""
    ar = area(spec["area"])
    extra = {}

    def total_at(h):
        if h in totals:
            return totals[h]
        if h == 0:
            return np.zeros((ar.height, ar.width), np.float32)  # nothing has fallen when the run starts
        if h not in extra:
            try:
                extra[h] = spec["qpf_at"](run, h) if spec.get("qpf_at") else None
            except Exception as e:  # noqa: BLE001  that window is just left out
                print(f"  rain total at +{h}h not available: {e!r}", flush=True)
                extra[h] = None
        return extra[h]

    def one(h):
        now = totals.get(h)
        if now is None:
            return
        pics = {}
        for k in windows:
            n = RAIN_WINDOWS[k]
            if k in (field_hours or {}) and h in field_hours[k]:
                continue  # the model's own map (GFS's 6-hour "precip")
            if h - n < 0:
                continue
            before = total_at(h - n)
            if before is None:
                continue
            amount = np.clip(now - before, 0, None)
            if k == "precip":
                pics[k] = rain_pic(ar, amount, "precip", pressure.get(h), 16 if spec["area"] == "conus" else 8)
            else:
                pics[k] = picture(ar, colorize(amount, k))
        pics = {k: v for k, v in pics.items() if v}
        if field_hours is not None:
            with lock:
                for k in pics:
                    field_hours.setdefault(k, []).append(h)
        save(h, pics)

    # The extra start hours are read first, then the maps are drawn side by side.
    need = sorted({h - RAIN_WINDOWS[k] for h in done for k in windows if h - RAIN_WINDOWS[k] > 0} - set(totals))
    with cf.ThreadPoolExecutor(max_workers=spec.get("workers", 4)) as pool:
        list(pool.map(total_at, need))
        list(pool.map(one, sorted(done)))
    print(f"  rain totals over {', '.join(str(RAIN_WINDOWS[k]) for k in windows)} hours drawn", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="also save pictures into this folder")
    ap.add_argument("--upload", action="store_true", help="upload to the website")
    ap.add_argument("--hours", help="comma list for a quick test, e.g. 0,6,12")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--force", action="store_true", help="draw even if this run is already up")
    ap.add_argument("--numbers-only", action="store_true", help="add city values to current maps")
    ap.add_argument("--no-soundings", action="store_true", help="skip the click-anywhere sounding grids")
    a = ap.parse_args()
    if mix_grid is None and "atmosai" in a.models.split(","):
        ap.error("AtmosDays AI needs the private atmosdays-ai repository checked out into ml/")
    if a.upload:
        # A preview directory or digest by itself can never enable public predictions.
        os.environ.pop("AI_3D_GRID", None)
        if os.getenv("AI_3D_RELEASE") != "on":
            os.environ.pop("AI_3D_PACKAGE", None)
    if a.upload and len(os.environ.get("MODELS_UPLOAD_KEY", "")) < 24:
        print("MODELS_UPLOAD_KEY is not set; nothing to do.")
        return 0
    pick = [int(x) for x in a.hours.split(",")] if a.hours else None
    now = dt.datetime.now(dt.timezone.utc)
    current = current_manifest() if a.upload else {"models": {}}
    manifest = {"updated": now.isoformat(timespec="seconds"), "bbox": list(BBOX), "legends": LEGENDS,
                "names": FIELD_NAMES, "fieldLegend": FIELD_LEGEND, "fieldGroups": FIELD_GROUPS,
                "credit": "NOAA NCEP GFS, AIGFS, AIGEFS, GEFS, NBM, HRRR, RAP, RRFS, REFS, HREF, NAM, CFSv2 and HiResW; ECMWF IFS, ENS and AIFS open data and WOOF-NAM by Recast (CC BY 4.0); DWD ICON. Resampled and colored by AtmosDays.",
                "models": dict(current.get("models") or {})}
    order = {k: i for i, k in enumerate(MODELS)}
    failed = []
    for model in a.models.split(","):
        spec = MODELS[model]
        try:
            if a.numbers_only:
                backfill_numbers(model, manifest["models"].get(model))
                continue
            run = spec["latest"](now)
            if not run:
                print(f"{model}: no complete run found")
                last = (manifest["models"].get(model) or {}).get("run")
                if model in SUNSET and last and now - dt.datetime.strptime(last, "%Y%m%d%H").replace(
                        tzinfo=dt.timezone.utc) > dt.timedelta(days=SUNSET_DAYS):
                    # NOAA has stopped this model: take it off the page.
                    print(f"{model}: no new run since {last}; taking it off the page")
                    manifest["models"].pop(model, None)
                    if a.upload:
                        retire(model, manifest)
                continue
            old = manifest["models"].get(model) or {}
            if (old.get("run") or "") > run or (old.get("run") == run and not a.force):
                print(f"{model}: run {run} is already up")
                continue
            # Wait until after the duplicate-run check, and use the actual selected cycle.
            if model == "atmosai" and os.getenv("AI_3D_PACKAGE"):
                from ml.phase3d_grid import prepare_run
                prepare_run(run)
            print(f"{model}: drawing run {run}", flush=True)
            t0 = time.time()
            available = spec["hours"](run) if callable(spec["hours"]) else spec["hours"]
            hours = [h for h in available if h in pick] if pick else available
            if pick and model == "cfsv2":
                hours = available[:2]
            points = {} if spec.get("points") else None
            field_hours = {}
            radar_grids = {}
            storms = {} if model == "atmosai" and run[-2:] in ("00", "12") else None
            sharp = SharpRun(spec, run) if model in SHARP_MODELS else None
            done = render_model(model, run, hours, a.out, a.upload, points, field_hours, radar_grids, storms, sharp)
            hd = None
            if sharp:
                try:
                    hd = sharp.finish(model, a.out, a.upload, field_hours)
                except Exception as e:  # noqa: BLE001  the standard maps still go up without them
                    print(f"{model}: sharp maps not saved: {e!r}", flush=True)
            print(f"{model}: {len(done)} hours in {time.time() - t0:.0f}s", flush=True)
            point_info = None
            if points:
                ph = spec.get("points_hours", spec["hours"])
                data = spec["points_writer"](points, ph) if spec.get("points_writer") else points_bytes(points, ph)
                key = f"{model}/{run}/{spec.get('points_name', 'wind')}/points.bin"
                if a.out:
                    p = os.path.join(a.out, key)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p, "wb") as fh:
                        fh.write(data)
                try:
                    if a.upload:
                        send("PUT", f"/weather/models/upload/{key}", data, "application/octet-stream")
                    point_info = {**spec.get("points_spec", POINTS), "key": key, "hours": ph}
                    print(f"{model}: numbers at every spot for {len(points)} hours ({len(data) / 1e6:.1f} MB)", flush=True)
                except Exception as e:  # noqa: BLE001  the maps still go up without it
                    print(f"{model}: wind at height not saved: {e!r}", flush=True)
            snd = None
            if model in SND and not a.no_soundings:
                try:
                    t0 = time.time()
                    snd = render_soundings(model, run, a.out, a.upload, pick)
                    print(f"{model}: soundings took {time.time() - t0:.0f}s", flush=True)
                except Exception as e:  # noqa: BLE001  the maps still go up without them
                    print(f"{model}: soundings not saved: {e!r}", flush=True)
        except Exception as e:  # noqa: BLE001  one model failing shouldn't stop the others
            print(f"{model}: FAILED: {e!r}", flush=True)
            failed.append(model)
            continue
        extension = None
        if model == "atmosai" and point_info and not pick and os.getenv("AI_3D_GRID"):
            try:
                from ml.phase3d_grid import publish_extension
                def save_extended(h, pics):
                    for field, image in pics.items():
                        ar = area("conus")
                        check_frame(image,(ar.width, ar.height))
                        key = f"atmosai/{run}/{field}/{h:03d}.webp"
                        if a.out:
                            path = os.path.join(a.out,key)
                            os.makedirs(os.path.dirname(path),exist_ok=True)
                            with open(path,"wb") as dest:
                                dest.write(image)
                        if a.upload:
                            send("PUT",f"/weather/models/upload/{key}",image,"image/webp")
                extension = publish_extension(run,a.out,a.upload,save_extended,field_hours)
                if extension:
                    done.extend(extension[0]["hours"])
            except Exception as exc:
                print(f"::warning::Retaining weekly coverage ({type(exc).__name__})")
        past = past_runs(old, run, spec.get("keep", KEEP_RUNS))
        ar = AREAS[spec["area"]][0]
        fields, fhours = map_list(spec["maps"], done, field_hours)
        if model == "atmosai":
            count = sum(len(field_hours[k]) for k in fields)
            print(f"atmosai: decoded {count} frames across {len(fields)} layers", flush=True)
        missing = [m for m in spec["maps"] if m not in fields]
        if missing:
            print(f"{model}: no pictures for {', '.join(missing)} (left off the list)", flush=True)
        manifest["models"][model] = {"name": spec["name"], "run": run, "hours": sorted(done), "fields": fields,
                                     "fieldHours": fhours, "note": spec.get("note", ""),
                                     "bbox": list(ar), "ext": "webp", "past": past, "keep": [p["run"] for p in past]}
        if extension:
            manifest["models"][model]["extended"] = extension[0]
        if hd:
            manifest["models"][model]["hd"] = hd
        if radar_grids:
            grid = radar_grids[min(radar_grids)]
            manifest["models"][model]["radarGrid"] = {
                "version": 1, "projection": grid, "ramps": {k: ramp for k, (_, ramp) in AI_RADAR.items()},
                "hours": sorted(h for h, g in radar_grids.items() if g == grid)}
        if point_info:
            manifest["models"][model]["points"] = point_info
        for k in ("plan", "credit", "outlook"):
            if spec.get(k):
                manifest["models"][model][k] = spec[k]
        if snd:
            manifest["models"][model]["snd"] = snd
        for gone in RETIRED:
            manifest["models"].pop(gone, None)
        manifest["models"] = dict(sorted(manifest["models"].items(), key=lambda kv: order.get(kv[0], 99)))
        if model == "atmosai" and a.out and not a.upload and not pick and os.getenv("AI_3D_GRID"):
            from ml.issued import build_receipt
            if not point_info or not extension:
                raise ValueError("private grid did not reach the extended window")
            record = build_receipt(manifest["models"][model], data, points,
                                   dt.datetime.now(dt.timezone.utc), storms, extension)
            with open(os.path.join(a.out, "private-issue.json"), "x") as dest:
                json.dump(record, dest, allow_nan=False, separators=(",", ":"))
        # Publish after each model so a slow or failed model doesn't hold the others back.
        if a.upload:
            publish(model, manifest)
            if model == "atmosai":
                issued_at = dt.datetime.now(dt.timezone.utc)
                try:
                    from ml.issued import capture
                    capture(manifest["models"][model], data if point_info else None, points, issued_at, storms, extension)
                except Exception as exc:
                    # A verification outage must not undo a successful forecast publication.
                    print(f"::warning::Verification receipt failed for {run} ({type(exc).__name__})")
    if a.out:
        os.makedirs(a.out, exist_ok=True)  # nothing drawn (no new run) leaves no folder yet
        with open(os.path.join(a.out, "manifest.json"), "w") as f:
            json.dump(manifest, f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
