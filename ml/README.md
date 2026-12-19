# Place-learning forecast (machine learning)

The "AI-powered local forecast and supplementary weather model" for AtmosDays
Weather+. It doesn't forecast the weather from scratch. It learns how the GFS
forecast tends to miss (by time of year, time of day, days ahead, location and
terrain), then corrects temperature, dew point and wind. It's a supplement:
people should still check the National Weather Service forecast, the other
models and official warnings.

## Data (all free, all public)

| What | Where | Years |
|---|---|---|
| Old forecasts: GEFS reforecast, control run (same model family as today's GFS) | AWS `noaa-gefs-retrospective` | 2000-2019 |
| Old forecasts: GFS archive | AWS `noaa-gfs-bdp-pds` | 2021 to now |
| What really happened: hourly airport weather (ISD) | AWS `noaa-global-hourly-pds` | 2000-2024 |
| What really happened, newer: GHCN-hourly (replaced ISD in late 2025, updated daily) | AWS `noaa-ghcnh-pds` | 2025 to now |
| Station list | NOAA NCEI `isd-history.csv` | |

Every 5th day, 00Z run, 6 to 168 hours ahead every 6 hours, at about one long-record
US airport station per 1-degree box. Only public stations are used; customer
places never come here.

## Model

LightGBM gradient-boosted trees, one set each for temperature, dew point and wind.
They predict measured minus forecast; corrected = forecast + prediction.
Features: `src, lead, solar_hour, doy_sin, doy_cos, lat, lon, zs_m, t_f, td_f, ws_mph`.

Testing: whole years (2004, 2012, 2019, 2023) are held back and never trained on;
the report compares the raw GFS-family forecast with the corrected one on them,
by days ahead and season. The shipped model is then retrained on all years.

The trees are exported as plain arrays (`ml/local-v1.json`) that the website
walks itself (`contractor-app/worker/localml.js` in the AtmosDays repo), so
running it costs nothing. `train.py` checks the export matches LightGBM.

## Running

`.github/workflows/place-forecast-ml.yml`, daily. Training data lives as assets of
the `ml-data` release. The first runs collect the history (a few hours each,
picking up where the last stopped); after that each week's run rebuilds this
year's GFS chunk with the newest days and retrains, so it keeps learning.
Public repo, so the GitHub minutes are free; NOAA's AWS data is free.

Locally: `python -m ml.run build --data data --max-minutes 30`, then
`python -m ml.run train --data data --out model/local-v1.json`.

## Live scoreboard

Held-back years test the model on the past. The live scoreboard (`ml/live.py`,
last step of the daily run) tests it on forecasts saved before the weather
happens: each day it saves, at the same stations, the raw GFS forecast, the
AtmosDays AI-corrected GFS, and ECMWF's AI model (AIFS, open data, CC BY 4.0).
Once the stations have measured those hours it scores all three on the same
rows: average miss by days ahead, and next-day temperature week by week. Saved
forecasts are `live-YYYY-MM.npz` and measured hours `obs-YYYY.npz` in the
`ml-data` release; the scores go into the report as `live`.

ECMWF's open data only keeps its latest runs, so this also builds an AIFS
archive at the stations for later training (using AIFS as a model input).

The scoreboard carries a `credit` line ("Contains ECMWF AIFS data, © ECMWF,
CC BY 4.0"); anything that shows the AIFS numbers, or a forecast that learned
from them, must show it too.

Owner's rule: Gemini or any other Google AI product must not be used to build,
train or write these forecasts or models.

## What it doesn't do

It doesn't predict tornadoes, hail or hurricanes. It corrects temperature, dew
point and wind at a place; on stormy days the official warnings come first.

## AtmosDays AI computer radar

The `radar` layer shows hourly simulated composite reflectivity in dBZ for
forecast hours 1–48. It uses the same Weather+ access and rain-amount test as
`rain1`. Each snapshot comes from the instantaneous REFC field in the HRRR
file used for that hour's precipitation type. A missing field leaves that
frame out of the manifest. The six-hour outlook never supplies radar frames.

Where HRRR indicates liquid rain, we use the existing neighborhood rain
multiplier as a small intensity correction. The [NWS rain relationship](https://www.weather.gov/tae/research-zrpaper)
Z = 300 R^1.4 gives a relative change of 14 log10(multiplier) dBZ. This is a
heuristic for a column maximum. We taper the change between 40 and 50 dBZ,
preserve strong cores, and leave snow, ice and unclassified echoes alone.
Without an AI multiplier we show the original HRRR composite. This layer
has no independent reflectivity skill score.

## Stage 3 ensemble archive

`ml/ensarchive.py`, run by `.github/workflows/ai-ens-archive.yml` four times a day.
It saves, for every ensemble run, the average, spread and chances at the same 1,906
public places as the stage 2 history, so stage 3 can learn how far to trust a forecast.

| File | Feed | Runs kept | What's inside |
|---|---|---|---|
| `aifs-RUN.npz` | ECMWF AI ensemble (AIFS ENS) statistics | 00/06/12/18Z | Average and spread of temperature, 10 m and 100 m wind, pressure, 0-360 h; ECMWF's chances (24 h rain of 1-100 mm, freezing, wind 10/15 m/s, days 5-10 spells); upper-air grid (2 degrees, North America) |
| `ifsgust-RUN.npz` | ECMWF physics ensemble (IFS ENS) | 00/12Z | Chances of gusts of 10/15/25 m/s and of 24 h rain |
| `gefs-RUN.npz` | NOAA GEFS average and spread | 00/12Z | Temperature, dew point, wind, gusts, cloud, 6 h rain, pressure, CAPE, PWAT, 6-240 h |
| `aigefs-RUN.npz` | Experimental NOAA EAGLE, 31 members | 00/12Z | Average, spread, 10th/50th/90th percentile of temperature, wind, pressure, 6 h rain; member chances, 6-384 h |
| `aigefs_op-RUN.npz` | NOAA operational AIGEFS, archived separately | 00/12Z | 31 complete members for comparison, never substituted for EAGLE |
| `hgefs-RUN.npz` | NOAA hybrid ensemble, from NOAA's own server | 00/12Z, live only | Average and spread of temperature, wind, pressure, 6 h rain, 6-240 h |

Files sit in one release per month (`ens-YYYY-MM`). History: 00Z every third day (the
stage 2 days) from mid-2025; from 2026-12-11 every run. A run that's already saved is
skipped, so a missed day is picked up later. An old run the server doesn't have is saved
as a small `missing` file so it isn't asked for again.

Locally: `python -m ml.run ensarchive --data data --feeds gefs --runs 2026121000 --no-upload`.

ECMWF data is CC BY 4.0: anything that shows numbers built from it shows the credit line.

## Stage 3B: trust that follows each model's recent record

`ml/mix3b.py` combines two independently trained forecasts for temperature, dew point and wind.
The first contributes 60% and starts from corrected GFS, AIFS and NBM. The other contributes 40%
and starts from raw GFS, AIFS and NBM. Each learns a correction to its own average. Both use IFS,
HRRR, forecast weather, and local and national records of past errors, including the errors of
their own starting averages. Neither reads the map position or calendar date directly.
Each component caps dew point at temperature and floors wind at zero before blending.

The record is kept against NOAA's hourly surface analysis (URMA), because that exists at every spot of
the map and airport readings do not. `ml/record.py` keeps it on the 0.1 degree grid
(`.github/workflows/ai-record.yml`, daily, files in the `ai-record` release) and `ml/mix3b_grid.py`
runs the trees on the map inside the same whole-grid read the gust and cloud trees use.

The test (`.github/workflows/ai-mix3b-train.yml`, Thursdays) is forward in time: the newest ten months
in two-month windows, each forecast by trees that only saw runs started 8 days or more before the
window; one airport in five is never shown to any trees, and the GFS correction used in the test never
saw those airports or anything after the test began. The yardstick is the stage 1 recipe refitted the
same way on the same rows. A field replaces the stage 1 number on the maps only if every gate holds
(`gates` in `ml/mix3b.py`): at least 2% less miss at new places with the whole 90% range above zero,
no lead group measurably worse, the known airports not measurably worse, still ahead since NOAA's NBM
v5.0, ahead on the newest six weeks held out of all training, not measurably worse with any one model
or the record missing. The ranges of stage 3A are straightened again around the 3B number and must
pass their own checks on the 3B test's forecasts (`--b3` of `conftrain`). On those forecasts the check
"places the range trees never saw" is a small slice (one set of two-week blocks at one airport in
five, about 17 runs), where ranges that pass over the whole history can sit just outside 77-83%. So
there each lead group passes when it is inside 77-83%, or no further from 80% than today's ranges
are on the same rows plus half a point; the report prints both. The public report is
`mix3b-v1.native-report.json` in the `ml-data` release.

The two sets of trees and the held-out forecasts carry a shared build ID. The map requires matching
range calibration, passing field and gust checks, and a record no more than two days old with at
least five distinct runs in its window. The range comparison pairs finite forecasts by run, place
and lead. If the data needed for a cell are missing, it keeps stage 1. The spot file's `mix3b` byte
marks each field that actually changed (1 for temperature, 2 for dew point, 4 for wind).

`AI_3B=shadow` (default) on the map job works 3B out and logs how far it is from stage 1 without putting it on
the maps. `AI_3B=on` publishes eligible fields and `AI_3B=off` skips it. The map workflow reads it from the repository variable `AI_3B`
(Settings, Variables), so 3B can be switched back to stage 1 without a code change.

### Field selection on the map

The two 3B treesets still blend 60/40. After that step, `ml/mix3b_policy.py`
selects a number for each field, cell and hour. Stage 1 remains in the grid
cells containing its training airports. A missing station list leaves the map
on stage 1. Elsewhere, a stage 1 wind of 12 mph or more cannot be reduced.
The map workflow defaults to stage 1 dew point, including after weekly retraining.
Only setting the separate repository variable `AI_3B_DEWPOINT=on` permits
3B dew point, subject to the master switch and all existing gates. The private
rehearsal honors the same field switch. Training still evaluates all fields.
When 3B dew point is enabled, keep the moister of the two forecasts during the first day,
when history is incomplete, or when the candidate rises at least 5 degrees F
above the lowest candidate in the preceding 24 hours of this same run.
The final dew point stays at or below temperature. No verifying observations
enter these decisions. Keeping more strong winds can also increase false alarms.

Weekly checks still test the unmodified trees, then also test the selection.
They evaluate the ranges on the selected forecasts with the original calibration
where a field fell back. The spot flags identify only actual 3B values. Models
trained before this selection step omit the old gain claims from the card.

For a private rehearsal, dispatch `model-maps.yml` with `models=atmosai` and
`test_only=true`. This tests the on path and checks the staged spot bytes for
hours 12, 24 and 48. No Weather+ files are published or attached to the run.
After changing the switch, redraw only `atmosai` with `force=true` to replace
the current run immediately. The same procedure with `AI_3B=shadow` restores
stage 1 while retaining comparison logs.

## Phase 3D private verification

The ordinary AtmosDays AI publication goes first. The existing model workflow
can then check the 00 UTC run against its first published airport receipt.
Set only `AI_3D_PREVIEW_SHA256` to the digest of the approved bundle provisioned
privately at `verification/phase3d/<digest>.zip` in the model bucket. The
uploader-authenticated read verifies the package hash before extraction.
A test-only run checks the package and EAGLE availability without a write.
The renderer gets no upload credentials. Its maps and full grid stay on the
runner. The first private `verification/shadow/<run>` holds only fixed airport
probes and metadata. A missing EAGLE run leaves the public product unchanged.

The weekly report scores preview ranges and matched rain probabilities separately.
It excludes preview output from live tuning. Check `dayFromIssue` and actual
remaining hours alongside model lead times. A 240-hour model with a delayed
publication cannot supply 240 new hours. Keep the live hash and release switch
unset through private validation. A public release requires separate approval.

## Checking published ranges

After a successful AtmosDays AI publication, the map job reads the final spot
bytes at 192 fixed US airport cells. The website stores the first 00Z and 12Z
receipts in private model storage. No backfill can reproduce the original
publication time. An upload failure warns without changing the forecast.
The first recorded version wins even if the same cycle is later redrawn.
No customer locations are collected.

- Deploy the companion website change first. Keep the existing upload key,
  Weather+ lock, field selection and training jobs. No new secret or database
  migration. After a normal publication, check for a grid and eight probe
  cards via the authenticated verification interface. Do not print the
  responses in public Actions or add them to a release.
- The fixed panel in `verification_sites.json` uses 96 training airports and
  96 other METAR locations from the NOAA Aviation Weather Center station
  catalog. Recheck cell membership against each run's training file.
  An unavailable list yields "unknown". These are monitoring locations,
  not evidence that all regions or climates perform equally well.
- In Weather+ select AtmosDays AI, Chances, Temperature uncertainty. Width
  is the difference between the two printed endpoints before local tuning.
  The 0.1° grid uses nearest cells. No range means no data, never zero width.
  Inspect the actual leads offered by the manifest. This does not predict the
  direction of the miss or change the temperature.
- Every Tuesday the verification workflow checks the most recent complete
  Monday–Sunday issue week after allowing seven forecast days and one extra
  day for observations. It can also be run manually with the first date.
  On a fresh installation earlier weeks have no receipts. Empty samples fail
  visibly. Missing runs and cards, already-valid times, incomplete windows and
  missing observations stay separate. No fallback replaces a missing range.
- The workflow summary contains aggregate scores. The authenticated report
  includes station and group breakdowns. For replay with the existing model
  upload credentials, use `python -m ml.verify --week YYYY-MM-DD` locally.
  Omit `--publish` to avoid writes. Keep verification-report.json private.
  Re-scoring a published week refreshes the observation and report files,
  never the original forecast. Preserve the observation version before a
  formal comparison. Include the second winter in seasonal review.

Routine Iowa Environmental Mesonet airport reports are matched to the nearest
UTC hour within 30 minutes. Temperature and dew point use °F, wind uses mph.
Gusts use NOAA URMA analysis at the sample coordinates. Each interval is
inclusive. The 80% score is width plus ten times the distance outside the
interval. Lower is better. Coverage uses only paired observations with a
range. MAE uses all paired points. A tier with few cases is inconclusive.
Interpolated hours, local daytime highs, the following overnight lows, wind
maxima and the maximum of six-hour gusts are estimates. Their checks are
separate. The daily comparison uses complete hourly observations within
the displayed window. It does not measure extremes between readings.

### Comparing a future pattern model

Before scoring, assign every run of a weather event to the same event ID.
Save the shadow forecast in the grid receipt schema with its real issue
time. Use only forecasts produced without the verifying observations.
In a private directory prepare a JSON list like this, one entry per start.

```json
[{"week":"2027010400","run":"2027010412","event":"front-1","candidate":"shadow-2027010412.json"}]
```

Run `python -m ml.compare_issued design.json --metric range --field t`.
The tool rejects changed point values in a range test. It reports paired
interval scores, coverage by lead and the gain with a 90% interval from
5,000 resamples of whole events. Use `--metric point` for MAE and
`--group training` for the separate familiar-cell check. Never select a
winner by deleting difficult cases. Check exclusions and hold new decisions
when observations are sparse or events overlap.

Require 77–83% coverage at each lead and ordered confidence errors. Look for
a lower interval score with a positive lower gain bound. For point changes
require at least 2% lower MAE at unfamiliar cells, a positive lower bound
and all existing seven-day tests. Retain separate dew point checks. This
diagnostic cannot switch on a candidate or replace the release tests.

## Stage 3C regional patterns and dew point

Both replays are offline. The published temperature ranges and original dew
point remain in use. Nothing in the map, training or verification workflows
loads these candidates. Keep fitted trees and airport-level files private.

### Regional error model

Run `python -m ml.pattern_review REPLAY.npz DATA AIR` with the 91-start
March–November 2026 forward replay, the corresponding Stage 2 and GEFS files,
and the directory of monthly AIFS ensemble archives. The replay needs
`init_utc_hours`, `lead_hours`, `lat`, `lon`, `held_out`, `fields`,
`observed`, `stage1` and `blend`. The last three are arrays of start, lead,
airport and field in °F, °F and mph. Preserve the ordering of the 406 airports.
Both fits use the same temperature forecast and the same NBM gust input
because the replay does not contain the original point gust.

The candidate adds same-cycle jet speed, 500 hPa height and curvature,
850 hPa temperature gradients, pressure and moisture changes, and broad
geographic regions. The two-degree grid characterizes the surrounding
weather. It does not resolve terrain or individual storms. Moisture uses
GEFS precipitable water and forecast dew point. No 700 hPa humidity was
assumed. Weather regimes are diagnostics and may overlap.

Train through July 13. Calibrate July 22–August 24. Exclude every fifth
airport from both. Test five separated periods beginning September 2, with
four starts spaced three days apart per period and no overlapping valid
hours across periods. Resample whole periods 5,000 times. Require the 90%
interval for gain in the 80% interval score to be positive, each lead group
to cover 77–83%, and error to increase as confidence decreases. The score
improved 0.26% at withheld airports, with a 90% interval from −0.24% to
+0.76%. Coverage was 74.91%. The experimental ranges fail the release
criteria. These matched historical fits do not measure current service accuracy.

### Dew point

Run `python -m ml.dew_review HISTORY DATA` with the frozen 336-run
`history.npz` (the arrays from `mix3b.load_history`, plus `lats` and
`lons`, with `A` stored separately in `A.npy`) and the corresponding
GFS and reforecast training archive. The full refit needs substantial RAM.
Use the archive order and the same held-out airport split as above.

The model learns only from earlier starts with an eight-day gap. The
reference and direct 60/40 candidate share the same selected temperature
ceiling. Every start in each of the three 2025 windows in `dew_review.BLOCKS`
stays together. These periods were excluded from the new fits and outside
the documented dew point tests. They had appeared in prior training data.
They are not prospective forecasts. Three blocks give limited precision.

The 0.83% improvement failed the 2% requirement and the 90% lower bound
was negative. Error increased 6.16% during rapid drying and 2.09% without
IFS. Later-era checks cannot be established from these dates. No range
refit or rollout is warranted. Treat these test periods as used.
