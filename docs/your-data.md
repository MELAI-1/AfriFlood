# Study your own area or your own data

AfriFlood works on any basin, not only the ten in the panel. Every route below
ends in the same place: a basin you can explore in the web app, train a model on
(`afriflood train`), and analyse with the library (`af.datasets.FloodCube`).

| You have | Route | Account needed |
|---|---|---|
| nothing but an area of interest | **A. Any area, public satellites** | Google Earth Engine (free for research) |
| your own rain, terrain and flood maps | **B. Import your files** | none |
| nothing yet, just curious | `afriflood demo` | none |

## A. Any area, from public satellites

```bash
pip install -e ".[ee]"
afriflood extract --basin my_river --bbox 13.2 9.0 13.8 9.5 --project <ee-project>
afriflood build   --basin my_river      # S1 (radar) and S2 (optical) flood labels + bias report
afriflood train   --basin my_river
afriflood serve
```

- `--bbox WEST SOUTH EAST NORTH` is in degrees.
- The default grid step is 0.01° (about 1.1 km). It allows up to 250 × 250 cells,
  so about 2.5° × 2.5°. For larger areas, use a coarser `--res`.
- Sources: CHIRPS daily rain, Copernicus DEM, HydroSHEDS, JRC surface water,
  ESA WorldCover, Sentinel-1 and Sentinel-2. Each source keeps its own licence;
  see [data-licences.md](data-licences.md).
- The extraction is resumable: run the same command again after an interruption.

## B. Import your own files

Put your grids in **one `.npz` file** (or a NetCDF `.nc` file, after
`pip install -e ".[geo]"`). To get a valid example to copy from:

```bash
afriflood import --example example.npz
```

| Variable | Shape | Required | Meaning |
|---|---|---|---|
| `lat`, `lon` | (H,), (W,) | yes | cell-centre coordinates of a regular grid; `lon` increasing |
| `time` | (T,) | yes | dates of `rain` (ISO strings or datetime64), daily |
| `rain` | (T, H, W) | yes | rainfall, mm/day; NaN = missing |
| `elevation` | (H, W) | yes | metres, no gaps |
| `flow_acc` | (H, W) | no | upstream area; computed from elevation (D8) if absent |
| `permanent_water`, `built_up` | (H, W) | no | fractions 0–1 |
| `dates_s1`, `water_s1` | (N,), (N, H, W) | yes | your reference flood maps: flooded fraction or 0/1 per date |
| `observed_s1` | (N, H, W) | recommended | 1 where the map really looked, 0 where it could not (clouds, gaps, no survey) |
| `dates_s2`, `water_s2`, `observed_s2` | as above | no | a second label source to compare with |

Then:

```bash
afriflood import --basin my_river --file my_data.npz --name "My river, 2018–2024"
afriflood train  --basin my_river
afriflood serve                         # your basin appears on the map, tagged "your data"
```

**The rule that matters:** a place that was not observed is *unknown*, not dry.
If your flood maps come from optical images, mark cloudy cells `observed = 0`.
If they come from a field survey, mark the areas the team did not visit
`observed = 0`. AfriFlood trains only on what was seen. That is why its forecasts
do not learn the clouds' blind spots as "no flood".

Flood maps can come from anywhere:
- a national agency's flood extents;
- drone or field surveys;
- your own SAR processing;
- gauge-based inundation maps.

Two label sources (s1, s2) let you measure how much one misses compared with the
other, the analysis done in [africa_label_bias.md](africa_label_bias.md).

## From Python

```python
from afriflood.datasets.byod import read_user_file, import_user_data, build_basin

raw = import_user_data(read_user_file("my_data.npz"), "my_river", "data/raw/user")
build_basin(raw, "data/processed", "my_river")
```

## Good to know

- **How much data.** At least two or three years. The model is tested on the
  last 20% of the period, so if that stretch has no flood, you get no skill score.
- **Grid size.** 8 × 8 to 400 × 400 cells for imports. Training takes about
  1 hour per basin on a laptop CPU at 120 × 140 cells × 11 years, and minutes on
  a GPU.
- **Labels from Earth Engine are screened.** An S1-only false-alarm check marks
  unreliable months as unobserved. Imported labels are trusted as they are.
- **What it is.** Forecasts are research hindcasts: they replay past dates from
  past rainfall. They are not official warnings.
