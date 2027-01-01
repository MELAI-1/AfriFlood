<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/afriflood-logo-dark.svg">
    <img alt="AfriFlood" src="assets/afriflood-logo.svg" width="520">
  </picture>
</p>

<p align="center">
  <b>Observation-aware flood forecasting for data-sparse Africa — and a measurement of what satellites miss.</b>
</p>

<p align="center">
  <a href="https://github.com/MELAI-1/AfriFlood/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/MELAI-1/AfriFlood/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-2a78d6">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/code-Apache--2.0-1baf7a"></a>
  <a href="docs/preregistration.md"><img alt="Pre-registered" src="https://img.shields.io/badge/hypotheses-pre--registered-eda100"></a>
</p>

---

<p align="center">
  <img alt="Clouds come with floods: optical satellites are blocked by the storm that causes the flood; radar sees through" src="assets/figures/fig1_concept.png" width="760">
</p>

Where river gauges are sparse, satellite flood maps are the labels that flood
models learn from and are judged on. Optical sensors cannot see through cloud,
and **the clouds come with the rain that makes the flood**: optical flood labels
are *missing not at random*. AfriFlood measures this bias cell-day by cell-day
on real data, against cloud-independent Sentinel-1 radar. It also provides a
benchmark and a PyTorch library that keep three things apart:
- what flooded;
- what a sensor actually saw;
- which inputs were available.

## Key findings

Fourteen river floodplains, seven African flood regimes, 2015–2025
([full table](docs/africa_label_bias.md)).

<p align="center">
  <img alt="Share of Sentinel-2 acquisitions on which a cell is observed, after dry days vs heavy rain, for fourteen African basins" src="assets/figures/fig2_africa_label_bias.png" width="820">
</p>

- **Optical satellites lose sight of the ground when it rains, in every basin.**
  The median share of cells Sentinel-2 observes falls from **42%** after dry days
  to **17%** after ≥ 20 mm of rain. This measurement needs no flood reference.
- **Where radar is a trustworthy reference, optical imagery misses most
  post-storm floods.** In six basins radar passes a physical screen and
  radar and optical agree (65–95%). In these basins, Sentinel-2 never
  sees **71–91%** of the radar-detected flood cell-days that follow heavy rain.
  A naive "unobserved = dry" pipeline mislabels **50–73%** of flood-season flood
  windows.
<p align="center">
  <img alt="Animation of the 2024 flood season on the Bénoué: 7-day forecast probability (left) and what radar and optical satellites saw in the same days (right), with optical blind spots hatched" src="assets/figures/benoue-season.gif" width="820">
  <br><sub>2024 flood season on the Bénoué. Left: the 7-day forecast. Right: what radar
  (orange) and optical (green) satellites saw in the same days; hatched cells are
  where clouds hid the ground from the optical satellite.
  <a href="assets/figures/benoue-season.mp4">MP4</a></sub>
</p>

- **Radar is not automatically ground truth.** A standard backscatter threshold
  fails a physical false-alarm screen in 4 of 14 basins: three arid ones,
  where sand looks like water, and the coastal Pungwe–Buzi. In 4 more it is not
  corroborated by optical imagery.

Results of the pre-registered tests are reported as they came out, including
null and inverted ones:

| Pre-registered hypothesis | Verdict |
|---|---|
| H1: observation-aware training beats naive labels | not supported (2 of 3 seeds) |
| H1b: naive labels increase under-forecasting | **supported** (3 of 3 seeds) |
| H2: availability gating protects against rainfall outages | not supported |
| H3: optical-label training under-forecasts heavy-rain floods (real data) | not supported, **inverted** |

Details: [preregistration](docs/preregistration.md),
[H1/H2](docs/results_h1_h2.md), [H3](docs/results_h3.md).

## Install

```bash
git clone https://github.com/MELAI-1/AfriFlood && cd AfriFlood
python -m pip install -e ".[dev]"          # add ".[ee]" to extract real data
pytest                                      # 44 tests
```

## Quick start

```python
import afriflood as af

# AfriFlood-Synth: six climate archetypes, routed hydrology, rain-correlated clouds,
# and the latent truth, so every model is scored on observed AND true floods.
cube  = af.datasets.make_synthetic_cube(n_days=730, size=48)
split = af.splits.make_split(cube, "lro", test_regions=["cameroon_like"])
train = af.datasets.FloodTileDataset(cube, split.train, split.train_pixels)
val   = af.datasets.FloodTileDataset(cube, split.val, split.train_pixels)

model   = af.models.AfriFloodNet()     # gated modalities, river routing, hazard head
trainer = af.training.Trainer(model, af.training.TrainConfig(label_policy="observed"))
trainer.fit(train, val)                # unobserved windows are masked, not called dry
```

Real data, for any basin in the panel or any box you define:

```bash
python scripts/extract_ee.py --project <your-ee-project> --region logone   # Earth Engine → data/raw/ee/
python scripts/build_real_cube.py --region logone                          # FloodCube + S1 vs S2 report
```

## Use it as a tool: AfriFlood Explorer

A web app and REST API on top of the library. Pick a basin on the map, replay the
flood forecast for any day since 2015, and compare it with what the radar
(Sentinel-1) and the optical satellite (Sentinel-2) actually saw. You can also
see where clouds hid the ground.

<p align="center">
  <img src="assets/figures/explorer-tour.gif" width="860"
       alt="AfriFlood Explorer tour: the basin map of Africa, then the Bénoué stepping through the 2024 flood season with forecast and radar layers, then optical layers and cloud blind spots">
  <br><sub>A real session of the app (<a href="assets/figures/explorer-tour.mp4">MP4</a>).
  Every view has a shareable link: <code>#basin/date/horizon/layers</code>.</sub>
</p>

**Each basin's model is scored against simple reference forecasts.**
`afriflood train` and `afriflood evaluate` measure it on 2023–2025, on
radar-observed cells only, against climatology (how often each cell flooded in
that month in 2015–2022) and persistence (the last radar image). PR-AUC at 3 days:

| Basin | Model | Climatology | Persistence | Base rate |
|---|---|---|---|---|
| Bénoué | **0.86** | 0.78 | 0.67 | 0.026 |
| Ubangi | **0.91** | 0.88 | 0.80 | 0.010 |
| Lower Shire | **0.70** | 0.56 | 0.51 | 0.011 |

The model leads both references at 1, 3 and 7 days on PR-AUC and Brier skill,
with one exception: at 1 day on the Lower Shire, persistence has the better Brier
skill (0.41 against 0.38). The margin over climatology is small on the Ubangi,
whose floods follow the season closely.

That lead comes from giving the model each cell's history: its last image
in the past 30 days and its flood climatology, with the sample's own year left
out during training. An earlier version without these inputs lost to both
references everywhere (3-day PR-AUC 0.34, 0.46 and 0.21); `afriflood train
--no-history` reproduces it. The app shows the comparison for each basin and
lead time.

**It is the inputs, not the network.** `afriflood ablation --basin X` trains
logistic regression and gradient-boosted trees per cell on exactly the same
days, labels and inputs, with and without the history channels, and scores
them on the same cells (2023–2025 only). PR-AUC at 3 days:

| Basin | AfriFlood-Net | Gradient boosting + history | Logistic + history | Gradient boosting, no history |
|---|---|---|---|---|
| Bénoué | 0.86 | **0.87** | 0.86 | 0.57 |
| Ubangi | 0.91 | **0.94** | 0.92 | 0.67 |
| Lower Shire | 0.70 | **0.74** | 0.66 | 0.34 |

Across the nine basin and lead pairs, gradient boosting with history is
significantly better than the network in five and never significantly worse.
Every model without history is weak. What a flood model needs here is each
cell's history; the architecture adds nothing measurable on top of it. The
extended 2026 blind test below confirms this on unseen data: the two tie.

`afriflood audit --basin X` checks each model three ways:

- **No look-ahead.** The model is rerun on data cut off at the issue date, and
  its forecasts must not change. They don't, on all three basins (difference
  exactly 0); a test checks that a model peeking one day ahead is caught.
- **Is the lead real?** 95 % intervals come from a bootstrap over 30-day blocks.
  The lead over persistence and climatology holds except in three cases, where
  the interval includes zero:
  - Ubangi PR-AUC against climatology at 3 and 7 days;
  - Brier skill against persistence at 1 day on the Bénoué and the Lower Shire;
  - Brier skill against climatology at 1 day on the Lower Shire.
- **Are the probabilities right?** Ranking is good, but calibration varies by
  basin. The Bénoué model under-forecasts mid-range risks (30 % forecast, 45 %
  observed). The ensemble's min–max range is too narrow to cover these errors.
  Cells where the three members disagree do carry 20–50× the error, so the
  spread is informative but not yet a calibrated interval.

A recalibration fitted on the validation year (`afriflood calibrate`: an
isotonic map plus a block-bootstrap band) helped on the Ubangi (3-day Brier
skill 0.82 → 0.83). It did not carry over elsewhere. The Bénoué was
over-corrected, because its validation year was calmer than the 2024 floods.
On the Lower Shire, 1-day Brier skill fell from 0.38 to 0.30. One year is too
little to learn calibration, so the app serves uncalibrated probabilities and
the option stays experimental. Calibrating from several held-out years is the
next step.

These 2023–2025 scores have informed design choices, so they are no longer
blind. The three models were therefore frozen and scored once on 2026, a year
they had never seen. The fingerprints and rules
([docs/blind_test_2026.md](docs/blind_test_2026.md)) were published before any
2026 data were extracted. **On January–November 2026, the 3-day PR-AUC beats
both references in all three basins**, with 95 % intervals above 0:

| Basin | Model | Climatology | Persistence |
|---|---|---|---|
| Bénoué | **0.82** | 0.72 | 0.63 |
| Ubangi | **0.90** | 0.85 | 0.74 |
| Lower Shire | **0.75** | 0.54 | 0.61 |

Brier skill beats climatology everywhere. It is not significantly better than
persistence on the Bénoué and the Lower Shire. The ensemble range is still not
a calibrated interval. Full results:
[docs/results_blind_2026.md](docs/results_blind_2026.md).

**Extended to ten basins.** After these results we froze seven more networks,
and a gradient-boosting model in every basin, each manifest pushed before the
2026 data of its basins were extracted
([extension](docs/blind_test_2026_ext.md), [EMS basins](docs/basins_ems.md)).
The choice to extend followed a positive result, so these are frozen tests,
not pre-registered ones. 3-day PR-AUC on 2026:

| Basin | Radar tier | Network | Gradient boosting | Climatology | Persistence |
|---|---|---|---|---|---|
| Bénoué | corroborated | **0.82** | 0.83 | 0.72 | 0.63 |
| Ubangi | corroborated | **0.90** | 0.91 | 0.85 | 0.74 |
| Lower Shire | corroborated | **0.75** | 0.76 | 0.54 | 0.61 |
| Niger at Lokoja | corroborated | **0.66** | 0.61 | 0.58 | 0.42 |
| Oti River | corroborated | **0.56** | 0.57 | 0.48 | 0.34 |
| Lower Limpopo | corroborated | **0.80** | 0.78 | 0.46 | 0.67 |
| Logone | screened | **0.83** | 0.82 | 0.77 | 0.63 |
| Sudd | screened | **0.75** | 0.73 | 0.42 | 0.60 |
| Shabelle | screened | **0.78** | 0.77 | 0.70 | 0.48 |
| Okavango | screened | **0.38** | 0.34 | 0.21 | 0.27 |

- **The network beats both references in all ten basins**, at all three lead
  times (30 of 30 intervals above 0 for each reference).
- **Gradient boosting ties it.** We had predicted that gradient boosting would
  be no worse anywhere and better in some basins. At 3 days the difference is
  not significant in 9 of 10 basins (the network is better on the Lower
  Limpopo). Over all leads, gradient boosting is better in 2 of 30 basin–lead
  pairs and the network in 4.
- "Screened" basins score on a radar label that optical imagery confirms less
  often, so their numbers are less certain.

Full results: [extension](docs/results_blind_2026_ext.md),
[EMS basins](docs/results_blind_2026_ems.md).

**When not to trust a forecast** (post hoc, after the blind test): keeping the
80 % most confident cell-windows cuts their Brier score by 84 % on average.
The forecast's own probability is the best guide. Seed disagreement, image age
and input novelty, fused as in SHRUG-FM, add nothing
([details](docs/results_selective_2026.md)).

```bash
afriflood demo          # synthetic basin + small model + web app: http://127.0.0.1:8000
```

The demo needs no account and no download. Its basin is synthetic and placed in
open sea at 0°N 0°E, so it cannot be mistaken for a real place. For real basins,
everything goes through the same command:

```bash
afriflood doctor                                   # what is installed, found and ready
afriflood extract --basin benoue --project <ee-project>   # Earth Engine (pip install ".[ee]")
afriflood build   --basin benoue                   # S1 and S2 FloodCubes
afriflood train   --basin benoue                   # 3-seed AfriFlood-Net (about 1 h on a laptop CPU)
afriflood forecast --basin benoue --date 2024-08-15 --out forecast.json
afriflood serve                                    # web app + API, docs at /docs
```

| Endpoint | Returns |
|---|---|
| `GET /v1/basins` | basins, radar-reference tier, label-bias summary, model status |
| `GET /v1/basins/{id}/forecast?issued=YYYY-MM-DD` | 1/3/7-day flood probability grids with the ensemble interval |
| `GET /v1/basins/{id}/observations?issued=…` | what S1 and S2 saw in the following 7 days, and where S2 saw nothing |
| `GET /v1/basins/{id}/timeseries` | daily basin rain and the share of the basin each sensor saw |
| `GET /v1/forecast`, `/v1/alerts` | a validated `ForecastArtifact` file (`afriflood forecast --out`) |

**Your own area or your own data:** `afriflood extract --bbox W S E N` for any
area from public satellites, or `afriflood import --file my_data.npz` for your
own rain, terrain and flood maps. No account is needed for an import. See
[docs/your-data.md](docs/your-data.md).

Grids are compact (uint8, base64), and responses are gzipped and cacheable. A
basin is unpacked once into a memory-mapped cache, so the server runs ten
basins on a laptop. Basins whose radar labels are unreliable are flagged, and
`afriflood train` refuses them unless you pass `--force`. The app shows research
hindcasts, **not official warnings**.

## Synthetic benchmark

<p align="center">
  <img alt="PR-AUC at 3 days against true floods, three protocols" src="assets/figures/fig4_synthetic.png" width="760">
</p>

PR-AUC at 3 days against the latent truth, mean of 3 seeds:

| Method | temporal | spatial blocks | leave-region-out |
|---|---|---|---|
| Logistic regression | 0.486 | 0.492 | 0.406 |
| Gradient boosting | 0.408 | 0.362 | 0.352 |
| **AfriFlood-Net** | **0.535** | **0.500** | **0.439** |
| AfriFlood-Net, oracle labels (upper bound) | 0.539 | 0.541 | 0.444 |

On a held-out climate, AfriFlood-Net reaches 0.439 against an upper bound of
0.444. AfriFlood-Synth validates the protocol and the pipeline; it is **not**
evidence of real-world forecast skill.

## Basins

Fourteen river floodplains, each a 1.4° × 1.2° box at 0.01° (≈ 1 km), daily
2015–2025. Each carries CHIRPS rain, Sentinel-1 and Sentinel-2 flood labels with
their own observation masks, and a HydroSHEDS drainage graph.

| Regime | Basins |
|---|---|
| Sahelian | Inner Niger Delta (Mali) · Niger at Niamey (Niger) |
| Sudanian | Bénoué at Garoua (Cameroon) · Logone floodplain (Cameroon–Chad) · Oti River (Togo) |
| Guinean | Niger–Benue confluence at Lokoja (Nigeria) |
| Nilotic | Sudd wetland (South Sudan) |
| Equatorial | Ubangi at Impfondo (Congo) |
| East African | Lower Tana (Kenya) · Shabelle at Beledweyne (Somalia) |
| Southern African | Lower Shire (Malawi–Mozambique) · Okavango Delta (Botswana) · Pungwe–Buzi near Beira (Mozambique) · Lower Limpopo (Mozambique) |

The last four were added where Copernicus EMS had mapped a flood, with the rule
and boxes fixed before their data were extracted
([docs/basins_ems.md](docs/basins_ems.md)).

**Checked against independent flood maps.** Copernicus EMS delineated floods
in six of our boxes, from 0.5–10 m imagery (COSMO-SkyMed, RADARSAT-2, Pléiades
or Sentinel-1). `scripts/validate_ems.py` compares all 16 maps with our labels
from the nearest day within ±3 days
([docs/ems_validation.md](docs/ems_validation.md)).

- **Sentinel-1.** When our label says water, EMS mapped water there too
  (precision 100%). Against EMS "flood" alone precision is lower (17–100%),
  because EMS counts rivers already high before the event as pre-event water.
  Our label finds only 14–65% of the water EMS mapped: it under-counts shallow
  and vegetated flooding. On the Niger at Lokoja (COSMO-SkyMed, independent of
  our sensor) it finds 49–65%.
- **Sentinel-2.** Where it saw the ground, it is also precise (84–100%) and
  finds 47–94%. It saw none of the cells within three days of the Lokoja maps.
- **Not seen.** The Pungwe–Buzi maps (cyclone Idai, 2019) and the Shabelle map
  had no Sentinel-1 or Sentinel-2 view of ours within three days.

No EMS map covers the Bénoué or Ubangi boxes.

## What is inside

| Module | Contents |
|---|---|
| `afriflood.datasets` | `FloodCube` (latent flood / sensor observation / input availability), `FloodTileDataset`, AfriFlood-Synth, Earth Engine extraction, real-cube assembly (HAND, sensor-only false-alarm screening) |
| `afriflood.models` | `AfriFloodNet`: modality gating, river routing on the drainage graph, monotone discrete-time hazard head ([diagram and details](docs/architecture.md)) |
| `afriflood.baselines` | climatology, persistence, logistic regression, gradient boosting |
| `afriflood.splits` | temporal, leave-region-out and spatial-block splits with leakage gaps |
| `afriflood.metrics`, `.calibration` | PR-AUC, Brier/BSS, ECE, block bootstrap; temperature scaling |
| `afriflood.experiments` | config-driven runner, report merger, S1-vs-S2 label-bias analysis, H3 |
| `afriflood.service`, `.api`, `.cli` | basin store (memory-mapped serving cache), per-basin model training and inference, REST API, web app, `afriflood` command |
| `afriflood.excalidraw` | editable Excalidraw scenes (sketch diagrams; the paper figures are matplotlib/TikZ PDFs) |

## Reproduce

```bash
afriflood-run configs/experiments/synth_main.yaml            # synthetic benchmark (Slurm: cluster/narval/)
python scripts/build_real_cube.py --region benoue            # real cube + label-bias report
python scripts/run_h3.py                                     # pre-registered H3 (GPU recommended)
python scripts/make_figures.py                               # vector PDF paper figures from run outputs
```

Every run writes its resolved config, environment and per-seed metrics. The
hypotheses were registered in git before the runs that test them
([`docs/preregistration.md`](docs/preregistration.md)).

## Responsible use

This is research software. It provides **no operational forecasts**, has no
local validation yet, and must not be the basis for evacuation, emergency or
insurance decisions. See [responsible use](docs/responsible-use.md) and
[risks](docs/risks.md).

## Data and licences

Code: Apache-2.0. Derived data keep their providers' terms (CHIRPS, Copernicus
Sentinel and DEM, JRC Global Surface Water, ESA WorldCover, HydroSHEDS). See
[`docs/data-licences.md`](docs/data-licences.md) and [`NOTICE`](NOTICE).

## Citation

See [`CITATION.cff`](CITATION.cff).
