<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/afriflood-logo-dark.svg">
    <img alt="AfriFlood" src="assets/afriflood-logo.svg" width="520">
  </picture>
</p>

<p align="center">
  <b>Observation-aware, transferable flood forecasting for data-sparse African regions</b>
</p>

---

AfriFlood is a research and decision-support project to evaluate whether openly
available Earth-observation and geospatial data can support calibrated flood-risk
forecasts at 1-, 3-, and 7-day lead times in regions with sparse gauges. Cameroon
is the primary deep case study; continental Africa is an evaluation domain, not a
claim of demonstrated generalization.

> **Research prototype.** This repository does not contain trained weights,
> validated forecast maps, or a verified Cameroon event-label collection. The API
> returns forecasts only when a validated forecast artifact is explicitly
> configured. It is not an operational warning service and must not be used as
> the sole basis for evacuation, emergency response, or insurance decisions.

## Research question and contribution

Can a multimodal spatio-temporal model produce better calibrated 1-, 3-, and
7-day probabilistic flood forecasts than strong climatology, persistence, and
tabular baselines when evaluated on spatially and temporally held-out African
regions, including a low-data Cameroon case?

The proposed contribution is a **rigorous transfer-and-reliability evaluation
protocol** for Africa: event-aware labels and observation-availability masks;
spatial, temporal, country- and region-held-out evaluation; explicit low-data and
missing-input tests; and calibration / uncertainty reporting alongside skill.
Any model-specific novelty must be established against existing global flood
forecasting work, not assumed from combining modalities.

## Start here

- [Project brief and scientific questions](docs/project-brief.md)
- [Literature, novelty, and reading list](docs/literature.md)
- [Datasets, access, licensing, and label protocol](docs/datasets.md)
- [Experimental protocol](docs/experiments.md)
- [Repository map and file descriptions](docs/repository-guide.md)
- [API, dashboard wireframe, and deployment](docs/application.md)
- [30-day plan and paper plan](docs/roadmap-and-paper.md)
- [Risks and rejection analysis](docs/risks.md)
- [Responsible use and alert policy](docs/responsible-use.md)

## Quick start

Python 3.11 or newer is required. Install the package and development tools:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pre-commit install
pytest
ruff check .
```

Inspect the versioned source manifest without downloading any data:

```bash
python -m afriflood.data.manifest --manifest configs/data/sources.yaml
```

Run the API locally:

```bash
uvicorn afriflood.api.app:app --reload
```

The health endpoint is available at `http://127.0.0.1:8000/health`. Forecast
requests return HTTP 503 until a validated JSON forecast artifact is mounted and
`AFRIFLOOD_FORECAST_PATH` points to it; this is intentional, not a dummy forecast.
See [application setup](docs/application.md) for the artifact schema and Docker.

## Library at a glance

```python
import afriflood as af

cube  = af.datasets.make_synthetic_cube(n_days=730, size=48)        # AfriFlood-Synth
split = af.splits.make_split(cube, "lro", test_regions=["cameroon_like"])
model = af.models.AfriFloodNet()                                     # hazard head, gated modalities
train = af.datasets.FloodTileDataset(cube, split.train, split.train_pixels)
val   = af.datasets.FloodTileDataset(cube, split.val, split.train_pixels)
trainer = af.training.Trainer(model, af.training.TrainConfig(label_policy="observed"))
trainer.fit(train, val)
```

| Module | Contents |
|---|---|
| `afriflood.datasets` | `FloodCube` (inputs, latent truth, label-observation mask), `FloodTileDataset`, AfriFlood-Synth generator |
| `afriflood.splits` | temporal / leave-region-out / spatial-block splits with leakage checks |
| `afriflood.models` | `AfriFloodNet` (modality gating, monotone discrete-time hazard head), `masked_bce` |
| `afriflood.baselines` | climatology, persistence, logistic regression, gradient boosting |
| `afriflood.metrics` | PR-AUC, ROC-AUC, Brier/BSS, log loss, ECE, reliability curves, block bootstrap CIs |
| `afriflood.calibration` | temperature scaling, monotone-horizon enforcement |
| `afriflood.viz` | figure style and fixed method colours |

## Running experiments

```bash
afriflood-run configs/experiments/synth_main.yaml --quick   # ~12 min smoke test (CPU)
afriflood-run configs/experiments/synth_main.yaml           # full matrix
afriflood-run configs/experiments/synth_main.yaml seeds=[0] train.epochs=5
```

Each run writes `runs/<name>/<timestamp>/` with the resolved config, environment,
`metrics.csv` (one row per protocol x scenario x method x seed x horizon x target),
`results.md` tables with 95 % block-bootstrap CIs, and figures (`skill_by_lead`,
`reliability_*`). Every metric is reported against **observed** labels (what a real
study can measure) and, on AfriFlood-Synth only, the **oracle** latent truth.

> AfriFlood-Synth results validate the protocol and pipeline. They are not
> evidence of real-world forecast skill and must not be reported as such.

The logo is generated from `scripts/make_logo.py` (SVG with outlined text + PNG).

## Repository status

Implemented scaffolding includes typed request/response contracts, explicit
artifact-backed API behavior, a small probabilistic PyTorch model, temperature
scaling, deterministic manifest validation, a minimal dashboard, and focused
tests. Data ingestion, event-label adjudication, trained models, operational
forecast inputs, partner validation, and deployment credentials remain research
work and are not represented as complete.

## Reproducibility

Record source product/version, access timestamp, license/terms snapshot,
geospatial grid, processing code revision, split manifest, random seeds,
configuration, and model artifact hash for every run. DVC is provided to version
data pointers and outputs; configure a private or approved remote locally rather
than committing credentials or redistributing restricted source data. MLflow is
the default experiment tracker and can be disabled for offline runs.

## License

Code is provided under Apache-2.0. Dataset terms remain those of their respective
providers; they do not become Apache-2.0 by being used with this code. See
[dataset terms](docs/datasets.md).

