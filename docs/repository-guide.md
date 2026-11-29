# Repository guide

## Full repository tree

```text
.
├── .github/workflows/{ci.yml,docker.yml}
├── .gitignore
├── .pre-commit-config.yaml
├── LICENSE
├── Makefile
├── README.md
├── Dockerfile
├── compose.yaml
├── configs/
│   ├── default.yaml
│   └── data/sources.yaml
├── data/{raw,interim,processed}/.gitkeep
├── docs/
│   ├── application.md
│   ├── datasets.md
│   ├── experiments.md
│   ├── literature.md
│   ├── project-brief.md
│   ├── repository-guide.md
│   ├── risks.md
│   ├── roadmap-and-paper.md
│   └── responsible-use.md
├── dvc.yaml
├── pyproject.toml
├── src/afriflood/
│   ├── __init__.py
│   ├── api/{__init__.py,app.py,schemas.py,store.py}
│   ├── calibration.py
│   ├── dashboard/{__init__.py,index.html,app.js,styles.css}
│   ├── data/{__init__.py,manifest.py}
│   └── models/{__init__.py,multimodal.py}
└── tests/
    ├── test_api.py
    ├── test_calibration.py
    ├── test_manifest.py
    └── test_model.py
```

## File-by-file purpose

| File(s) | Responsibility |
|---|---|
| `README.md` | Scope, scientific question, status, quick start, and links to research docs. |
| `LICENSE` | Apache-2.0 for original repository code only. |
| `pyproject.toml` | Python package metadata, optional training/geospatial dependencies, pytest, Ruff, Black. |
| `.gitignore` | Excludes downloaded geodata, caches, local credentials, and model checkpoints. |
| `.pre-commit-config.yaml`, `Makefile` | Formatting/lint hooks and common local commands. |
| `Dockerfile`, `compose.yaml` | Non-root API container and local serving deployment; artifacts are mounted read-only. |
| `.github/workflows/ci.yml` | Python 3.11/3.12 lint and test matrix. |
| `.github/workflows/docker.yml` | Container build check. |
| `configs/default.yaml` | Hydra experiment settings and explicit placeholders for split choices. |
| `configs/data/sources.yaml` | Source, access, version, and license-status inventory; no dataset bytes. |
| `dvc.yaml` | Reproducible source-manifest validation stage. |
| `src/afriflood/calibration.py` | Temperature application and ECE metric utility. |
| `src/afriflood/models/multimodal.py` | Minimal multi-horizon pixel-logit CNN skeleton. |
| `src/afriflood/data/manifest.py` | Validate required source provenance fields and emit deterministic report. |
| `src/afriflood/api/schemas.py` | Pydantic forecast artifact contract and range checks. |
| `src/afriflood/api/store.py` | Load configured JSON; fail explicitly if missing or invalid. |
| `src/afriflood/api/app.py` | Health, forecast, horizon, and model-threshold endpoints. |
| `src/afriflood/dashboard/*` | Accessible static proof-of-concept view; no fabricated data or map tiles. |
| `tests/*` | Unit and API contract tests for current implemented skeleton. |
| `docs/project-brief.md` | One-page research brief. |
| `docs/literature.md` | Positioning, novelty checks, and initial papers. |
| `docs/datasets.md` | Acquisition, licensing, label, and Cameroon partner protocol. |
| `docs/experiments.md` | Targets, splits, baselines, ablations, metrics, and tracking. |
| `docs/application.md` | API contract, wireframe, and deployment notes. |
| `docs/roadmap-and-paper.md` | Thirty-day execution and paper outlines for venues. |
| `docs/risks.md` | Project risks and rejection reasons. |
| `docs/responsible-use.md` | Use limitations and safety/communication policy. |

## Initial code status

The current package is intentionally a small foundation rather than a false
claim of a complete trained system. It provides executable contracts and
validation points that the next implementation steps can build on. In
particular, `MultiHorizonRiskNet` is not a selected or validated final model,
the manifest checker does not download or approve data, and the dashboard does
not yet render a spatial map.

