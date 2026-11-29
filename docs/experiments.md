# Experimental protocol

## Prediction targets

Pre-register the prediction unit (grid cell or basin), issue time, and label
definition with domain partners. For each issue time, predict event occurrence
within 1, 3, and 7 days. If reliable extent labels exist, evaluate segmentation
separately. Exposure counts and road length are downstream overlays, not targets
for hazard classification. Do not mix flood susceptibility (static propensity)
with event forecasting (time-conditioned risk).

## Splits and leakage control

- Partition spatial blocks (initial design: 50 km blocks; sensitivity at 25/100
  km) before normalization, sampling, or tuning. Keep adjacent cells and event
  footprints together.
- Use a strict chronological train/validation/test ordering, with a fixed recent
  test period only after checking label availability; configured years are
  placeholders and must be revised to the data inventory.
- Report leave-one-country-out and leave-one-region-out folds. Ensure test
  countries/regions are not represented by neighboring tiles in training.
- Report Cameroon as (a) held-out country transfer where possible and (b) a
  separately disclosed deep case study. Do not claim both if split design makes
  them mutually incompatible.
- Fit all transforms and thresholds on training/validation only. No temporal
  reanalysis fields observed after issue time may enter a forecast.
- Deduplicate event labels and overlapping imagery. Split by event ID, not only
  raster tile.

## Baselines

1. Seasonal climatology and persistence, with identical inputs and support.
2. Logistic regression and Random Forest on tabular cell/time features.
3. XGBoost/LightGBM (where license, dependency, and install environment allow).
4. LSTM/ConvLSTM for sequences with time-matched observed inputs.
5. U-Net or DeepLabV3+ for flood-extent segmentation where labels justify it.
6. Spatio-temporal transformer with a fixed, declared compute budget.
7. Optional JEPA-inspired latent prediction only after conventional baselines
   and adequate data are established; not a substitute for probabilistic
   calibration or label validation.

Tune each baseline on the same validation folds and report compute, predictors,
missingness handling, and hyperparameter search budget.

## Ablations and stress tests

- Remove rainfall, reanalysis, terrain/hydrography, land cover, surface-water
  history, population, or event history one group at a time.
- Compare complete-case versus missingness-indicator approaches.
- Mask rainfall, optical observations/cloud-affected dates, or entire input
  modalities at controlled rates; report results by real coverage strata too.
- Train with 1%, 5%, 10%, 25%, and 100% of eligible training events; bootstrap
  event IDs, not overlapping pixels.
- Evaluate season (wet/dry and local season definitions), climate zone,
  population density, elevation, river proximity, country, urban/rural strata,
  event size, and source availability. Publish sample counts and uncertainty.
- Measure sensitivity to event buffer, onset tolerance, label confidence,
  grid resolution, and positive/negative sampling.

## Metrics

- Discrimination: PR-AUC (primary for rare events), ROC-AUC (secondary), CSI,
  precision, recall, and F1 at validation-selected thresholds.
- Probabilities: Brier score, log loss, reliability diagrams, ECE with declared
  binning, and calibration slope/intercept. Report subgroup calibration.
- Extent: IoU/F1 and event-level hit rate, with observation mask and extent
  quality stated.
- Operational behavior: false-alarm ratio, missed-event rate, lead time, event
  recall at fixed false-alarm burden, and decision curves under stakeholder
  costs. Pixel-level specificity alone is misleading with class imbalance.
- Uncertainty: validation-fitted temperature scaling or isotonic calibration;
  ensemble/member spread and/or spatial/event-block bootstrap confidence
  intervals. Distinguish aleatoric, epistemic, and data/label uncertainty when
  the method supports it. A probability interval is not a guarantee of
  coverage unless validated.

## Reporting and error analysis

Report performance and uncertainty by region, climate zone, season, population
density, elevation, river proximity, and data availability. Include maps of
false positives/negatives only at appropriate disclosure resolution. Inspect
missed-event and false-alarm cases with local experts. Report abstention or
insufficient-input behavior. Confidence intervals must resample independent
events/blocks, not neighboring pixels. Freeze the final evaluation set.

## Experiment tracking and release

Use Hydra configs; save the resolved config, split manifest, source version
manifest, code commit, random seeds, package lock/export, model hash, and MLflow
run ID. DVC-track permitted derived data and artifacts. A result is not
reproducible if access to its label or split manifest cannot be documented.

