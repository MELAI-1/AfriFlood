# Blind test on 2026: protocol (frozen 2026-12-30)

## Why

The 2023-10 → 2025-12 test period of the per-basin models is no longer blind.
Its scores led to two decisions: adding each cell's history as inputs, and
leaving the validation-year recalibration off. A score on data that shaped the
model is optimistic by an unknown amount. Our data end on 2025-12-31, so the
year 2026 has never been seen by the models, by their training choices or by
us.

## What is frozen

[`blind_test_2026.json`](blind_test_2026.json) was written by `afriflood
freeze` and pushed **before** any 2026 data were extracted. It holds:

- the SHA-256 of each model file: Bénoué, Ubangi and Lower Shire, with history
  inputs and no recalibration;
- the code commit used (`4e97d51`);
- the training period, 2015-01-31 → 2022-09-09;
- the label settings: Sentinel-1, minimum observed fraction 0.5, minimum water
  excess 0.1, HAND ≤ 15 m, and the unreliable months fixed per basin;
- the scoring rules below.

`afriflood blindtest` refuses to run if a model file no longer matches its
hash, or if the rebuilt 2015–2025 data differ in any way from the data the
models were trained on. It also refuses to run twice on a basin.

## Rules

- **Issue days.** Every day *d* of 2026 such that:
  - CHIRPS rain exists for each of the 7 days *d*−6 … *d*;
  - *d*+7 is not after the last Sentinel-1 acquisition extracted.
- **Labels.** Sentinel-1, observed cells only. A cell not seen in the window is
  left out, not counted as dry.
- **References.** Climatology (per cell, month and horizon) and persistence
  (the last image in the past 30 days). Both are fitted on the same frozen
  training period as the model.
- **Intervals.** 95 %, from a paired bootstrap over 30-day blocks of issue
  dates, with 1,000 resamples.
- **Primary outcome: 3-day PR-AUC.** In a basin, the model *beats* a reference
  if the 95 % interval of (model − reference) lies above 0.
- **Secondary outcomes.** The same comparison at 1 and 7 days, and for Brier
  skill. Calibration (reliability, ECE) and coverage of the ensemble range are
  also reported.
- **Reporting.** Every basin, horizon and metric is reported, whatever the
  outcome. No model, setting or rule changes after the freeze. A deviation
  would be written here, dated, with its reason.

## How to run

The 2026 extraction goes to its own folder. The 2015–2025 data stay untouched.

```bash
for r in benoue ubangi shire; do
  mkdir -p data/raw/ee_2026/$r && cp data/raw/ee/$r/static.npz data/raw/ee_2026/$r/
  python scripts/extract_ee.py --project <ee-project> --region $r \
      --start-year 2026 --end-year 2026 --out data/raw/ee_2026
done
afriflood blindtest --manifest docs/blind_test_2026.json --new-raw data/raw/ee_2026
```

Results go to `runs/blind_2026/<basin>.json` and are reported as they come out.

## Known limits, stated in advance

- **Short year.** CHIRPS daily rain is published with a delay of a few weeks,
  so the last weeks of 2026 may be missing. The issue-day rule drops those
  days; the period actually scored is reported with the results.
- **Small sample.** One year holds one flood season per basin, so the
  intervals will be wide. A null result means "not shown", not "no skill".
- **Same-day image.** A forecast issued on day *d* uses the Sentinel-1 image
  of day *d*, if there is one (data are available within hours). This is the
  same as in training.
