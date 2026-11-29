# Pre-registration: observation and label bias in flood forecasting

Registered 2026-11-29, before the full AfriFlood-Synth run (Narval) and before any
model is trained on real data. The registration is the git commit that adds this
file; later edits go to the **Deviations** log at the bottom, never into the
hypotheses themselves.

## Framing

Satellite flood labels are missing *not at random*: optical sensors are blind
under the clouds that come with flood-producing rain. We ask whether this
observation process biases (a) what models learn and (b) what evaluations
report, and whether observation-aware training corrects it.

## What has already been seen (not pre-registered, reported as exploratory)

- **Bénoué, S1 vs S2 labels** (`runs/real_benoue/label_bias.md`). Raw
  Sentinel-1 water labels (VV < −18 dB) show false alarms in March–May. These
  months are masked by an S1-only check on high-HAND cells.
  - In the wet season, S2 leaves 66% of S1-positive 7-day windows unobserved.
  - S2 calls a further 7% of those windows dry.
  - When both sensors observe a cell (±1 day), S2 recalls 81% of S1 floods.
- **AfriFlood-Net transfer fix**: chosen on the `lro_cameroon` test region. The
  fix is to drop the day-of-year input and use per-pixel normalisation. It was
  then checked on `lro_sahel` and `lro_equatorial` with a criterion fixed before
  running (see Deviations, D1).
- **Quick smoke runs** (400 days, 32×32, one seed) of the synthetic benchmark
  exist in `runs/synth_quick`. They are not evidence for any hypothesis below.

## Fixed setup

- **Synthetic benchmark:**
  - data: `configs/experiments/synth_main.yaml` as committed with this file
    (730 days, 48×48, seed 2026, routed hydrology);
  - seeds 0, 1, 2;
  - protocols `temporal`, `lro_cameroon` and `spatial_blocks`;
  - scenarios `nominal` and `rain_outage_50`.
- **Primary metric:** PR-AUC at the 3-day horizon. Secondary: 1/7-day horizons,
  BSS, ECE.
- **Decision rule (synthetic):** a paired difference "A > B" is supported if both
  of these hold:
  - the mean over seeds of PR-AUC(A) − PR-AUC(B) is > 0;
  - the difference has the same sign in all 3 seeds.

  Anything else is reported as *not supported*, with the numbers.
- No hyperparameter is changed after seeing the full-run results. A failed run
  may be re-run unchanged.

## Hypotheses

### H1 — Observation-aware training beats naive labels (synthetic)

In the setting where labels matter most, the model trained with
observation-aware labels ranks true floods better than the same model trained
on naive labels (unobserved = no flood).
- **Setting:** `lro_cameroon`, nominal scenario, scored on oracle labels.
- **Comparison:** `afrifloodnet` (observed policy, unobserved windows masked)
  vs `afrifloodnet_naive`.
- **Prediction:** `afrifloodnet` > `afrifloodnet_naive` on oracle PR-AUC@3d.
- **Secondary prediction:** the naive model under-forecasts. Its mean predicted
  3-day probability falls below the oracle base rate by more than the observed
  model's does.

### H2 — Availability gating limits the damage of rainfall outages (synthetic)

**Setting:** `lro_cameroon`, scored on oracle labels.

**Prediction:** going from `nominal` to `rain_outage_50` (half of the
rainfall-product days missing at test time), `afrifloodnet` loses less oracle
PR-AUC@3d than `afrifloodnet_no_gating`.

### H3 — Optical labels teach models to under-forecast heavy-rain floods (real, Bénoué)

**Setup:**
- Same model and inputs (CHIRPS, static layers, drainage graph).
- Trained once with Sentinel-2 labels and once with Sentinel-1 labels, both
  observation-aware.
- Data split: train 2015–2021, validation 2022, test 2023–2025.
- Evaluated on June–October issue days against S1 labels. S1 is the
  cloud-independent *reference*, not ground truth.

**Prediction:** let *R* be the S2-trained model's mean predicted 7-day flood
probability divided by the S1-trained model's, on cells and windows that S1
observes.
- *R* is < 1 in the heaviest rain stratum (3-day CHIRPS ≥ 20 mm).
- *R* is smaller in that stratum than in the driest one (< 1 mm).

In words: the optical model's deficit grows with rain. This is tested with a
block bootstrap over weeks; the claim is supported only if the 95% CI of
R(≥20 mm) − R(<1 mm) lies below 0. Models: logistic regression, and
AfriFlood-Net with its committed defaults.

*Known limitation:* evaluating on S1 favours the S1-trained model overall, which
is why H3 is stated on the rain-dependence of the gap, not on the gap itself.

## Reporting

All three hypotheses are reported whatever the outcome, including null and
negative results, with the commit hashes of code and configuration.

## Deviations

- **D1 (2026-11-29, before the full run):** the AfriFlood-Net defaults
  (`norm="pixel"`, `drop_groups=("season",)`) were selected on `lro_cameroon`.
  - Validation criterion, fixed before running: the new default beats
    `afrifloodnet_v1_arch` on mean oracle PR-AUC@3d over seeds 0–2 in both
    `lro_sahel` and `lro_equatorial`.
  - Outcome: **validated** in both regions, and the new default is ahead in
    every seed (`runs/tx_validate_{sahel,equatorial}`).

    | Mean oracle PR-AUC@3d, seeds 0–2 | new default | v1_arch | logistic (seed 0) |
    |---|---|---|---|
    | `lro_sahel` | 0.412 | 0.327 | 0.353 |
    | `lro_equatorial` | 0.413 | 0.326 | 0.371 |
- **D2 (2026-11-29, before any model is trained on real data):** H3
  clarifications, fixed in `src/afriflood/experiments/h3.py` before running.
  - *Inputs:* both models drop the `recent_obs` group (it is built from the
    label sensor, so it would differ between the S1 and S2 models) and the
    `season` group (as in the committed AfriFlood-Net defaults). Logistic
    regression uses the same reduced channels.
  - *Rain strata:* CHIRPS accumulated over the issue day and the 2 days before,
    at the cell, binned as in `runs/real_benoue/label_bias.md`.
  - *Bootstrap:* 2000 resamples of calendar weeks of wet-season test issue days.
  - *AfriFlood-Net seeds:* 0, 1, 2. The decision uses the mean of the three
    seeds' probabilities; per-seed results are reported alongside.
  - *Supported* additionally requires the point estimates to satisfy both
    stated predictions (R(≥20 mm) < 1 and R(≥20 mm) < R(<1 mm)).
  - *Disclosure (recorded before the full run):* a smoke run of
    `scripts/run_h3.py --smoke` was made on the laptop after D2 and `h3.py`
    were written (file times 04:55:51 and 04:55:53), and its output was seen
    (`runs/h3_benoue_smoke`). The H3 code and settings have not been changed
    since.
    - *Logistic:* this smoke run is effectively the final result, being
      deterministic with the same settings, except for 200 instead of 2000
      bootstrap resamples. R(<1 mm) = 1.18, R(≥20 mm) = 1.10, so it is
      **not supported** (R(≥20 mm) > 1). The full run reports it again
      unchanged.
    - *AfriFlood-Net:* trained for 1 epoch and 1 seed only, so not a test of
      H3. Its R increased with rain (0.76 → 0.93), the opposite direction to
      the prediction.
    - The full run is executed as registered regardless.
- **D3 (2026-11-29, after all registered tests were scored):** the
  repository history was rewritten. Commit-message trailers were removed and
  local-only paths were dropped. File contents and commit dates are unchanged.
  - Commit hashes changed: the registration commit `1bdcc27` is now `7a6aea5`;
    the H3 registration `868edd2` is now `93df4b9`.
  - The original history is kept as an offline git bundle.
  - For independent timestamping before submission, deposit this file on OSF
    or Zenodo.
