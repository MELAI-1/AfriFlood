# Outcome of pre-registered H3 (real data, Bénoué)

Scored 2026-11-29 against `docs/preregistration.md`: H3 plus the D2 rules and
disclosure, registered in commit `93df4b9` before the run.
- **Run:** Narval job 11023501 (A100 MIG slice), COMPLETED in 34 min.
- **Settings:** code and settings exactly as committed.
- **Evaluation set:** wet-season test issue days 2023–2025, 5,278,627 (cell,
  7-day window) pairs observed by S1.

R = mean P(S2-trained) / mean P(S1-trained), for the 7-day probability.
H3 predicted that R(≥20 mm) < 1 and that R(≥20 mm) < R(<1 mm), with the 95%
week-block CI of the difference below 0.

## Verdict: NOT SUPPORTED (both models)

| Model | R(<1 mm) | R(≥20 mm) | R(≥20) − R(<1) [95% CI] | Verdict |
|---|---|---|---|---|
| Logistic | 1.179 | 1.104 | −0.075 [−0.149, −0.021] | not supported (R(≥20) > 1) |
| AfriFlood-Net, mean of seeds 0–2 | 0.978 | 1.166 | **+0.188 [+0.080, +0.279]** | not supported, *opposite direction* |

AfriFlood-Net per seed: +0.188, +0.254, +0.112. All three are positive; the CI
excludes 0 for seeds 0 and 1.

- **Logistic:** the S2-trained model forecasts *more* than the S1-trained one in
  every rain stratum. Its excess shrinks slightly with rain. This matches the
  disclosed smoke run.
- **AfriFlood-Net:** the S2-trained model's relative forecast *rises* with rain.
  It is about 17% above the S1-trained model at ≥ 20 mm. The data contradict the
  hypothesised mechanism: optical labels do not teach this model to under-forecast
  heavy-rain floods.

## Exploratory (not part of the registered test)

- **Ranking against S1 labels.** PR-AUC against S1 labels: AfriFlood-Net 0.667
  when S1-trained vs 0.385 when S2-trained; logistic 0.324 vs 0.325. As stated
  in the registration, this comparison favours the S1-trained model by
  construction. The gap for the network, which logistic does not show, is still
  worth a dedicated, separately registered analysis.
- **A possible explanation (post hoc, untested).** With observation-aware
  training, the S2 model learns P(flood | S2 observed the window). S2 seldom
  sees through heavy rain, so it is mostly the large, persistent floods that are
  still visible when the sky clears. Selection on observability could inflate
  the S2 model's flood probability after heavy rain, rather than deflate it.
- **Raw S1 labels.** The S1 flood rate is nearly flat across rain strata
  (0.025–0.028). At 1 km / 7 days, CHIRPS rain at the cell is a weak predictor
  of S1-detected flooding, consistent with routed, upstream-driven floods.
