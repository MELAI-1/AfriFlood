# Outcomes of pre-registered H1 and H2 (AfriFlood-Synth, full run)

Scored 2026-11-29 against `docs/preregistration.md` (registration commit
`1bdcc27`), with the decision rule exactly as registered: for "A > B", the mean
over seeds 0–2 of the paired difference must be > 0 **and** the difference must
have the same sign in all three seeds.

- **Run:** Narval array job 11018262, 9 tasks (3 protocols × 3 seeds), all
  COMPLETED. The code included the committed defaults `norm="pixel"` and
  `drop_groups=("season",)`; this was checked on the cluster before scoring.
- **Rows used:** `lro_cameroon`, horizon 3 days, scored on oracle labels
  (3-day base rate 0.01573).

## H1: observation-aware labels > naive labels — NOT SUPPORTED

| Oracle PR-AUC@3d, nominal | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| `afrifloodnet` (observed policy) | 0.4407 | 0.4287 | 0.4490 | 0.4395 |
| `afrifloodnet_naive` | 0.4356 | 0.4357 | 0.3656 | 0.4123 |
| difference | +0.0051 | **−0.0069** | +0.0834 | +0.0272 |

The mean difference is positive, but seed 1 has the opposite sign. Most of the
mean comes from one seed (seed 2), where the naive model is much worse.

### H1, secondary (under-forecasting) — SUPPORTED

Deficit = oracle base rate − mean predicted 3-day probability.

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| deficit, naive | 0.0061 | 0.0077 | 0.0068 | 0.0069 |
| deficit, observation-aware | 0.0032 | 0.0061 | 0.0041 | 0.0045 |
| naive − aware | +0.0028 | +0.0016 | +0.0027 | +0.0024 |

The naive model under-forecasts more in every seed. Both models under-forecast,
and naive labels make it about 50% worse.

## H2: gating limits the outage drop — NOT SUPPORTED

Drop = nominal − `rain_outage_50`, oracle PR-AUC@3d.

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| drop, `afrifloodnet` | 0.0443 | 0.0545 | 0.0594 | 0.0527 |
| drop, `afrifloodnet_no_gating` | 0.0361 | 0.0887 | 0.0444 | 0.0564 |
| no_gating − gated | −0.0082 | +0.0342 | −0.0149 | +0.0037 |

The gated model loses less in only one seed out of three. There is no evidence
that availability gating protects against rainfall outages here.

## Exploratory notes (not part of the registered tests)

- **Spread of the naive model.** Across seeds, the naive model's PR-AUC is
  0.37–0.44; the observation-aware model stays in 0.43–0.45. The stabilising
  effect suggested by this is a post-hoc observation. A test with more seeds
  would need its own registration.
- **Spatial blocks (corrected 2026-11-29).** An earlier version of this note
  said `afrifloodnet_v1_arch` beat the new default on `spatial_blocks` (0.489
  vs 0.451). That came from a partial merge covering only one seed. With all
  3 seeds (`runs/narval_report`), the new default is ahead: oracle PR-AUC@3d
  0.500 vs 0.453. It is also ahead on `temporal` (0.535 vs 0.487) and on
  `lro_cameroon` (0.439 vs 0.365).
- **H3** (real Bénoué data) has not been scored yet.
