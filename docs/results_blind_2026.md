# Blind test on 2026: results

Run once by `afriflood blindtest`, as frozen in [blind_test_2026.md](blind_test_2026.md)
(manifest [blind_test_2026.json](blind_test_2026.json)). Raw outputs:
[results_blind_2026.json](results_blind_2026.json). Nothing was changed after the freeze.

Issue days: 2026-01-01 → 2026-11-30; 334 per basin (CHIRPS ends 2026-11-30).
Every basin passed the look-ahead check (difference 0) and the history check (2015–2025 rebuilt identically).

## Summary

- **Primary outcome met in all three basins.** At 3 days, the model ranks
  flooded cells above dry ones better than both climatology and persistence:
  every 95 % interval of the difference lies above 0. The margin over
  climatology on the Ubangi is small (+0.006 to +0.083), as it was in 2023–2025.
- **Probability quality (Brier skill).** The model beats climatology
  everywhere and persistence on the Ubangi. Against persistence on the Bénoué
  and the Lower Shire, the difference is not significant at any lead.
- **Lower than on 2023–2025, as expected for a truly unseen year.** Bénoué
  3-day PR-AUC is 0.82 (0.86 before), Ubangi 0.90 (0.91). The Lower Shire is
  higher, at 0.75 (0.70).
- **The uncertainty range is not calibrated.** The three-member min–max range
  contains the observed frequency in 0–4 of 10 probability bins. Report the
  probabilities; do not read the range as an interval.

## Primary outcome: 3-day PR-AUC

| Basin | Model | Climatology | Persistence | Model − climatology (95 % CI) | Model − persistence (95 % CI) | Beats both? |
|---|---|---|---|---|---|---|
| Bénoué | 0.820 | 0.723 | 0.634 | [+0.052, +0.146] | [+0.153, +0.232] | yes |
| Ubangi | 0.897 | 0.853 | 0.741 | [+0.006, +0.083] | [+0.124, +0.195] | yes |
| Lower Shire | 0.748 | 0.535 | 0.612 | [+0.181, +0.242] | [+0.109, +0.168] | yes |

## Secondary outcomes

95 % intervals of the difference; ✓ when above 0, ✗ when below 0, · when they include 0.

| Basin | Lead | PR-AUC vs clim. | PR-AUC vs pers. | Brier skill vs clim. | Brier skill vs pers. |
|---|---|---|---|---|---|
| Bénoué | 1d | ✓ [+0.085, +0.208] | ✓ [+0.142, +0.230] | ✓ [+0.079, +0.215] | · [-0.039, +0.057] |
| Bénoué | 3d | ✓ [+0.052, +0.146] | ✓ [+0.153, +0.232] | ✓ [+0.053, +0.196] | · [-0.028, +0.060] |
| Bénoué | 7d | ✓ [+0.043, +0.116] | ✓ [+0.137, +0.224] | ✓ [+0.057, +0.186] | · [-0.030, +0.063] |
| Ubangi | 1d | ✓ [+0.002, +0.068] | ✓ [+0.123, +0.200] | ✓ [+0.045, +0.123] | ✓ [+0.018, +0.104] |
| Ubangi | 3d | ✓ [+0.006, +0.083] | ✓ [+0.124, +0.195] | ✓ [+0.025, +0.116] | ✓ [+0.012, +0.097] |
| Ubangi | 7d | ✓ [+0.010, +0.083] | ✓ [+0.131, +0.202] | ✓ [+0.021, +0.112] | ✓ [+0.018, +0.094] |
| Lower Shire | 1d | ✓ [+0.197, +0.263] | ✓ [+0.105, +0.165] | ✓ [+0.178, +0.253] | · [-0.041, +0.006] |
| Lower Shire | 3d | ✓ [+0.181, +0.242] | ✓ [+0.109, +0.168] | ✓ [+0.167, +0.234] | · [-0.036, +0.011] |
| Lower Shire | 7d | ✓ [+0.186, +0.258] | ✓ [+0.115, +0.173] | ✓ [+0.175, +0.248] | · [-0.040, +0.011] |

## Calibration and uncertainty range

| Basin | Lead | Base rate | Model Brier skill | ECE | Bins with observed rate inside the ensemble range |
|---|---|---|---|---|---|
| Bénoué | 1d | 0.012 | 0.64 | 0.004 | 0/10 |
| Bénoué | 3d | 0.013 | 0.63 | 0.004 | 0/10 |
| Bénoué | 7d | 0.014 | 0.65 | 0.004 | 0/10 |
| Ubangi | 1d | 0.011 | 0.77 | 0.001 | 4/10 |
| Ubangi | 3d | 0.011 | 0.79 | 0.001 | 3/10 |
| Ubangi | 7d | 0.011 | 0.78 | 0.001 | 3/10 |
| Lower Shire | 1d | 0.015 | 0.57 | 0.003 | 2/10 |
| Lower Shire | 3d | 0.015 | 0.56 | 0.003 | 1/10 |
| Lower Shire | 7d | 0.015 | 0.57 | 0.003 | 2/10 |
