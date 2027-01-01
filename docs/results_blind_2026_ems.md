# Blind test on 2026, EMS basins: results

Run once by `afriflood blindtest`, as frozen in [basins_ems.md](basins_ems.md)
(manifest [blind_test_2026_ems.json](blind_test_2026_ems.json)). Raw outputs:
[results_blind_2026_ems.json](results_blind_2026_ems.json). Nothing was changed after the freeze.

Issue days: 2026-01-01 → 2026-11-30; 334 per basin.
Look-ahead check (network and gradient boosting): passed in every basin (difference 0).

## Summary

<!-- summary -->
- **Network against the references: met in all three basins.** At 3 days the
  network's PR-AUC beats climatology and persistence on the Niger at Lokoja,
  the Oti and the Lower Limpopo, and at 1 and 7 days too; every 95 % interval
  lies above 0. All three basins are radar-corroborated, and their boxes were
  chosen from Copernicus EMS maps before their data were extracted.
- **The Oti scores lowest** (3-day PR-AUC 0.56 against 0.48 for
  climatology), as it did in development (0.62 against 0.54).
- **Probability quality.** Brier skill beats climatology everywhere and
  persistence on the Oti. On the Lower Limpopo persistence is slightly but
  significantly better calibrated at every lead; on the Niger at Lokoja the
  difference is not significant.
- **Network against gradient boosting.** At 3 days the two tie on the Niger at
  Lokoja and the Oti; the network is better on the Lower Limpopo. At 7 days
  gradient boosting is better on the Oti. Together with the extended test,
  the predicted gradient-boosting advantage does not appear on unseen data.
- **The uncertainty range is still not calibrated** (0–6 of 10 bins).
<!-- /summary -->

## Primary outcome: 3-day PR-AUC

| Basin | Network | Climatology | Persistence | Net − clim. (95 % CI) | Net − pers. (95 % CI) | Beats both? |
|---|---|---|---|---|---|---|
| Niger at Lokoja | 0.659 | 0.578 | 0.422 | [+0.040, +0.115] | [+0.183, +0.295] | yes |
| Oti | 0.556 | 0.478 | 0.339 | [+0.059, +0.101] | [+0.174, +0.241] | yes |
| Lower Limpopo | 0.801 | 0.459 | 0.671 | [+0.299, +0.372] | [+0.116, +0.152] | yes |

## Network against gradient boosting

Paired 95 % intervals of network minus gradient boosting; ✓ network better, ✗ gradient boosting better, · no significant difference.

| Basin | Lead | Network PR-AUC | GBDT PR-AUC | PR-AUC difference | Brier-skill difference |
|---|---|---|---|---|---|
| Niger at Lokoja | 1d | 0.667 | 0.614 | · [-0.038, +0.098] | · [-0.022, +0.242] |
| Niger at Lokoja | 3d | 0.659 | 0.614 | · [-0.029, +0.085] | · [-0.013, +0.494] |
| Niger at Lokoja | 7d | 0.668 | 0.638 | · [-0.020, +0.060] | ✓ [+0.006, +0.461] |
| Oti | 1d | 0.576 | 0.570 | · [-0.046, +0.045] | · [-0.027, +0.043] |
| Oti | 3d | 0.556 | 0.569 | · [-0.034, +0.006] | · [-0.003, +0.014] |
| Oti | 7d | 0.563 | 0.583 | ✗ [-0.033, -0.009] | · [-0.016, +0.015] |
| Lower Limpopo | 1d | 0.790 | 0.751 | ✓ [+0.023, +0.056] | ✓ [+0.020, +0.099] |
| Lower Limpopo | 3d | 0.801 | 0.785 | ✓ [+0.007, +0.025] | · [-0.006, +0.018] |
| Lower Limpopo | 7d | 0.806 | 0.800 | · [-0.014, +0.024] | · [-0.016, +0.014] |

## Secondary outcomes

95 % intervals of the difference; ✓ when above 0, ✗ when below 0, · when they include 0.

| Basin | Lead | PR-AUC vs clim. | PR-AUC vs pers. | Brier skill vs clim. | Brier skill vs pers. |
|---|---|---|---|---|---|
| Niger at Lokoja | 1d | ✓ [+0.044, +0.139] | ✓ [+0.178, +0.288] | ✓ [+0.023, +0.146] | · [-0.042, +0.108] |
| Niger at Lokoja | 3d | ✓ [+0.040, +0.115] | ✓ [+0.183, +0.295] | ✓ [+0.022, +0.146] | · [-0.041, +0.119] |
| Niger at Lokoja | 7d | ✓ [+0.044, +0.105] | ✓ [+0.174, +0.265] | ✓ [+0.034, +0.133] | · [-0.046, +0.092] |
| Oti | 1d | ✓ [+0.060, +0.125] | ✓ [+0.179, +0.240] | ✓ [+0.053, +0.115] | ✓ [+0.028, +0.062] |
| Oti | 3d | ✓ [+0.059, +0.101] | ✓ [+0.174, +0.241] | ✓ [+0.050, +0.101] | ✓ [+0.017, +0.070] |
| Oti | 7d | ✓ [+0.051, +0.109] | ✓ [+0.181, +0.247] | ✓ [+0.051, +0.103] | ✓ [+0.022, +0.072] |
| Lower Limpopo | 1d | ✓ [+0.295, +0.366] | ✓ [+0.120, +0.164] | ✓ [+0.310, +0.345] | ✗ [-0.041, -0.003] |
| Lower Limpopo | 3d | ✓ [+0.299, +0.372] | ✓ [+0.116, +0.152] | ✓ [+0.324, +0.370] | ✗ [-0.032, -0.005] |
| Lower Limpopo | 7d | ✓ [+0.314, +0.392] | ✓ [+0.120, +0.160] | ✓ [+0.327, +0.393] | ✗ [-0.024, -0.001] |

## Calibration and uncertainty range

| Basin | Lead | Base rate | Network Brier skill | ECE | Bins with observed rate inside the ensemble range |
|---|---|---|---|---|---|
| Niger at Lokoja | 1d | 0.012 | 0.47 | 0.003 | 2/10 |
| Niger at Lokoja | 3d | 0.013 | 0.46 | 0.003 | 2/10 |
| Niger at Lokoja | 7d | 0.013 | 0.47 | 0.003 | 6/10 |
| Oti | 1d | 0.015 | 0.38 | 0.005 | 1/10 |
| Oti | 3d | 0.015 | 0.37 | 0.004 | 1/10 |
| Oti | 7d | 0.016 | 0.37 | 0.005 | 2/10 |
| Lower Limpopo | 1d | 0.029 | 0.58 | 0.009 | 0/10 |
| Lower Limpopo | 3d | 0.030 | 0.61 | 0.008 | 0/10 |
| Lower Limpopo | 7d | 0.033 | 0.62 | 0.010 | 0/10 |
