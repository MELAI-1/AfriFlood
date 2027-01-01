# Blind test on 2026, extended: results

Run once by `afriflood blindtest`, as frozen in [blind_test_2026_ext.md](blind_test_2026_ext.md)
(manifest [blind_test_2026_ext.json](blind_test_2026_ext.json)). Raw outputs:
[results_blind_2026_ext.json](results_blind_2026_ext.json). Nothing was changed after the freeze.

Issue days: 2026-01-01 → 2026-11-30; 334 per basin.
Look-ahead check (network and gradient boosting): passed in every basin (difference 0).

## Summary

<!-- summary -->
- **Network against the references: met in all seven basins.** At 3 days the
  network's PR-AUC beats climatology and persistence in every basin; every 95 %
  interval lies above 0. This also holds at 1 and 7 days (21 of 21 leads for
  each reference). The first three basins reproduce the first test exactly.
- **The four screened basins** (Logone, Sudd, Shabelle, Okavango) score on the
  Sentinel-1 label, which optical imagery confirms less often (stated in
  advance). The Okavango is the weakest: 3-day PR-AUC 0.38 against 0.21 for
  climatology, and its Brier skill is low (0.06–0.20) and below persistence's
  at 3 and 7 days.
- **Network against gradient boosting: our prediction was not borne out.** We
  predicted that gradient boosting would be no worse anywhere and better in
  some basins. At 3 days (the stated outcome) the PR-AUC difference is not
  significant in any of the seven basins. At the other leads, gradient boosting
  is better once (Logone, 7 days) and the network twice (Okavango, 1 day; Sudd,
  7 days). Brier skill is mixed: gradient boosting is better in the Sudd at 3
  and 7 days, and in the Ubangi and Logone at 7 days; the network is better in
  the Ubangi and Logone at 1 day, and in the Okavango at every lead, where
  gradient boosting is badly calibrated. The honest reading:
  on unseen data the two models are tied; the inputs, not the network, carry
  most of the skill.
- **The uncertainty range is still not calibrated** (0–5 of 10 bins). Report
  the probabilities; do not read the range as an interval.
<!-- /summary -->

## Primary outcome: 3-day PR-AUC

| Basin | Network | Climatology | Persistence | Net − clim. (95 % CI) | Net − pers. (95 % CI) | Beats both? |
|---|---|---|---|---|---|---|
| Bénoué | 0.820 | 0.723 | 0.634 | [+0.052, +0.146] | [+0.153, +0.232] | yes |
| Ubangi | 0.897 | 0.853 | 0.741 | [+0.006, +0.083] | [+0.124, +0.195] | yes |
| Lower Shire | 0.748 | 0.535 | 0.612 | [+0.181, +0.242] | [+0.109, +0.168] | yes |
| Logone | 0.832 | 0.767 | 0.634 | [+0.052, +0.082] | [+0.152, +0.243] | yes |
| Sudd | 0.746 | 0.416 | 0.599 | [+0.247, +0.433] | [+0.099, +0.193] | yes |
| Shabelle | 0.778 | 0.700 | 0.476 | [+0.049, +0.107] | [+0.273, +0.338] | yes |
| Okavango | 0.381 | 0.208 | 0.275 | [+0.107, +0.229] | [+0.052, +0.166] | yes |

## Network against gradient boosting

Paired 95 % intervals of network minus gradient boosting; ✓ network better, ✗ gradient boosting better, · no significant difference.

| Basin | Lead | Network PR-AUC | GBDT PR-AUC | PR-AUC difference | Brier-skill difference |
|---|---|---|---|---|---|
| Bénoué | 1d | 0.821 | 0.817 | · [-0.036, +0.049] | · [-0.057, +0.029] |
| Bénoué | 3d | 0.820 | 0.829 | · [-0.033, +0.022] | · [-0.044, +0.021] |
| Bénoué | 7d | 0.823 | 0.840 | · [-0.036, +0.008] | · [-0.046, +0.001] |
| Ubangi | 1d | 0.875 | 0.879 | · [-0.026, +0.017] | ✓ [+0.044, +0.094] |
| Ubangi | 3d | 0.897 | 0.905 | · [-0.024, +0.009] | · [-0.004, +0.020] |
| Ubangi | 7d | 0.901 | 0.909 | · [-0.021, +0.006] | ✗ [-0.020, -0.000] |
| Lower Shire | 1d | 0.763 | 0.739 | · [-0.012, +0.056] | · [-0.012, +0.083] |
| Lower Shire | 3d | 0.748 | 0.758 | · [-0.034, +0.013] | · [-0.035, +0.024] |
| Lower Shire | 7d | 0.763 | 0.746 | · [-0.006, +0.043] | · [-0.022, +0.052] |
| Logone | 1d | 0.846 | 0.799 | · [-0.007, +0.082] | ✓ [+0.008, +0.153] |
| Logone | 3d | 0.832 | 0.820 | · [-0.012, +0.039] | · [-0.001, +0.069] |
| Logone | 7d | 0.837 | 0.853 | ✗ [-0.025, -0.006] | ✗ [-0.026, -0.002] |
| Sudd | 1d | 0.747 | 0.740 | · [-0.010, +0.027] | · [-0.122, +0.007] |
| Sudd | 3d | 0.746 | 0.729 | · [-0.001, +0.038] | ✗ [-0.110, -0.008] |
| Sudd | 7d | 0.746 | 0.714 | ✓ [+0.007, +0.061] | ✗ [-0.106, -0.021] |
| Shabelle | 1d | 0.738 | 0.745 | · [-0.043, +0.022] | · [-0.044, +0.030] |
| Shabelle | 3d | 0.778 | 0.767 | · [-0.018, +0.032] | · [-0.022, +0.036] |
| Shabelle | 7d | 0.807 | 0.795 | · [-0.007, +0.029] | · [-0.015, +0.034] |
| Okavango | 1d | 0.402 | 0.270 | ✓ [+0.022, +0.188] | ✓ [+0.227, +2.601] |
| Okavango | 3d | 0.381 | 0.344 | · [-0.026, +0.108] | ✓ [+0.357, +2.390] |
| Okavango | 7d | 0.411 | 0.374 | · [-0.021, +0.087] | ✓ [+0.448, +2.100] |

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
| Logone | 1d | ✓ [+0.062, +0.087] | ✓ [+0.156, +0.236] | ✓ [+0.073, +0.110] | ✓ [+0.053, +0.092] |
| Logone | 3d | ✓ [+0.052, +0.082] | ✓ [+0.152, +0.243] | ✓ [+0.076, +0.120] | ✓ [+0.053, +0.100] |
| Logone | 7d | ✓ [+0.050, +0.080] | ✓ [+0.150, +0.243] | ✓ [+0.068, +0.135] | ✓ [+0.051, +0.107] |
| Sudd | 1d | ✓ [+0.249, +0.435] | ✓ [+0.100, +0.193] | ✓ [+0.226, +0.409] | · [-0.100, +0.024] |
| Sudd | 3d | ✓ [+0.247, +0.433] | ✓ [+0.099, +0.193] | ✓ [+0.238, +0.425] | · [-0.081, +0.041] |
| Sudd | 7d | ✓ [+0.259, +0.428] | ✓ [+0.088, +0.175] | ✓ [+0.258, +0.444] | · [-0.083, +0.028] |
| Shabelle | 1d | ✓ [+0.031, +0.093] | ✓ [+0.265, +0.332] | ✓ [+0.026, +0.091] | ✓ [+0.081, +0.141] |
| Shabelle | 3d | ✓ [+0.049, +0.107] | ✓ [+0.273, +0.338] | ✓ [+0.038, +0.093] | ✓ [+0.089, +0.152] |
| Shabelle | 7d | ✓ [+0.055, +0.107] | ✓ [+0.267, +0.350] | ✓ [+0.042, +0.095] | ✓ [+0.086, +0.168] |
| Okavango | 1d | ✓ [+0.119, +0.277] | ✓ [+0.051, +0.170] | ✓ [+0.398, +1.125] | · [-0.076, +0.038] |
| Okavango | 3d | ✓ [+0.107, +0.229] | ✓ [+0.052, +0.166] | ✓ [+0.443, +1.128] | ✗ [-0.176, -0.043] |
| Okavango | 7d | ✓ [+0.128, +0.223] | ✓ [+0.036, +0.143] | ✓ [+0.530, +1.118] | ✗ [-0.241, -0.129] |

## Calibration and uncertainty range

| Basin | Lead | Base rate | Network Brier skill | ECE | Bins with observed rate inside the ensemble range |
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
| Logone | 1d | 0.179 | 0.61 | 0.017 | 5/10 |
| Logone | 3d | 0.169 | 0.59 | 0.017 | 5/10 |
| Logone | 7d | 0.169 | 0.60 | 0.018 | 4/10 |
| Sudd | 1d | 0.115 | 0.42 | 0.051 | 0/10 |
| Sudd | 3d | 0.115 | 0.43 | 0.046 | 0/10 |
| Sudd | 7d | 0.120 | 0.44 | 0.046 | 0/10 |
| Shabelle | 1d | 0.020 | 0.53 | 0.004 | 2/10 |
| Shabelle | 3d | 0.024 | 0.57 | 0.004 | 1/10 |
| Shabelle | 7d | 0.027 | 0.60 | 0.005 | 1/10 |
| Okavango | 1d | 0.011 | 0.20 | 0.018 | 0/10 |
| Okavango | 3d | 0.012 | 0.07 | 0.028 | 0/10 |
| Okavango | 7d | 0.012 | 0.06 | 0.033 | 0/10 |
