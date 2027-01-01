# When not to trust a forecast: selective prediction on 2026

**Post-hoc analysis, not blind.** It was run after the 2026 blind test, on the
same frozen models. No model was refitted.

**Question.** Can a forecast flag its own failures? SHRUG-FM
(Gonzalez-Calabuig et al., CVPR Workshops 2026) lets a foundation model
abstain, using signals from its input, its embedding and its ensemble. We test
the same idea on the AfriFlood-Net forecasts at 3 days.

**Signals.** For each observed cell-window, we use five signals known at issue
time:
- the entropy of the calibrated forecast;
- the disagreement (mutual information) of the three seeds;
- the age of the cell's last Sentinel-1 image;
- the share of the last 7 days with no rain estimate;
- how unusual the basin's 30-day rain is, ranked against the training days.

**Fused selector.** A depth-3 decision tree, fitted on 2023-10 to 2025-12,
combines the signals into an expected error. That period was never used to fit
the models.

**Evaluation.** On 2026, cell-windows are kept in order of each signal. The
risk is the Brier score of the kept ones.

Code: [`scripts/selective.py`](../scripts/selective.py).
Full curves and the fitted tree: [`results_selective_2026.json`](results_selective_2026.json).

## Brier score cut when keeping the 80 % most confident cell-windows

| Basin | cell-windows | floods | entropy | seed disagreement | image age | fused tree |
|---|---:|---:|---:|---:|---:|---:|
| Bénoué | 1,970,505 | 25,006 | 95% | 89% | 23% | 95% |
| Logone | 2,509,922 | 424,710 | 60% | 48% | 8% | 60% |
| Lower Limpopo | 3,287,341 | 98,084 | 83% | 81% | 16% | 83% |
| Niger at Lokoja | 2,239,402 | 28,171 | 91% | 82% | 0% | 91% |
| Okavango | 1,248,634 | 14,532 | 82% | 49% | 9% | 82% |
| Oti | 2,650,674 | 38,733 | 83% | 70% | 20% | 83% |
| Shabelle | 2,693,683 | 63,642 | 95% | 91% | 21% | 95% |
| Lower Shire | 1,998,286 | 29,940 | 99% | 94% | 2% | 99% |
| Sudd | 856,827 | 98,247 | 57% | 47% | 22% | 57% |
| Ubangi | 1,997,935 | 22,198 | 98% | 94% | 12% | 98% |

Averaged over basins, the cut is 84 % for entropy, 75 % for seed
disagreement, 13 % for image age and 84 % for the fused tree.

## Finding

The forecast's own probability is the best guide to when to abstain. Fusing
the other signals adds nothing: the tree splits mostly on entropy and matches
it.

This is expected for calibrated forecasts. For a calibrated probability *p*,
the expected Brier score is *p*(1 − *p*), so *p* already ranks the expected
error. The extra signals help only where calibration fails, and they do not
help here. They matter more for a large, uncalibrated model such as a
foundation model.

For a warning service, the rule is therefore simple: send the cells with
intermediate probabilities to an analyst.
