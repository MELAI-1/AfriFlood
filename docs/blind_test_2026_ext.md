# Blind test on 2026, extended: protocol (written 2026-12-31)

This extends [the first blind test](blind_test_2026.md) to four more basins.
It also adds a frozen gradient-boosting model next to the network in all seven
basins. The first test's protocol, manifest and results are unchanged.

## Why, and when this was decided

- **Too few basins.** The first test covered three basins, and its primary
  outcome was met in all three. Three basins are a small sample next to
  published flood benchmarks.
- **Inputs or network?** The development-period ablation found that gradient
  boosting fed the same history inputs matches or beats AfriFlood-Net. That
  comparison has not yet been made on unseen data.

The extension was decided **after** the first test's results were known. Those
three results remain the pre-registered primary result. Everything below is
fixed before any 2026 data of the four new basins are extracted.

## Basins

The four basins whose Sentinel-1 labels pass the false-alarm screen but are not
corroborated by Sentinel-2 ("screened" in
[africa_label_bias.md](africa_label_bias.md)):

| Basin | Regime |
|---|---|
| Logone floodplain | Sudanian |
| Sudd wetland | Nilotic |
| Shabelle at Beledweyne | East African |
| Okavango Delta | Southern African |

The three basins that fail the screen (Inner Niger Delta, Niger at Niamey,
Lower Tana) stay out: their radar labels are not trusted.

**Stated in advance.** In these four basins, optical imagery confirms fewer than
half of the radar floods. A score here measures skill at forecasting the
Sentinel-1 label, which is less certain than in the first three basins. They
are reported separately from the corroborated basins.

## What is frozen

[`blind_test_2026_ext.json`](blind_test_2026_ext.json) is written by `afriflood
freeze` and pushed before the 2026 extraction of the four basins. For each of
the seven basins it holds:

- the SHA-256 of the network;
- the SHA-256 of the gradient-boosting model (`gbdt.joblib`);
- the code commit, the training period and the label settings.

Settings:

- **The four new networks** are trained with exactly the settings of the first
  three: `afriflood train`, three seeds, five epochs, history inputs, no
  recalibration.
- **The gradient-boosting models** are fitted with `afriflood train-gbdt`,
  using the settings of the development ablation (commit 0ff878a): the same
  training days, inputs and labels as the network.
- **Development scores do not change this.** Both models are frozen whatever
  their development-period scores. Nothing is retrained or tuned.

## Outcomes

Same issue days, labels, references and intervals as the first test
([rules](blind_test_2026.md#rules)).

1. **Network against the references, four new basins.** The primary outcome of
   the first test, applied to each new basin: the 3-day PR-AUC of the network
   beats a reference if the 95 % interval of the difference lies above 0. The
   1-day, 7-day and Brier-skill outcomes are secondary, as before.
2. **Network against gradient boosting, seven basins.** The 3-day PR-AUC of the
   network minus that of gradient boosting, with a paired 95 % interval. Our
   prediction, from the development ablation: gradient boosting is not worse
   anywhere and is better in some basins.
   - In the four new basins this comparison is blind.
   - In the first three basins it is not fully blind. Their 2026 data were
     extracted, and the network's results seen, on 2026-12-31. The
     gradient-boosting model was never run on 2026, and its settings were fixed
     before (0ff878a). We report it as frozen before scoring, not as blind.
3. **Every basin, horizon and metric is reported**, whatever the outcome.

## How to run

```bash
for b in logone sudd shabelle okavango; do afriflood train --basin $b; done
for b in benoue ubangi shire logone sudd shabelle okavango; do afriflood train-gbdt --basin $b; done
afriflood freeze --basins benoue ubangi shire logone sudd shabelle okavango \
    --year 2026 --out docs/blind_test_2026_ext.json
# commit and push, then extract 2026 for the four new basins (as in the first test)
afriflood blindtest --manifest docs/blind_test_2026_ext.json \
    --new-raw data/raw/ee_2026 --out runs/blind_2026_ext
```

## Known limits, stated in advance

- **The first test's limits still apply:** a short year, one flood season per
  basin, and wide intervals.
- **Okavango and Sudd are slow wetlands.** Persistence and climatology are
  strong references there, so a null result is likely and will be reported.
