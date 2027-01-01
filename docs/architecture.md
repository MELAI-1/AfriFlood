# Models

Every model scored on the real basins, as trained for the 2026 blind test.
Code: [`src/afriflood/models/hazard.py`](../src/afriflood/models/hazard.py)
(AfriFlood-Net), [`src/afriflood/baselines.py`](../src/afriflood/baselines.py)
and [`src/afriflood/service/baselines.py`](../src/afriflood/service/baselines.py)
(the others).

## AfriFlood-Net

<p align="center">
  <img alt="AfriFlood-Net: six input groups, each encoded by a 1x1 convolution and combined by an availability-gated sum; river routing down the drainage graph; a small U-Net and a per-pixel path feed a hazard head that gives flood probabilities at 1, 3 and 7 days" src="figures/afriflood_net.png" width="900">
</p>

Source of the diagram: [`figures/afriflood_net.tex`](figures/afriflood_net.tex)
(TikZ; `pdflatex afriflood_net.tex`).

One model per basin, about 190,000 parameters, trained on a laptop CPU.

| Part | What it does |
|---|---|
| **Inputs** (25 channels per 1 km cell, issue day *t*) | log rain for the last 7 days with a missing flag per day; log 30-day rain total; elevation, log upstream area, built-up fraction; max flood and observed share over the last 3 days; history: last image in the past 30 days (wet or dry), its age, and the cell's flood climatology at 1/3/7 days. A rain-forecast group exists in the code but is zero on real data: no issue-time forecast is used. |
| **Per-group encoders** | a 1×1 convolution to 32 channels for each group. |
| **Gated sum** | groups are summed; the rain group is weighted by its availability *a*, and a learnt "missing" embedding *m* fills the gap: *a·f + (1 − a)·m*. During training, whole groups are dropped with probability 0.15 so the model survives product outages. |
| **River routing** | features projected to 16 channels move down the HydroSHEDS drainage graph for 24 hops, with a learnt decay per channel; the decay-weighted upstream mean and log upstream mass are added back. Convolutions alone cannot tell which way water flows. |
| **Small U-Net** | two levels (32 and 64 channels), 3×3 convolutions, per-pixel layer norm, GELU, dropout 0.1. |
| **Local path** | a per-pixel 1×1 convolution straight to the head, so local physics is not overridden by regional context. |
| **Hazard head** | predicts daily hazards λ₁…λ₇ and returns P(flood within *h* days) = 1 − ∏_{d≤h}(1 − λ_d) for *h* = 1, 3, 7. A 3-day probability can never be lower than the 1-day one. |
| **Training** | binary cross-entropy on observed cell-windows only (an unseen cell is not counted as dry); 5 epochs; temperature scaling on the validation year; mean of 3 seeds. |

## Reference models

| Model | Definition |
|---|---|
| **Climatology** | for each cell, calendar month and lead: the frequency of observed floods in the training years, shrunk towards the basin-wide monthly rate. |
| **Persistence** | the cell's last Sentinel-1 image in the 30 days before issue (flooded, dry or none), mapped to the training-period flood frequency of that state. |
| **Gradient boosting (GBDT)** | scikit-learn `HistGradientBoostingClassifier` (200 iterations, learning rate 0.08, 31 leaves), one per lead, fitted per cell on the same days, labels and inputs as the network, plus a 5×5 mean of recent rain. Missing rain stays missing. |
| **Logistic regression** | the same features, standardised, with gaps zero-filled and flagged. |

On the 2026 blind test the network and gradient boosting tie at 3 days in 9 of
10 basins ([results](results_blind_2026_ext.md), [EMS basins](results_blind_2026_ems.md)):
the history inputs, not the architecture, carry the skill.
