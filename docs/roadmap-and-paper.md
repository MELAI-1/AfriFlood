# 30-day execution plan and conference paper

## Thirty-day execution plan

| Days | Work | Exit criteria |
|---|---|---|
| 1–3 | Confirm research question, decision context, event definition, partner contacts, spatial grid, and data access constraints. | Written target protocol; source and license checklist; risks reviewed with domain users. |
| 4–6 | Audit open source coverage and temporal overlap over Africa/Cameroon; prototype label availability and observation masks. | Coverage report with no assumed local dataset; go/no-go for broad versus narrowed geography. |
| 7–9 | Define event adjudication, independent negative evidence, sampling, and quality grades. Seek Cameroon validation access. | Label handbook and versioned sample inventory; unresolved access clearly documented. |
| 10–12 | Implement geospatial metadata manifest, stable grid, harmonization checks, spatial/temporal split generator, and leakage tests. | Unit tests prevent event/block leakage and future features. |
| 13–15 | Build transparent baselines: climatology, persistence, logistic regression, Random Forest/XGBoost. | Reproducible baseline runs with per-region denominators and artifact metadata. |
| 16–18 | Train and tune one neural sequence/spatial baseline using validation folds only. | Training logs and compute budget; holdout untouched. |
| 19–21 | Run held-out country/region and Cameroon experiments; perform low-data and missingness sweeps. | Results table with sample counts, uncertainty, and subgroup metrics. |
| 22–24 | Add calibration, bootstrap confidence intervals, false-alarm/miss analysis, and event case reviews. | Reliability diagrams, calibration tables, limitations reviewed with local experts. |
| 25–26 | Build artifact-backed API/dashboard integration and test stale/missing artifact behavior. | Reproducible Docker build and explicit unavailable state. |
| 27–28 | Robustness, data-license audit, error analysis, ablation, reproducibility rerun. | Frozen result bundle, source attributions, split and config hashes. |
| 29–30 | Draft paper and supplement; seek independent review and determine venue fit. | Paper draft contains only supported claims; release checklist complete. |

This schedule is a sequence for a first month, not a promise that data agreements,
labels, or robust results can be completed in 30 days. If local labels or
partner review are unavailable, narrow claims and prioritize dataset-quality
and baseline feasibility work.

## Conference paper plan

### Working title

**Reliable Cross-Region Flood-Risk Forecasting in Data-Sparse African Settings:
An Observation-Aware Benchmark and Cameroon Case Study**

### Core claims (only if supported)

1. A transparent, versioned evaluation protocol can measure transfer and
   reliability across explicitly defined African regions.
2. A proposed multimodal method improves a predeclared skill/calibration metric
   over matched baselines on held-out regions, with uncertainty intervals.
3. Missingness and label/observation availability explain a measurable portion
   of performance variation; Cameroon results expose both strengths and failure
   modes.

No claim of continent-wide operational readiness or generalized performance is
made without representative cross-regional tests and independent validation.

### Outline

1. **Abstract:** question, data scope, split design, methods, quantitative
   results, and cautious conclusion.
2. **Introduction:** user need and limits of sparse gauges; contribution stated
   as benchmark/reliability/transfer evidence.
3. **Related work:** global flood forecasting, remote-sensing event mapping,
   Africa hydrology/early warning, calibration and missing-data robustness.
4. **Data and labels:** source products, licensing, spatial/temporal support,
   event adjudication, observation masks, partner validation, sampling bias.
5. **Methods:** target and horizons, baselines, proposed model, training,
   calibration, uncertainty intervals, compute budget.
6. **Evaluation:** spatial blocks, future-time test, leave-one-country/region
   out, Cameroon deep case, low-data and missing-modality stress tests.
7. **Results:** overall and subgroup metrics; calibration, ablations, event-level
   false alarms/misses, uncertainty and coverage.
8. **Discussion:** transfer boundaries, label error, data sparsity, decision
   costs, limitations, and operational prerequisites.
9. **Conclusion:** evidence-supported scope only.
10. **Supplement:** source manifest, split IDs where legally possible,
    evaluation code, complete hyperparameters, per-event cases, license review.

### Venue strategy

- **First target:** NeurIPS Climate Change AI Workshop for an early, transparent
  methods/evaluation contribution, subject to that year's call and timeline.
- **Journal / Earth-science route:** AGU Fall Meeting or EGU General Assembly for
  hydrologic interpretation, stakeholder relevance, and regional validation.
- **Main ML conference (NeurIPS/ICML/ICLR/KDD):** pursue only if the work offers a
  generalizable methodological or benchmark contribution, strong baselines,
  rigorous external/held-out evaluation, and sufficient label evidence. A
  regional application alone may not satisfy these venues.

Before submitting, confirm venue scope, page format, reproducibility rules,
ethics/data policies, and calendar. Include regional collaborators as
co-authors when they meet authorship criteria; do not treat data access as a
substitute for meaningful collaboration.

