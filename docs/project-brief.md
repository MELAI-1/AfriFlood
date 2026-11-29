# AfriFlood project brief

## One-page brief

**Problem.** Flood losses are high in many African settings, while dense,
high-quality gauge networks and consistent event labels are not available
everywhere. Satellite and reanalysis products provide broad coverage but have
different sampling, error, latency, and licensing characteristics. A model can
therefore appear skillful while exploiting place/time leakage, confusing missing
observations with dry conditions, or reporting overconfident probabilities.

**Research question.** Can a multimodal model forecast pixel/grid-cell flood risk
at 1, 3, and 7 days, with better spatial transfer and useful probability
calibration than climatology, persistence, and strong tabular/deep baselines,
under spatially blocked and temporally future evaluation in Africa? Does
performance and uncertainty remain acceptable in held-out Cameroon subregions
and controlled low-data / missing-input regimes?

**Scope.** The geographic sampling frame is continental Africa. Cameroon is the
primary deep case study, stratified into coastal/urban, riverine, and northern
Sahelian contexts. Global applicability is a hypothesis to test, not an outcome
to assert. If event-label coverage or valid forecast drivers do not support
continental evaluation, narrow the claim and document the sampling frame.

**Target.** For a defined grid cell and issue date, estimate the probability of a
pre-registered flood-impact/extent event within 1, 3, or 7 days. The paper must
define the event unit, threshold, attribution window, and spatial support before
training. Separate (a) event likelihood, (b) observed flood extent, and (c)
exposure; do not conflate population exposure with hazard.

**Scientific contribution.** A reproducible transfer and reliability benchmark:
harmonized event-aware labels with observation masks; spatial/temporal/country/
region holdouts; probabilistic scoring and calibration; low-data and
missing-modality stress tests; Cameroon-specific error reporting. A novel
architecture is secondary and only a contribution if robustly better than
well-tuned baselines.

**Primary users.** National disaster agencies, municipalities, humanitarian
organizations, insurers, local communities, and climate adaptation planners.
These groups have different thresholds and decision costs; an experimental
probability surface is not an official alert. Co-design, local-language
communication, provenance, accessibility, and alert validation are prerequisites
for deployment.

**Deliverable.** An open Python package, reproducible evaluation pipeline,
source and label provenance, artifact-backed API and dashboard, documentation,
and conference-ready evaluation. The repository code is Apache-2.0; each dataset
retains its provider terms. No source data or forecast weights are included.

**Success criteria.** (1) Strict leakage-resistant splits; (2) performance
reported with confidence intervals against all registered baselines; (3)
calibration and event-level false alarm/miss costs; (4) explicit coverage and
missingness analysis; (5) reproducible manifests and hashes; (6) no unsupported
Africa-wide operational claim. Numerical acceptance thresholds should be
registered after a label-quality and baseline pilot, before tuning the final
test set.

