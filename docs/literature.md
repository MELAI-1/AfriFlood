# Literature, novelty, and reading list

## Literature and novelty analysis

Research on global flood forecasting has demonstrated that learned models can
extend skill to ungauged watersheds, while operational systems and hydrological
forecasting methods provide important baselines. Remote-sensing flood mapping
adds event-extent evidence but observes only intermittently and can miss events
because of clouds, revisit timing, vegetation, and sensor geometry. In Africa,
these limitations interact with uneven station coverage and inconsistent
historical event reporting. Recent uncertainty research also shows that
forecasting uncertainty is not a single scalar: hydrometeorological forcing,
model structure, labels, calibration, and observation availability all matter.

AfriFlood's defensible gap is therefore **not** “the first multimodal model for
floods” or “the first AI flood forecaster.” It is a carefully scoped, open,
Africa-oriented transfer evaluation that treats label/observation availability,
calibration, and decision-relevant errors as first-class outcomes, including a
well-validated Cameroon case study. The existence, novelty, and feasibility of
that gap require a systematic search and consultation with regional experts
before paper submission.

Do not treat susceptibility mapping as forecasting, near-real-time satellite
extent as an event census, a global river-flow forecast as local urban
inundation, or a calibrated model as automatically safe. Maintain separate
prediction targets and compare systems on matched spatial support, timestamps,
and observation coverage.

## Five candidate novel contributions

1. A versioned, observation-aware flood event benchmark for selected African
   regions, with label provenance and explicit non-observation states.
2. Cross-country and cross-region evaluation with a preregistered Cameroon
   case-study protocol, spatial blocks, and future-time tests.
3. A missing-modality-aware probabilistic forecast with uncertainty decomposition
   and calibration evaluated under actual and simulated coverage gaps.
4. Decision-weighted evaluation of false alarms, missed events, lead time, and
   exposure, stratified by climate and data-availability regimes.
5. A reproducible open pipeline that links forecast cells to source lineage,
   caveats, and user-facing uncertainty rather than releasing an opaque risk map.

Each item is a hypothesis, not a novelty claim. Check prior work and present
negative or null results when appropriate.

## Ten papers to read first

The list prioritizes transferable hydrology, flood mapping, calibration, and
climate-AI evaluation. DOI links lead to bibliographic records; verify full text,
publication status, and exact methods before citing. The 2026 climate-AI review
was also present in the supplied workspace as `papers/s44163-026-01262-8.pdf`.

1. Nearing et al. (2024), “Global prediction of extreme floods in ungauged
   watersheds,” *Nature*. [doi:10.1038/s41586-024-07145-1](https://doi.org/10.1038/s41586-024-07145-1)
2. “Deep learning for cross-region streamflow and flood forecasting at a global
   scale” (2024), *The Innovation*. [doi:10.1016/j.xinn.2024.100617](https://doi.org/10.1016/j.xinn.2024.100617)
3. “Flood forecasting with machine learning models in an operational framework”
   (2022), *Hydrology and Earth System Sciences*. [doi:10.5194/hess-26-4013-2022](https://doi.org/10.5194/hess-26-4013-2022)
4. “Quantifying and reducing flood forecast uncertainty by the CHUP-BMA method”
   (2024), *Hydrology and Earth System Sciences*. [doi:10.5194/hess-28-2809-2024](https://doi.org/10.5194/hess-28-2809-2024)
5. “Perspective on uncertainty quantification and reduction in compound flood
   modeling and forecasting” (2022), *iScience*. [doi:10.1016/j.isci.2022.105201](https://doi.org/10.1016/j.isci.2022.105201)
6. “Integrating Satellite Images and Machine Learning for Flood Prediction and
   Susceptibility Mapping for the Case of Amibara, Awash Basin, Ethiopia” (2024),
   *Remote Sensing*. [doi:10.3390/rs16122163](https://doi.org/10.3390/rs16122163)
7. “Combining Machine Learning Models and Satellite Data of an Extreme Flood
   Event for Flood Susceptibility Mapping” (2025), *Water*. [doi:10.3390/w17182678](https://doi.org/10.3390/w17182678)
8. “Towards global flood mapping onboard low cost satellites with machine
   learning” (2021), *Scientific Reports*. [doi:10.1038/s41598-021-86650-z](https://doi.org/10.1038/s41598-021-86650-z)
9. “The State of the Art in Deep Learning Applications, Challenges, and Future
   Prospects: A Comprehensive Review of Flood Forecasting and Management” (2023),
   *Sustainability*. [doi:10.3390/su151310543](https://doi.org/10.3390/su151310543)
10. Houssein et al. (2026), “Advances in artificial intelligence for climate
    science methods applications and evaluation challenges,” *Discover
    Artificial Intelligence*. [doi:10.1007/s44163-026-01262-8](https://doi.org/10.1007/s44163-026-01262-8)

## Search and novelty checks before submission

- Search Google Scholar, Crossref/OpenAlex, Web of Science/Scopus where licensed,
  and arXiv for African, Cameroon, transfer, calibration, early-warning, and
  observation-bias studies.
- Search product-specific evaluation papers and published operational warning
  systems, not only neural architectures.
- Build a comparison table of target, spatial support, lead time, geography,
  labels, split design, uncertainty, calibration, and data assumptions.
- Check whether Cameroon agency or humanitarian operational datasets already
  exist and whether their use is permitted.
- Record the search date and queries in the paper supplement.

