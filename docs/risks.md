# Risks, mitigations, and rejection analysis

## Five project risks and mitigations

1. **Biased/incomplete flood labels.** Satellite products miss events and
   reported archives overrepresent severe or urban events. Maintain source-level
   observation masks, label grades, multi-source adjudication, event-level
   sampling, and error bars; never treat unobserved as negative.
2. **Spatial/temporal leakage.** Nearby tiles, duplicated events, or reanalysis
   fields can leak location/future information. Split blocks and events before
   preprocessing; use strict issue-time feature availability; add automated
   leakage assertions.
3. **False confidence in transfer.** Continental averages can hide poor regional
   performance. Use leave-one-country/region-out tests, climate/season strata,
   low-data stress tests, confidence intervals, and restrict claims to tested
   populations.
4. **Licensing, access, and continuity.** Terms differ by product and CHIRPS
   versions change. Store a per-product terms snapshot and exact version; request
   permission where unclear; avoid redistributing restricted datasets; maintain
   alternate sources only as prespecified sensitivity analyses.
5. **Harm from false alarms or missed events.** A map can be mistaken for an
   official warning or used against communities. No autonomous alerting;
   communicate uncertainty and data freshness; co-design thresholds and
   escalation with authorized agencies; document non-use and incident policy.

## Five plausible reasons a paper could be rejected

1. The novelty is incremental relative to global flood forecasting, hydrologic
   baselines, or existing African studies.
2. Event labels are too sparse, biased, or weakly validated to support forecast
   claims or geographic conclusions.
3. Splits leak spatial/event/time information, or the test set is not independent.
4. The study measures susceptibility or retrospective detection while describing
   it as 1/3/7-day forecasting; forecast inputs may include hindsight fields.
5. Results lack calibrated uncertainty, competitive tuned baselines, decision-
   relevant metrics, or robust region/season/data-availability error analysis.

