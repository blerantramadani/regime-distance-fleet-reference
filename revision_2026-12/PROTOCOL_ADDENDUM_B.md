# Protocol addendum B: detection with a full-season normal model (R1.5)

Written on 9 December 2026 and frozen with its SHA-256 before any result of this addendum was computed.

**Reason.** Reviewer 1 (comment 5) asked to repeat the key comparison with a stronger normal model and a full-season training window. Part S7 of PROTOCOL.md did this for the spread comparison (M and L folds). The detection chronology of Part D still trains a ridge model on 14 May to 31 August 2015 with the meteorological temperature, which is quality-gated from 14 May 2015 12:00, so its normal model has not seen winter conditions.

**Fixed elements (as in PROTOCOL.md Part D).** 2015 base layer (SHA-256 checked against its manifest); tuning September, calibration October, test November-December 2015; eligibility gate; references (distance, midpoint unweighted, lower-median unweighted, C1); trimming at 4.5 robust scales with floor 0.25 and at least three peers; bandwidth grid and selection rule on September; persistent flag of three rows at most 20 min apart; anchors every second day from 2 November to 30 December; synthetic family F (steps and drifts of 1, 6 and 24 h, amplitudes -3 to +3 training scales); the 99.5% rule; the D1 alarm-budget rules (smallest quantile on the grid 0.9500-0.9995 whose October burden does not exceed 5, 10 or 20 episodes per 100 turbine-days, or 0.1, 0.2 or 0.5% flagged time).

**Configurations.**

- B0 Manuscript: meteorological temperature, ridge (alpha on September RMSE), training 14 May 12:00 to 31 August. This is a code check: the family-F detection, comparator differences, intervals and test burdens must reproduce `results_detect_2015/d1.csv` and `burden.csv` within 1e-9, otherwise the run stops.
- B1 Bridge: turbine-local outdoor temperature (as in the L folds) as covariate and regime descriptor, ridge, training 14 May 12:00 to 31 August. Separates the change of covariate from the change of window.
- B2 Full season: local temperature, ridge, training 1 January to 31 August 2015.
- B3 Full season, flexible model: local temperature, gradient boosting with the S7 specification (HistGradientBoostingRegressor, squared error, learning rate 0.05, at most 31 leaves, at least 50 rows per leaf, turbine as a categorical feature, random_state 0, rows after the robust ridge screen of S7, iterations chosen from 100, 300 and 1000 by September RMSE), training 1 January to 31 August 2015.

Descriptor standardisation uses the eligible training rows of each configuration.

**Outputs per configuration and target.** Normal-model RMSE in November-December; share of eligible test ambient values outside the training minimum-maximum; common-state point rate in the test months (median of eligible finite residuals with at least four turbines, centre and 99.5% threshold from October); median over turbines of the specific-state (distance) point rate under the 99.5% rule; change in test-month specific-state standard deviation, distance against midpoint unweighted; for the 99.5% rule and each D1 rule: realised test burden per reference, family-F detection per reference, distance minus each comparator with a 95% two-way bootstrap interval over turbines and anchors (2000 draws), and the median delay of detected shifts. Seeds: B0 uses the Part D seed (20261210 + 100 x target index) so that it reproduces; B1-B3 use 20270501 + 1000 x configuration + 100 x target index.

**Reporting.** Descriptive revision analysis, post hoc relative to the submitted study, without a decision rule. All configurations are reported for the three primary channels in an appendix table, and the main text states whether the direction of the locked-budget results under B2 and B3 agrees with the manuscript chronology. Main bearing and hydraulic oil are written to the result files only.
