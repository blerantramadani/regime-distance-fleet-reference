# Revision analyses for wind-4743145 (protocol)

**Status.** Written on 9 December 2026, after the three review reports were received and before any revision analysis was written or run. All analyses below are post hoc with respect to the submitted manuscript. They answer specific reviewer requests (R1 = Reviewer 1, R2 = Reviewer 2, R3 = Reviewer 3). Every result is reported whatever its direction. No multiplicity adjustment is applied.

**Unchanged from the manuscript unless stated:** data layers (2015 and 2021–2022), eligibility gate, chronologies (M1–M4, L1–L5, nested alert chronology, H3/H4 chronology), normal-model features, ridge grid and training trim, descriptor standardisation, bandwidth grid and selection rule, contemporaneous trim (4.5 × max(1.4826·MAD, median peer training scale, 0.25), at least three peers), lower weighted median for the distance reference, persistence rule (three consecutive point exceedances on rows at most 20 min apart), synthetic scenario set of Section 2.4.7 (step and drift; 1, 6, 24 h; ±1, ±2, ±3 training residual scales; 30 anchors), and the two-way turbine × date bootstrap of Section 2.4.8 (2000 draws, interval only if at least 95 % of draws are finite).

Primary channels: gear oil, generator bearing G, generator bearing R. Main bearing and hydraulic oil are reported descriptively.

References compared: distance (trimmed, Gaussian, lower weighted median); unweighted midpoint median with the same trim (as in the manuscript); unweighted **lower** median with the same trim ("harmonized"); C1 (self-inclusive fleet median of residuals).

## Part S. Spread robustness (M1–M4 primary, L1–L5 secondary)

Statistic: percentage change in the population standard deviation of the specific state, distance against the trimmed unweighted references, with the seven-day calendar-block bootstrap (2000 draws). Bandwidth is re-selected on the validation month with the manuscript rule whenever the reference definition changes; the ridge alpha is the locked manuscript value unless the training data change.

- **S0 Reproduction.** The base configuration must reproduce the manuscript spreads to within 1e-9 before any variant is read.
- **S1 Effective peers (R1.6, R2.6).** Per fold and target: 5th, 25th and 50th percentiles of n_eff over scored rows; share of scored rows with n_eff ≥ 3 and ≥ 5; scored rows as a share of eligible rows.
- **S2 Trim (R1 minor, R2.6).** Trim multiplier 3.5 and 6.0 (base 4.5); scale floor 0.10 and 0.50 (base 0.25); one change at a time.
- **S3 Mahalanobis distance (R1.6).** Descriptors whitened with the covariance of eligible training rows (after the usual standardisation).
- **S4 Descriptor ablation (R1.6).** Leave out one group at a time: power; wind speed; rotational speeds (generator and main shaft); pitch (mean and spread); ambient temperature.
- **S5 Wind direction (R1.6, R1 questions).** (a) Add sin and cos of the nacelle position as two further descriptors. (b) Descriptive: the base spread contrast stratified by independent-meteorology wind-direction octant (M folds only, where the signal passes the quality gate).
- **S6 Relaxed gate (R1.6).** Remove the power-reference condition (≥ 2200 kW); all other gates kept. Alpha and bandwidth re-selected on the validation month. Report retained rows relative to the base gate.
- **S7 Flexible normal model (R1.5, R1 questions).** HistGradientBoostingRegressor (squared loss, learning rate 0.05, at most 31 leaf nodes, minimum 50 samples per leaf, random_state 0) on the same 14 features plus the turbine label as a categorical feature, fitted on the rows kept by the manuscript's initial ridge training trim. The number of iterations is chosen from {100, 300, 1000} by validation RMSE. Residual scales come from the fitted model's training residuals. All M and L folds; L4 and L5 train on January to September and January to October.
- **S8 Placebo with 1000 permutations (R1.7).** As in the manuscript, with 1000 permutations; p = (1 + k) / 1001.
- **S9 Fleet size (R1 questions).** For each M fold and primary target, 20 random subsets of 5 and of 10 turbines (seed 20261209 + fold, target and size offsets). Peers and scored turbines are restricted to the subset; bandwidth re-selected within the subset. Report the median and range of the spread change over subsets.
- **S10 Thermal lag (R3.3).** In the M test months, rows are binned by the absolute change in active power from the previous contiguous row (< 100, 100–300, 300–600, ≥ 600 kW). Per bin: standard deviation of the raw normal-model residual and of the unweighted and distance specific states, and their ratio to the raw residual.

## Part D. Detection

Chronologies: the 2015 nested alert chronology (calibration October, test November–December) and, where stated, the 2021–2022 H3 chronology (calibration November 2021, test December 2021–April 2022).

- **D1 Calibration-locked alarm burden (R2.1, R1.2).** For each reference, a single quantile q is chosen on the grid 0.9500, 0.9505, …, 0.9995 as the smallest q whose pooled **calibration-month** rate does not exceed the target; per-turbine thresholds are then the q-quantiles of the absolute deviation from the calibration centre and are locked. Targets: episode frequency 5, 10 and 20 episodes per 100 scored turbine-days, and persistent-alert rate 0.1, 0.2 and 0.5 % of scored rows. In the test period report, per reference: realised episode frequency and persistent-alert rate without injection, detection and excess detection over the scenario set (all scored windows), and the median detection delay (minutes from window start to the first persistent-flag row, detected windows only). Contrasts distance minus each comparator with the two-way bootstrap. Both chronologies. Seeds 20261210 + 100·target + 10000·target-type index (+ 50000 for 2021–2022).
- **D2 Harmonized median in the matched curves (R2.2).** The F2 and F3 analyses (2015 and 2021–2022, both rules for 2021–2022) are repeated with the unweighted lower median added as a comparator; all other settings and seeds as in F2 and F3.
- **D3 Joint day-block bootstrap (R2.4, R1.7).** For the 2015 F2 and F3 matched contrasts: resample seven-day blocks of test days (all turbines together), recompute both the background rates and the detection curves from the resampled days, re-match and recompute the contrasts in each draw. 2000 draws; report the interval and the share of finite draws. Seed 20261211 + 100·target.
- **D4 Synthetic extensions (R1.4, R3.4).** 2015 chronology, references and rules as in D1 plus the manuscript's October 99.5th percentile rule. (a) Amplitudes reported in °C (per-turbine training scale × amplitude; median per target). (b) Detection delay for the manuscript scenarios. (c) Slow drifts of 72 h and 168 h with the same final amplitudes (anchors whose window ends by 31 December). (d) Load-dependent heating: shift = amplitude × training scale × clip((P/2300 − 0.5)/0.5, 0, 1), i.e. zero below half rated power and full at rated power, as 6 h and 24 h steps and drifts.
- **D5 Faults that change the descriptors (R2.5).** 2015 chronology, 6 h and 24 h windows: the target turbine's descriptors are changed as for a derating (active power × 0.8 and pitch mean + 3°, in raw units before standardisation) together with a temperature shift of 1–3 training scales. Report the share of window rows that stay scored under the recorded gate, the change in n_eff and in the weight share of the five nearest peers for the target, and detection under the manuscript rule.
- **D6 Persistence of six rows (R1 minor).** The manuscript rule and D1 with six consecutive exceedances (60 min) instead of three, 2015 chronology.

## Reproduction checks

S0 as above. D1–D6 must reproduce the manuscript F results at q = 0.995 (detection rates and evaluable counts) before any new contrast is read; D2 must reproduce the F2/F3 curves of the existing comparators to within 1e-9.

## Outputs

New scripts and a separate results folder per part, with a `verification.json` holding input, runner and protocol hashes. Nothing existing is overwritten. The SHA-256 of this protocol is recorded in `PROTOCOL.sha256` before any runner is written.
