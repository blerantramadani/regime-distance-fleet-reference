# Regime-distance fleet reference for label-free thermal condition assessment

Analysis code for the manuscript “Regime-Distance Fleet References for Label-Free Thermal Monitoring of Wind Turbines: Lower Residual Spread Does Not Guarantee Better Detection” by Blerant Ramadani, Vangel Fustić and Goce Dzambazovski (revised version; the submitted version was subtitled “Detection Depends on How Alert Rates Are Matched”).

The code compares each turbine's thermal normal-behaviour residual with a leave-one-turbine-out reference built from all eligible peers and weighted by Gaussian operating-regime distance. It evaluates the reference in chronological folds, separates fleet-common and turbine-specific states, and tests alert rates and detection with synthetic shifts, at fixed calibration quantiles, at matched persistent-alert rates, at matched alarm-episode frequencies and, in the revision, with alarm budgets fixed in a calibration month. A preregistered test repeats the main comparisons on 2021–2022 data from the same farm. No fault labels are used.

## Quick start with synthetic data

Use Python 3.9.6 in a fresh environment to match the analysis environment. From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

The [synthetic example](tests/test_synthetic.py) exercises the actual peer scorer and alarm logic with invented observations. It checks the weighted and unweighted medians, propagation of a target shift, peer eligibility and persistence across gaps. It reads no SCADA files. Reproducing the study estimates requires the restricted input tables described below.

## Data

The study uses 10-min SCADA data from 2015 and from April 2021 to April 2022 for the 16 turbines of the Bogdanci wind farm (North Macedonia), provided by AD Elektrani na Severna Makedonija (ESM). The data are confidential and are not part of this repository. They can be shared only with the prior written permission of ESM.

Both processed tables use the [same schema](docs/DATA_SCHEMA.md), neutral signal names and local standard time (UTC+01:00 year-round). Each directory below must contain `health_twin_base_v1.csv.gz` and its matching `health_twin_base_v1_manifest.json`.

| Period | Directory relative to repository root |
|---|---|
| 2015 | `data/research_layers/` |
| April 2021 to April 2022 | `confirmation_2021-2022/data/research_layers/` |

The site-specific database extraction and the operator's tag mapping remain confidential. The historical ambient-temperature audit records the evidence available at the time of that audit. The data schema records the subsequent operator clarification.

Folder names in this repository differ from those used during the analysis. The original protocols retain their historical folder names.

| Name in the protocols | Folder here |
|---|---|
| `Bogdanci_dataset/scripts/` | `scripts/` |
| `Korrigjimet_2026-09-18/` | `repairs_2026-09-18/` |
| `Placebo_2026-10-30/` | `posthoc_2026-10-30/placebo/` |
| `Chesterman_baza_2026-10-30/` | `posthoc_2026-10-30/fleet_median_baselines/` |
| `Chesterman_gain_2026-10-30/` | `posthoc_2026-10-30/gain_adjusted/` |
| `Zbulimi_F_2026-10-30/` | `posthoc_2026-10-30/detection/` |
| `Zbulimi_F2_2026-11-02/` | `posthoc_2026-11-02/matched_persistent_alert_rate/` |
| `Zbulimi_F3_2026-11-07/` | `posthoc_2026-11-07/matched_episode_frequency/` |
| `Konfirmimi_2021-2022/` | `confirmation_2021-2022/` |
| `Rishikimi_2026-12/` | `revision_2026-12/` |

The public scripts use the paths above and neutral signal names. The plotting code accepts local input paths, and the revision includes a command-line interface for the summaries. The runner hashes in the original protocols and verification files refer to the archived analysis copies. The [registered confirmation protocol](https://osf.io/vxqhk) and the [deviations log](confirmation_2021-2022/DEVIATIONS.md) document the 2021–2022 analysis. Figure 1 is a workflow diagram. Its drawing script is outside the scope of the analysis code.

The prefix `health_twin` in script names is a historical project label. The method estimates fleet and turbine residual states offline (Section 4.4 of the revised manuscript).

## Requirements

The analyses used Python 3.9.6, NumPy 2.0.2 and pandas 2.3.3. The gradient-boosting models use scikit-learn 1.6.1, and the figures use Matplotlib 3.9.4. The [requirements file](requirements.txt) pins these versions.

## Structure

Section, table and figure numbers in this table refer to the submitted version, except in the `revision_2026-12/` row.

| Folder | Content |
|---|---|
| `scripts/` | Normal-behaviour model, regime-distance reference, rolling-origin folds, sequential ablation, expanded ridge grid, alert experiments, synthetic tests and the data-quality audits |
| `repairs_2026-09-18/` | Calendar repair of the M2 bootstrap, matched-median sensitivity and common-state support revision, run under the protocol in that folder |
| `posthoc_2026-10-30/` | Permuted-weight placebo, fleet-median baselines, gain-adjusted comparison and detection at a fixed calibration quantile, each with the protocol written before it was run; `detection/diagnostics/` holds the threshold-tail and threshold-scale checks of Section 3.6 |
| `posthoc_2026-11-02/` | Detection at matched persistent-alert rates (2015 and 2021–2022), the extra checks of Section 3.6 and the Figure 7 script |
| `posthoc_2026-11-07/` | Detection at matched alarm-episode frequencies (2015 and 2021–2022) |
| `confirmation_2021-2022/` | Preregistered protocol, deviations log and the runners for hypotheses H1–H4 |
| `figures/` | Script for the figures of the submitted version (Figures 2–6 and A1–A3 there) |
| `revision_2026-12/` | Analyses added in the revision, run under the protocol and the two addenda in that folder, each written and hashed before its run: spread robustness (trim, distance metric, descriptors, gate, effective peers, power ramps, wind direction), placebo with 1000 permutations, fleet size, gradient boosting, alarm budgets fixed in calibration, other shift types, full-season normal model and the descriptive 2021–2022 analyses. `make_tables.py` rebuilds the numeric tables of the revised manuscript and compares them with the LaTeX source; `make_figures_alerts.py` draws Figures A5 and A6 |

Use a fresh working directory. Several runners refuse to overwrite existing results. Some diagnostics and figure scripts replace their previous outputs. Keep input files, manifests and generated results private.

## Run order

Run the steps in order from the repository root in the same shell. Use the same Python environment throughout. The 2021–2022 layer must be at the location shown below because the revision runner also reads this location directly.

```bash
LAYER_2122="confirmation_2021-2022/data/research_layers/health_twin_base_v1.csv.gz"
```

1. Data-quality audits:

   ```bash
   python3 scripts/audit_health_meteorological_gate.py
   python3 scripts/audit_local_ambient_proxy.py
   python3 scripts/audit_health_twin_covariate_support.py
   ```

2. Rolling-origin folds, sequential ablation and ridge sensitivity for both temperature sources.

   ```bash
   for protocol in independent local
   do
       python3 scripts/run_health_twin_rolling_ablation_v1.py --protocol ${protocol} --output-dir data/experiment_results/health_twin_rolling_ablation_${protocol}_v1
       python3 scripts/run_health_twin_trim_distance_ablation.py --protocol ${protocol} --reference-dir data/experiment_results/health_twin_rolling_ablation_${protocol}_v1 --output-dir data/experiment_results/health_twin_trim_distance_ablation_${protocol}_v1
       python3 scripts/run_health_twin_alpha_boundary_sensitivity_v1.py --protocol ${protocol} --reference-dir data/experiment_results/health_twin_trim_distance_ablation_${protocol}_v1 --output-dir data/experiment_results/health_twin_alpha_boundary_sensitivity_${protocol}_v1
   done
   ```

3. Nested alert experiment:

   ```bash
   python3 scripts/run_health_twin_alert_stability_v1.py --output-dir data/experiment_results/health_twin_alert_stability_v1
   python3 scripts/run_health_twin_all_peer_alert_stability_v2.py --output-dir data/experiment_results/health_twin_all_peer_alert_stability_v2
   ```

4. Repairs and support sensitivities of 18 September 2026:

   ```bash
   python3 repairs_2026-09-18/run_thermal_checks.py --part rolling
   python3 repairs_2026-09-18/run_thermal_checks.py --part common
   python3 repairs_2026-09-18/correct_all_m2_contrasts.py
   python3 repairs_2026-09-18/update_expanded_alpha.py
   ```

5. Synthetic tests on the states of step 3. The first two commands give the state-separation results with the original and the adopted (at least four eligible turbines) common-state definition; the last two give the sustained-alert sensitivity with the original states and with the adopted definition:

   ```bash
   V2=data/experiment_results/health_twin_all_peer_alert_stability_v2
   python3 scripts/run_health_twin_all_peer_state_separation_v2.py --scores $V2/test_alert_states.csv.gz --residual-frames $V2/test_residual_frames.csv.gz --source-provenance $V2/provenance.json --output-dir data/experiment_results/synthetic_state_original
   python3 scripts/run_health_twin_all_peer_state_separation_eligible_min4.py --scores $V2/test_alert_states.csv.gz --residual-frames $V2/test_residual_frames.csv.gz --source-provenance $V2/provenance.json --output-dir data/experiment_results/synthetic_state_adopted
   python3 scripts/run_health_twin_synthetic_alert_sensitivity.py --input-dir $V2 --output-dir data/experiment_results/health_twin_all_peer_synthetic_alert_sensitivity_v2 --artifact-name health_twin_all_peer_synthetic_alert_sensitivity_v2 --deterministic-provenance
   mkdir -p data/experiment_results/synthetic_alert_adopted_inputs
   cp $V2/calibration_alert_states.csv.gz $V2/test_alert_states.csv.gz $V2/provenance.json data/experiment_results/synthetic_alert_adopted_inputs/
   cp repairs_2026-09-18/common/common_eligible_min4_calibration.csv.gz data/experiment_results/synthetic_alert_adopted_inputs/calibration_common_alert_states.csv.gz
   cp repairs_2026-09-18/common/common_eligible_min4_test.csv.gz data/experiment_results/synthetic_alert_adopted_inputs/test_common_alert_states.csv.gz
   python3 scripts/run_health_twin_synthetic_alert_sensitivity.py --input-dir data/experiment_results/synthetic_alert_adopted_inputs --output-dir data/experiment_results/synthetic_alert_adopted --artifact-name health_twin_synthetic_alert_sensitivity_v0_7_eligible_min4 --deterministic-provenance
   ```

6. Post hoc analyses of 30 October 2026:

   ```bash
   python3 posthoc_2026-10-30/placebo/run_placebo.py
   python3 posthoc_2026-10-30/fleet_median_baselines/run_chesterman.py
   python3 posthoc_2026-10-30/gain_adjusted/run_gain.py
   python3 posthoc_2026-10-30/detection/run_detection.py
   ```

   They read the outputs of steps 2–4 and write to a `results/` folder next to each script. The two diagnostics write their tables next to themselves:

   ```bash
   python3 posthoc_2026-10-30/detection/diagnostics/diag_tails.py
   python3 posthoc_2026-10-30/detection/diagnostics/diag_thr_scale.py
   ```

7. Preregistered confirmation on 2021–2022 data. The second command checks the confirmation runner against the 2015 local-temperature folds.

   ```bash
   python3 confirmation_2021-2022/code/run_h1_h2.py --data "$LAYER_2122" --folds N --out confirmation_2021-2022/results/h1_h2
   python3 confirmation_2021-2022/code/run_h1_h2.py --data data/research_layers/health_twin_base_v1.csv.gz --folds L2015 --check data/experiment_results/health_twin_trim_distance_ablation_local_v1 --out confirmation_2021-2022/results/h1_h2_check_2015 --no-placebo
   python3 confirmation_2021-2022/code/run_h3_h4.py --data "$LAYER_2122" --out confirmation_2021-2022/results/h3_h4
   ```

8. Detection at matched persistent-alert rates (after steps 6 and 7), then the extra checks and Figure 7:

   ```bash
   python3 posthoc_2026-11-02/matched_persistent_alert_rate/run_f2_2015.py
   python3 posthoc_2026-11-02/matched_persistent_alert_rate/run_f2_2021_2022.py --data "$LAYER_2122"
   python3 posthoc_2026-11-02/matched_persistent_alert_rate/extra_checks.py
   python3 posthoc_2026-11-02/matched_persistent_alert_rate/make_figure7.py
   ```

9. Detection at matched alarm-episode frequencies (after step 8):

   ```bash
   python3 posthoc_2026-11-07/matched_episode_frequency/run_f3_2015.py
   python3 posthoc_2026-11-07/matched_episode_frequency/run_f3_2021_2022.py --data "$LAYER_2122"
   ```

   Steps 8 and 9 write to `results_2015/` and `results_2021_2022/` next to the scripts and check that they reproduce the earlier analyses before any contrast is computed.

10. Figures 2–6 and A1–A3. The script reads the outputs of steps 2–5; `--synthetic-root` is the folder `data/experiment_results/synthetic_alert_adopted` of step 5:

    ```bash
    python3 figures/make_figures.py --synthetic-root data/experiment_results/synthetic_alert_adopted --output-dir figures/output
    ```

11. Revision analyses (after steps 1–10). `run_detect_2122.py` reads the 2021–2022 table from `confirmation_2021-2022/data/research_layers/health_twin_base_v1.csv.gz`, with its manifest next to it:

    ```bash
    python3 revision_2026-12/run_spread.py --part variants
    python3 revision_2026-12/run_spread.py --part placebo
    python3 revision_2026-12/run_spread.py --part subsets
    python3 revision_2026-12/run_spread.py --part gb
    python3 revision_2026-12/run_detect_2015.py
    python3 revision_2026-12/run_detect_2122.py
    python3 revision_2026-12/run_detect_fullseason.py
    PYTHONPATH=scripts python3 revision_2026-12/run_n_descriptive.py --data "$LAYER_2122" --out revision_2026-12/results_n_descriptive
    python3 revision_2026-12/summarise.py d2015
    python3 revision_2026-12/summarise.py d2015_more
    python3 revision_2026-12/summarise.py d2122
    python3 revision_2026-12/make_figures_alerts.py --out revision_2026-12/figures
    ```

    The runners write their results to `results_*` folders under `revision_2026-12/`. The summaries read these outputs. Calling `summarise.py` without arguments prints all three summaries.

12. Optional manuscript check. Set `TEX_DIR` to the directory containing the revised manuscript files `body_front.tex`, `body_back.tex` and `body_appendix.tex`. The LaTeX sources are separate from this repository.

    ```bash
    python3 revision_2026-12/make_tables.py --tex "${TEX_DIR:?Set TEX_DIR to the manuscript source directory}"
    ```

    The checker compares the expected rows in nine tables with the manuscript. It returns a nonzero exit status on a mismatch. It does not verify prose or recompute the models.

## Reproduction check

**Original analysis, 9 November 2026.** A clean-copy run using confidential tables with neutral signal names compared 122 outputs. The comparison log marked 115 as passing its checks. Six had numerical differences and one had different column names. The numerical differences involved a validation grid, daily statistics and trim-stage bootstrap summaries. This run preceded the December revision.

**Revision, 13 December 2026.** Using saved analysis outputs with neutral target labels, we checked the repository's table script against the revised LaTeX source. All 69 rows across nine numerical tables agreed. We also regenerated Figures A5 and A6 from saved outputs and matched both archived PDFs byte for byte. These checks cover the reporting stage. A full rerun of the December pipeline from confidential input tables was outside their scope.

See the [change log](CHANGELOG.md) for revision notes and [citation metadata](CITATION.cff) for software attribution.

## Licence

MIT, see [LICENSE](LICENSE).
