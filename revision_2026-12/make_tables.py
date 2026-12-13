"""Regenerate the numeric tables of the revised manuscript from the result files and
check them, row by row, against the LaTeX source.

    python3 make_tables.py --tex <folder with body_front.tex, body_back.tex, body_appendix.tex> [--write tables_generated.tex]

Read-only on all result folders. Exits with status 1 if any table row differs.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
EXP = ANALYSIS / "data" / "experiment_results"

PRIMARY = ["gear_oil_temp_mean", "gen_bearing_g_temp_mean", "gen_bearing_r_temp_mean"]
ALL5 = PRIMARY + ["main_bearing_temp_mean", "hydraulic_oil_temp_mean"]
NAME = {"gear_oil_temp_mean": "Gear oil", "gen_bearing_g_temp_mean": "Generator bearing G", "gen_bearing_r_temp_mean": "Generator bearing R",
        "main_bearing_temp_mean": "Main bearing", "hydraulic_oil_temp_mean": "Hydraulic oil"}
NAME_T3 = {**NAME, "main_bearing_temp_mean": "Main bearing (exploratory)", "hydraulic_oil_temp_mean": "Hydraulic oil (comparison)"}


def s(x, d=2, plus=True):
    """Signed number in the manuscript style: $-$1.23 / $+$1.23 (plus=False: 1.23)."""
    v = round(float(x), d) + 0.0  # turns -0.0 into 0.0
    if v < 0:
        return f"$-${abs(v):.{d}f}"
    return f"$+${v:.{d}f}" if plus else f"{v:.{d}f}"


def ci(p, lo, hi, d=2):
    return f"{s(p, d)} ({s(lo, d, False)} to {s(hi, d, False)})"


def count(series, cond):
    return f"{int(cond(series).sum())}/{len(series)}"


# ----------------------------------------------------------------------------- tables
def table_spread():
    v = pd.read_csv(HERE / "results_spread/variants/spread_variants.csv")
    b = v[v.variant == "base"]
    rows = []
    for t in ALL5:
        m = b[(b.protocol == "independent") & (b.target == t)]
        l = b[(b.protocol == "local") & (b.target == t)]
        rows.append((NAME_T3[t], [f"{s(m.vs_midpoint_pct.median())} ({s(m.vs_midpoint_pct.min())} to {s(m.vs_midpoint_pct.max())})",
                                  count(m.vs_midpoint_pct, lambda x: x < 0), count(m.vs_midpoint_ci_high, lambda x: x < 0),
                                  s(m.vs_lower_pct.median()), count(m.vs_lower_ci_high, lambda x: x < 0),
                                  s(l.vs_lower_pct.median()), count(l.vs_lower_pct, lambda x: x < 0)]))
    return "tab:spread", rows


def table_robust():
    v = pd.read_csv(HERE / "results_spread/variants/spread_variants.csv")
    v = v[v.protocol == "independent"]
    gb = pd.read_csv(HERE / "results_spread/gb/gradient_boosting.csv")
    gb = gb[gb.protocol == "independent"]
    sub = pd.read_csv(HERE / "results_spread/subsets/fleet_subsets.csv")

    def cell(frame, t):
        x = frame[frame.target == t]
        return f"{s(x.vs_midpoint_pct.median())}\\% ({count(x.vs_midpoint_pct, lambda y: y < 0)}; {count(x.vs_midpoint_ci_high, lambda y: y < 0)})"

    def med(frame, t):
        return s(frame[frame.target == t].vs_midpoint_pct.median())

    rows = []
    for label, var in [("Manuscript configuration", "base"), ("Mahalanobis distance", "mahalanobis"),
                       ("Without power descriptor", "drop_power"), ("Without wind speed", "drop_wind"),
                       ("Without rotational speeds", "drop_speeds"), ("Without pitch", "drop_pitch"),
                       ("With nacelle direction", "nacelle_direction"), ("Without power-reference gate", "gate_relaxed")]:
        rows.append((label, [cell(v[v.variant == var], t) for t in PRIMARY]))
    rows.insert(1, ("Trim cut 3.5 / 6.0 scales", [f"{med(v[v.variant == 'trim_3.5'], t)} / {med(v[v.variant == 'trim_6.0'], t)}\\%" for t in PRIMARY]))
    rows.append(("Gradient-boosting normal model", [cell(gb, t) for t in PRIMARY]))
    for size in (10, 5):
        x = sub[sub.fleet_size == size]
        rows.append((f"Sub-fleets of {size} turbines (median of 80)", [f"{med(x, t)}\\%" for t in PRIMARY]))
    return "tab:robust", rows


def table_baselines():
    c = pd.read_csv(ANALYSIS / "posthoc_2026-10-30/fleet_median_baselines/results/chesterman_fold_effects.csv")
    g = pd.read_csv(ANALYSIS / "posthoc_2026-10-30/gain_adjusted/results/gain_adjusted_effects.csv")
    c, g = c[c.protocol == "independent"], g[g.protocol == "independent"]
    rows = []
    for t in PRIMARY:
        ct, gt = c[c.target == t], g[g.target == t]
        rows.append((NAME[t], [s(ct.distance_vs_fleet_raw_pct.median()), s(ct.distance_vs_fleet_residual_pct.median()),
                               f"{gt[gt.delta_scales == 1].gain_C1.median():.3f}",
                               s(gt[gt.delta_scales == 1].adjusted_distance_vs_C1_pct.median()),
                               s(gt[gt.delta_scales == 2].adjusted_distance_vs_C1_pct.median())]))
    return "tab:baselines", rows


def table_detection():
    d = pd.read_csv(ANALYSIS / "posthoc_2026-10-30/detection/results/detection_decision.csv")
    d = d[d.variant == "q995"]
    rows = []
    for t in PRIMARY:
        r = d[d.target == t].iloc[0]
        rows.append((NAME[t], [f"{int(r.evaluable):,}", f"{r.detection_distance_pct:.2f}", f"{r.detection_static_trim_pct:.2f}",
                               f"{r.detection_fleet_median_residual_pct:.2f}",
                               ci(r.distance_minus_static_trim_pp, r.ci_low_vs_static_trim, r.ci_high_vs_static_trim),
                               ci(r.distance_minus_C1_pp, r.ci_low_vs_C1, r.ci_high_vs_C1)]))
    return "tab:detection", rows


def table_locked():
    d15 = pd.read_csv(HERE / "results_detect_2015/d1.csv")
    b15 = pd.read_csv(HERE / "results_detect_2015/burden.csv")
    d22 = pd.read_csv(HERE / "results_detect_2122/d1.csv")
    b22 = pd.read_csv(HERE / "results_detect_2122/burden.csv")
    rows = []
    for t in PRIMARY:
        for label, rule, typ, level in [("5 episodes", "episodes_5", "episodes", 5.0), ("10 episodes", "episodes_10", "episodes", 10.0),
                                        ("0.2\\% flagged", "rate_0.2", "rate", 0.2)]:
            x15 = d15[(d15.target == t) & (d15.family == "F") & (d15.rule == rule) & (d15.comparator == "static_trim")].iloc[0]
            bb15 = b15[(b15.target == t) & (b15.rule == rule)].set_index("reference").test_episodes_per_100_turbine_days
            x22 = d22[(d22.target == t) & (d22.rule == "fixed") & (d22.type == typ) & (d22.level == level) & (d22.comparator == "static_trim")].iloc[0]
            bb22 = b22[(b22.target == t) & (b22.rule == "fixed") & (b22.type == typ) & (b22.level == level)].set_index("reference").test_episodes_per_100_turbine_days
            rows.append((f"{NAME[t]}|{label}", [f"{bb15['distance']:.1f} / {bb15['static_trim']:.1f}", ci(x15.point, x15.ci_low, x15.ci_high),
                                                f"{bb22['distance']:.1f} / {bb22['static_trim']:.1f}", ci(x22.point, x22.ci_low, x22.ci_high)]))
    return "tab:locked", rows


def table_rmse():
    f = pd.read_csv(EXP / "health_twin_rolling_ablation_independent_v1/fold_target_method_results.csv")
    f = f[f.method == f.method.iloc[0]]
    rows = []
    for t in ALL5:
        x = f[f.target == t]
        rows.append((NAME[t], [f"{x.normal_model_test_rmse.median():.3f}",
                               f"{x.normal_model_test_rmse.min():.3f}--{x.normal_model_test_rmse.max():.3f}",
                               f"{x.normal_model_test_mae.median():.3f}", count(x.normal_model_alpha_boundary, lambda y: y.astype(bool))]))
    return "tab:3", rows


def table_f2():
    f2 = pd.read_csv(ANALYSIS / "posthoc_2026-11-02/matched_persistent_alert_rate/results_2015/f2_matched_contrasts.csv")
    f3 = pd.read_csv(ANALYSIS / "posthoc_2026-11-07/matched_episode_frequency/results_2015/f3_matched_contrasts.csv")
    h = pd.read_csv(HERE / "results_detect_2015/d2_contrasts.csv")
    f2, f3, h = f2[f2.measure == "detection"], f3[f3.measure == "detection"], h[h.measure == "detection"]
    spec = [("gear_oil_temp_mean", "rate", 0.1), ("gear_oil_temp_mean", "rate", 0.2), ("gear_oil_temp_mean", "episodes", 5.0),
            ("gear_oil_temp_mean", "episodes", 10.0), ("gear_oil_temp_mean", "episodes", 20.0),
            ("gen_bearing_g_temp_mean", "rate", 0.2), ("gen_bearing_g_temp_mean", "rate", 1.0), ("gen_bearing_g_temp_mean", "episodes", 10.0),
            ("gen_bearing_g_temp_mean", "episodes", 20.0), ("gen_bearing_r_temp_mean", "rate", 1.0), ("gen_bearing_r_temp_mean", "episodes", 20.0)]
    rows = []
    for t, axis, level in spec:
        if axis == "rate":
            src, col, label = f2, "alarm_rate_pct", f"{level:g}\\% flagged"
        else:
            src, col, label = f3, "episodes_per_100_turbine_days", f"{level:g} episodes"
        cells = []
        for comp in ["static_trim", None, "fleet_median_residual"]:
            if comp is None:
                r = h[(h.target == t) & (h.axis == axis) & (h.level == level) & (h.comparator == "static_lower")].iloc[0]
            else:
                r = src[(src.target == t) & (src.comparator == comp) & (src[col] == level)].iloc[0]
                r = r.rename({"distance_minus_comparator_pp": "point"})
            cells.append(ci(r["point"], r["ci_low"], r["ci_high"]))
        rows.append((f"{NAME[t]}|{label}", cells))
    return "tab:f2", rows


def table_n_descriptive():
    a = pd.read_csv(HERE / "results_n_descriptive/a1_gain_adjusted.csv")
    c = pd.read_csv(HERE / "results_n_descriptive/a2_common_state.csv").set_index("target")
    rows = []
    for t in ALL5:
        one, two = a[(a.target == t) & (a.delta_scales == 1)], a[(a.target == t) & (a.delta_scales == 2)]
        rows.append((NAME_T3[t], [s(one.raw_distance_vs_C2_pct.median()),
                                  f"{s(one.raw_distance_vs_C1_pct.median())} ({count(one.raw_distance_vs_C1_pct, lambda y: y < 0)})",
                                  f"{one.gain_C1.median():.3f}",
                                  f"{s(one.adjusted_distance_vs_C1_pct.median())} ({count(one.adjusted_distance_vs_C1_pct, lambda y: y < 0)}; {count(one.adjusted_ci_high, lambda y: y < 0)})",
                                  f"{s(two.adjusted_distance_vs_C1_pct.median())} ({count(two.adjusted_distance_vs_C1_pct, lambda y: y < 0)})",
                                  f"{c.loc[t, 'common_test_point_rate_pct']:.2f}",
                                  f"{c.loc[t, 'specific_distance_point_rate_median_pct']:.2f}"]))
    return "tab:n-descriptive", rows


def table_fullseason():
    sm = pd.read_csv(HERE / "results_detect_fullseason/summary.csv").set_index(["config", "target"])
    d = pd.read_csv(HERE / "results_detect_fullseason/d1.csv")
    d = d[d.comparator == "static_trim"].set_index(["config", "target", "rule"])
    b = pd.read_csv(HERE / "results_detect_fullseason/burden.csv")
    b = b.set_index(["config", "target", "rule", "reference"])["test_episodes_per_100_turbine_days"]
    label = {"B0": "Manuscript", "B1": "Local, May--Aug.", "B2": "Ridge, Jan.--Aug.", "B3": "Boosting, Jan.--Aug."}
    rules = ["episodes_5", "episodes_10", "episodes_20", "rate_0.1", "rate_0.2", "rate_0.5", "q995"]

    def cell(c, t, rule):
        r = d.loc[(c, t, rule)]
        star = "$^{*}$" if (r.ci_low > 0 or r.ci_high < 0) else ""
        return s(r.point, 1) + star

    rows = []
    for c in ["B0", "B1", "B2", "B3"]:
        for t in PRIMARY:
            m = sm.loc[(c, t)]
            rows.append((f"{label[c]}|{NAME[t]}",
                         [f"{m.test_rmse:.2f}", f"{m.common_test_point_rate_pct:.2f}", s(m.test_spread_distance_vs_midpoint_pct, 1)]
                         + [cell(c, t, r) for r in rules]))
    g = PRIMARY[0]
    for c in ["B0", "B1", "B2", "B3"]:
        ratio = [100 * (b.loc[(c, g, r, "distance")] / b.loc[(c, g, r, "static_trim")] - 1) for r in rules]
        rows.append((f"{label[c]}|", ["", "", ""] + [s(v, 0) for v in ratio]))
    return "tab:fullseason", rows


def table_block(tex, label):
    i = tex.index("\\label{" + label + "}")
    start = tex.index("\\midrule", i)
    end = tex.index("\\bottomrule", start)
    lines = []
    for line in tex[start:end].split("\n"):
        line = line.strip()
        if line.endswith("\\\\") and "&" in line:
            lines.append([c.strip() for c in line[:-2].split("&")])
    return lines


def check(tex, label, rows):
    lines = table_block(tex, label)
    problems, current = [], None
    for key, cells in rows:
        if "|" in key:
            first, second = key.split("|")
            match = None
            for ln in lines:
                if ln[0]:
                    current = ln[0]
                if (ln[0] == first or (not ln[0] and current == first)) and ln[1] == second:
                    match = ln[2:]
            current = None
        else:
            match = next((ln[1:] for ln in lines if ln[0] == key), None)
        if match is None:
            problems.append(f"{label}: row '{key}' not found")
        elif match != cells:
            problems.append(f"{label}: row '{key}'\n   tex:      {match}\n   expected: {cells}")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, required=True)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    tex = "".join((args.tex / f).read_text() for f in ["body_front.tex", "body_back.tex", "body_appendix.tex"])
    builders = [table_spread, table_robust, table_baselines, table_detection, table_locked, table_rmse, table_f2, table_n_descriptive, table_fullseason]
    problems, out = [], []
    for build in builders:
        label, rows = build()
        p = check(tex, label, rows)
        problems += p
        print(f"{label}: {len(rows)} rows, {'OK' if not p else str(len(p)) + ' differences'}")
        out.append(f"% {label}\n" + "\n".join(f"{k.replace('|', ' & ')} & {' & '.join(c)}\\\\" for k, c in rows))
    if args.write:
        args.write.write_text("\n\n".join(out) + "\n")
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
