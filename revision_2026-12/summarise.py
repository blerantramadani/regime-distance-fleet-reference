"""Print compact summaries of the revision results (read-only)."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 400)
SHORT = {"gear_oil_temp_mean": "gear", "gen_bearing_g_temp_mean": "genG", "gen_bearing_r_temp_mean": "genR",
         "main_bearing_temp_mean": "main", "hydraulic_oil_temp_mean": "hyd"}


def short(df):
    return df.assign(target=df.target.map(SHORT)) if "target" in df else df


def d2015():
    p = ROOT / "results_detect_2015"
    th = short(pd.read_csv(p / "thresholds.csv"))
    print("== q* (persistence 3)")
    print(th[th.persistence == 3].pivot_table(index=["target", "type", "level"], columns="reference", values="q_star").to_string())
    b = short(pd.read_csv(p / "burden.csv"))
    print("== realised test burden")
    print(b[b.rule.str.match(r"^(q995|episodes|rate)")].pivot_table(index=["target", "rule"], columns="reference",
          values="test_episodes_per_100_turbine_days").round(2).to_string())
    d1 = short(pd.read_csv(p / "d1.csv"))
    print("== D1 (F family) distance minus comparator")
    show = d1[d1.rule.str.match(r"^(q995|episodes|rate)")]
    print(show[["target", "rule", "comparator", "detection_distance_pct", "detection_comparator_pct", "point", "ci_low", "ci_high", "reading"]].round(2).to_string(index=False))
    dl = short(pd.read_csv(p / "delays.csv"))
    print("== delays (F family)")
    print(dl[(dl.family == "F") & dl.rule.isin(["q995", "episodes_10", "rate_0.2"])].pivot_table(
        index=["target", "rule"], columns="reference", values="median_delay_min").round(0).to_string())


def d2015_more():
    p = ROOT / "results_detect_2015"
    d4 = short(pd.read_csv(p / "d4.csv"))
    print("== D4 families")
    print(d4[d4.rule.isin(["q995", "episodes_10"]) & (d4.comparator != "static_lower")][["target", "family", "rule", "comparator", "detection_distance_pct", "detection_comparator_pct", "point", "ci_low", "ci_high", "reading"]].round(2).to_string(index=False))
    print("== D6 persistence 6")
    d1 = short(pd.read_csv(p / "d1.csv"))
    print(d1[d1.rule.str.startswith("p6_")][["target", "rule", "comparator", "point", "ci_low", "ci_high", "reading"]].round(2).to_string(index=False))
    d2 = short(pd.read_csv(p / "d2_contrasts.csv"))
    print("== D2 harmonized comparator (detection)")
    print(d2[d2.measure == "detection"][["target", "axis", "level", "point", "ci_low", "ci_high", "finite_draws", "reading"]].round(2).to_string(index=False))
    d3 = short(pd.read_csv(p / "d3.csv"))
    print("== D3 joint day-block bootstrap")
    print(d3[["target", "axis", "level", "comparator", "point", "ci_low", "ci_high", "share_finite_pct", "reading"]].round(2).to_string(index=False))
    print("== D5 derating")
    print(short(pd.read_csv(p / "d5.csv")).round(2).to_string(index=False))
    print(short(pd.read_csv(p / "scale_degc.csv")).round(2).to_string(index=False))


def d2122():
    p = ROOT / "results_detect_2122"
    d1 = short(pd.read_csv(p / "d1.csv"))
    print("== 2021-22 D1")
    print(d1[["target", "rule", "type", "level", "comparator", "detection_distance_pct", "detection_comparator_pct", "point", "ci_low", "ci_high", "reading"]].round(2).to_string(index=False))
    b = short(pd.read_csv(p / "burden.csv"))
    print(b.pivot_table(index=["target", "rule", "type", "level"], columns="reference", values="test_episodes_per_100_turbine_days").round(2).to_string())
    d2 = short(pd.read_csv(p / "d2_contrasts.csv"))
    print("== 2021-22 D2")
    print(d2[d2.measure == "detection"][["target", "rule", "axis", "level", "point", "ci_low", "ci_high", "reading"]].round(2).to_string(index=False))


def main():
    reports = {"d2015": d2015, "d2015_more": d2015_more, "d2122": d2122}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", choices=[*reports, "all"], nargs="?", default="all",
                        help="Summary to print (default: all three)")
    args = parser.parse_args()
    selected = reports.values() if args.report == "all" else [reports[args.report]]
    try:
        for report in selected:
            report()
    except FileNotFoundError as exc:
        parser.error(f"Missing result {exc.filename}. Run the corresponding detection analysis in README step 11 first.")


if __name__ == "__main__":
    main()
