"""Figures A5 and A6 of the revised manuscript (alert activity and threshold scale).

    python3 make_figures_alerts.py --out <folder>

Reads the 2015 plotted values of the submitted version (figures/output of figures/make_figures.py,
adopted common-state definition), the per-turbine thresholds of the 2015 alert run and
the 2021-2022 addendum results (results_n_descriptive/a2_common_state.csv).
Specific and common states get different markers as well as colours.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
V07 = ANALYSIS / "figures/output"
THR = ANALYSIS / "data/experiment_results/health_twin_all_peer_synthetic_alert_sensitivity_v2/threshold_scale_ratio.csv"
A2 = HERE / "results_n_descriptive/a2_common_state.csv"

ORDER = ["gear_oil_temp_mean", "gen_bearing_g_temp_mean", "gen_bearing_r_temp_mean", "main_bearing_temp_mean", "hydraulic_oil_temp_mean"]
LABELS = ["Gear\noil", "Generator\nbearing G", "Generator\nbearing R", "Main\nbearing", "Hydraulic\noil"]
BLUE, ORANGE, GREY, INK = "#0072B2", "#E69F00", "#6B7280", "#111827"
SPEC = dict(marker="o", color=BLUE, markersize=6.5, linestyle="None", label="Specific state (median over turbines)")
COMM = dict(marker="s", markerfacecolor="white", markeredgecolor=ORANGE, markeredgewidth=1.6, markersize=6.5,
            linestyle="None", label="Common state")
DX = 0.13


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
                         "axes.edgecolor": "#374151", "axes.linewidth": 0.8, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.color": "#374151", "ytick.color": "#374151",
                         "text.color": INK, "xtick.labelsize": 7.5, "axes.titleweight": "bold", "pdf.fonttype": 42})


def save(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight",
                    metadata={"Creator": "make_figures_alerts.py", "CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def label(ax, x, y, text, side):
    ax.annotate(text, (x, y), xytext=(-5 if side == "left" else 5, 0), textcoords="offset points",
                ha="right" if side == "left" else "left", va="center", fontsize=7.5, color=INK)


def rates_panel(ax, specific, common, title):
    x = np.arange(len(ORDER))
    ax.axhline(0.5, color=GREY, linestyle="--", linewidth=1.0, zorder=1)
    ax.plot(x - DX, specific, **SPEC, zorder=3)
    ax.plot(x + DX, common, **COMM, zorder=3)
    for i in range(len(ORDER)):
        label(ax, x[i] - DX, specific[i], f"{specific[i]:.2f}", "left")
        label(ax, x[i] + DX, common[i], f"{common[i]:.2f}", "right")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 40)
    ax.set_yticks([0.1, 0.5, 1, 5, 10, 20])
    ax.set_yticklabels(["0.1", "0.5", "1", "5", "10", "20"])
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_xlim(-0.8, len(ORDER) - 0.3)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", alpha=0.18, which="major")


def figure_rates(out):
    r15 = pd.read_csv(V07 / "plot_alert_rates.csv").set_index("target").reindex(ORDER)
    r22 = pd.read_csv(A2).set_index("target").reindex(ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
    rates_panel(axes[0], r15.median_test_point_rate_pct.to_numpy(), r15.common_point_rate_pct.to_numpy(),
                "(a) November–December 2015")
    rates_panel(axes[1], r22.specific_distance_point_rate_median_pct.to_numpy(), r22.common_test_point_rate_pct.to_numpy(),
                "(b) December 2021–April 2022")
    axes[0].set_ylabel("Point-exceedance rate (%, log scale)")
    axes[1].annotate("nominal 0.5%", (len(ORDER) - 0.45, 0.5), xytext=(0, 3), textcoords="offset points",
                     ha="right", va="bottom", fontsize=7.5, color=GREY)
    handles = [plt.Line2D([], [], **SPEC), plt.Line2D([], [], **COMM),
               plt.Line2D([], [], color=GREY, linestyle="--", linewidth=1.0, label="Nominal rate of the 99.5% rule")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig04_alert_rates")


def figure_threshold(out):
    s = pd.read_csv(V07 / "plot_threshold_scale.csv")
    spec = s[s.channel == "turbine_specific"].set_index("target").reindex(ORDER)
    comm = s[s.channel == "fleet_common"].set_index("target").reindex(ORDER)
    t = pd.read_csv(THR)
    t = t[t.channel == "turbine_specific"].groupby("target").threshold.agg(["median", "min", "max"]).reindex(ORDER)
    # the ratios of this file must equal the plotted specific medians of the submitted figure
    chk = pd.read_csv(THR)
    chk = chk[chk.channel == "turbine_specific"].groupby("target").threshold_to_robust_scale.median().reindex(ORDER)
    assert np.allclose(chk.to_numpy(), spec.median_threshold_sigma.to_numpy(), atol=1e-9)

    x = np.arange(len(ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5))
    ax = axes[0]
    ax.vlines(x - DX, spec.q25_threshold_sigma, spec.q75_threshold_sigma, color=BLUE, linewidth=2, zorder=2)
    ax.plot(x - DX, spec.median_threshold_sigma, **SPEC, zorder=3)
    ax.plot(x + DX, comm.median_threshold_sigma, **COMM, zorder=3)
    for i in range(len(ORDER)):
        label(ax, x[i] - DX, spec.median_threshold_sigma.iloc[i], f"{spec.median_threshold_sigma.iloc[i]:.1f}", "left")
        label(ax, x[i] + DX, comm.median_threshold_sigma.iloc[i], f"{comm.median_threshold_sigma.iloc[i]:.1f}", "right")
    ax.set_ylabel("Ratio")
    ax.set_title("(a) Threshold / October robust scale", loc="left")
    ax.set_ylim(0, 27)

    ax = axes[1]
    ax.vlines(x, t["min"], t["max"], color=BLUE, linewidth=1.2, zorder=2)
    ax.plot(x, t["median"], **SPEC, zorder=3)
    for i in range(len(ORDER)):
        label(ax, x[i], t["median"].iloc[i], f"{t['median'].iloc[i]:.1f}", "right")
    ax.set_ylabel("Threshold (°C)")
    ax.set_title("(b) Specific-state threshold", loc="left")
    ax.set_ylim(0, 24)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS)
        ax.set_xlim(-0.8, len(ORDER) - 0.3)
        ax.grid(axis="y", alpha=0.18)
    handles = [plt.Line2D([], [], **SPEC), plt.Line2D([], [], **COMM),
               plt.Line2D([], [], color=BLUE, linewidth=2, label="IQR (a) or range (b) over 16 turbines")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig06_threshold_scale")
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    figure_rates(a.out)
    t = figure_threshold(a.out)
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
