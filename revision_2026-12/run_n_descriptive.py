"""Addendum A (PROTOCOL_ADDENDUM_A.md): descriptive analyses of the 2021-2022 confirmation
that the OSF protocol listed but the submitted version did not run.

A1 gain-adjusted C1/C2 on folds N1-N8; A2 common state in the H3 chronology.
Reuses the unchanged 2015/2021-2022 functions and checks that it reproduces the saved
H1 fold results and the saved H3 background counts before writing anything.

    PYTHONPATH=scripts python3 run_n_descriptive.py --data <2021-2022 layer> --out results_n_descriptive
"""
import argparse
import hashlib
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
CONF = ANALYSIS / "confirmation_2021-2022"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


h12 = load("run_h1_h2", CONF / "code" / "run_h1_h2.py")
h34 = load("run_h3_h4", CONF / "code" / "run_h3_h4.py")
gain = load("run_gain", ANALYSIS / "posthoc_2026-10-30/gain_adjusted" / "run_gain.py")
rc = h12.rc
from run_health_twin_baseline import SOURCE_COLUMNS, TARGETS, predict  # noqa: E402
from run_health_twin_regime_peer_v2 import residual_frame  # noqa: E402
from run_health_twin_rolling_ablation_v1 import fit_window  # noqa: E402
from run_health_twin_trim_distance_ablation import validation_bandwidth_grid  # noqa: E402

DELTAS = [1.0, 2.0, 3.0]
AMBIENT = h12.AMBIENT


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bandwidth_rule(frame, target, scales):
    grid = pd.DataFrame(validation_bandwidth_grid(frame, target, scales))
    return float(grid.sort_values(["specific_median_abs", "specific_std", "distance_bandwidth"], kind="stable").iloc[0]["distance_bandwidth"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    manifest = json.loads(args.data.with_name("health_twin_base_v1_manifest.json").read_text())
    assert sha(args.data) == manifest["output_sha256"], "processed table does not match its manifest"
    saved_h1 = pd.read_csv(CONF / "results" / "h1_h2" / "h1_h2_fold_effects.csv")
    saved_bg = pd.read_csv(CONF / "results" / "h3_h4" / "background_rates.csv")

    data = pd.read_csv(args.data, usecols=SOURCE_COLUMNS, parse_dates=["timestamp"]).sort_values(
        ["timestamp", "turbine_id"], kind="stable").reset_index(drop=True)
    turbines = sorted(data.turbine_id.unique())
    turbine = data.turbine_id.to_numpy()
    time = data.timestamp
    x, rawdesc, eligible = rc.prepare(data, AMBIENT, turbines)
    i_dist, i_c1 = rc.METHODS.index("distance"), rc.METHODS.index("fleet_median_residual")

    # ---------------- A1: gain-adjusted C1 and C2 on N1-N8 ----------------
    gain_rows, checks = [], []
    for fi, fold in enumerate(h12.N_FOLDS):
        train = (time.ge(fold["start"]) & time.lt(fold["train_end"])).to_numpy()
        valid = (time.ge(fold["train_end"]) & time.lt(fold["valid_end"])).to_numpy()
        test = (time.ge(fold["valid_end"]) & time.lt(fold["test_end"])).to_numpy()
        scale = np.std(rawdesc[eligible & train], axis=0)
        descriptor = (rawdesc - np.mean(rawdesc[eligible & train], axis=0)) / np.where(scale > 1e-8, scale, 1.0)
        for ki, target in enumerate(TARGETS):
            y = data[target].to_numpy(dtype=float)
            usable = eligible & np.isfinite(y)
            fitted = fit_window(x, y, turbine, usable, train, valid, test)
            scales = fitted["residual_scales"]
            vmask = fitted["valid_mask"]
            vframe = residual_frame(data, y[vmask] - predict(fitted["model"], x[vmask]), vmask, descriptor)
            bandwidth = bandwidth_rule(vframe, target, scales)
            mask = usable & test
            frame = residual_frame(data, y[mask] - predict(fitted["model"], x[mask]), mask, descriptor)
            raw_frame = residual_frame(data, y[mask], mask, descriptor)
            times, ok, specific = rc.states(frame, raw_frame, scales, bandwidth, turbines)
            sd = {m: float(np.std(specific[m][ok])) for m in rc.METHODS}
            saved = saved_h1[(saved_h1.fold == fold["fold"]) & (saved_h1.target == target)].iloc[0]
            checks.append({"part": "A1", "fold": fold["fold"], "target": target,
                           "alpha_match": fitted["alpha"] == float(saved["alpha"]),
                           "bandwidth_match": bandwidth == float(saved["bandwidth"]),
                           "rows_match": int(ok.sum()) == int(saved["rows"]),
                           "sd_distance_diff": abs(sd["distance"] - float(saved["sd_distance"]))})
            assert checks[-1]["alpha_match"] and checks[-1]["bandwidth_match"] and checks[-1]["rows_match"], checks[-1]
            assert checks[-1]["sd_distance_diff"] < 1e-9, checks[-1]
            r = gain.matrix(frame, frame.residual.to_numpy(), turbines)
            raw = gain.matrix(raw_frame, raw_frame.residual.to_numpy(), turbines)
            cube = rc.daily_cube(times, ok, specific, fold["valid_end"], fold["test_end"])
            ratio_draws = gain.boot_ratio(cube, 20270301 + 10000 * fi + 100 * ki, i_dist, i_c1)
            for delta in DELTAS:
                g1 = gain.self_inclusive_gain(r, ok, scales, turbines, delta)
                g2 = gain.self_inclusive_gain(raw, ok, scales, turbines, delta)
                low, high = np.quantile(100 * (ratio_draws * g1 - 1), [0.025, 0.975])
                gain_rows.append({"fold": fold["fold"], "target": target, "delta_scales": delta,
                                  "gain_C1": g1, "gain_C2": g2,
                                  "sd_distance": sd["distance"], "sd_C1": sd["fleet_median_residual"], "sd_C2": sd["fleet_median_raw"],
                                  "raw_distance_vs_C1_pct": 100 * (sd["distance"] / sd["fleet_median_residual"] - 1),
                                  "adjusted_distance_vs_C1_pct": 100 * (sd["distance"] / sd["fleet_median_residual"] * g1 - 1),
                                  "adjusted_ci_low": float(low), "adjusted_ci_high": float(high),
                                  "raw_distance_vs_C2_pct": 100 * (sd["distance"] / sd["fleet_median_raw"] - 1),
                                  "adjusted_distance_vs_C2_pct": 100 * (sd["distance"] / sd["fleet_median_raw"] * g2 - 1)})
            print(f"A1 {fold['fold']} {target}: gain C1(1)={gain_rows[-3]['gain_C1']:.3f} adj vs C1(1)={gain_rows[-3]['adjusted_distance_vs_C1_pct']:+.2f}%", flush=True)

    # ---------------- A2: common state in the H3 chronology ----------------
    train = (time.ge(h34.START) & time.lt(h34.TRAIN_END)).to_numpy()
    tuning = (time.ge(h34.TRAIN_END) & time.lt(h34.TUNING_END)).to_numpy()
    calibration = (time.ge(h34.TUNING_END) & time.lt(h34.CALIBRATION_END)).to_numpy()
    test = (time.ge(h34.CALIBRATION_END) & time.lt(h34.TEST_END)).to_numpy()
    scale = np.std(rawdesc[eligible & train], axis=0)
    descriptor = (rawdesc - np.mean(rawdesc[eligible & train], axis=0)) / np.where(scale > 1e-8, scale, 1.0)
    amb = data[AMBIENT].to_numpy(dtype=float)
    common_rows = []
    for target in TARGETS:
        y = data[target].to_numpy(dtype=float)
        usable = eligible & np.isfinite(y)
        fitted = fit_window(x, y, turbine, usable, train, tuning, calibration)
        scales = fitted["residual_scales"]
        frames = {}
        for name, mask in [("tuning", fitted["valid_mask"]), ("calibration", usable & calibration), ("test", usable & test)]:
            frames[name] = residual_frame(data, y[mask] - predict(fitted["model"], x[mask]), mask, descriptor)
            frames[name + "_raw"] = residual_frame(data, y[mask], mask, descriptor)
        bandwidth = bandwidth_rule(frames["tuning"], target, scales)
        cal_t, cal_v, cal_s = rc.states(frames["calibration"], frames["calibration_raw"], scales, bandwidth, turbines)
        test_t, test_v, test_s = rc.states(frames["test"], frames["test_raw"], scales, bandwidth, turbines)
        # Specific state, distance reference, fixed 99.5% rule, per turbine; must match the saved H3 background counts.
        rates, total_point, total_rows = [], 0, 0
        for i in range(len(turbines)):
            c = cal_s["distance"][cal_v[:, i], i]
            centre = float(np.median(c))
            limit = float(np.quantile(np.abs(c - centre), 0.995))
            s = test_s["distance"][test_v[:, i], i]
            flags = np.abs(s - centre) > limit
            total_point += int(flags.sum())
            total_rows += len(s)
            if len(s):
                rates.append(100 * flags.mean())
        saved = saved_bg[(saved_bg.rule == "fixed") & (saved_bg.variant == "q995") & (saved_bg.target == target) & (saved_bg.reference == "distance")].iloc[0]
        checks.append({"part": "A2", "fold": "H3", "target": target, "alpha_match": True, "bandwidth_match": True,
                       "rows_match": total_rows == int(saved["rows"]) and total_point == int(saved["point"]), "sd_distance_diff": 0.0})
        assert checks[-1]["rows_match"], (target, total_rows, saved["rows"], total_point, saved["point"])
        # Common state: median of eligible finite residuals, at least four turbines.
        out = {}
        for name in ["calibration", "test"]:
            fr = frames[name]
            g = fr.groupby("timestamp").residual
            med = g.median()[g.count() >= 4]
            out[name] = med.to_numpy()
        centre = float(np.median(out["calibration"]))
        limit = float(np.quantile(np.abs(out["calibration"] - centre), 0.995))
        common_rate = 100 * float(np.mean(np.abs(out["test"] - centre) > limit))
        amb_train = amb[usable & train]
        amb_test = amb[usable & test]
        outside = 100 * float(np.mean((amb_test < np.nanmin(amb_train)) | (amb_test > np.nanmax(amb_train))))
        common_rows.append({"target": target, "alpha": fitted["alpha"], "bandwidth": bandwidth,
                            "common_calibration_timestamps": len(out["calibration"]), "common_test_timestamps": len(out["test"]),
                            "common_threshold": limit, "common_test_point_rate_pct": common_rate,
                            "specific_distance_point_rate_median_pct": float(np.median(rates)),
                            "specific_distance_point_rate_pooled_pct": 100 * total_point / total_rows,
                            "ambient_test_outside_training_range_pct": outside})
        print(f"A2 {target}: common {common_rate:.2f}% specific median {np.median(rates):.2f}% ambient outside {outside:.1f}%", flush=True)

    args.out.mkdir(parents=True)
    pd.DataFrame(gain_rows).to_csv(args.out / "a1_gain_adjusted.csv", index=False)
    pd.DataFrame(common_rows).to_csv(args.out / "a2_common_state.csv", index=False)
    pd.DataFrame(checks).to_csv(args.out / "checks.csv", index=False)
    (args.out / "verification.json").write_text(json.dumps({
        "input_sha256": manifest["output_sha256"],
        "runner_sha256": sha(Path(__file__)),
        "addendum_sha256": sha(HERE / "PROTOCOL_ADDENDUM_A.md"),
        "outputs": {f: sha(args.out / f) for f in ["a1_gain_adjusted.csv", "a2_common_state.csv", "checks.csv"]}}, indent=2))


if __name__ == "__main__":
    main()
