"""Part S of PROTOCOL.md: spread robustness on the M and L folds.

Usage: python3 run_spread.py --part {variants,placebo,subsets,gb}
Each part writes only to ./results_spread/<part>/ and refuses to overwrite it.
"""
import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd

from core import (ROOT, PROJECT, LAYER, SOURCE_COLUMNS, TARGETS, PRIMARY, INDEPENDENT_FOLDS, LOCAL_FOLDS,
                  make_feature_matrix, regime_matrix, residual_frame, predict, robust_training_keep, fit_ridge,
                  gate, fit_frozen, fit_select, peer_states, select_bandwidth, daily_cube, block_ci, sha, rmse)

EXTRA = ["nacelle_position_mean", "met_wind_direction_mean"]
REFS = ["distance", "static_trim", "static_lower"]
PROTOCOLS = [("independent", INDEPENDENT_FOLDS, "met_temperature_mean", 0),
             ("local", LOCAL_FOLDS, "local_ambient_temp_mean", 5_000_000)]


def load():
    manifest = json.loads(LAYER.with_name("health_twin_base_v1_manifest.json").read_text())
    digest = sha(LAYER)
    assert digest == manifest["output_sha256"]
    data = pd.read_csv(LAYER, usecols=SOURCE_COLUMNS + EXTRA, parse_dates=["timestamp"]).sort_values(
        ["timestamp", "turbine_id"], kind="stable").reset_index(drop=True)
    return data, digest


def locked_table(protocol):
    return pd.read_csv(PROJECT / f"data/experiment_results/health_twin_trim_distance_ablation_{protocol}_v1/fold_target_method_results.csv")


def standardise(raw, rows):
    mean = np.nanmean(raw[rows], axis=0)
    scale = np.nanstd(raw[rows], axis=0)
    return (raw - mean) / np.where(scale > 1e-8, scale, 1.0)


def descriptor_variants(data, rawdesc, eligible, train):
    base = standardise(rawdesc, eligible & train)
    out = {"base": base}
    cov = np.cov(base[eligible & train].T)
    vals, vecs = np.linalg.eigh(cov)
    whitening = vecs @ np.diag(1 / np.sqrt(np.maximum(vals, 1e-8))) @ vecs.T
    out["mahalanobis"] = base @ whitening
    for name, cols in [("drop_power", [0]), ("drop_wind", [1]), ("drop_speeds", [2, 3]),
                       ("drop_pitch", [4, 5]), ("drop_ambient", [6])]:
        out[name] = np.delete(base, cols, axis=1)
    angle = np.deg2rad(data.nacelle_position_mean.to_numpy(dtype=float))
    extra = standardise(np.column_stack([np.sin(angle), np.cos(angle)]), eligible & train)
    out["nacelle_direction"] = np.column_stack([base, extra])
    return out


def contrast_row(states, valid, times, fold, seed):
    sds = {m: float(np.std(states[m][valid])) for m in REFS}
    cube = daily_cube(times, valid, states, REFS, fold["valid_end"], fold["test_end"])
    ci = block_ci(cube, 0, [1, 2], seed)
    return {"rows": int(valid.sum()), **{f"sd_{m}": sds[m] for m in REFS},
            "vs_midpoint_pct": 100 * (sds["distance"] / sds["static_trim"] - 1),
            "vs_midpoint_ci_low": float(ci[0, 0]), "vs_midpoint_ci_high": float(ci[1, 0]),
            "vs_lower_pct": 100 * (sds["distance"] / sds["static_lower"] - 1),
            "vs_lower_ci_low": float(ci[0, 1]), "vs_lower_ci_high": float(ci[1, 1])}


def fold_setup(data, protocol, fold, ambient, turbines, power_reference=True):
    time = data.timestamp
    x, _ = make_feature_matrix(data, turbines, ambient)
    rawdesc, _ = regime_matrix(data, ambient)
    eligible = gate(data, x, rawdesc, power_reference)
    train = (time.ge(fold["start"]) & time.lt(fold["train_end"])).to_numpy()
    valid = (time.ge(fold["train_end"]) & time.lt(fold["valid_end"])).to_numpy()
    test = (time.ge(fold["valid_end"]) & time.lt(fold["test_end"])).to_numpy()
    return x, rawdesc, eligible, train, valid, test


def frames(data, y, pred_fn, mask_valid, mask_test, descriptor):
    fv = residual_frame(data, y[mask_valid] - pred_fn(mask_valid), mask_valid, descriptor)
    ft = residual_frame(data, y[mask_test] - pred_fn(mask_test), mask_test, descriptor)
    return fv, ft


def part_variants(data, out):
    turbines = sorted(data.turbine_id.unique())
    turbine = data.turbine_id.to_numpy()
    rows, neff_rows, lag_rows, dir_rows = [], [], [], []
    for protocol, folds, ambient, offset in PROTOCOLS:
        locked_all = locked_table(protocol)
        for fi, fold in enumerate(folds):
            x, rawdesc, eligible, train, vmask, tmask = fold_setup(data, protocol, fold, ambient, turbines)
            descs = descriptor_variants(data, rawdesc, eligible, train)
            for ki, target in enumerate(TARGETS):
                locked = locked_all[(locked_all.fold == fold["fold"]) & (locked_all.target == target)].set_index("method")
                alpha = float(locked.loc["distance_trim", "normal_model_alpha"])
                bw_locked = float(locked.loc["distance_trim", "selected_distance_bandwidth"])
                y = data[target].to_numpy()
                usable = eligible & np.isfinite(y)
                model, scales = fit_frozen(x, y, turbine, usable & train, alpha)
                pred = lambda m: predict(model, x[m])  # noqa: E731
                seed0 = 20261209 + offset + 10000 * fi + 100 * ki
                configs = [("base", "base", {}), ("trim_3.5", "base", {"trim_c": 3.5}), ("trim_6.0", "base", {"trim_c": 6.0}),
                           ("floor_0.10", "base", {"floor": 0.10}), ("floor_0.50", "base", {"floor": 0.50})]
                configs += [(name, name, {}) for name in descs if name != "base"]
                for vi, (variant, dname, kw) in enumerate(configs):
                    fv, ft = frames(data, y, pred, usable & vmask, usable & tmask, descs[dname])
                    bw = select_bandwidth(fv, scales, turbines, **kw)
                    s = peer_states(ft, scales, bw, turbines, **kw)
                    valid = s["valid"]
                    if variant == "base":
                        # S0: reproduction of the manuscript spreads and bandwidth.
                        assert bw == bw_locked, (protocol, fold["fold"], target, bw, bw_locked)
                        np.testing.assert_allclose(np.std(s["distance"][valid]), locked.loc["distance_trim", "specific_std"], atol=1e-9, rtol=1e-9)
                        np.testing.assert_allclose(np.std(s["static_trim"][valid]), locked.loc["static_trim", "specific_std"], atol=1e-9, rtol=1e-9)
                        assert int(valid.sum()) == int(locked.loc["distance_trim", "score_rows"])
                        nf = s["neff"][valid]
                        elig_test = int((usable & tmask).sum())
                        neff_rows.append({"protocol": protocol, "fold": fold["fold"], "target": target, "bandwidth": bw,
                                          "eligible_test_rows": elig_test, "scored_rows": int(valid.sum()),
                                          "scored_share_pct": 100 * valid.sum() / elig_test,
                                          "neff_p05": float(np.quantile(nf, 0.05)), "neff_p25": float(np.quantile(nf, 0.25)),
                                          "neff_p50": float(np.quantile(nf, 0.50)),
                                          "share_neff_ge3_pct": float(100 * np.mean(nf >= 3)),
                                          "share_neff_ge5_pct": float(100 * np.mean(nf >= 5)),
                                          "retained_peers_p50": float(np.median(s["count"][valid]))})
                        if protocol == "independent":
                            lag_rows += thermal_lag(data, s, turbines, fold, target)
                            dir_rows += direction_strata(data, s, turbines, fold, target)
                    rows.append({"protocol": protocol, "fold": fold["fold"], "target": target, "variant": variant,
                                 "bandwidth": bw, "alpha": alpha,
                                 **contrast_row(s, valid, s["times"], fold, seed0 + vi)})
                # S6 relaxed gate: new eligibility, alpha and bandwidth re-selected.
                xg, rawg, elig_g, train_g, vmask_g, tmask_g = fold_setup(data, protocol, fold, ambient, turbines, power_reference=False)
                usable_g = elig_g & np.isfinite(y)
                model_g, scales_g, alpha_g = fit_select(xg, y, turbine, usable_g & train_g, usable_g & vmask_g)
                desc_g = standardise(rawg, elig_g & train_g)
                fv, ft = frames(data, y, lambda m: predict(model_g, xg[m]), usable_g & vmask_g, usable_g & tmask_g, desc_g)
                bw = select_bandwidth(fv, scales_g, turbines)
                s = peer_states(ft, scales_g, bw, turbines)
                row = {"protocol": protocol, "fold": fold["fold"], "target": target, "variant": "gate_relaxed",
                       "bandwidth": bw, "alpha": alpha_g, **contrast_row(s, s["valid"], s["times"], fold, seed0 + 99)}
                row["eligible_rows_vs_base_pct"] = 100 * (usable_g & tmask_g).sum() / (usable & tmask).sum()
                rows.append(row)
                print(f"{protocol} {fold['fold']} {target}: done", flush=True)
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "spread_variants.csv", index=False)
    pd.DataFrame(neff_rows).to_csv(out / "effective_peers.csv", index=False)
    pd.DataFrame(lag_rows).to_csv(out / "thermal_lag.csv", index=False)
    pd.DataFrame(dir_rows).to_csv(out / "direction_strata.csv", index=False)


def row_lookup(data, s, turbines, column):
    """Value of a data column on the (time, turbine) grid of a states dict."""
    grid = np.full(s["r"].shape, np.nan)
    sub = data[data.timestamp.isin(s["times"])]
    a = s["times"].get_indexer(sub.timestamp)
    b = pd.Index(turbines).get_indexer(sub.turbine_id)
    ok = (a >= 0) & (b >= 0)
    grid[a[ok], b[ok]] = sub[column].to_numpy(dtype=float)[ok]
    return grid


def thermal_lag(data, s, turbines, fold, target):
    power = data[["timestamp", "turbine_id", "active_power_mean"]].copy()
    power = power.sort_values(["turbine_id", "timestamp"])
    gap = power.groupby("turbine_id").timestamp.diff().dt.total_seconds().div(60)
    power["ramp"] = np.where(gap <= 20, power.groupby("turbine_id").active_power_mean.diff().abs(), np.nan)
    data2 = data.merge(power[["timestamp", "turbine_id", "ramp"]], on=["timestamp", "turbine_id"], how="left")
    ramp = row_lookup(data2, s, turbines, "ramp")
    valid = s["valid"] & np.isfinite(ramp)
    out = []
    for lo, hi, label in [(0, 100, "<100"), (100, 300, "100-300"), (300, 600, "300-600"), (600, np.inf, ">=600")]:
        m = valid & (ramp >= lo) & (ramp < hi)
        if m.sum() < 50:
            continue
        sd_raw = float(np.std(s["r"][m]))
        out.append({"fold": fold["fold"], "target": target, "ramp_kw": label, "rows": int(m.sum()), "sd_residual": sd_raw,
                    "sd_unweighted": float(np.std(s["static_trim"][m])), "sd_distance": float(np.std(s["distance"][m])),
                    "ratio_unweighted": float(np.std(s["static_trim"][m]) / sd_raw),
                    "ratio_distance": float(np.std(s["distance"][m]) / sd_raw)})
    return out


def direction_strata(data, s, turbines, fold, target):
    direction = row_lookup(data, s, turbines, "met_wind_direction_mean")
    octant = np.floor(((direction + 22.5) % 360) / 45)
    out = []
    for o in range(8):
        m = s["valid"] & (octant == o)
        if m.sum() < 200:
            continue
        sd_d, sd_u = float(np.std(s["distance"][m])), float(np.std(s["static_trim"][m]))
        out.append({"fold": fold["fold"], "target": target, "octant_deg": int(o * 45), "rows": int(m.sum()),
                    "vs_midpoint_pct": 100 * (sd_d / sd_u - 1),
                    "vs_lower_pct": 100 * (sd_d / float(np.std(s["static_lower"][m])) - 1)})
    return out


def permute(rng):
    def f(weights, keep):
        t, n, m = weights.shape
        position = np.where(keep, np.arange(m)[None, None, :], m)
        kept_first = np.argsort(position, axis=2, kind="stable")
        values = np.take_along_axis(weights, kept_first, axis=2)
        count = keep.sum(axis=2)
        keys = np.where(np.arange(m)[None, None, :] < count[:, :, None], rng.random((t, n, m)), np.inf)
        shuffled = np.take_along_axis(values, np.argsort(keys, axis=2, kind="stable"), axis=2)
        out = np.zeros_like(weights)
        np.put_along_axis(out, kept_first, shuffled, axis=2)
        return out
    return f


def part_placebo(data, out):
    turbines = sorted(data.turbine_id.unique())
    turbine = data.turbine_id.to_numpy()
    rows = []
    for protocol, folds, ambient, offset in PROTOCOLS:
        locked_all = locked_table(protocol)
        for fi, fold in enumerate(folds):
            x, rawdesc, eligible, train, vmask, tmask = fold_setup(data, protocol, fold, ambient, turbines)
            desc = standardise(rawdesc, eligible & train)
            for ki, target in enumerate(TARGETS):
                locked = locked_all[(locked_all.fold == fold["fold"]) & (locked_all.target == target)].set_index("method")
                alpha = float(locked.loc["distance_trim", "normal_model_alpha"])
                bw = float(locked.loc["distance_trim", "selected_distance_bandwidth"])
                y = data[target].to_numpy()
                usable = eligible & np.isfinite(y)
                model, scales = fit_frozen(x, y, turbine, usable & train, alpha)
                ft = residual_frame(data, y[usable & tmask] - predict(model, x[usable & tmask]), usable & tmask, desc)
                base = peer_states(ft, scales, bw, turbines)
                valid = base["valid"]
                sd_d, sd_l = float(np.std(base["distance"][valid])), float(np.std(base["static_lower"][valid]))
                rng = np.random.default_rng(20261212 + offset + 10000 * fi + 100 * ki)
                arr = base["_arrays"]
                shuffle = permute(rng)
                placebo = []
                for _ in range(1000):
                    w = shuffle(arr["weights"], arr["keep"])
                    cumulative = np.cumsum(np.take_along_axis(w, arr["order"], axis=2), axis=2)
                    index = np.argmax(cumulative >= w.sum(axis=2, keepdims=True) / 2, axis=2)
                    ref = np.take_along_axis(arr["sorted_values"], index[:, :, None], axis=2)[:, :, 0]
                    placebo.append(float(np.std((arr["r"] - ref)[valid])))
                placebo = np.array(placebo)
                k = int((placebo <= sd_d).sum())
                rows.append({"protocol": protocol, "fold": fold["fold"], "target": target, "sd_distance": sd_d,
                             "sd_lower_median": sd_l, "placebo_median_sd": float(np.median(placebo)),
                             "placebo_vs_lower_pct": 100 * (np.median(placebo) / sd_l - 1),
                             "distance_vs_placebo_pct": 100 * (sd_d / np.median(placebo) - 1),
                             "placebo_le_distance": k, "p_value": (1 + k) / 1001})
                print(f"placebo {protocol} {fold['fold']} {target}: p={(1 + k) / 1001:.4f}", flush=True)
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "placebo_1000.csv", index=False)


def part_subsets(data, out):
    turbines_all = sorted(data.turbine_id.unique())
    turbine = data.turbine_id.to_numpy()
    rows = []
    locked_all = locked_table("independent")
    for fi, fold in enumerate(INDEPENDENT_FOLDS):
        x, rawdesc, eligible, train, vmask, tmask = fold_setup(data, "independent", fold, "met_temperature_mean", turbines_all)
        desc = standardise(rawdesc, eligible & train)
        for ki, target in enumerate(PRIMARY):
            locked = locked_all[(locked_all.fold == fold["fold"]) & (locked_all.target == target)].set_index("method")
            alpha = float(locked.loc["distance_trim", "normal_model_alpha"])
            y = data[target].to_numpy()
            usable = eligible & np.isfinite(y)
            model, scales = fit_frozen(x, y, turbine, usable & train, alpha)
            fv_all = residual_frame(data, y[usable & vmask] - predict(model, x[usable & vmask]), usable & vmask, desc)
            ft_all = residual_frame(data, y[usable & tmask] - predict(model, x[usable & tmask]), usable & tmask, desc)
            for size in (5, 10):
                rng = np.random.default_rng(20261213 + 10000 * fi + 100 * ki + size)
                for rep in range(20):
                    sub = sorted(rng.choice(turbines_all, size=size, replace=False).tolist())
                    fv = fv_all[fv_all.turbine_id.isin(sub)].reset_index(drop=True)
                    ft = ft_all[ft_all.turbine_id.isin(sub)].reset_index(drop=True)
                    bw = select_bandwidth(fv, scales, sub)
                    s = peer_states(ft, scales, bw, sub)
                    v = s["valid"]
                    if v.sum() < 100:
                        continue
                    sd = {m: float(np.std(s[m][v])) for m in REFS}
                    rows.append({"fold": fold["fold"], "target": target, "fleet_size": size, "replicate": rep,
                                 "bandwidth": bw, "rows": int(v.sum()),
                                 "vs_midpoint_pct": 100 * (sd["distance"] / sd["static_trim"] - 1),
                                 "vs_lower_pct": 100 * (sd["distance"] / sd["static_lower"] - 1)})
            print(f"subsets {fold['fold']} {target}: done", flush=True)
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "fleet_subsets.csv", index=False)


def part_gb(data, out):
    from sklearn.ensemble import HistGradientBoostingRegressor
    turbines = sorted(data.turbine_id.unique())
    turbine = data.turbine_id.to_numpy()
    tcode = pd.Index(turbines).get_indexer(turbine).astype(float)
    rows = []
    for protocol, folds, ambient, offset in PROTOCOLS:
        locked_all = locked_table(protocol)
        for fi, fold in enumerate(folds):
            x, rawdesc, eligible, train, vmask, tmask = fold_setup(data, protocol, fold, ambient, turbines)
            desc = standardise(rawdesc, eligible & train)
            xg = np.column_stack([x[:, :14], tcode])
            for ki, target in enumerate(TARGETS):
                locked = locked_all[(locked_all.fold == fold["fold"]) & (locked_all.target == target)].set_index("method")
                y = data[target].to_numpy()
                usable = eligible & np.isfinite(y)
                tr = usable & train
                initial = fit_ridge(x[tr], y[tr], alpha=10.0)
                keep, _ = robust_training_keep(y[tr] - predict(initial, x[tr]), turbine[tr])
                gbm = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.05, max_leaf_nodes=31,
                                                    min_samples_leaf=50, max_iter=1000, early_stopping=False,
                                                    categorical_features=[14], random_state=0)
                gbm.fit(xg[tr][keep], y[tr][keep])
                vv = usable & vmask
                scores = {}
                for i, p in enumerate(gbm.staged_predict(xg[vv]), start=1):
                    if i in (100, 300, 1000):
                        scores[i] = rmse(y[vv], p)
                best = min(scores, key=scores.get)
                gbm_b = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.05, max_leaf_nodes=31,
                                                      min_samples_leaf=50, max_iter=best, early_stopping=False,
                                                      categorical_features=[14], random_state=0)
                gbm_b.fit(xg[tr][keep], y[tr][keep])
                _, scales = robust_training_keep(y[tr] - gbm_b.predict(xg[tr]), turbine[tr])
                pred = lambda m: gbm_b.predict(xg[m])  # noqa: E731
                fv, ft = frames(data, y, pred, usable & vmask, usable & tmask, desc)
                bw = select_bandwidth(fv, scales, turbines)
                s = peer_states(ft, scales, bw, turbines)
                tt = usable & tmask
                rows.append({"protocol": protocol, "fold": fold["fold"], "target": target, "variant": "gradient_boosting",
                             "iterations": best, "validation_rmse": scores[best],
                             "test_rmse_gb": rmse(y[tt], gbm_b.predict(xg[tt])),
                             "test_rmse_ridge": float(locked.loc["distance_trim", "normal_model_test_rmse"]) if "normal_model_test_rmse" in locked.columns else np.nan,
                             "bandwidth": bw, **contrast_row(s, s["valid"], s["times"], fold, 20261214 + offset + 10000 * fi + 100 * ki)})
                print(f"gb {protocol} {fold['fold']} {target}: iters={best} vs_mid={rows[-1]['vs_midpoint_pct']:+.2f}%", flush=True)
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "gradient_boosting.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["variants", "placebo", "subsets", "gb"], required=True)
    args = ap.parse_args()
    out = ROOT / "results_spread" / args.part
    if out.exists():
        raise FileExistsError(out)
    data, digest = load()
    {"variants": part_variants, "placebo": part_placebo, "subsets": part_subsets, "gb": part_gb}[args.part](data, out)
    prov = {"input_sha256": digest, "runner_sha256": sha(__file__), "core_sha256": sha(ROOT / "core.py"),
            "protocol_sha256": sha(ROOT / "PROTOCOL.md"), "python": sys.version.split()[0],
            "numpy": np.__version__, "pandas": pd.__version__,
            "outputs": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "verification.json").write_text(json.dumps(prov, indent=2) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
