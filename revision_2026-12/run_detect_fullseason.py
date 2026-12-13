"""Protocol addendum B: detection with a full-season normal model (R1.5).

Configurations B0 (manuscript, must reproduce results_detect_2015), B1 (local temperature,
May-August), B2 (local temperature, January-August, ridge) and B3 (local temperature,
January-August, gradient boosting). Writes only to ./results_detect_fullseason and refuses
to overwrite it.
"""
from pathlib import Path
import importlib.util
import json
import sys
import warnings

import numpy as np
import pandas as pd

from core import ROOT, sha, peer_states

spec = importlib.util.spec_from_file_location("d15", ROOT / "run_detect_2015.py")
d15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d15)
rd = d15.rd
persistent_rows, episode_starts, summarise = d15.persistent_rows, d15.episode_starts, d15.summarise

REFS = ["distance", "static_trim", "static_lower", "C1"]
COMPARATORS = ["static_trim", "static_lower", "C1"]
QF, TYPES = d15.QF, d15.TYPES
DRAWS = 2000
MET = rd.AMBIENT_SOURCES["independent_meteorology"]["column"]
LOCAL = "local_ambient_temp_mean"
JAN1 = pd.Timestamp("2015-01-01")
CONFIGS = [("B0", MET, rd.MONITORING_START, "ridge"), ("B1", LOCAL, rd.MONITORING_START, "ridge"),
           ("B2", LOCAL, JAN1, "ridge"), ("B3", LOCAL, JAN1, "gb")]


def fit_gb(features, y, turbine, tcode, usable, train, tuning):
    from sklearn.ensemble import HistGradientBoostingRegressor
    xg = np.column_stack([features[:, :14], tcode])
    from run_health_twin_baseline import fit_ridge, predict, robust_training_keep, rmse
    tr = usable & train
    initial = fit_ridge(features[tr], y[tr], alpha=10.0)
    keep, _ = robust_training_keep(y[tr] - predict(initial, features[tr]), turbine[tr])
    kw = dict(loss="squared_error", learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
              early_stopping=False, categorical_features=[14], random_state=0)
    gbm = HistGradientBoostingRegressor(max_iter=1000, **kw).fit(xg[tr][keep], y[tr][keep])
    vv = usable & tuning
    scores = {i: rmse(y[vv], p) for i, p in enumerate(gbm.staged_predict(xg[vv]), start=1) if i in (100, 300, 1000)}
    best = min(scores, key=scores.get)
    model = HistGradientBoostingRegressor(max_iter=best, **kw).fit(xg[tr][keep], y[tr][keep])
    _, scales = robust_training_keep(y[tr] - model.predict(xg[tr]), turbine[tr])
    return {"predict": lambda m: model.predict(xg[m]), "scales": scales, "setting": float(best),
            "valid_mask": vv, "validation_rmse": scores[best]}


def fit_ridge_window(features, y, turbine, usable, train, tuning, calibration):
    f = rd.fit_window(features, y, turbine, usable, train, tuning, calibration)
    return {"predict": lambda m: rd.predict(f["model"], features[m]), "scales": f["residual_scales"],
            "setting": f["alpha"], "valid_mask": f["valid_mask"], "validation_rmse": f["validation_rmse"]}


def run_config(ci, name, ambient, train_start, model_kind, data, digest, out_rows):
    turbines = sorted(data["turbine_id"].dropna().astype(str).unique().tolist())
    turbine_id = data["turbine_id"].astype(str).to_numpy()
    tcode = pd.Index(turbines).get_indexer(turbine_id).astype(float)
    features, _ = rd.make_feature_matrix(data, turbines, ambient)
    descriptor, _ = rd.regime_matrix(data, ambient)
    eligible = (data["timestamp"].ge(train_start) & data["has_temperature_record"]
                & data["active_power_mean"].between(0.0, 2350.0) & data["wind_speed_mean"].between(4.0, 20.0)
                & data["generator_speed_mean"].ge(100.0) & data["power_reference_end"].ge(2200.0)
                & np.isfinite(features).all(axis=1) & np.isfinite(descriptor).all(axis=1)).to_numpy()
    time = data["timestamp"]
    train = (time.ge(train_start) & time.lt(rd.TRAIN_END)).to_numpy()
    tuning = (time.ge(rd.TRAIN_END) & time.lt(rd.TUNING_END)).to_numpy()
    calibration = (time.ge(rd.TUNING_END) & time.lt(rd.CALIBRATION_END)).to_numpy()
    test = (time.ge(rd.CALIBRATION_END) & time.lt(rd.TEST_END)).to_numpy()
    dmean = np.mean(descriptor[eligible & train], axis=0)
    dscale = np.std(descriptor[eligible & train], axis=0)
    descriptor = (descriptor - dmean) / np.where(dscale > 1e-8, dscale, 1.0)
    amb = data[ambient].to_numpy(dtype=float)
    anchors = list(rd.ANCHORS)
    nT, nA = len(turbines), len(anchors)
    families = [("F", s, h) for s in rd.SHAPES for h in rd.DURATIONS]

    for ki, target in enumerate(rd.TARGETS):
        y = data[target].to_numpy(dtype=float)
        usable = eligible & np.isfinite(y)
        if model_kind == "ridge":
            fitted = fit_ridge_window(features, y, turbine_id, usable, train, tuning, calibration)
        else:
            fitted = fit_gb(features, y, turbine_id, tcode, usable, train, tuning)
        scales = fitted["scales"]
        frames = {}
        for fname, mask in [("tuning", fitted["valid_mask"]), ("calibration", usable & calibration), ("test", usable & test)]:
            frames[fname] = rd.residual_frame(data, y[mask] - fitted["predict"](mask), mask, descriptor)
        grid = pd.DataFrame(rd.validation_bandwidth_grid(frames["tuning"], target, scales))
        bandwidth = float(grid.sort_values(["specific_median_abs", "specific_std", "distance_bandwidth"], kind="stable").iloc[0]["distance_bandwidth"])
        cal = peer_states(frames["calibration"], scales, bandwidth, turbines)
        tst = peer_states(frames["test"], scales, bandwidth, turbines)
        cal_stamps = cal["times"].to_numpy().astype("datetime64[ns]").astype("int64")
        stamps = tst["times"].to_numpy().astype("datetime64[ns]").astype("int64")
        centre = {ref: np.array([np.median(cal[ref][cal["valid"][:, i], i]) for i in range(nT)]) for ref in REFS}

        def limits(ref, qs):
            return np.array([np.quantile(np.abs(cal[ref][cal["valid"][:, i], i] - centre[ref][i]), qs) for i in range(nT)])

        # D1 rules chosen on October (three-row persistence).
        qstar = {}
        for ref in REFS:
            limf = limits(ref, QF)
            pers_rows = np.zeros(len(QF)); eps = np.zeros(len(QF)); rows_total = 0
            for i in range(nT):
                crow = np.where(cal["valid"][:, i])[0]
                ccont = np.r_[False, np.diff(cal_stamps[crow]) <= rd.MAX_GAP]
                pr = persistent_rows(np.abs(cal[ref][crow, i] - centre[ref][i])[:, None] > limf[i][None, :], ccont, 3)
                pers_rows += pr.sum(axis=0); eps += episode_starts(pr, ccont).sum(axis=0); rows_total += len(crow)
            rate = 100 * pers_rows / rows_total
            epf = 100 * eps / (rows_total / 144.0)
            for t, (kind, level) in enumerate(TYPES):
                ok = np.where((epf if kind == "episodes" else rate) <= level)[0]
                qstar[(ref, t)] = QF[ok[0]] if len(ok) else np.nan
        rules = [("q995", {ref: 0.995 for ref in REFS})]
        rules += [(f"{k}_{l:g}", {ref: qstar[(ref, t)] for ref in REFS}) for t, (k, l) in enumerate(TYPES)]
        evalq = sorted({q for _, d in rules for q in d.values() if np.isfinite(q)})
        qidx = {q: j for j, q in enumerate(evalq)}
        lim = {ref: limits(ref, evalq) for ref in REFS}
        nE = len(evalq)

        def jidx(qd, ref):
            return qidx[qd[ref]] if np.isfinite(qd[ref]) else None

        # Background burden in the test months.
        rows_t = np.zeros(nT); bg = np.zeros((nT, len(REFS), nE)); bge = np.zeros((nT, len(REFS), nE))
        point_rate = []
        for i in range(nT):
            rows = np.where(tst["valid"][:, i])[0]
            cont = np.r_[False, np.diff(stamps[rows]) <= rd.MAX_GAP]
            rows_t[i] = len(rows)
            for r, ref in enumerate(REFS):
                flags = np.abs(tst[ref][rows, i] - centre[ref][i])[:, None] > lim[ref][i][None, :]
                pr = persistent_rows(flags, cont, 3)
                bg[i, r] = pr.sum(axis=0); bge[i, r] = episode_starts(pr, cont).sum(axis=0)
                if ref == "distance" and len(rows):
                    point_rate.append(100 * flags[:, qidx[0.995]].mean())
        for rname, qd in rules:
            for r, ref in enumerate(REFS):
                j = jidx(qd, ref)
                out_rows["burden"].append({"config": name, "target": target, "rule": rname, "reference": ref, "q": qd[ref],
                                           "test_episodes_per_100_turbine_days": np.nan if j is None else 100 * bge[:, r, j].sum() / (rows_t.sum() / 144.0),
                                           "test_persistent_rate_pct": np.nan if j is None else 100 * bg[:, r, j].sum() / rows_t.sum()})

        # Scenario loop: family F, all scored windows.
        resid = tst["r"]
        nwin = np.zeros((nT, nA)); det = np.zeros((nT, nA, len(REFS), nE)); delays = {}
        for i, tur in enumerate(turbines):
            rows = np.where(tst["valid"][:, i])[0]
            ts = stamps[rows]
            cont = np.r_[False, np.diff(ts) <= rd.MAX_GAP]
            for a, anchor in enumerate(anchors):
                in_hour = np.where((ts >= anchor.value) & (ts <= (anchor + pd.Timedelta(hours=1)).value))[0]
                if len(in_hour) == 0:
                    continue
                start = ts[in_hour[0]]
                for fam, shape, hours in families:
                    if start + pd.Timedelta(hours=hours).value > pd.Timestamp("2016-01-01").value:
                        continue
                    window = np.where((ts >= start) & (ts < start + pd.Timedelta(hours=hours).value))[0]
                    if len(window) < 3:
                        continue
                    w_rows, w_ts, w_cont = rows[window], ts[window], cont[window].copy()
                    w_cont[0] = False
                    elapsed = (w_ts - start) / 6e10
                    fraction = np.ones(len(window)) if shape == "step" else np.clip(elapsed / max(hours * 60.0 - 10.0, 1.0), 0.0, 1.0)
                    for amp in rd.AMPLITUDES:
                        delta = amp * scales[tur] * fraction
                        nwin[i, a] += 1
                        for r, ref in enumerate(REFS):
                            if ref == "C1":
                                block = resid[w_rows].copy(); block[:, i] += delta
                                with warnings.catch_warnings():
                                    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                                    injected = block[:, i] - np.nanmedian(block, axis=1)
                            else:
                                injected = tst[ref][w_rows, i] + delta
                            pr = persistent_rows(np.abs(injected - centre[ref][i])[:, None] > lim[ref][i][None, :], w_cont, 3)
                            hit = pr.any(axis=0)
                            det[i, a, r] += hit
                            for rname, qd in rules:
                                j = jidx(qd, ref)
                                if j is not None and hit[j]:
                                    delays.setdefault((rname, ref), []).append((w_ts[int(np.argmax(pr[:, j]))] - start) / 6e10)

        seed = 20261210 + 100 * ki if name == "B0" else 20270501 + 1000 * ci + 100 * ki
        rng = np.random.default_rng(seed)
        draws = [(rng.integers(0, nT, nT), rng.integers(0, nA, nA)) for _ in range(DRAWS)]
        for rname, qd in rules:
            jr = {ref: jidx(qd, ref) for ref in REFS}

            def rate(ti, ai, ref):
                j = jr[ref]
                if j is None:
                    return np.nan
                return 100 * det[np.ix_(ti, ai)][..., REFS.index(ref), j].sum() / nwin[np.ix_(ti, ai)].sum()
            allT, allA = np.arange(nT), np.arange(nA)
            point = {ref: rate(allT, allA, ref) for ref in REFS}
            for comp in COMPARATORS:
                res = summarise(point["distance"] - point[comp], [rate(ti, ai, "distance") - rate(ti, ai, comp) for ti, ai in draws])
                out_rows["d1"].append({"config": name, "target": target, "rule": rname, "comparator": comp,
                                       "detection_distance_pct": point["distance"], "detection_comparator_pct": point[comp], **res})
        for (rname, ref), vals in delays.items():
            out_rows["delays"].append({"config": name, "target": target, "rule": rname, "reference": ref, "detected": len(vals),
                                       "median_delay_min": float(np.median(vals))})

        # Common state, ambient support, spread and model error.
        com = {}
        for fname in ["calibration", "test"]:
            g = frames[fname].groupby("timestamp").residual
            com[fname] = g.median()[g.count() >= 4].to_numpy()
        c0 = float(np.median(com["calibration"]))
        climit = float(np.quantile(np.abs(com["calibration"] - c0), 0.995))
        amb_train, amb_test = amb[usable & train], amb[usable & test]
        v = tst["valid"]
        tt = usable & test
        out_rows["summary"].append({
            "config": name, "target": target, "ambient": ambient, "train_start": str(train_start), "model": model_kind,
            "setting": fitted["setting"], "bandwidth": bandwidth, "train_rows": int((usable & train).sum()),
            "test_rmse": float(np.sqrt(np.mean((y[tt] - fitted["predict"](tt)) ** 2))),
            "ambient_test_outside_training_range_pct": 100 * float(np.mean((amb_test < np.nanmin(amb_train)) | (amb_test > np.nanmax(amb_train)))),
            "common_test_point_rate_pct": 100 * float(np.mean(np.abs(com["test"] - c0) > climit)),
            "specific_distance_point_rate_median_pct": float(np.median(point_rate)),
            "test_spread_distance_vs_midpoint_pct": 100 * (np.std(tst["distance"][v]) / np.std(tst["static_trim"][v]) - 1),
            "windows": int(nwin.sum())})
        print(f"{name} {target}: setting={fitted['setting']} bw={bandwidth} rmse={out_rows['summary'][-1]['test_rmse']:.3f} "
              f"common={out_rows['summary'][-1]['common_test_point_rate_pct']:.2f}% outside={out_rows['summary'][-1]['ambient_test_outside_training_range_pct']:.1f}%", flush=True)


def main():
    out = ROOT / "results_detect_fullseason"
    if out.exists():
        raise FileExistsError(out)
    path = rd.rc.PROJECT / "data/research_layers/health_twin_base_v1.csv.gz"
    manifest = json.loads(path.with_name("health_twin_base_v1_manifest.json").read_text())
    digest = sha(path)
    assert digest == manifest["output_sha256"]
    cols = list(dict.fromkeys(rd.SOURCE_COLUMNS + [LOCAL]))
    data = pd.read_csv(path, usecols=cols, parse_dates=["timestamp"]).sort_values(["timestamp", "turbine_id"], kind="stable").reset_index(drop=True)
    out_rows = {k: [] for k in ["d1", "burden", "delays", "summary"]}
    for ci, (name, ambient, start, kind) in enumerate(CONFIGS):
        run_config(ci, name, ambient, start, kind, data, digest, out_rows)
        if name == "B0":
            # Code check against results_detect_2015 (family F, three-row rules).
            ref_d1 = pd.read_csv(ROOT / "results_detect_2015/d1.csv")
            ref_d1 = ref_d1[ref_d1.family == "F"].set_index(["target", "rule", "comparator"])
            mine = pd.DataFrame(out_rows["d1"]).query("config == 'B0'").set_index(["target", "rule", "comparator"])
            for col in ["detection_distance_pct", "detection_comparator_pct", "point", "ci_low", "ci_high"]:
                a, b = mine[col], ref_d1.loc[mine.index, col]
                assert np.allclose(a, b, atol=1e-9, equal_nan=True), col
            ref_b = pd.read_csv(ROOT / "results_detect_2015/burden.csv").set_index(["target", "rule", "reference"])
            mb = pd.DataFrame(out_rows["burden"]).query("config == 'B0'").set_index(["target", "rule", "reference"])
            for col in ["test_episodes_per_100_turbine_days", "test_persistent_rate_pct"]:
                assert np.allclose(mb[col], ref_b.loc[mb.index, col], atol=1e-9, equal_nan=True), col
            print("B0 reproduces results_detect_2015 (d1 family F and burden)", flush=True)
    out.mkdir()
    for k, v in out_rows.items():
        pd.DataFrame(v).to_csv(out / f"{k}.csv", index=False)
    prov = {"input_sha256": digest, "runner_sha256": sha(__file__), "core_sha256": sha(ROOT / "core.py"),
            "addendum_sha256": sha(ROOT / "PROTOCOL_ADDENDUM_B.md"), "python": sys.version.split()[0],
            "numpy": np.__version__, "pandas": pd.__version__,
            "outputs": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "verification.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
