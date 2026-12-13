"""Part D of PROTOCOL.md on the 2015 alert chronology: D1 (calibration-locked alarm burden),
D2 (harmonized median in the F2/F3 curves), D3 (joint day-block bootstrap), D4 (synthetic
extensions), D5 (derating faults that change the descriptors) and D6 (six-row persistence).

Writes only to ./results_detect_2015 and refuses to overwrite it.
"""
from pathlib import Path
import importlib.util
import json
import sys
import warnings

import numpy as np
import pandas as pd

from core import ROOT, sha, peer_states

ANALYSIS = ROOT.parent
spec = importlib.util.spec_from_file_location("rd", ANALYSIS / "posthoc_2026-10-30/detection" / "run_detection.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)
spec2 = importlib.util.spec_from_file_location("f2", ANALYSIS / "posthoc_2026-11-02/matched_persistent_alert_rate" / "run_f2_2015.py")
f2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(f2)
interpolate = f2.interpolate

REFS = ["distance", "static_trim", "static_lower", "C1"]
F2NAME = {"distance": "distance", "static_trim": "static_trim", "C1": "fleet_median_residual"}
COMPARATORS = ["static_trim", "static_lower", "C1"]
Q13 = list(f2.Q)
QF = [round(0.95 + 0.0005 * k, 4) for k in range(100)]  # 0.9500 ... 0.9995
TYPES = [("episodes", 5.0), ("episodes", 10.0), ("episodes", 20.0), ("rate", 0.1), ("rate", 0.2), ("rate", 0.5)]
F2_RATES = [0.1, 0.2, 0.5, 1.0]
F3_LEVELS = [5.0, 10.0, 20.0, 40.0]
AMPS = rd.AMPLITUDES
DRAWS = 2000
NOV1 = pd.Timestamp("2015-11-01")


def persistent_rows(flags, contiguous, p):
    """Rows that end a run of p flagged rows on contiguous rows; flags is (rows x thresholds)."""
    out = np.zeros(flags.shape, dtype=bool)
    n = len(flags)
    if n < p:
        return out
    run = flags[p - 1:].copy()
    for j in range(1, p):
        run &= flags[p - 1 - j:n - j]
    for j in range(0, p - 1):
        run &= contiguous[p - 1 - j:n - j][:, None]
    out[p - 1:] = run
    return out


def episode_starts(pers, contiguous):
    previous = np.vstack([np.zeros((1, pers.shape[1]), dtype=bool), pers[:-1]]) & contiguous[:, None]
    return pers & ~previous


def block_days(rng, n, block=7):
    starts = np.arange(n - block + 1)
    sel = []
    while len(sel) < n:
        s = int(rng.choice(starts))
        sel.extend(range(s, s + block))
    return np.array(sel[:n])


def reading(point, lo, hi):
    if not np.isfinite(point) or not np.isfinite(lo):
        return "not estimable"
    return "better" if point > 0 and lo > 0 else "worse" if point < 0 and hi < 0 else "no clear difference"


def summarise(point, draws):
    draws = np.asarray(draws, dtype=float)
    ok = np.isfinite(draws)
    lo, hi = (np.quantile(draws[ok], [0.025, 0.975]) if ok.sum() >= 0.95 * len(draws) else (np.nan, np.nan))
    return {"point": point, "ci_low": lo, "ci_high": hi, "finite_draws": int(ok.sum()), "reading": reading(point, lo, hi)}


def main():
    out = ROOT / "results_detect_2015"
    if out.exists():
        raise FileExistsError(out)
    path = rd.rc.PROJECT / "data/research_layers/health_twin_base_v1.csv.gz"
    manifest = json.loads(path.with_name("health_twin_base_v1_manifest.json").read_text())
    digest = sha(path)
    assert digest == manifest["output_sha256"]
    ambient = rd.AMBIENT_SOURCES["independent_meteorology"]["column"]
    data = pd.read_csv(path, usecols=rd.SOURCE_COLUMNS, parse_dates=["timestamp"])
    data = data.sort_values(["timestamp", "turbine_id"], kind="stable").reset_index(drop=True)
    turbines = sorted(data["turbine_id"].dropna().astype(str).unique().tolist())
    turbine_id = data["turbine_id"].astype(str).to_numpy()
    features, _ = rd.make_feature_matrix(data, turbines, ambient)
    descriptor, _ = rd.regime_matrix(data, ambient)
    eligible = (data["timestamp"].ge(rd.MONITORING_START) & data["has_temperature_record"]
                & data["active_power_mean"].between(0.0, 2350.0) & data["wind_speed_mean"].between(4.0, 20.0)
                & data["generator_speed_mean"].ge(100.0) & data["power_reference_end"].ge(2200.0)
                & np.isfinite(features).all(axis=1) & np.isfinite(descriptor).all(axis=1)).to_numpy()
    time = data["timestamp"]
    train = (time.ge(rd.MONITORING_START) & time.lt(rd.TRAIN_END)).to_numpy()
    tuning = (time.ge(rd.TRAIN_END) & time.lt(rd.TUNING_END)).to_numpy()
    calibration = (time.ge(rd.TUNING_END) & time.lt(rd.CALIBRATION_END)).to_numpy()
    test = (time.ge(rd.CALIBRATION_END) & time.lt(rd.TEST_END)).to_numpy()
    dmean = np.mean(descriptor[eligible & train], axis=0)
    dscale = np.std(descriptor[eligible & train], axis=0)
    dscale = np.where(dscale > 1e-8, dscale, 1.0)
    descriptor = (descriptor - dmean) / dscale
    saved_config = pd.read_csv(rd.SAVED / "selected_configuration.csv").set_index("target")
    f_decision = pd.read_csv(ANALYSIS / "posthoc_2026-10-30/detection" / "results" / "detection_decision.csv")
    f2_curves = pd.read_csv(ANALYSIS / "posthoc_2026-11-02/matched_persistent_alert_rate" / "results_2015" / "f2_curves.csv")
    power_grid_src = data[["timestamp", "turbine_id", "active_power_mean", "power_reference_end"]]

    anchors = list(rd.ANCHORS)
    nT, nA, nR = len(turbines), len(anchors), len(REFS)
    families = ([("F", s, h, False) for s in rd.SHAPES for h in rd.DURATIONS]
                + [("slow", "drift", h, False) for h in (72, 168)]
                + [("load", s, h, True) for s in rd.SHAPES for h in (6, 24)])
    fam_names = ["F", "slow", "load"]
    out_rows = {k: [] for k in ["thresholds", "burden", "d1", "d4", "delays", "d2_curves", "d2_contrasts", "d3", "d5", "scale_degc", "checks"]}

    for ki, target in enumerate(rd.TARGETS):
        y = data[target].to_numpy(dtype=float)
        usable = eligible & np.isfinite(y)
        fitted = rd.fit_window(features, y, turbine_id, usable, train, tuning, calibration)
        assert fitted["alpha"] == float(saved_config.loc[target, "normal_model_alpha"])
        scales = fitted["residual_scales"]
        frames = {}
        for name, period in [("tuning", tuning), ("calibration", calibration), ("test", test)]:
            mask = fitted["valid_mask"] if name == "tuning" else usable & period
            frames[name] = rd.residual_frame(data, y[mask] - rd.predict(fitted["model"], features[mask]), mask, descriptor)
            frames[name + "_raw"] = rd.residual_frame(data, y[mask], mask, descriptor)
        grid = pd.DataFrame(rd.validation_bandwidth_grid(frames["tuning"], target, scales))
        bandwidth = float(grid.sort_values(["specific_median_abs", "specific_std", "distance_bandwidth"], kind="stable").iloc[0]["distance_bandwidth"])
        assert bandwidth == float(saved_config.loc[target, "selected_distance_bandwidth"])
        cal = peer_states(frames["calibration"], scales, bandwidth, turbines)
        tst = peer_states(frames["test"], scales, bandwidth, turbines)
        # Check against the manuscript scorer on the test month.
        _, f_valid, f_spec = rd.rc.states(frames["test"], frames["test_raw"], scales, bandwidth, turbines)
        assert (f_valid == tst["valid"]).all()
        for ref, fname in F2NAME.items():
            diff = np.nanmax(np.abs(np.where(f_valid, tst[ref] - f_spec[fname], 0)))
            assert diff <= 1e-9, (ref, diff)
        cal_stamps = cal["times"].to_numpy().astype("datetime64[ns]").astype("int64")
        stamps = tst["times"].to_numpy().astype("datetime64[ns]").astype("int64")
        resid = tst["r"]
        # Per-turbine scales in degrees C (D4a).
        sc = np.array([scales[t] for t in turbines])
        out_rows["scale_degc"].append({"target": target, "median_training_scale_degC": float(np.median(sc)),
                                       "min": float(sc.min()), "max": float(sc.max())})

        # Calibration centres and absolute deviations.
        centre = {ref: np.array([np.median(cal[ref][cal["valid"][:, i], i]) for i in range(nT)]) for ref in REFS}

        def limits(ref, qs):
            return np.array([np.quantile(np.abs(cal[ref][cal["valid"][:, i], i] - centre[ref][i]), qs) for i in range(nT)])

        # D1 / D6: choose q* on the calibration month.
        cal_rows_total = 0
        qstar = {}
        for p in (3, 6):
            for ref in REFS:
                limf = limits(ref, QF)
                pers_rows = np.zeros(len(QF)); eps = np.zeros(len(QF)); rows_total = 0
                for i in range(nT):
                    crow = np.where(cal["valid"][:, i])[0]
                    ccont = np.r_[False, np.diff(cal_stamps[crow]) <= rd.MAX_GAP]
                    flags = np.abs(cal[ref][crow, i] - centre[ref][i])[:, None] > limf[i][None, :]
                    pr = persistent_rows(flags, ccont, p)
                    pers_rows += pr.sum(axis=0)
                    eps += episode_starts(pr, ccont).sum(axis=0)
                    rows_total += len(crow)
                cal_rows_total = rows_total
                rate = 100 * pers_rows / rows_total
                epf = 100 * eps / (rows_total / 144.0)
                for t, (kind, level) in enumerate(TYPES):
                    series = epf if kind == "episodes" else rate
                    ok = np.where(series <= level)[0]
                    qstar[(p, ref, t)] = QF[ok[0]] if len(ok) else np.nan
                    out_rows["thresholds"].append({"target": target, "persistence": p, "reference": ref, "type": kind, "level": level,
                                                   "q_star": qstar[(p, ref, t)],
                                                   "calibration_value": float(series[ok[0]]) if len(ok) else np.nan})
        rules = [("q995", 3, {ref: 0.995 for ref in REFS})]
        rules += [(f"{k}_{l:g}", 3, {ref: qstar[(3, ref, t)] for ref in REFS}) for t, (k, l) in enumerate(TYPES)]
        rules += [("p6_q995", 6, {ref: 0.995 for ref in REFS})]
        rules += [(f"p6_{k}_{l:g}", 6, {ref: qstar[(6, ref, t)] for ref in REFS}) for t, (k, l) in enumerate(TYPES)]
        evalq = sorted(set(Q13) | {q for _, _, d in rules for q in d.values() if np.isfinite(q)})
        qidx = {q: j for j, q in enumerate(evalq)}
        q13idx = [qidx[q] for q in Q13]
        lim = {ref: limits(ref, evalq) for ref in REFS}
        nE = len(evalq)

        def rule_index(rule, ref):
            q = rule[2][ref]
            return qidx[q] if np.isfinite(q) else None

        # Background in the test months, per turbine and per day.
        rows_t = np.zeros(nT)
        bg = {p: np.zeros((nT, nR, nE)) for p in (3, 6)}
        bge = {p: np.zeros((nT, nR, nE)) for p in (3, 6)}
        bgd_rows = np.zeros((61, nR, nE)); bgd_eps = np.zeros((61, nR, nE)); rowsd = np.zeros(61)
        for i in range(nT):
            rows = np.where(tst["valid"][:, i])[0]
            ts = stamps[rows]
            cont = np.r_[False, np.diff(ts) <= rd.MAX_GAP]
            day = ((ts - NOV1.value) // (86400 * 10**9)).astype(int)
            rows_t[i] = len(rows)
            rowsd += np.bincount(day, minlength=61)
            for r, ref in enumerate(REFS):
                flags = np.abs(tst[ref][rows, i] - centre[ref][i])[:, None] > lim[ref][i][None, :]
                for p in (3, 6):
                    pr = persistent_rows(flags, cont, p)
                    st = episode_starts(pr, cont)
                    bg[p][i, r] = pr.sum(axis=0)
                    bge[p][i, r] = st.sum(axis=0)
                    if p == 3:
                        for j in range(nE):
                            bgd_rows[:, r, j] += np.bincount(day, weights=pr[:, j], minlength=61)
                            bgd_eps[:, r, j] += np.bincount(day, weights=st[:, j], minlength=61)

        # Realised burden in the test months for each rule.
        for name, p, qd in rules:
            for r, ref in enumerate(REFS):
                j = rule_index((name, p, qd), ref)
                out_rows["burden"].append({"target": target, "rule": name, "reference": ref, "q": qd[ref],
                                           "test_episodes_per_100_turbine_days": np.nan if j is None else 100 * bge[p][:, r, j].sum() / (rows_t.sum() / 144.0),
                                           "test_persistent_rate_pct": np.nan if j is None else 100 * bg[p][:, r, j].sum() / rows_t.sum()})

        # Scenario loop.
        keys = [f"{f}|{abs(a):g}" for f in fam_names for a in (1, 2, 3)]
        kidx = {k: j for j, k in enumerate(keys)}
        nK = len(keys)
        nwin = np.zeros((nT, nA, nK))
        det = {p: np.zeros((nT, nA, nK, nR, nE)) for p in (3, 6)}
        bgw = np.zeros((nT, nA, nK, nR, nE))
        delays = {}
        f_eval = 0; f_det = np.zeros(nR)
        power_grid = np.full(resid.shape, np.nan); pref_grid = np.full(resid.shape, np.nan)
        sub = power_grid_src[power_grid_src.timestamp.isin(tst["times"])]
        a_ = tst["times"].get_indexer(sub.timestamp); b_ = pd.Index(turbines).get_indexer(sub.turbine_id)
        okk = (a_ >= 0) & (b_ >= 0)
        power_grid[a_[okk], b_[okk]] = sub.active_power_mean.to_numpy(dtype=float)[okk]
        pref_grid[a_[okk], b_[okk]] = sub.power_reference_end.to_numpy(dtype=float)[okk]
        for i, tur in enumerate(turbines):
            rows = np.where(tst["valid"][:, i])[0]
            ts = stamps[rows]
            cont = np.r_[False, np.diff(ts) <= rd.MAX_GAP]
            for a, anchor in enumerate(anchors):
                in_hour = np.where((ts >= anchor.value) & (ts <= (anchor + pd.Timedelta(hours=1)).value))[0]
                if len(in_hour) == 0:
                    continue
                start = ts[in_hour[0]]
                for fam, shape, hours, load in families:
                    if start + pd.Timedelta(hours=hours).value > pd.Timestamp("2016-01-01").value:
                        continue
                    window = np.where((ts >= start) & (ts < start + pd.Timedelta(hours=hours).value))[0]
                    if len(window) < 3:
                        continue
                    w_rows, w_ts, w_cont = rows[window], ts[window], cont[window].copy()
                    w_cont[0] = False
                    base = {ref: tst[ref][w_rows, i] for ref in REFS}
                    bgflag = {ref: persistent_rows(np.abs(base[ref] - centre[ref][i])[:, None] > lim[ref][i][None, :], w_cont, 3).any(axis=0)
                              for ref in REFS}
                    f_evaluable = fam == "F" and not any(bgflag[ref][qidx[0.995]] for ref in ["distance", "static_trim", "C1"])
                    elapsed = (w_ts - start) / 6e10
                    fraction = np.ones(len(window)) if shape == "step" else np.clip(elapsed / max(hours * 60.0 - 10.0, 1.0), 0.0, 1.0)
                    if load:
                        fraction = fraction * np.clip((power_grid[w_rows, i] / 2300.0 - 0.5) / 0.5, 0.0, 1.0)
                    for amp in AMPS:
                        key = kidx[f"{fam}|{abs(amp):g}"]
                        delta = amp * scales[tur] * fraction
                        nwin[i, a, key] += 1
                        if f_evaluable:
                            f_eval += 1
                        for r, ref in enumerate(REFS):
                            if ref == "C1":
                                block = resid[w_rows].copy()
                                block[:, i] += delta
                                with warnings.catch_warnings():
                                    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                                    injected = block[:, i] - np.nanmedian(block, axis=1)
                            else:
                                injected = base[ref] + delta
                            flags = np.abs(injected - centre[ref][i])[:, None] > lim[ref][i][None, :]
                            for p in (3, 6):
                                pr = persistent_rows(flags, w_cont, p)
                                hit = pr.any(axis=0)
                                det[p][i, a, key, r] += hit
                                if p == 3:
                                    bgw[i, a, key, r] += bgflag[ref]
                                    if f_evaluable:
                                        f_det[r] += hit[qidx[0.995]]
                                for name, pp, qd in rules:
                                    if pp != p:
                                        continue
                                    j = rule_index((name, pp, qd), ref)
                                    if j is None or not hit[j]:
                                        continue
                                    first = int(np.argmax(pr[:, j]))
                                    delays.setdefault((fam, name, ref), []).append((w_ts[first] - start) / 6e10)
        # Reproduction of F (q = 0.995, F's evaluability rule).
        fd = f_decision[(f_decision.variant == "q995") & (f_decision.target == target)].iloc[0]
        assert f_eval == int(fd.evaluable), (f_eval, fd.evaluable)
        for r, ref in enumerate(REFS):
            if ref in F2NAME:
                assert abs(100 * f_det[r] / f_eval - fd[f"detection_{F2NAME[ref]}_pct"]) <= 1e-9
        # Reproduction of the F2 curves (F family, all scored windows, Q13).
        Fk = [kidx[f"F|{a}"] for a in (1, 2, 3)]
        n_F = nwin[:, :, Fk].sum()
        x13 = 100 * bg[3][:, :, q13idx].sum(axis=0) / rows_t.sum()
        d13 = 100 * det[3][:, :, Fk][..., q13idx].sum(axis=(0, 1, 2)) / n_F
        for r, ref in enumerate(REFS):
            if ref in F2NAME:
                c = f2_curves[(f2_curves.target == target) & (f2_curves.reference == F2NAME[ref])].sort_values("q")
                assert np.allclose(c.detection_pct.to_numpy(), d13[r], atol=1e-9)
                assert np.allclose(c.test_alarm_rate_pct.to_numpy(), x13[r], atol=1e-9)
        out_rows["checks"].append({"target": target, "f_evaluable": f_eval, "f2_curves_reproduced": True,
                                   "calibration_rows": cal_rows_total})
        print(f"{target}: reproduction checks passed", flush=True)

        # D1 and D4: detection at locked rules, two-way bootstrap over turbines and anchors.
        rng = np.random.default_rng(20261210 + 100 * ki)
        draws = [(rng.integers(0, nT, nT), rng.integers(0, nA, nA)) for _ in range(DRAWS)]
        for fam in fam_names:
            fk = [kidx[f"{fam}|{a}"] for a in (1, 2, 3)]
            for name, p, qd in rules:
                jr = {ref: rule_index((name, p, qd), ref) for ref in REFS}

                def rate(ti, ai, ref):
                    j = jr[ref]
                    if j is None:
                        return np.nan
                    n = nwin[np.ix_(ti, ai, fk)].sum()
                    return 100 * det[p][np.ix_(ti, ai, fk)][..., REFS.index(ref), j].sum() / n
                allT, allA = np.arange(nT), np.arange(nA)
                point = {ref: rate(allT, allA, ref) for ref in REFS}
                for comp in COMPARATORS:
                    est = point["distance"] - point[comp]
                    boots = [rate(ti, ai, "distance") - rate(ti, ai, comp) for ti, ai in draws]
                    res = summarise(est, boots)
                    row = {"target": target, "family": fam, "rule": name, "comparator": comp,
                           "detection_distance_pct": point["distance"], "detection_comparator_pct": point[comp], **res}
                    out_rows["d1" if fam == "F" else "d4"].append(row)
        for (fam, name, ref), vals in delays.items():
            out_rows["delays"].append({"target": target, "family": fam, "rule": name, "reference": ref,
                                       "detected": len(vals), "median_delay_min": float(np.median(vals)),
                                       "p25_delay_min": float(np.quantile(vals, 0.25)), "p75_delay_min": float(np.quantile(vals, 0.75))})

        # D2: F2 and F3 curves with the harmonized comparator (same bootstrap draws as F2/F3).
        def curves(ti, ai, days=None):
            if days is None:
                rows_sum = rows_t[ti].sum()
                x = 100 * bg[3][ti][:, :, q13idx].sum(axis=0) / rows_sum
                epf = 100 * bge[3][ti][:, :, q13idx].sum(axis=0) / (rows_sum / 144.0)
                n = nwin[np.ix_(ti, ai, Fk)].sum()
                d = 100 * det[3][np.ix_(ti, ai, Fk)][..., q13idx].sum(axis=(0, 1, 2)) / n
                b = 100 * bgw[np.ix_(ti, ai, Fk)][..., q13idx].sum(axis=(0, 1, 2)) / n
            else:
                rows_sum = rowsd[days].sum()
                x = 100 * bgd_rows[days][:, :, q13idx].sum(axis=0) / rows_sum
                epf = 100 * bgd_eps[days][:, :, q13idx].sum(axis=0) / (rows_sum / 144.0)
                n = nwin[:, ai][:, :, Fk].sum()
                d = 100 * det[3][:, ai][:, :, Fk][..., q13idx].sum(axis=(0, 1, 2)) / n
                b = 100 * bgw[:, ai][:, :, Fk][..., q13idx].sum(axis=(0, 1, 2)) / n
            return x, epf, d, d - b

        allT, allA = np.arange(nT), np.arange(nA)
        x0, ep0, d0, e0 = curves(allT, allA)
        for r, ref in enumerate(REFS):
            for k, q in enumerate(Q13):
                out_rows["d2_curves"].append({"target": target, "reference": ref, "q": q, "test_alarm_rate_pct": x0[r, k],
                                              "episodes_per_100_turbine_days": ep0[r, k], "detection_pct": d0[r, k],
                                              "excess_detection_pct": e0[r, k]})
        for axis, levels, seed in [("rate", F2_RATES, 20261103), ("episodes", F3_LEVELS, 20261107)]:
            rngd = np.random.default_rng(seed + 100 * ki)
            boots = {(m, l): [] for m in ("detection", "excess") for l in levels}
            for _ in range(DRAWS):
                ti, ai = rngd.integers(0, nT, nT), rngd.integers(0, nA, nA)
                x, ep, d, e = curves(ti, ai)
                xx = x if axis == "rate" else ep
                for m, val in (("detection", d), ("excess", e)):
                    for l in levels:
                        boots[(m, l)].append(interpolate(xx[0], val[0], l) - interpolate(xx[2], val[2], l))
            xx0 = x0 if axis == "rate" else ep0
            for m, val in (("detection", d0), ("excess", e0)):
                for l in levels:
                    point = interpolate(xx0[0], val[0], l) - interpolate(xx0[2], val[2], l)
                    out_rows["d2_contrasts"].append({"target": target, "axis": axis, "measure": m, "level": l,
                                                     "comparator": "static_lower", **summarise(point, boots[(m, l)])})
        # D3: joint seven-day block bootstrap over test days (all turbines together).
        anchor_day = np.array([(an - NOV1).days for an in anchors])
        rngj = np.random.default_rng(20261211 + 100 * ki)
        jb = {(axis, comp, l): [] for axis, levels in (("rate", F2_RATES), ("episodes", F3_LEVELS)) for comp in COMPARATORS for l in levels}
        for _ in range(DRAWS):
            days = block_days(rngj, 61)
            ai = np.concatenate([np.where(anchor_day == dd)[0] for dd in days])
            if len(ai) == 0:
                continue
            x, ep, d, e = curves(None, ai, days)
            for axis, levels, xx in (("rate", F2_RATES, x), ("episodes", F3_LEVELS, ep)):
                for comp in COMPARATORS:
                    c = REFS.index(comp)
                    for l in levels:
                        jb[(axis, comp, l)].append(interpolate(xx[0], d[0], l) - interpolate(xx[c], d[c], l))
        for (axis, comp, l), vals in jb.items():
            xx0 = x0 if axis == "rate" else ep0
            c = REFS.index(comp)
            point = interpolate(xx0[0], d0[0], l) - interpolate(xx0[c], d0[c], l)
            out_rows["d3"].append({"target": target, "axis": axis, "level": l, "comparator": comp,
                                   "share_finite_pct": 100 * np.mean(np.isfinite(vals)), **summarise(point, vals)})

        # D5: derating that changes the target's descriptors, manuscript rule (q = 0.995).
        arr = tst["_arrays"]
        desc_grid = np.full((*resid.shape, 7), np.nan)
        fa = tst["times"].get_indexer(frames["test"].timestamp); fb = pd.Index(turbines).get_indexer(frames["test"].turbine_id)
        desc_grid[fa, fb, :] = frames["test"][[f"regime_{c}" for c in range(7)]].to_numpy()
        j995 = qidx[0.995]
        d5 = {"n": 0, "kept_if_pref_drops": [], "neff_before": [], "neff_after": [], "top5_before": [], "top5_after": [],
              "hit_distance_modified": 0, "hit_distance_plain": 0, "hit_static_trim": 0, "hit_C1": 0}
        for i, tur in enumerate(turbines):
            rows = np.where(tst["valid"][:, i])[0]
            ts = stamps[rows]
            cont = np.r_[False, np.diff(ts) <= rd.MAX_GAP]
            for a, anchor in enumerate(anchors):
                in_hour = np.where((ts >= anchor.value) & (ts <= (anchor + pd.Timedelta(hours=1)).value))[0]
                if len(in_hour) == 0:
                    continue
                start = ts[in_hour[0]]
                for hours in (6, 24):
                    window = np.where((ts >= start) & (ts < start + pd.Timedelta(hours=hours).value))[0]
                    if len(window) < 3:
                        continue
                    w_rows, w_cont = rows[window], cont[window].copy()
                    w_cont[0] = False
                    dmod = desc_grid[w_rows].copy()
                    dmod[:, i, 0] += (-0.2 * power_grid[w_rows, i] / 2300.0) / dscale[0]
                    dmod[:, i, 4] += 3.0 / dscale[4]
                    dist = np.sqrt(np.sum((dmod[:, i, None, :] - dmod[:, :, :]) ** 2, axis=2))
                    keep = arr["keep"][w_rows, i]
                    kern = np.where(keep, -0.5 * (dist / bandwidth) ** 2, -np.inf)
                    mx = np.max(kern, axis=1, keepdims=True)
                    w = np.exp(kern - np.where(np.isfinite(mx), mx, 0))
                    order = arr["order"][w_rows, i]
                    cum = np.cumsum(np.take_along_axis(w, order, axis=1), axis=1)
                    idx = np.argmax(cum >= w.sum(axis=1, keepdims=True) / 2, axis=1)
                    ref_mod = np.take_along_axis(arr["sorted_values"][w_rows, i], idx[:, None], axis=1)[:, 0]
                    w0 = arr["weights"][w_rows, i]
                    for ww, key in ((w0, "before"), (w, "after")):
                        d5[f"neff_{key}"] += list(ww.sum(axis=1) ** 2 / (ww ** 2).sum(axis=1))
                        srt = -np.sort(-ww / ww.sum(axis=1, keepdims=True), axis=1)
                        d5[f"top5_{key}"] += list(srt[:, :5].sum(axis=1))
                    d5["kept_if_pref_drops"] += list(0.8 * pref_grid[w_rows, i] >= 2200.0)
                    for amp in AMPS:
                        delta = amp * scales[tur]
                        d5["n"] += 1
                        cand = {"hit_distance_modified": resid[w_rows, i] - ref_mod + delta,
                                "hit_distance_plain": tst["distance"][w_rows, i] + delta,
                                "hit_static_trim": tst["static_trim"][w_rows, i] + delta}
                        block = resid[w_rows].copy(); block[:, i] += delta
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                            cand["hit_C1"] = block[:, i] - np.nanmedian(block, axis=1)
                        for keyname, val in cand.items():
                            ref = "C1" if keyname == "hit_C1" else ("static_trim" if keyname == "hit_static_trim" else "distance")
                            flags = (np.abs(val - centre[ref][i]) > lim[ref][i][j995])[:, None]
                            d5[keyname] += int(persistent_rows(flags, w_cont, 3).any())
        out_rows["d5"].append({"target": target, "scenarios": d5["n"],
                               "rows_kept_if_power_reference_fell_pct": 100 * float(np.mean(d5["kept_if_pref_drops"])),
                               "neff_median_before": float(np.median(d5["neff_before"])), "neff_median_after": float(np.median(d5["neff_after"])),
                               "top5_weight_share_median_before": float(np.median(d5["top5_before"])),
                               "top5_weight_share_median_after": float(np.median(d5["top5_after"])),
                               **{k.replace("hit_", "detection_") + "_pct": 100 * d5[k] / d5["n"] for k in d5 if k.startswith("hit_")}})
        print(f"{target}: done", flush=True)

    out.mkdir()
    for k, v in out_rows.items():
        pd.DataFrame(v).to_csv(out / f"{k}.csv", index=False)
    prov = {"input_sha256": digest, "runner_sha256": sha(__file__), "core_sha256": sha(ROOT / "core.py"),
            "protocol_sha256": sha(ROOT / "PROTOCOL.md"), "f_runner_sha256": sha(ANALYSIS / "posthoc_2026-10-30/detection" / "run_detection.py"),
            "f2_runner_sha256": sha(ANALYSIS / "posthoc_2026-11-02/matched_persistent_alert_rate" / "run_f2_2015.py"),
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "outputs": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "verification.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
