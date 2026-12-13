"""Part D of PROTOCOL.md on the 2021-2022 chronology: D1 (calibration-locked alarm burden, fixed and
EWMA rules) and D2 (harmonized median in the F2/F3 curves). Post hoc and descriptive.

Writes only to ./results_detect_2122 and refuses to overwrite it.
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
H_RUNNER = ANALYSIS / "confirmation_2021-2022" / "code" / "run_h3_h4.py"
spec = importlib.util.spec_from_file_location("run_h3_h4", H_RUNNER)
hb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hb)
DATA = ANALYSIS / "confirmation_2021-2022" / "data" / "research_layers" / "health_twin_base_v1.csv.gz"

REFS = ["distance", "static_trim", "static_lower", "fleet_median_residual"]
PRIMARY = ["distance", "static_trim", "fleet_median_residual"]
COMPARATORS = ["static_trim", "static_lower", "fleet_median_residual"]
Q13 = [0.950, 0.960, 0.970, 0.975, 0.980, 0.985, 0.990, 0.9925, 0.995, 0.996, 0.997, 0.998, 0.999]
QF = [round(0.95 + 0.0005 * k, 4) for k in range(100)]
TYPES = [("episodes", 5.0), ("episodes", 10.0), ("episodes", 20.0), ("rate", 0.1), ("rate", 0.2), ("rate", 0.5)]
F2_RATES = [0.1, 0.2, 0.5, 1.0]
F3_LEVELS = [5.0, 10.0, 20.0, 40.0]
SEED_OFFSET = {"fixed": 50000, "ewma": 60000}
DRAWS = 2000


def persistent_rows(flags, contiguous):
    out = np.zeros(flags.shape, dtype=bool)
    if len(flags) >= 3:
        out[2:] = flags[2:] & flags[1:-1] & flags[:-2] & (contiguous[2:] & contiguous[1:-1])[:, None]
    return out


def episode_starts(pers, contiguous):
    previous = np.vstack([np.zeros((1, pers.shape[1]), dtype=bool), pers[:-1]]) & contiguous[:, None]
    return pers & ~previous


def interpolate(x, d, a):
    keep = x > 0
    if keep.sum() < 2:
        return np.nan
    lx, dd = np.log10(x[keep]), d[keep]
    order = np.lexsort((dd, lx))
    lx, dd = lx[order], dd[order]
    la = np.log10(a)
    if la < lx[0] or la > lx[-1]:
        return np.nan
    return float(np.interp(la, lx, dd))


def summarise(point, draws):
    draws = np.asarray(draws, dtype=float)
    ok = np.isfinite(draws)
    lo, hi = (np.quantile(draws[ok], [0.025, 0.975]) if ok.sum() >= 0.95 * len(draws) else (np.nan, np.nan))
    rd = ("not estimable" if not np.isfinite(point) or not np.isfinite(lo)
          else "better" if point > 0 and lo > 0 else "worse" if point < 0 and hi < 0 else "no clear difference")
    return {"point": point, "ci_low": lo, "ci_high": hi, "finite_draws": int(ok.sum()), "reading": rd}


def main():
    out = ROOT / "results_detect_2122"
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads(DATA.with_name("health_twin_base_v1_manifest.json").read_text())
    digest = sha(DATA)
    assert digest == manifest["output_sha256"]
    saved = pd.read_csv(ANALYSIS / "confirmation_2021-2022" / "results" / "h3_h4" / "h3_h4_detection.csv")
    f2c = pd.read_csv(ANALYSIS / "posthoc_2026-11-02/matched_persistent_alert_rate" / "results_2021_2022" / "f2_curves.csv")
    data = pd.read_csv(DATA, usecols=hb.SOURCE_COLUMNS, parse_dates=["timestamp"]).sort_values(
        ["timestamp", "turbine_id"], kind="stable").reset_index(drop=True)
    turbines = sorted(data.turbine_id.unique())
    turbine = data.turbine_id.to_numpy()
    time = data.timestamp
    x, rawdesc, eligible = hb.rc.prepare(data, hb.AMBIENT, turbines)
    train = (time.ge(hb.START) & time.lt(hb.TRAIN_END)).to_numpy()
    tuning = (time.ge(hb.TRAIN_END) & time.lt(hb.TUNING_END)).to_numpy()
    calibration = (time.ge(hb.TUNING_END) & time.lt(hb.CALIBRATION_END)).to_numpy()
    test = (time.ge(hb.CALIBRATION_END) & time.lt(hb.TEST_END)).to_numpy()
    scale = np.std(rawdesc[eligible & train], axis=0)
    descriptor = (rawdesc - np.mean(rawdesc[eligible & train], axis=0)) / np.where(scale > 1e-8, scale, 1.0)
    anchors = list(hb.ANCHORS)
    nT, nA, nR = len(turbines), len(anchors), len(REFS)
    res = {k: [] for k in ["thresholds", "burden", "d1", "delays", "d2_curves", "d2_contrasts", "checks"]}

    for ki, target in enumerate(hb.TARGETS):
        y = data[target].to_numpy(dtype=float)
        usable = eligible & np.isfinite(y)
        fitted = hb.fit_window(x, y, turbine, usable, train, tuning, calibration)
        scales = fitted["residual_scales"]
        frames = {}
        for name, mask in [("tuning", fitted["valid_mask"]), ("calibration", usable & calibration), ("test", usable & test)]:
            frames[name] = hb.residual_frame(data, y[mask] - hb.predict(fitted["model"], x[mask]), mask, descriptor)
            frames[name + "_raw"] = hb.residual_frame(data, y[mask], mask, descriptor)
        grid = pd.DataFrame(hb.validation_bandwidth_grid(frames["tuning"], target, scales))
        bandwidth = float(grid.sort_values(["specific_median_abs", "specific_std", "distance_bandwidth"], kind="stable").iloc[0]["distance_bandwidth"])
        cal_t, cal_v, cal_s = hb.rc.states(frames["calibration"], frames["calibration_raw"], scales, bandwidth, turbines)
        test_t, test_v, test_s = hb.rc.states(frames["test"], frames["test_raw"], scales, bandwidth, turbines)
        for period, (tt, vv, ss) in (("calibration", (cal_t, cal_v, cal_s)), ("test", (test_t, test_v, test_s))):
            ps = peer_states(frames[period], scales, bandwidth, turbines)
            assert (ps["valid"] == vv).all()
            assert np.nanmax(np.abs(np.where(vv, ps["distance"] - ss["distance"], 0))) <= 1e-9
            ss["static_lower"] = ps["static_lower"]
        cal_stamps = cal_t.to_numpy().astype("datetime64[ns]").astype("int64")
        stamps = test_t.to_numpy().astype("datetime64[ns]").astype("int64")
        mats = {"residual": hb.matrix(frames["test"], test_t, turbines)}

        # Calibration statistics, centres and q* on the fine grid.
        calstat, centres = {}, {}
        for i in range(nT):
            crow = np.where(cal_v[:, i])[0]
            ccont = hb.contiguity(cal_stamps[crow])
            for ref in REFS:
                s = cal_s[ref][crow, i]
                for rule in hb.RULES:
                    stat = s if rule == "fixed" else hb.ewma(s, ccont)
                    calstat[(rule, ref, i)] = (stat, ccont)
                    centres[(rule, ref, i)] = float(np.median(stat))
        cal_rows_total = sum(len(calstat[("fixed", "distance", i)][0]) for i in range(nT))
        qstar = {}
        for rule in hb.RULES:
            for ref in REFS:
                pr_rows = np.zeros(len(QF)); eps = np.zeros(len(QF))
                for i in range(nT):
                    stat, ccont = calstat[(rule, ref, i)]
                    lim = np.quantile(np.abs(stat - centres[(rule, ref, i)]), QF)
                    pr = persistent_rows(np.abs(stat - centres[(rule, ref, i)])[:, None] > lim[None, :], ccont)
                    pr_rows += pr.sum(axis=0); eps += episode_starts(pr, ccont).sum(axis=0)
                rate = 100 * pr_rows / cal_rows_total
                epf = 100 * eps / (cal_rows_total / 144.0)
                for t, (kind, level) in enumerate(TYPES):
                    series = epf if kind == "episodes" else rate
                    ok = np.where(series <= level)[0]
                    qstar[(rule, ref, t)] = QF[ok[0]] if len(ok) else np.nan
                    res["thresholds"].append({"target": target, "rule": rule, "reference": ref, "type": kind, "level": level,
                                              "q_star": qstar[(rule, ref, t)],
                                              "calibration_value": float(series[ok[0]]) if len(ok) else np.nan})
        evalq = sorted(set(Q13) | {q for q in qstar.values() if np.isfinite(q)})
        qidx = {q: j for j, q in enumerate(evalq)}
        q13 = [qidx[q] for q in Q13]
        nE = len(evalq)
        limits = {}
        for (rule, ref, i), (stat, _) in calstat.items():
            limits[(rule, ref, i)] = np.quantile(np.abs(stat - centres[(rule, ref, i)]), evalq)

        acc = {rule: {"bg_rows": np.zeros((nT, nR, nE)), "bg_eps": np.zeros((nT, nR, nE)), "det": np.zeros((nT, nA, nR, nE)),
                      "bgw": np.zeros((nT, nA, nR, nE)), "f_eval": 0, "f_det": np.zeros(nR)} for rule in hb.RULES}
        delays = {}
        rows_t, nwin = np.zeros(nT), np.zeros((nT, nA))
        for i, tur in enumerate(turbines):
            rows = np.where(test_v[:, i])[0]
            ts = stamps[rows]
            cont = hb.contiguity(ts)
            rows_t[i] = len(rows)
            base_s = {ref: test_s[ref][rows, i] for ref in REFS}
            base_z = {ref: hb.ewma(base_s[ref], cont) for ref in REFS}
            for rule in hb.RULES:
                for r, ref in enumerate(REFS):
                    stat = base_s[ref] if rule == "fixed" else base_z[ref]
                    pr = persistent_rows(np.abs(stat - centres[(rule, ref, i)])[:, None] > limits[(rule, ref, i)][None, :], cont)
                    acc[rule]["bg_rows"][i, r] = pr.sum(axis=0)
                    acc[rule]["bg_eps"][i, r] = episode_starts(pr, cont).sum(axis=0)
            for a, anchor in enumerate(anchors):
                in_hour = np.where((ts >= anchor.value) & (ts <= (anchor + pd.Timedelta(hours=1)).value))[0]
                if len(in_hour) == 0:
                    continue
                start = ts[in_hour[0]]
                for hours in hb.DURATIONS:
                    window = np.where((ts >= start) & (ts < start + pd.Timedelta(hours=hours).value))[0]
                    if len(window) < 3:
                        continue
                    w_rows, w_ts = rows[window], ts[window]
                    w_cont = cont[window].copy()
                    first_cont = bool(w_cont[0])
                    w_cont[0] = False
                    z_prev = {ref: (base_z[ref][window[0] - 1] if first_cont else None) for ref in REFS}
                    ecal = np.r_[first_cont, cont[window][1:]]
                    bg = {}
                    for rule in hb.RULES:
                        for ref in REFS:
                            stat = base_s[ref][window] if rule == "fixed" else base_z[ref][window]
                            bg[(rule, ref)] = persistent_rows(np.abs(stat - centres[(rule, ref, i)])[:, None] > limits[(rule, ref, i)][None, :], w_cont).any(axis=0)
                    f_ev = {rule: not any(bg[(rule, ref)][qidx[0.995]] for ref in PRIMARY) for rule in hb.RULES}
                    elapsed = (w_ts - start) / 6e10
                    for shape in hb.SHAPES:
                        fraction = np.ones(len(window)) if shape == "step" else np.clip(elapsed / max(hours * 60.0 - 10.0, 1.0), 0.0, 1.0)
                        for amp in hb.AMPLITUDES:
                            delta = amp * scales[tur] * fraction
                            nwin[i, a] += 1
                            injected = {}
                            for ref in REFS:
                                if ref == "fleet_median_residual":
                                    block = mats["residual"][w_rows].copy()
                                    block[:, i] += delta
                                    with warnings.catch_warnings():
                                        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                                        injected[ref] = block[:, i] - np.nanmedian(block, axis=1)
                                else:
                                    injected[ref] = base_s[ref][window] + delta
                            for rule in hb.RULES:
                                if f_ev[rule]:
                                    acc[rule]["f_eval"] += 1
                                for r, ref in enumerate(REFS):
                                    stat = injected[ref] if rule == "fixed" else hb.ewma(injected[ref], ecal, z_prev[ref])
                                    pr = persistent_rows(np.abs(stat - centres[(rule, ref, i)])[:, None] > limits[(rule, ref, i)][None, :], w_cont)
                                    hit = pr.any(axis=0)
                                    acc[rule]["det"][i, a, r] += hit
                                    acc[rule]["bgw"][i, a, r] += bg[(rule, ref)]
                                    if f_ev[rule]:
                                        acc[rule]["f_det"][r] += hit[qidx[0.995]]
                                    for t in range(len(TYPES)):
                                        q = qstar[(rule, ref, t)]
                                        if np.isfinite(q) and hit[qidx[q]]:
                                            first = int(np.argmax(pr[:, qidx[q]]))
                                            delays.setdefault((rule, t, ref), []).append((w_ts[first] - start) / 6e10)
        for rule in hb.RULES:
            A = acc[rule]
            sv = saved[(saved["rule"] == rule) & (saved.variant == "q995") & (saved.target == target)].iloc[0]
            assert A["f_eval"] == int(sv.evaluable), (rule, A["f_eval"], sv.evaluable)
            for r, ref in enumerate(REFS):
                if ref in PRIMARY:
                    assert abs(100 * A["f_det"][r] / A["f_eval"] - sv[f"detection_{ref}_pct"]) <= 1e-9
            x13 = 100 * A["bg_rows"][:, :, q13].sum(axis=0) / rows_t.sum()
            d13 = 100 * A["det"][..., q13].sum(axis=(0, 1)) / nwin.sum()
            for r, ref in enumerate(REFS):
                if ref in PRIMARY:
                    c = f2c[(f2c["rule"] == rule) & (f2c.target == target) & (f2c.reference == ref)].sort_values("q")
                    assert np.allclose(c.detection_pct.to_numpy(), d13[r], atol=1e-9)
                    assert np.allclose(c.test_alarm_rate_pct.to_numpy(), x13[r], atol=1e-9)
            res["checks"].append({"target": target, "rule": rule, "f_evaluable": A["f_eval"], "f2_curves_reproduced": True})

            for t, (kind, level) in enumerate(TYPES):
                for r, ref in enumerate(REFS):
                    q = qstar[(rule, ref, t)]
                    j = qidx[q] if np.isfinite(q) else None
                    res["burden"].append({"target": target, "rule": rule, "type": kind, "level": level, "reference": ref, "q": q,
                                          "test_episodes_per_100_turbine_days": np.nan if j is None else 100 * A["bg_eps"][:, r, j].sum() / (rows_t.sum() / 144.0),
                                          "test_persistent_rate_pct": np.nan if j is None else 100 * A["bg_rows"][:, r, j].sum() / rows_t.sum()})
                rng = np.random.default_rng(20261210 + 100 * ki + 10000 * t + 50000 + (0 if rule == "fixed" else 1000))
                draws = [(rng.integers(0, nT, nT), rng.integers(0, nA, nA)) for _ in range(DRAWS)]

                def rate(ti, ai, ref):
                    q = qstar[(rule, ref, t)]
                    if not np.isfinite(q):
                        return np.nan
                    return 100 * A["det"][np.ix_(ti, ai)][..., REFS.index(ref), qidx[q]].sum() / nwin[np.ix_(ti, ai)].sum()
                allT, allA = np.arange(nT), np.arange(nA)
                for comp in COMPARATORS:
                    pt = rate(allT, allA, "distance") - rate(allT, allA, comp)
                    boots = [rate(ti, ai, "distance") - rate(ti, ai, comp) for ti, ai in draws]
                    res["d1"].append({"target": target, "rule": rule, "type": kind, "level": level, "comparator": comp,
                                      "detection_distance_pct": rate(allT, allA, "distance"), "detection_comparator_pct": rate(allT, allA, comp),
                                      **summarise(pt, boots)})

            def curves(ti, ai):
                rs = rows_t[ti].sum()
                xr = 100 * A["bg_rows"][ti][:, :, q13].sum(axis=0) / rs
                ep = 100 * A["bg_eps"][ti][:, :, q13].sum(axis=0) / (rs / 144.0)
                n = nwin[np.ix_(ti, ai)].sum()
                d = 100 * A["det"][np.ix_(ti, ai)][..., q13].sum(axis=(0, 1)) / n
                b = 100 * A["bgw"][np.ix_(ti, ai)][..., q13].sum(axis=(0, 1)) / n
                return xr, ep, d, d - b
            allT, allA = np.arange(nT), np.arange(nA)
            x0, ep0, d0, e0 = curves(allT, allA)
            for r, ref in enumerate(REFS):
                for k, q in enumerate(Q13):
                    res["d2_curves"].append({"target": target, "rule": rule, "reference": ref, "q": q, "test_alarm_rate_pct": x0[r, k],
                                             "episodes_per_100_turbine_days": ep0[r, k], "detection_pct": d0[r, k], "excess_detection_pct": e0[r, k]})
            sl = REFS.index("static_lower")
            for axis, levels, seed in (("rate", F2_RATES, 20261103), ("episodes", F3_LEVELS, 20261107)):
                rngd = np.random.default_rng(seed + 100 * ki + SEED_OFFSET[rule])
                boots = {(m, l): [] for m in ("detection", "excess") for l in levels}
                for _ in range(DRAWS):
                    ti, ai = rngd.integers(0, nT, nT), rngd.integers(0, nA, nA)
                    xr, ep, d, e = curves(ti, ai)
                    xx = xr if axis == "rate" else ep
                    for m, val in (("detection", d), ("excess", e)):
                        for l in levels:
                            boots[(m, l)].append(interpolate(xx[0], val[0], l) - interpolate(xx[sl], val[sl], l))
                xx0 = x0 if axis == "rate" else ep0
                for m, val in (("detection", d0), ("excess", e0)):
                    for l in levels:
                        pt = interpolate(xx0[0], val[0], l) - interpolate(xx0[sl], val[sl], l)
                        res["d2_contrasts"].append({"target": target, "rule": rule, "axis": axis, "measure": m, "level": l,
                                                    "comparator": "static_lower", **summarise(pt, boots[(m, l)])})
        for (rule, t, ref), vals in delays.items():
            kind, level = TYPES[t]
            res["delays"].append({"target": target, "rule": rule, "type": kind, "level": level, "reference": ref,
                                  "detected": len(vals), "median_delay_min": float(np.median(vals))})
        print(f"{target}: done", flush=True)

    out.mkdir()
    for k, v in res.items():
        pd.DataFrame(v).to_csv(out / f"{k}.csv", index=False)
    prov = {"input_sha256": digest, "runner_sha256": sha(__file__), "core_sha256": sha(ROOT / "core.py"),
            "protocol_sha256": sha(ROOT / "PROTOCOL.md"), "h3_h4_runner_sha256": sha(H_RUNNER),
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "outputs": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "verification.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
