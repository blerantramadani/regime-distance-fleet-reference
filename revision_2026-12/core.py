"""Shared helpers for the revision analyses (see PROTOCOL.md).

Generalises the vectorised scorer of ../posthoc_2026-10-30/placebo/run_placebo.py and
../posthoc_2026-10-30/fleet_median_baselines/run_chesterman.py: trim multiplier, scale floor and any number
of descriptor columns can be changed, and the unweighted lower median and n_eff are returned.
With the default settings it reproduces those scorers exactly (checked in run_spread.py, S0).
"""
from pathlib import Path
import hashlib
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "scripts"))
from run_health_twin_baseline import (SOURCE_COLUMNS, TARGETS, make_feature_matrix,  # noqa: E402,F401
                                      fit_ridge, robust_training_keep, predict, rmse)
from run_health_twin_regime_peer_v2 import regime_matrix, residual_frame  # noqa: E402,F401
from run_health_twin_rolling_ablation_v1 import INDEPENDENT_FOLDS, LOCAL_FOLDS, ALPHA_GRID  # noqa: E402,F401

BANDWIDTHS = [0.25, 0.5, 1.0, 2.0, 4.0]
PRIMARY = TARGETS[:3]
LAYER = PROJECT / "data/research_layers/health_twin_base_v1.csv.gz"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gate(data, x, desc, power_reference=True):
    g = (data.has_temperature_record & data.active_power_mean.between(0, 2350)
         & data.wind_speed_mean.between(4, 20) & data.generator_speed_mean.ge(100)
         & np.isfinite(x).all(axis=1) & np.isfinite(desc).all(axis=1))
    if power_reference:
        g &= data.power_reference_end.ge(2200)
    return g.to_numpy()


def fit_frozen(x, y, turbine, train, alpha):
    initial = fit_ridge(x[train], y[train], alpha=10.0)
    keep, _ = robust_training_keep(y[train] - predict(initial, x[train]), turbine[train])
    model = fit_ridge(x[train][keep], y[train][keep], alpha=alpha)
    _, scales = robust_training_keep(y[train] - predict(model, x[train]), turbine[train])
    return model, scales


def fit_select(x, y, turbine, train, valid):
    """Ridge with alpha chosen on the validation month by RMSE (manuscript rule)."""
    initial = fit_ridge(x[train], y[train], alpha=10.0)
    keep, _ = robust_training_keep(y[train] - predict(initial, x[train]), turbine[train])
    best = None
    for alpha in ALPHA_GRID:
        model = fit_ridge(x[train][keep], y[train][keep], alpha=alpha)
        score = rmse(y[valid], predict(model, x[valid]))
        if best is None or score < best[0]:
            best = (score, alpha, model)
    _, alpha, model = best
    _, scales = robust_training_keep(y[train] - predict(model, x[train]), turbine[train])
    return model, scales, alpha


def peer_states(frame, scales, bandwidth, turbines, trim_c=4.5, floor=0.25, raw_frame=None, weights_override=None):
    """Specific states on scored rows.

    Returns dict with keys: times, valid, neff, and states for distance, static_trim (midpoint),
    static_lower (unweighted lower median), static_no_trim, C1 (and C2 when raw_frame is given).
    """
    cols = sorted([c for c in frame.columns if c.startswith("regime_")], key=lambda c: int(c.split("_")[1]))
    times = pd.Index(frame.timestamp.unique()).sort_values()
    a = times.get_indexer(frame.timestamp)
    b = pd.Index(turbines).get_indexer(frame.turbine_id)
    n = len(turbines)
    r = np.full((len(times), n), np.nan)
    desc = np.full((len(times), n, len(cols)), np.nan)
    r[a, b] = frame.residual.to_numpy()
    desc[a, b, :] = frame[cols].to_numpy()
    candidates = np.isfinite(r[:, None, :]) & ~np.eye(n, dtype=bool)[None, :, :]
    v = np.where(candidates, r[:, None, :], np.nan)
    peer_scale = np.array([scales[t] for t in turbines])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        center = np.nanmedian(v, axis=2)
        scale = np.maximum(np.maximum(1.4826 * np.nanmedian(abs(v - center[:, :, None]), axis=2),
                                      np.nanmedian(np.where(candidates, peer_scale[None, None, :], np.nan), axis=2)), floor)
        keep = candidates & (abs(v - center[:, :, None]) <= trim_c * scale[:, :, None])
        midpoint = np.nanmedian(np.where(keep, v, np.nan), axis=2)
        fleet = np.nanmedian(r, axis=1)
    count = keep.sum(axis=2)
    sorted_values = np.sort(np.where(keep, v, np.inf), axis=2, kind="stable")
    lower = np.take_along_axis(sorted_values, np.maximum((count - 1) // 2, 0)[:, :, None], axis=2)[:, :, 0]
    distances = np.sqrt(np.sum((desc[:, :, None, :] - desc[:, None, :, :]) ** 2, axis=3))
    kernel = np.where(keep, -0.5 * (distances / bandwidth) ** 2, -np.inf)
    maximum = np.max(kernel, axis=2, keepdims=True)
    weights = np.exp(kernel - np.where(np.isfinite(maximum), maximum, 0))
    if weights_override is not None:
        weights = weights_override(weights, keep)
    order = np.argsort(np.where(keep, v, np.inf), axis=2, kind="stable")
    cumulative = np.cumsum(np.take_along_axis(weights, order, axis=2), axis=2)
    index = np.argmax(cumulative >= weights.sum(axis=2, keepdims=True) / 2, axis=2)
    distance = np.take_along_axis(sorted_values, index[:, :, None], axis=2)[:, :, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        neff = weights.sum(axis=2) ** 2 / (weights ** 2).sum(axis=2)
    valid = np.isfinite(r) & (candidates.sum(axis=2) >= 3) & (count >= 3)
    out = {"times": times, "valid": valid, "neff": neff, "r": r, "count": count,
           "distance": r - distance, "static_trim": r - midpoint, "static_lower": r - lower,
           "static_no_trim": r - center, "C1": r - fleet[:, None],
           "_arrays": dict(r=r, keep=keep, sorted_values=sorted_values, order=order, weights=weights, valid=valid)}
    if raw_frame is not None:
        raw = np.full_like(r, np.nan)
        raw[a, b] = raw_frame.residual.to_numpy()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            out["C2"] = raw - np.nanmedian(raw, axis=1)[:, None]
    return out


def select_bandwidth(frame, scales, turbines, **kw):
    """Manuscript rule: smallest median |distance state|, then smallest SD, then narrower bandwidth."""
    rows = []
    for bw in BANDWIDTHS:
        s = peer_states(frame, scales, bw, turbines, **kw)
        val = s["distance"][s["valid"]]
        rows.append((float(np.median(np.abs(val))), float(np.std(val)), bw))
    return sorted(rows)[0][2]


def daily_cube(times, valid, states, names, start, end):
    days = pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), freq="D")
    ti, _ = np.where(valid)
    day = days.get_indexer(pd.DatetimeIndex(times.to_numpy()[ti]).floor("D"))
    assert (day >= 0).all()
    cube = np.zeros((len(days), len(names), 3))
    for j, name in enumerate(names):
        val = states[name][valid]
        cube[:, j, 0] = np.bincount(day, minlength=len(days))
        cube[:, j, 1] = np.bincount(day, weights=val, minlength=len(days))
        cube[:, j, 2] = np.bincount(day, weights=val * val, minlength=len(days))
    return cube


def block_ci(cube, num, dens, seed, block=7, draws=2000):
    rng = np.random.default_rng(seed)
    n = len(cube)
    starts = np.arange(n - block + 1)
    out = []
    for _ in range(draws):
        selected = []
        while len(selected) < n:
            start = int(rng.choice(starts))
            selected.extend(range(start, start + block))
        st = cube[np.array(selected[:n])].sum(axis=0)
        sd = np.sqrt(np.maximum(st[..., 2] / st[..., 0] - (st[..., 1] / st[..., 0]) ** 2, 0))
        out.append([100 * (sd[num] / sd[d] - 1) for d in dens])
    return np.quantile(np.array(out), [0.025, 0.975], axis=0)
