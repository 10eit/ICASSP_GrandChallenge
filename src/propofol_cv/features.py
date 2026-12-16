"""Multi-scale qEEG temporal features (temporal60 + recent5) and raw-EEG PAC28 coupling with 8ms single-sample gap repair."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

SIGNALS = [
    "abs_delta1", "abs_delta2", "abs_theta", "abs_alpha", "abs_beta1",
    "rel_delta1", "rel_alpha", "sync_alpha", "SEF95", "MF", "PE31", "PE61",
]
TEMPORAL_STATS = ["median", "iqr", "late_minus_early", "late_iqr_minus_early_iqr", "curvature"]
FS = 125
SOS = {
    name: butter(3, band, btype="bandpass", fs=FS, output="sos")
    for name, band in [("slow", (0.3, 1.5)), ("delta", (1.5, 4.0)), ("alpha", (8.0, 14.0))]
}


def summary(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 3:
        return np.nan, np.nan
    return float(np.median(x)), float(np.quantile(x, 0.75) - np.quantile(x, 0.25))


def temporal_features(times, values, columns) -> dict[str, float]:
    """60 robust [-30, 0)s qEEG temporal features (12 signals x 5 stats)."""
    t, v = np.asarray(times, float), np.asarray(values, float)
    assert v.shape == (len(t), len(columns)) and np.isfinite(t).all()
    assert ((t >= -30 - 1e-5) & (t < 0)).all()
    cols = [c.split("/")[-1] for c in columns]
    result = {}
    for name in SIGNALS:
        col = v[:, cols.index(name)]
        valid = np.isfinite(col)
        median, iqr = summary(col[valid])
        early, early_iqr = summary(col[valid & (t < -10)])
        late, late_iqr = summary(col[valid & (t >= -10)])
        medians = [summary(col[valid & (t >= a) & (t < b)])[0] for a, b in [(-30, -20), (-20, -10), (-10, 0)]]
        vals = [median, iqr, late - early, late_iqr - early_iqr, medians[2] - 2 * medians[1] + medians[0]]
        result.update({f"qextra__{name}__{stat}": float(val) for stat, val in zip(TEMPORAL_STATS, vals)})
    return result


def recent_features(times, values, columns) -> dict[str, float]:
    """48 terminal 5-second [-5, 0)s vs [-10, -5)s qEEG shift features (12 signals x 4 stats)."""
    t, v = np.asarray(times), np.asarray(values)
    assert v.shape == (len(t), len(columns)) and np.isfinite(t).all()
    assert ((t >= -30 - 1e-5) & (t < 0)).all()
    cols = [c.split("/")[-1] for c in columns]
    result = {}
    for name in SIGNALS:
        col = v[:, cols.index(name)]
        valid = np.isfinite(col)
        late, late_iqr = summary(col[valid & (t >= -5)])
        prior, prior_iqr = summary(col[valid & (t >= -10) & (t < -5)])
        result.update(
            {
                f"qrecent__{name}__median_last5": late,
                f"qrecent__{name}__iqr_last5": late_iqr,
                f"qrecent__{name}__median_last5_minus_prior5": late - prior,
                f"qrecent__{name}__iqr_last5_minus_prior5": late_iqr - prior_iqr,
            }
        )
    return result


def normalize_window(times, values, *, max_gap_samples: float = 2.1) -> tuple[np.ndarray, np.ndarray]:
    """Align 125 Hz bipolar pre-index raw EEG onto [-30, 0)s grid in native uV without extrapolation.

    Setting max_gap_samples=2.1 linearly interpolates strictly across isolated single-sample (8 ms)
    drops while keeping multi-sample gaps masked and leaving gap-free training episodes bit-for-bit identical.
    """
    times, values = np.asarray(times, float), np.asarray(values, float)
    assert values.shape == (len(times), 2)
    assert np.isfinite(times).all() and np.all(np.diff(times) > 0)
    assert ((times >= -30 - 1e-7) & (times < 0)).all()
    grid = -30.0 + np.arange(3750) / 125.0
    eeg = np.zeros((2, 3750), np.float32)
    valid = np.zeros((2, 3750), bool)
    for ch in range(2):
        finite = np.isfinite(values[:, ch])
        t, x = times[finite], values[finite, ch]
        if not len(t):
            continue
        q = np.clip(grid, t[0], t[-1])
        hi = np.minimum(np.searchsorted(t, q, side="left"), len(t) - 1)
        lo = np.maximum(hi - 1, 0)
        exact = np.abs(q - t[hi]) <= 1e-7
        support = (grid >= t[0] - 1e-7) & (grid <= t[-1] + 1e-7)
        support &= exact | (t[hi] - t[lo] <= max_gap_samples / 125.0 + 1e-7)
        eeg[ch, support] = np.interp(q[support], t, x).astype(np.float32)
        valid[ch] = support
    eeg = np.where(valid, eeg, 0.0).astype(np.float32)
    assert np.isfinite(eeg).all() and (eeg[~valid] == 0).all()
    return eeg, valid


def _coupling(phase: np.ndarray, amplitude: np.ndarray) -> dict[str, float]:
    a = amplitude / max(float(np.mean(amplitude)), 1e-12)
    z = np.mean((a - 1.0) * np.exp(1j * phase))
    bins = np.minimum(((phase + np.pi) / (2 * np.pi) * 18).astype(int), 17).clip(0)
    means = np.array([a[bins == b].mean() if np.any(bins == b) else np.nan for b in range(18)])
    if np.isfinite(means).all() and means.sum() > 0:
        p = means / means.sum()
        mi = float(np.sum(p * np.log(np.maximum(p, 1e-12) * 18)) / np.log(18))
    else:
        mi = np.nan
    return dict(real=float(z.real), imag=float(z.imag), strength=float(abs(z)), mi=mi)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if min(np.std(a), np.std(b)) < 1e-10:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _longest_run(valid: np.ndarray) -> tuple[int, int]:
    edges = np.diff(np.r_[False, valid, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        return 0, 0
    i = int(np.argmax(ends - starts))
    return int(starts[i]), int(ends[i])


def pac28_window_features(times, values, *, max_gap_samples: float = 2.1) -> dict[str, float]:
    """28 causal raw-EEG phase-amplitude coupling, alpha-envelope, and inter-channel synchrony features."""
    eeg, valid = normalize_window(times, values, max_gap_samples=max_gap_samples)
    channel, analytic, supports = [], [], []
    for ch in range(2):
        row = {f"pac_{band}_{stat}": np.nan for band in ["slow", "delta"] for stat in ["real", "imag", "strength", "mi"]}
        row.update({f"alpha_env_{stat}": np.nan for stat in ["cv", "lag1s", "low_fraction", "late_early_logratio"]})
        start, end = _longest_run(valid[ch])
        support = np.zeros(3750, bool)
        signals = {}
        if end - start >= 20 * FS:
            x = eeg[ch, start:end].astype(float)
            x = x - np.median(x)
            for name, sos in SOS.items():
                a = np.zeros(3750, np.complex128)
                a[start:end] = hilbert(sosfiltfilt(sos, x))
                signals[name] = a
            support[start + 3 * FS : end - 3 * FS] = True
            amp = np.abs(signals["alpha"])[support]
            for band in ["slow", "delta"]:
                c = _coupling(np.angle(signals[band])[support], amp)
                row.update({f"pac_{band}_{k}": v for k, v in c.items()})
            mean = max(float(amp.mean()), 1e-12)
            row["alpha_env_cv"] = float(amp.std() / mean)
            row["alpha_env_lag1s"] = _corr(amp[:-FS], amp[FS:])
            row["alpha_env_low_fraction"] = float(np.mean(amp < 0.25 * np.median(amp)))
            cut = 2 * len(amp) // 3
            row["alpha_env_late_early_logratio"] = float(np.log((amp[cut:].mean() + 1e-6) / (amp[:cut].mean() + 1e-6)))
        channel.append(row)
        analytic.append(signals)
        supports.append(support)

    result = {}
    for key in channel[0]:
        v = np.asarray([r[key] for r in channel])
        ok = np.isfinite(v)
        result[f"raw_{key}_channel_mean"] = float(v[ok].mean()) if ok.any() else np.nan
        result[f"raw_{key}_channel_absdiff"] = float(abs(v[0] - v[1])) if ok.all() else np.nan
    result.update({"raw_alpha_plv": np.nan, "raw_alpha_wpli": np.nan, "raw_alpha_env_corr": np.nan, "raw_slow_plv": np.nan})
    joint = supports[0] & supports[1]
    if joint.sum() >= 10 * FS:
        for band in ["alpha", "slow"]:
            cross = analytic[0][band][joint] * analytic[1][band][joint].conj()
            result[f"raw_{band}_plv"] = float(abs(np.exp(1j * np.angle(cross)).mean()))
            if band == "alpha":
                result["raw_alpha_wpli"] = float(abs(cross.imag.mean()) / max(np.abs(cross.imag).mean(), 1e-12))
                result["raw_alpha_env_corr"] = _corr(abs(analytic[0][band][joint]), abs(analytic[1][band][joint]))
    assert len(result) == 28 and all(np.isfinite(v) or np.isnan(v) for v in result.values())
    return result


def extract_recent5_extra(episode_ids: list[str], signals_path: Path) -> pd.DataFrame:
    """Extract 60 temporal60 + 48 recent5 = 108 qEEG temporal columns for each episode."""
    t_rows, r_rows = [], []
    with h5py.File(signals_path, "r") as h:
        for i, eid in enumerate(episode_ids):
            g = h["episodes"][eid]["peeg"]
            t, v, cols = g["time_s"][:], g["values"][:], json.loads(g.attrs["columns"])
            t_rows.append(temporal_features(t, v, cols))
            r_rows.append(recent_features(t, v, cols))
            if (i + 1) % 500 == 0 or (i + 1) == len(episode_ids):
                print(f"  Extracted recent5 108 qEEG temporal features: {i + 1}/{len(episode_ids)}", flush=True)
    df = pd.concat([pd.DataFrame(t_rows), pd.DataFrame(r_rows)], axis=1)
    assert df.shape == (len(episode_ids), 108)
    return df


def extract_pac28_features(episode_ids: list[str], signals_path: Path, *, max_gap_samples: float = 2.1) -> pd.DataFrame:
    """Extract 28 raw-EEG coupling/envelope columns for each episode."""
    rows = []
    with h5py.File(signals_path, "r") as h:
        for i, eid in enumerate(episode_ids):
            g = h["episodes"][eid]["eeg"]
            assert json.loads(g.attrs["columns"]) == ["Intellivue/EEG_1", "Intellivue/EEG_2"]
            assert set(json.loads(g.attrs["units"]).values()) == {"uV"}
            rows.append(pac28_window_features(g["time_s"][:], g["values"][:], max_gap_samples=max_gap_samples))
            if (i + 1) % 500 == 0 or (i + 1) == len(episode_ids):
                print(f"  Extracted PAC28 features (max_gap={max_gap_samples}): {i + 1}/{len(episode_ids)}", flush=True)
    df = pd.DataFrame(rows)
    assert df.shape == (len(episode_ids), 28)
    return df
