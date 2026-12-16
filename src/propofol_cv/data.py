"""Strictly causal per-episode base tabular feature extraction (288 features, zero missing-rate shortcuts)."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DIRECTIONS = ["less_responsive", "unchanged", "more_responsive"]
CATEGORICAL = ["sex", "handedness", "care_type", "endoscopy_type"]
NON_FEATURES = {"episode_id", "recording_id", "index_time", "cv_fold", "subject_id", "source"}
FORBIDDEN = {"target_moaas", "target_offset_s", "target_change", "direction_of_change", "current_moaas"}


def restore_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in CATEGORICAL:
        if col in df:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def matrix_statistics(group, prefix: str) -> dict:
    """Summarize each column's finite [-30, 0)s observations (or [-30, 0]s for PK) with no missing-rate columns."""
    columns = json.loads(group.attrs["columns"])
    times, values = group["time_s"][:], group["values"][:]
    if len(times):
        assert np.all(times >= -30 - 1e-5)
        assert np.all(times <= 0) if prefix == "pk" else np.all(times < 0)
    features = {}
    for j, name in enumerate(columns):
        valid = np.isfinite(values[:, j])
        x, t = values[valid, j], times[valid]
        stem = prefix + "__" + name.split("/")[-1] + "__"
        for stat in ["mean", "std", "last", "slope", "age_s"]:
            features[stem + stat] = np.nan
        if len(x):
            features[stem + "mean"] = x.mean()
            features[stem + "std"] = x.std()
            features[stem + "last"] = x[-1]
            features[stem + "age_s"] = -t[-1]
            if len(x) > 1 and np.var(t) > 0:
                features[stem + "slope"] = np.mean((t - t.mean()) * (x - x.mean())) / np.var(t)
    return features


def extract_base_features(table: pd.DataFrame, history: pd.DataFrame, signals_path: Path, feature_names: list[str] | None = None) -> pd.DataFrame:
    """Shared train/inference 288-column causal tabular extraction (no labels or population-fitted statistics)."""
    histories = {key: g for key, g in history.groupby("episode_id")}
    features = table.drop(columns=list(NON_FEATURES), errors="ignore").reset_index(drop=True).copy()
    for col in features:
        if features[col].dtype == bool:
            features[col] = features[col].astype(float)

    rows = []
    with h5py.File(signals_path, "r") as h5:
        assert set(table.episode_id).issubset(h5["episodes"])
        for i, row in table.reset_index(drop=True).iterrows():
            g = h5["episodes"][row.episode_id]
            assert g.attrs["recording_id"] == row.recording_id
            assert g.attrs["index_dose_mg"] == row.index_dose_mg
            extra = {}
            for source, prefix in [("numerics", "vital"), ("peeg", "peeg"), ("eleveld", "pk")]:
                extra.update(matrix_statistics(g[source], prefix))
            hist = histories.get(row.episode_id)
            ht = hist.time_s.to_numpy() if hist is not None else np.array([])
            hd = hist.dose_mg.to_numpy() if hist is not None else np.array([])
            extra["dose__count"] = len(hd)
            extra["dose__last_mg"] = hd[np.argmax(ht)] if len(ht) else 0.0
            for window in [30, 60, 120, 300, 600]:
                extra[f"dose__prior_{window}s"] = hd[ht >= -window].sum()
            for tau in [60, 180, 600]:
                extra[f"dose__decay_{tau}s"] = np.sum(hd * np.exp(ht / tau))
            for col in ["index_dose_mg", "cumulative_prior_propofol_mg"]:
                extra[col + "_per_kg"] = row[col] / row.weight
            extra["dose__positive"] = float(row.index_dose_mg > 0)
            rows.append(extra)
            if (i + 1) % 500 == 0 or (i + 1) == len(table):
                print(f"  Extracted base 288 features: {i + 1}/{len(table)}", flush=True)

    features = pd.concat([features, pd.DataFrame(rows)], axis=1)
    assert not (set(features) & (NON_FEATURES | FORBIDDEN))
    features = features.replace([np.inf, -np.inf], np.nan)
    if feature_names is not None:
        features = features[feature_names].copy()
    return restore_categoricals(features)
