"""Train-only TabularPreprocessor (median imputation, z-scaling clipped to [-8, 8], quantile PLE bins)."""
from __future__ import annotations

import warnings

import numpy as np
import rtdl_num_embeddings as rtdl
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import torch

from .data import CATEGORICAL

warnings.filterwarnings(
    "ignore",
    message=r"The .* feature has just two bin edges.*",
    category=UserWarning,
    module="rtdl_num_embeddings",
)


class TabularPreprocessor:
    """All statistics, category vocabularies, and quantile bin edges are fitted on training rows only."""

    def __init__(self, add_missing_indicators: bool = False):
        self.add_missing_indicators = add_missing_indicators

    def fit(self, frame, n_bins: int = 16, ple: bool = True):
        self.feature_names = list(frame)
        self.cat_names = [c for c in frame if c in CATEGORICAL]
        self.num_names = [c for c in frame if c not in CATEGORICAL]
        self.imputer = SimpleImputer(
            strategy="median",
            add_indicator=self.add_missing_indicators,
            keep_empty_features=True,
        )
        numeric = self.imputer.fit_transform(frame[self.num_names])
        self.scaler = StandardScaler().fit(numeric)
        numeric = np.clip(self.scaler.transform(numeric), -8, 8).astype(np.float32)
        self.variable = np.ptp(numeric, axis=0) > 0
        numeric = numeric[:, self.variable]
        self.categories = {
            c: {value: i + 1 for i, value in enumerate(sorted(self.cat_strings(frame[c]).unique()))}
            for c in self.cat_names
        }
        # Index 0 is reserved for unseen categories at inference time.
        self.cardinalities = [len(self.categories[c]) + 1 for c in self.cat_names]
        self.n_numeric = numeric.shape[1]
        self.fit_rows = len(frame)
        self.bins = rtdl.compute_bins(torch.from_numpy(numeric), n_bins=n_bins) if ple else None
        return self

    @staticmethod
    def cat_strings(column):
        return column.fillna("__missing__").astype(str)

    def transform(self, frame):
        assert list(frame) == self.feature_names, "Feature column names or order mismatch."
        numeric = self.imputer.transform(frame[self.num_names])
        numeric = np.clip(self.scaler.transform(numeric), -8, 8).astype(np.float32)[:, self.variable]
        categorical = np.column_stack(
            [
                self.cat_strings(frame[c]).map(self.categories[c]).fillna(0).to_numpy(dtype=np.int64)
                for c in self.cat_names
            ]
        )
        assert np.isfinite(numeric).all()
        return torch.from_numpy(numeric), torch.from_numpy(categorical)
