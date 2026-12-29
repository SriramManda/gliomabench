"""Train-only Empirical Bayes location/scale batch adjustment (ComBat-style)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class BatchAdjuster:
    """Adjust known technical batch location/scale shifts fit ONLY on training data.

    Unseen batches at transform time fall back cleanly to the global training
    distribution so external cohorts (e.g., CGGA) never leak statistics.
    """

    def __init__(self, prior_strength: float = 5.0) -> None:
        self.prior_strength = prior_strength
        self.global_mean_: np.ndarray | None = None
        self.global_std_: np.ndarray | None = None
        self.batch_params_: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, X: np.ndarray, batch: np.ndarray) -> "BatchAdjuster":
        X_arr = np.asarray(X, dtype=float)
        b_arr = np.asarray(batch).astype(str)
        self.global_mean_ = np.mean(X_arr, axis=0)
        self.global_std_ = np.std(X_arr, axis=0)
        self.global_std_ = np.where(self.global_std_ < 1e-8, 1.0, self.global_std_)
        self.batch_params_ = {}

        for label in np.unique(b_arr):
            mask = b_arr == label
            n_b = int(mask.sum())
            if n_b < 3:
                continue
            b_mean = np.mean(X_arr[mask], axis=0)
            b_std = np.std(X_arr[mask], axis=0)
            # Empirical Bayes shrinkage toward global mean/std.
            weight = n_b / (n_b + self.prior_strength)
            shrunk_mean = weight * b_mean + (1.0 - weight) * self.global_mean_
            shrunk_std = weight * b_std + (1.0 - weight) * self.global_std_
            shrunk_std = np.where(shrunk_std < 1e-8, 1.0, shrunk_std)
            self.batch_params_[label] = (shrunk_mean, shrunk_std)
        return self

    def transform(self, X: np.ndarray, batch: np.ndarray) -> np.ndarray:
        if self.global_mean_ is None or self.global_std_ is None:
            raise RuntimeError("BatchAdjuster must be fit before transform.")
        X_out = np.asarray(X, dtype=float).copy()
        b_arr = np.asarray(batch).astype(str)
        for label in np.unique(b_arr):
            mask = b_arr == label
            if label in self.batch_params_:
                b_mean, b_std = self.batch_params_[label]
                X_out[mask] = (X_out[mask] - b_mean) / b_std * self.global_std_ + self.global_mean_
        return X_out

    def fit_transform(self, X: np.ndarray, batch: np.ndarray) -> np.ndarray:
        return self.fit(X, batch).transform(X, batch)


def batch_variance_ratio(X: np.ndarray, batch: np.ndarray, n_components: int = 3) -> float:
    """Measure average R^2 of top PCs explained by technical batch (lower is cleaner)."""
    X_arr = np.asarray(X, dtype=float)
    b_arr = np.asarray(batch).astype(str)
    unique_batches = np.unique(b_arr)
    if len(unique_batches) < 2 or X_arr.shape[1] < 2:
        return 0.0
    k = min(n_components, X_arr.shape[0] - 1, X_arr.shape[1])
    pcs = PCA(n_components=k, random_state=42).fit_transform(X_arr)
    r2_vals = []
    for j in range(k):
        v = pcs[:, j]
        ss_tot = float(np.sum((v - v.mean()) ** 2))
        if ss_tot < 1e-12:
            r2_vals.append(0.0)
            continue
        ss_between = sum(
            float(np.sum(b_arr == b)) * float((v[b_arr == b].mean() - v.mean()) ** 2)
            for b in unique_batches
        )
        r2_vals.append(ss_between / ss_tot)
    return float(np.mean(r2_vals))
