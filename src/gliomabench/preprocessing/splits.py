"""Patient-level stratified cross-validation split generation."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

from gliomabench.data.cohort import GliomaCohort


def make_cv_splits(
    cohort: GliomaCohort,
    n_splits: int = 5,
    n_repeats: int = 1,
    seed: int = 42,
    stratify_col: str = "subtype",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create reproducible patient-level CV splits stratified by subtype and event."""
    if stratify_col in cohort.clinical.columns:
        base_label = cohort.clinical[stratify_col].astype(str).to_numpy()
    else:
        base_label = cohort.y.astype(str)

    # Jointly stratify on subtype x survival event when every stratum is large enough.
    joint_label = np.array([f"{s}_e{e}" for s, e in zip(base_label, cohort.event)])
    _, counts = np.unique(joint_label, return_counts=True)
    strata = joint_label if counts.min() >= n_splits else base_label

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return [(train_idx, test_idx) for train_idx, test_idx in rskf.split(np.zeros(cohort.n_samples), strata)]
