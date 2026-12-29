"""Zero-leakage guarantees: patient isolation and strict train-only fitting."""

from __future__ import annotations

import numpy as np

from gliomabench.data.synthetic import make_synthetic_pair
from gliomabench.preprocessing.pipeline import MultiOmicsPreprocessor
from gliomabench.preprocessing.splits import make_cv_splits


def test_cv_splits_have_zero_patient_overlap():
    disc, _ = make_synthetic_pair(n_discovery=120, n_external=60, seed=7)
    splits = make_cv_splits(disc, n_splits=5, seed=7)
    all_val_ids = []
    for tr_idx, va_idx in splits:
        tr_ids = set(disc.sample_ids[tr_idx])
        va_ids = set(disc.sample_ids[va_idx])
        assert tr_ids.isdisjoint(va_ids), "Patient leaked across train and validation!"
        all_val_ids.extend(va_idx.tolist())
    assert sorted(all_val_ids) == list(range(disc.n_samples))


def test_preprocessor_fit_is_invariant_to_test_perturbation():
    disc, _ = make_synthetic_pair(n_discovery=120, n_external=40, seed=11)
    tr_idx, va_idx = make_cv_splits(disc, n_splits=4, seed=11)[0]
    tr = disc.subset(tr_idx)
    va_clean = disc.subset(va_idx)
    va_extreme = disc.subset(va_idx)

    # Inject extreme values into validation fold; training transforms MUST be identical.
    for mod in va_extreme.modalities:
        va_extreme.modalities[mod] = va_extreme.modalities[mod] + 9999.0

    prep_a = MultiOmicsPreprocessor(top_k_per_omic={"rna": 40, "methylation": 40, "cnv": 30, "mutation": 25})
    X_tr_a, C_tr_a = prep_a.fit_transform(tr.modalities, tr.clinical_features(), batch=tr.batch)
    _ = prep_a.transform(va_clean.modalities, va_clean.clinical_features(), batch=va_clean.batch)

    prep_b = MultiOmicsPreprocessor(top_k_per_omic={"rna": 40, "methylation": 40, "cnv": 30, "mutation": 25})
    X_tr_b, C_tr_b = prep_b.fit_transform(tr.modalities, tr.clinical_features(), batch=tr.batch)
    _ = prep_b.transform(va_extreme.modalities, va_extreme.clinical_features(), batch=va_extreme.batch)

    np.testing.assert_allclose(C_tr_a, C_tr_b)
    for mod in X_tr_a:
        assert prep_a.feature_names[mod] == prep_b.feature_names[mod]
        np.testing.assert_allclose(X_tr_a[mod], X_tr_b[mod])
        assert np.isfinite(X_tr_a[mod]).all()


def test_discovery_and_external_cohorts_disjoint():
    disc, ext = make_synthetic_pair(n_discovery=80, n_external=50, seed=3)
    assert set(disc.sample_ids).isdisjoint(set(ext.sample_ids))
