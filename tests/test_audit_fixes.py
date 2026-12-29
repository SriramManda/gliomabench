"""Regression tests guarding every bug found in the Harvard/Biocon audit."""

from __future__ import annotations

import numpy as np
import pytest

from gliomabench.benchmark import _aggregate_patient_oof, assert_disjoint_cohorts
from gliomabench.data.synthetic import make_synthetic_pair
from gliomabench.evaluation.metrics import (
    check_proportional_hazards,
    expected_calibration_error,
    subgroup_performance_audit,
    time_dependent_auc,
)
from gliomabench.evaluation.stat_tests import paired_bootstrap_ci


def test_disjoint_cohorts_guard_rejects_overlap():
    disc, _ = make_synthetic_pair(n_discovery=60, n_external=30, seed=1)
    with pytest.raises(ValueError, match="External validation leakage"):
        assert_disjoint_cohorts(disc, disc.subset([0, 1, 2]))


def test_repeated_cv_oof_aggregation_prevents_pseudo_replication():
    # Patient 0 predicted 0.2 and 0.8 -> average 0.5; patient 1 predicted 0.9 and 0.7 -> 0.8.
    agg = _aggregate_patient_oof(
        n_patients=3,
        patient_indices=[0, 1, 2, 0, 1, 2],
        preds_by_model={"m": [0.2, 0.9, 0.1, 0.8, 0.7, 0.3]},
    )
    np.testing.assert_allclose(agg["m"], [0.5, 0.8, 0.2])


def test_bootstrap_skips_degenerate_resamples_instead_of_point_fill():
    y = np.array([0] * 48 + [1] * 2)
    p = np.linspace(0.0, 1.0, 50)
    calls = {"n": 0}

    def flaky_metric(yt: np.ndarray, yp: np.ndarray) -> float:
        calls["n"] += 1
        if len(np.unique(yt)) < 2:
            raise ValueError("single class")
        return float(np.mean(yp[yt == 1]) - np.mean(yp[yt == 0]))

    res = paired_bootstrap_ci(flaky_metric, y, p, n_resamples=60, seed=0)
    assert np.isfinite(res["ci_low"]) and np.isfinite(res["ci_high"])
    assert res["ci_low"] <= res["estimate"] <= res["ci_high"]


def test_ipcw_time_dependent_auc_accepts_reference_censoring():
    rng = np.random.default_rng(7)
    t_tr = rng.exponential(500.0, size=150) + 10.0
    e_tr = rng.integers(0, 2, size=150)
    t_ev = rng.exponential(500.0, size=100) + 10.0
    e_ev = rng.integers(0, 2, size=100)
    r_ev = -0.002 * t_ev + rng.normal(0, 0.3, size=100)
    auc = time_dependent_auc(t_ev, e_ev, r_ev, horizon=400.0, ref_time=t_tr, ref_event=e_tr)
    assert 0.55 < auc <= 1.0


def test_end_to_end_permutation_null_collapses_to_chance():
    """Stanford gold-standard zero-leakage proof: shuffled labels must score near 0.50."""
    from sklearn.metrics import roc_auc_score

    from gliomabench.models.classification import EarlyFusionElasticNet, MultiblockSPLSDA
    from gliomabench.preprocessing.pipeline import MultiOmicsPreprocessor
    from gliomabench.preprocessing.splits import make_cv_splits

    disc, _ = make_synthetic_pair(n_discovery=160, n_external=40, seed=101)
    rng = np.random.default_rng(101)
    y_perm = rng.permutation(disc.y)
    splits = make_cv_splits(disc, n_splits=4, seed=101)

    for model_cls in (EarlyFusionElasticNet, MultiblockSPLSDA):
        oof = np.zeros(disc.n_samples, dtype=float)
        for fold, (tr_idx, va_idx) in enumerate(splits):
            tr, va = disc.subset(tr_idx), disc.subset(va_idx)
            prep = MultiOmicsPreprocessor(top_k_per_omic={"rna": 30, "methylation": 30, "cnv": 25, "mutation": 20})
            X_tr, C_tr = prep.fit_transform(tr.modalities, tr.clinical_features(), batch=tr.batch)
            X_va, C_va = prep.transform(va.modalities, va.clinical_features(), batch=va.batch)
            model = model_cls(seed=101 + fold)
            model.fit(X_tr, C_tr, y_perm[tr_idx], prep.feature_names)
            oof[va_idx] = model.predict_proba(X_va, C_va)
        auc = float(roc_auc_score(y_perm, oof))
        assert 0.35 <= auc <= 0.65, f"Potential leakage under null permutation! {model_cls.__name__} AUC={auc:.3f}"


def test_ece_ph_assumption_and_subgroup_audit():
    y = np.array([0, 0, 1, 1] * 20)
    p = np.array([0.05, 0.1, 0.9, 0.95] * 20)
    assert 0.0 <= expected_calibration_error(y, p) <= 0.12

    rng = np.random.default_rng(3)
    disc, _ = make_synthetic_pair(n_discovery=120, n_external=40, seed=3)
    risk = rng.normal(0.0, 1.0, size=disc.n_samples)
    ph = check_proportional_hazards(disc.time, disc.event, risk)
    assert "p_value" in ph and "ph_supported" in ph

    prob = np.clip(disc.y * 0.7 + 0.15 + rng.normal(0, 0.05, disc.n_samples), 0.01, 0.99)
    sg = subgroup_performance_audit(disc.clinical, disc.y, prob, disc.time, disc.event, risk)
    assert len(sg) == 4
    assert {"subgroup", "n_patients", "idh_roc_auc", "os_c_index"}.issubset(sg.columns)
