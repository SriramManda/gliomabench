"""Smoke tests verifying every classification and survival tier trains and generalizes."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from gliomabench.data.synthetic import make_synthetic_pair
from gliomabench.evaluation.metrics import harrell_c_index
from gliomabench.models.classification import build_classification_models
from gliomabench.models.survival import build_survival_models
from gliomabench.preprocessing.pipeline import MultiOmicsPreprocessor


def test_all_classification_tiers_predict_and_handle_missing_modality():
    disc, ext = make_synthetic_pair(n_discovery=160, n_external=80, seed=19)
    prep = MultiOmicsPreprocessor(top_k_per_omic={"rna": 50, "methylation": 50, "cnv": 40, "mutation": 35})
    X_tr, C_tr = prep.fit_transform(disc.modalities, disc.clinical_features(), batch=disc.batch)
    X_ex, C_ex = prep.transform(ext.modalities, ext.clinical_features(), batch=ext.batch)
    X_drop, C_drop = prep.transform(
        ext.modalities, ext.clinical_features(), batch=ext.batch, drop_modality="methylation"
    )

    for model in build_classification_models(list(disc.modalities.keys()), seed=19):
        model.fit(X_tr, C_tr, disc.y, prep.feature_names)
        p = model.predict_proba(X_ex, C_ex)
        assert p.shape == (ext.n_samples,)
        assert np.all((p >= 0.0) & (p <= 1.0))
        auc = roc_auc_score(ext.y, p)
        assert auc > 0.65, f"{model.spec.name} underperformed: AUC={auc:.3f}"
        # Missing-modality inference must remain finite and valid.
        p_drop = model.predict_proba(X_drop, C_drop)
        assert np.isfinite(p_drop).all()


def test_all_survival_tiers_beat_random():
    disc, ext = make_synthetic_pair(n_discovery=260, n_external=120, seed=23)
    prep = MultiOmicsPreprocessor(top_k_per_omic={"rna": 60, "methylation": 60, "cnv": 45, "mutation": 40})
    X_tr, C_tr = prep.fit_transform(disc.modalities, disc.clinical_features(), batch=disc.batch)
    X_ex, C_ex = prep.transform(ext.modalities, ext.clinical_features(), batch=ext.batch)

    for model in build_survival_models(list(disc.modalities.keys()), seed=23):
        model.fit(X_tr, C_tr, disc.time, disc.event, prep.feature_names)
        risk = model.predict_risk(X_ex, C_ex)
        assert risk.shape == (ext.n_samples,)
        assert np.isfinite(risk).all()
        c_idx = harrell_c_index(ext.time, ext.event, risk)
        assert c_idx > 0.55, f"{model.spec.name} underperformed: C-index={c_idx:.3f}"
