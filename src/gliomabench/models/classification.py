"""Classification benchmark ladder with nested-CV calibration and clinical+multi-omics.

Tiers:
  0: Clinical baseline (L2 logistic on age, sex, grade, KPS)
  1: Single-omic ElasticNet baselines (inner-CV C tuning)
  2: Early ElasticNet, Early HistGB (real permutation importance), Late inner-CV Stacker
  3: DIABLO-style sparse multiblock PLS-DA, MOFA+-style joint latent factors
  4: Block-size-balanced ElasticNet & Clinical+Multi-Omics combined model
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, train_test_split

from gliomabench.models.base import ModelSpec


def _concat_blocks(mods: dict[str, np.ndarray], order: list[str]) -> tuple[np.ndarray, list[str]]:
    return np.hstack([mods[m] for m in order]), order


def _flatten_names(feature_names: dict[str, list[str]], order: list[str]) -> list[str]:
    names: list[str] = []
    for m in order:
        names.extend(feature_names[m])
    return names


def _soft_threshold(v: np.ndarray, sparsity_keep: int) -> np.ndarray:
    """Keep top-k entries by magnitude and apply soft-thresholding shrinkage."""
    if sparsity_keep >= len(v):
        return v
    abs_v = np.abs(v)
    cutoff = float(np.partition(abs_v, -sparsity_keep)[-sparsity_keep])
    out = np.sign(v) * np.maximum(abs_v - cutoff * 0.5, 0.0)
    mask = np.zeros(len(v), dtype=bool)
    mask[np.argsort(abs_v)[::-1][:sparsity_keep]] = True
    out[~mask] = 0.0
    return out


def _make_logit(c: float = 0.25, seed: int = 42, l1_ratio: float | None = None) -> LogisticRegression:
    """Construct a modern scikit-learn compatible regularized LogisticRegression."""
    if l1_ratio is not None:
        return LogisticRegression(
            C=c,
            solver="saga",
            l1_ratio=l1_ratio,
            max_iter=1500,
            random_state=seed,
        )
    return LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=seed)


def _make_cv_logit(
    cs: tuple[float, ...] = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
    seed: int = 42,
    l1_ratio: float | None = None,
    cv: int = 3,
) -> LogisticRegressionCV:
    """Inner-CV tuned LogisticRegressionCV for well-calibrated probabilities (slope ~ 1)."""
    if l1_ratio is not None:
        return LogisticRegressionCV(
            Cs=list(cs),
            cv=cv,
            scoring="neg_log_loss",
            solver="saga",
            l1_ratios=(l1_ratio,),
            max_iter=1200,
            random_state=seed,
            use_legacy_attributes=False,
        )
    return LogisticRegressionCV(
        Cs=list(cs),
        cv=cv,
        scoring="neg_log_loss",
        solver="lbfgs",
        l1_ratios=(0.0,),
        max_iter=1000,
        random_state=seed,
        use_legacy_attributes=False,
    )


def _extract_coef_1d(clf) -> np.ndarray:
    coef = np.asarray(clf.coef_, dtype=float)
    return coef.reshape(-1)


class ClinicalLogitModel:
    """Tier 0 baseline using only clinical covariates (age, sex, grade, KPS)."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="clinical_logit",
            tier=0,
            family="clinical_baseline",
            description="Nested-CV L2 Logistic Regression on clinical covariates only",
        )
        self.clf = _make_cv_logit(seed=seed)
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        self.clf.fit(clinical, y)
        self.weights_ = {
            f"clinical__var_{i}": float(abs(w)) for i, w in enumerate(_extract_coef_1d(self.clf))
        }
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        return self.clf.predict_proba(clinical)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class SingleOmicElasticNet:
    """Tier 1 baseline fitting inner-CV tuned ElasticNet on a single modality."""

    def __init__(self, modality: str, seed: int = 42) -> None:
        self.modality = modality
        self.spec = ModelSpec(
            name=f"single_{modality}",
            tier=1,
            family="single_omic",
            description=f"Inner-CV ElasticNet Logistic Regression on {modality} only",
            modality=modality,
        )
        self.clf = _make_cv_logit(cs=(0.02, 0.06, 0.2, 0.6, 2.0), seed=seed, l1_ratio=0.5)
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        X = mods[self.modality]
        self.clf.fit(X, y)
        names = feature_names[self.modality]
        self.weights_ = {n: float(abs(w)) for n, w in zip(names, _extract_coef_1d(self.clf))}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        return self.clf.predict_proba(mods[self.modality])[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class EarlyFusionElasticNet:
    """Tier 2 early fusion: concatenated multi-omics with inner-CV ElasticNet."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="early_enet",
            tier=2,
            family="early_fusion",
            description="Concatenated multi-omics inner-CV ElasticNet Logistic Regression",
        )
        self.clf = _make_cv_logit(cs=(0.02, 0.06, 0.2, 0.6, 2.0), seed=seed, l1_ratio=0.5)
        self.order_: list[str] = []
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        X, _ = _concat_blocks(mods, self.order_)
        self.clf.fit(X, y)
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(abs(w)) for n, w in zip(names, _extract_coef_1d(self.clf))}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        X, _ = _concat_blocks(mods, self.order_)
        return self.clf.predict_proba(X)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class EarlyFusionHistGB:
    """Tier 2 nonlinear tree baseline with true model-based permutation importance."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="early_histgb",
            tier=2,
            family="tree_ensemble",
            description="Histogram Gradient Boosting with permutation feature importance",
        )
        self.seed = seed
        self.clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=120,
            learning_rate=0.06,
            l2_regularization=2.0,
            min_samples_leaf=15,
            random_state=seed,
        )
        self.order_: list[str] = []
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        X, _ = _concat_blocks(mods, self.order_)
        names = _flatten_names(feature_names, self.order_)
        # Compute permutation importance on a clean internal 80/20 holdout split
        # so importance reflects generalization rather than memorized training splits.
        if len(y) >= 40 and np.min(np.bincount(y)) >= 5:
            X_imp_tr, X_imp_va, y_imp_tr, y_imp_va = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=self.seed
            )
            imp_model = HistGradientBoostingClassifier(
                max_depth=4,
                max_iter=120,
                learning_rate=0.06,
                l2_regularization=2.0,
                min_samples_leaf=15,
                random_state=self.seed,
            )
            imp_model.fit(X_imp_tr, y_imp_tr)
            perm = permutation_importance(
                imp_model,
                X_imp_va,
                y_imp_va,
                scoring="roc_auc",
                n_repeats=5,
                random_state=self.seed,
            )
        else:
            self.clf.fit(X, y)
            perm = permutation_importance(
                self.clf,
                X,
                y,
                scoring="roc_auc",
                n_repeats=3,
                random_state=self.seed,
            )
        self.weights_ = {
            n: float(max(val, 0.0)) for n, val in zip(names, perm.importances_mean)
        }
        # Refit final predictor on 100% of training fold.
        self.clf.fit(X, y)
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        X, _ = _concat_blocks(mods, self.order_)
        return self.clf.predict_proba(X)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class LateFusionStacker:
    """Tier 2 late fusion: per-omic ElasticNet heads + leak-free inner-CV meta-learner."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="late_stack",
            tier=2,
            family="late_fusion",
            description="Per-modality inner-CV ElasticNet stacker trained on OOF logits",
        )
        self.seed = seed
        self.heads_: dict[str, LogisticRegressionCV] = {}
        self.meta_: LogisticRegressionCV | None = None
        self.order_: list[str] = []
        self.weights_: dict[str, float] = {}

    def _to_logit(self, p: np.ndarray) -> np.ndarray:
        clipped = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        n = len(y)
        oof_meta = np.zeros((n, len(self.order_)), dtype=float)
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=self.seed)

        for j, mod in enumerate(self.order_):
            X = mods[mod]
            for tr, va in skf.split(X, y):
                inner_clf = _make_logit(c=0.25, seed=self.seed)
                inner_clf.fit(X[tr], y[tr])
                oof_meta[va, j] = self._to_logit(inner_clf.predict_proba(X[va])[:, 1])
            full_clf = _make_cv_logit(cs=(0.02, 0.06, 0.2, 0.6, 2.0), seed=self.seed, l1_ratio=0.5)
            full_clf.fit(X, y)
            self.heads_[mod] = full_clf

        self.meta_ = _make_cv_logit(cs=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0), seed=self.seed)
        self.meta_.fit(oof_meta, y)

        meta_w = np.abs(_extract_coef_1d(self.meta_))
        meta_w = meta_w / (meta_w.sum() + 1e-12)
        self.weights_ = {}
        for j, mod in enumerate(self.order_):
            coef = np.abs(_extract_coef_1d(self.heads_[mod])) * meta_w[j]
            for name, val in zip(feature_names[mod], coef):
                self.weights_[name] = float(val)
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        assert self.meta_ is not None
        meta_X = np.column_stack(
            [self._to_logit(self.heads_[m].predict_proba(mods[m])[:, 1]) for m in self.order_]
        )
        return self.meta_.predict_proba(meta_X)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class MultiblockSPLSDA:
    """Tier 3 DIABLO-inspired native Python sparse multiblock PLS-DA with exact deflation."""

    def __init__(
        self,
        n_components: int = 3,
        keep_fraction: float = 0.25,
        design_weight: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.spec = ModelSpec(
            name="multiblock_splsda",
            tier=3,
            family="joint_stats",
            description="Sparse multiblock PLS-DA (DIABLO-style joint integration)",
        )
        self.n_components = n_components
        self.keep_fraction = keep_fraction
        self.design_weight = design_weight
        self.seed = seed
        self.order_: list[str] = []
        self.loadings_: dict[str, np.ndarray] = {}
        self.p_loads_: dict[str, np.ndarray] = {}
        self.t_mean_: np.ndarray | None = None
        self.t_std_: np.ndarray | None = None
        self.head_: LogisticRegressionCV | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        residuals = {m: mods[m].astype(float).copy() for m in self.order_}
        y_vec = y.astype(float) - float(np.mean(y))
        y_res = y_vec / (float(np.std(y_vec)) + 1e-12)

        self.loadings_ = {m: np.zeros((mods[m].shape[1], self.n_components)) for m in self.order_}
        self.p_loads_ = {m: np.zeros((mods[m].shape[1], self.n_components)) for m in self.order_}
        all_scores: list[np.ndarray] = []

        for k in range(self.n_components):
            w_dict: dict[str, np.ndarray] = {}
            t_dict: dict[str, np.ndarray] = {}
            for m in self.order_:
                X = residuals[m]
                keep_k = max(5, int(round(X.shape[1] * self.keep_fraction)))
                w = _soft_threshold(X.T @ y_res / len(y_res), keep_k)
                w = w / (np.linalg.norm(w) + 1e-12)
                w_dict[m] = w
                t = X @ w
                t_dict[m] = (t - t.mean()) / (np.std(t) + 1e-12)

            for _ in range(8):
                for m in self.order_:
                    X = residuals[m]
                    keep_k = max(5, int(round(X.shape[1] * self.keep_fraction)))
                    other_sum = sum(t_dict[o] for o in self.order_ if o != m)
                    if len(self.order_) > 1:
                        target = (1.0 - self.design_weight) * y_res + self.design_weight * (
                            other_sum / (len(self.order_) - 1)
                        )
                    else:
                        target = y_res
                    w = _soft_threshold(X.T @ target / len(target), keep_k)
                    w = w / (np.linalg.norm(w) + 1e-12)
                    w_dict[m] = w
                    t = X @ w
                    t_dict[m] = (t - t.mean()) / (np.std(t) + 1e-12)

            for m in self.order_:
                self.loadings_[m][:, k] = w_dict[m]
                t = residuals[m] @ w_dict[m]
                all_scores.append(t)
                denom = float(t @ t) + 1e-12
                p_load = (residuals[m].T @ t) / denom
                self.p_loads_[m][:, k] = p_load
                residuals[m] = residuals[m] - np.outer(t, p_load)

            mean_t = np.mean(list(t_dict.values()), axis=0)
            y_res = y_res - mean_t * (float(mean_t @ y_res) / (float(mean_t @ mean_t) + 1e-12))

        Z_raw = np.column_stack(all_scores)
        self.t_mean_ = Z_raw.mean(axis=0)
        self.t_std_ = np.where(Z_raw.std(axis=0) < 1e-8, 1.0, Z_raw.std(axis=0))
        Z = (Z_raw - self.t_mean_) / self.t_std_

        self.head_ = _make_cv_logit(cs=(0.05, 0.2, 0.5, 1.5, 5.0), seed=self.seed)
        self.head_.fit(Z, y)

        self.weights_ = {}
        for m in self.order_:
            imp = np.linalg.norm(self.loadings_[m], axis=1)
            for name, val in zip(feature_names[m], imp):
                self.weights_[name] = float(val)
        return self

    def _transform(self, mods: dict[str, np.ndarray]) -> np.ndarray:
        assert self.t_mean_ is not None and self.t_std_ is not None
        residuals = {m: mods[m].astype(float).copy() for m in self.order_}
        scores: list[np.ndarray] = []
        for k in range(self.n_components):
            for m in self.order_:
                w = self.loadings_[m][:, k]
                p_load = self.p_loads_[m][:, k]
                t = residuals[m] @ w
                scores.append(t)
                residuals[m] = residuals[m] - np.outer(t, p_load)
        Z_raw = np.column_stack(scores)
        return (Z_raw - self.t_mean_) / self.t_std_

    def predict_proba(self, mods, clinical) -> np.ndarray:
        assert self.head_ is not None
        return self.head_.predict_proba(self._transform(mods))[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class JointFactorLogit:
    """Tier 3 MOFA+-inspired balanced joint latent factor model with inner-CV head."""

    def __init__(self, n_factors: int = 12, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="joint_factor",
            tier=3,
            family="joint_stats",
            description="Balanced multi-omics joint latent factors (MOFA+-style) + inner-CV head",
        )
        self.n_factors = n_factors
        self.seed = seed
        self.order_: list[str] = []
        self.block_scales_: dict[str, float] = {}
        self.components_: np.ndarray | None = None
        self.z_mean_: np.ndarray | None = None
        self.z_std_: np.ndarray | None = None
        self.head_: LogisticRegressionCV | None = None
        self.weights_: dict[str, float] = {}

    def _balance_concat(self, mods: dict[str, np.ndarray]) -> np.ndarray:
        return np.hstack([mods[m] / self.block_scales_[m] for m in self.order_])

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        self.block_scales_ = {
            m: float(np.sqrt(np.mean(mods[m] ** 2) * mods[m].shape[1]) + 1e-8)
            for m in self.order_
        }
        X_bal = self._balance_concat(mods)
        k = min(self.n_factors, X_bal.shape[0] - 1, X_bal.shape[1])
        _, _, vt = np.linalg.svd(X_bal, full_matrices=False)
        self.components_ = vt[:k].T
        Z_raw = X_bal @ self.components_
        self.z_mean_ = Z_raw.mean(axis=0)
        self.z_std_ = np.where(Z_raw.std(axis=0) < 1e-8, 1.0, Z_raw.std(axis=0))
        Z = (Z_raw - self.z_mean_) / self.z_std_

        self.head_ = _make_cv_logit(cs=(0.05, 0.2, 0.6, 2.0, 6.0), seed=self.seed)
        self.head_.fit(Z, y)

        gene_coef = np.abs(self.components_ @ (_extract_coef_1d(self.head_) / self.z_std_))
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(w) for n, w in zip(names, gene_coef)}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        assert (
            self.components_ is not None
            and self.head_ is not None
            and self.z_mean_ is not None
            and self.z_std_ is not None
        )
        Z = (self._balance_concat(mods) @ self.components_ - self.z_mean_) / self.z_std_
        return self.head_.predict_proba(Z)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class BlockWeightedElasticNet:
    """Tier 4 modality-aware ElasticNet scaling each block by 1 / sqrt(p_m) + inner-CV C."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="block_weighted_enet",
            tier=4,
            family="modality_aware",
            description="Block-size-balanced multi-omics inner-CV ElasticNet (1/sqrt(p_m))",
        )
        self.clf = _make_cv_logit(cs=(0.3, 1.0, 3.0, 10.0, 30.0), seed=seed, l1_ratio=0.5)
        self.order_: list[str] = []
        self.scales_: dict[str, float] = {}
        self.weights_: dict[str, float] = {}

    def _transform(self, mods: dict[str, np.ndarray]) -> np.ndarray:
        return np.hstack([mods[m] / self.scales_[m] for m in self.order_])

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        self.scales_ = {m: float(np.sqrt(max(mods[m].shape[1], 1))) for m in self.order_}
        X = self._transform(mods)
        self.clf.fit(X, y)
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(abs(w)) for n, w in zip(names, _extract_coef_1d(self.clf))}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        return self.clf.predict_proba(self._transform(mods))[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class ClinicalPlusMultiOmicsModel:
    """Tier 4 incremental model: standard-of-care clinical covariates + balanced multi-omics."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="combined_enet",
            tier=4,
            family="clinical_plus_omics",
            description="Clinical covariates + block-balanced multi-omics (inner-CV ElasticNet)",
        )
        self.clf = _make_cv_logit(cs=(0.3, 1.0, 3.0, 10.0, 30.0), seed=seed, l1_ratio=0.5)
        self.order_: list[str] = []
        self.scales_: dict[str, float] = {}
        self.clin_scale_: float = 1.0
        self.weights_: dict[str, float] = {}

    def _transform(self, mods: dict[str, np.ndarray], clinical: np.ndarray) -> np.ndarray:
        blocks = [clinical / self.clin_scale_] if clinical.shape[1] > 0 else []
        blocks.extend(mods[m] / self.scales_[m] for m in self.order_)
        return np.hstack(blocks)

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        self.scales_ = {m: float(np.sqrt(max(mods[m].shape[1], 1))) for m in self.order_}
        self.clin_scale_ = float(np.sqrt(max(clinical.shape[1], 1)))
        X = self._transform(mods, clinical)
        self.clf.fit(X, y)
        coef = _extract_coef_1d(self.clf)
        omic_coef = coef[clinical.shape[1] :]
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(abs(w)) for n, w in zip(names, omic_coef)}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        return self.clf.predict_proba(self._transform(mods, clinical))[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


def build_classification_models(modalities: list[str], seed: int = 42) -> list:
    """Instantiate the full tiered glioma IDH classification benchmark ladder."""
    models: list = [ClinicalLogitModel(seed=seed)]
    for mod in modalities:
        models.append(SingleOmicElasticNet(modality=mod, seed=seed))
    models.extend(
        [
            EarlyFusionElasticNet(seed=seed),
            EarlyFusionHistGB(seed=seed),
            LateFusionStacker(seed=seed),
            MultiblockSPLSDA(seed=seed),
            JointFactorLogit(seed=seed),
            BlockWeightedElasticNet(seed=seed),
            ClinicalPlusMultiOmicsModel(seed=seed),
        ]
    )
    return models
