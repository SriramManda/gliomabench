"""Classification benchmark ladder: clinical, single-omic, fusion, joint stats, block-weighted."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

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
    # Guarantee exactly top-k sparsity support.
    mask = np.zeros(len(v), dtype=bool)
    mask[np.argsort(abs_v)[::-1][:sparsity_keep]] = True
    out[~mask] = 0.0
    return out


def _make_logit(c: float = 0.2, seed: int = 42, l1_ratio: float | None = None) -> LogisticRegression:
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


class ClinicalLogitModel:
    """Tier 0 baseline using only clinical covariates (age, sex, grade, KPS)."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="clinical_logit",
            tier=0,
            family="clinical_baseline",
            description="L2 Logistic Regression on clinical covariates only",
        )
        self.clf = _make_logit(c=0.5, seed=seed)
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        self.clf.fit(clinical, y)
        self.weights_ = {
            f"clinical__var_{i}": float(abs(w)) for i, w in enumerate(self.clf.coef_[0])
        }
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        return self.clf.predict_proba(clinical)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class SingleOmicElasticNet:
    """Tier 1 baseline fitting ElasticNet Logistic Regression on a single modality."""

    def __init__(self, modality: str, seed: int = 42, c: float = 0.25) -> None:
        self.modality = modality
        self.spec = ModelSpec(
            name=f"single_{modality}",
            tier=1,
            family="single_omic",
            description=f"ElasticNet Logistic Regression on {modality} only",
            modality=modality,
        )
        self.clf = _make_logit(c=c, seed=seed, l1_ratio=0.5)
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        X = mods[self.modality]
        self.clf.fit(X, y)
        names = feature_names[self.modality]
        self.weights_ = {n: float(abs(w)) for n, w in zip(names, self.clf.coef_[0])}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        return self.clf.predict_proba(mods[self.modality])[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class EarlyFusionElasticNet:
    """Tier 2 early fusion: concatenate all omics modalities into ElasticNet."""

    def __init__(self, seed: int = 42, c: float = 0.15) -> None:
        self.spec = ModelSpec(
            name="early_enet",
            tier=2,
            family="early_fusion",
            description="Concatenated multi-omics ElasticNet Logistic Regression",
        )
        self.clf = _make_logit(c=c, seed=seed, l1_ratio=0.5)
        self.order_: list[str] = []
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        X, _ = _concat_blocks(mods, self.order_)
        self.clf.fit(X, y)
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(abs(w)) for n, w in zip(names, self.clf.coef_[0])}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        X, _ = _concat_blocks(mods, self.order_)
        return self.clf.predict_proba(X)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class EarlyFusionHistGB:
    """Tier 2 nonlinear tree baseline on concatenated multi-omics."""

    def __init__(self, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="early_histgb",
            tier=2,
            family="tree_ensemble",
            description="Histogram Gradient Boosting on concatenated multi-omics",
        )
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
        self.clf.fit(X, y)
        # Fast correlation-proxy ranking weighted by tree model fit for stability reporting.
        names = _flatten_names(feature_names, self.order_)
        yc = y - y.mean()
        denom = np.sqrt(np.sum(yc**2) * np.sum((X - X.mean(axis=0)) ** 2, axis=0)) + 1e-12
        corr = np.abs(np.dot(yc, X - X.mean(axis=0)) / denom)
        self.weights_ = {n: float(c) for n, c in zip(names, corr)}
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
            description="Per-modality ElasticNet stacker trained via inner CV OOF logits",
        )
        self.seed = seed
        self.heads_: dict[str, LogisticRegression] = {}
        self.meta_: LogisticRegression | None = None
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
            full_clf = _make_logit(c=0.25, seed=self.seed, l1_ratio=0.5)
            full_clf.fit(X, y)
            self.heads_[mod] = full_clf

        self.meta_ = _make_logit(c=0.5, seed=self.seed)
        self.meta_.fit(oof_meta, y)

        # Combine per-omic feature magnitudes weighted by learned meta-coefficient.
        meta_w = np.abs(self.meta_.coef_[0])
        meta_w = meta_w / (meta_w.sum() + 1e-12)
        self.weights_ = {}
        for j, mod in enumerate(self.order_):
            coef = np.abs(self.heads_[mod].coef_[0]) * meta_w[j]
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
    """Tier 3 DIABLO-inspired native Python sparse multiblock PLS-DA.

    Learns sparse latent components per modality maximizing BOTH cross-omic
    block correlation and covariance with class outcome y, then fits a compact
    regularized logistic classifier on the joint block scores.
    """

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
        self.head_: LogisticRegression | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        residuals = {m: mods[m].astype(float).copy() for m in self.order_}
        y_vec = y.astype(float) - float(np.mean(y))
        y_std = float(np.std(y_vec)) + 1e-12
        y_res = y_vec / y_std

        self.loadings_ = {m: np.zeros((mods[m].shape[1], self.n_components)) for m in self.order_}
        self.p_loads_ = {m: np.zeros((mods[m].shape[1], self.n_components)) for m in self.order_}
        all_scores: list[np.ndarray] = []

        for k in range(self.n_components):
            # Initialize sparse loading vector for each modality via covariance with y.
            w_dict: dict[str, np.ndarray] = {}
            t_dict: dict[str, np.ndarray] = {}
            for m in self.order_:
                X = residuals[m]
                p_m = X.shape[1]
                keep_k = max(5, int(round(p_m * self.keep_fraction)))
                w = X.T @ y_res / len(y_res)
                w = _soft_threshold(w, keep_k)
                w = w / (np.linalg.norm(w) + 1e-12)
                w_dict[m] = w
                t_dict[m] = X @ w

            # Alternating cross-block correlation + outcome covariance updates.
            for _ in range(8):
                for m in self.order_:
                    X = residuals[m]
                    p_m = X.shape[1]
                    keep_k = max(5, int(round(p_m * self.keep_fraction)))
                    other_sum = sum(t_dict[o] for o in self.order_ if o != m)
                    if len(self.order_) > 1:
                        target = (1.0 - self.design_weight) * y_res + self.design_weight * (
                            other_sum / (len(self.order_) - 1)
                        )
                    else:
                        target = y_res
                    w = X.T @ target / len(target)
                    w = _soft_threshold(w, keep_k)
                    w = w / (np.linalg.norm(w) + 1e-12)
                    w_dict[m] = w
                    t = X @ w
                    t_dict[m] = t / (np.std(t) + 1e-12)

            # Store loadings, collect component scores, and deflate each block.
            for m in self.order_:
                self.loadings_[m][:, k] = w_dict[m]
                t = residuals[m] @ w_dict[m]
                all_scores.append(t)
                denom = float(t @ t) + 1e-12
                p_load = (residuals[m].T @ t) / denom
                self.p_loads_[m][:, k] = p_load
                residuals[m] = residuals[m] - np.outer(t, p_load)

            mean_t = np.mean([residuals_s for residuals_s in t_dict.values()], axis=0)
            y_res = y_res - mean_t * (float(mean_t @ y_res) / (float(mean_t @ mean_t) + 1e-12))

        Z = np.column_stack(all_scores)
        self.head_ = _make_logit(c=0.4, seed=self.seed)
        self.head_.fit(Z, y)

        self.weights_ = {}
        for m in self.order_:
            imp = np.linalg.norm(self.loadings_[m], axis=1)
            for name, val in zip(feature_names[m], imp):
                self.weights_[name] = float(val)
        return self

    def _transform(self, mods: dict[str, np.ndarray]) -> np.ndarray:
        residuals = {m: mods[m].astype(float).copy() for m in self.order_}
        scores: list[np.ndarray] = []
        for k in range(self.n_components):
            for m in self.order_:
                w = self.loadings_[m][:, k]
                p_load = self.p_loads_[m][:, k]
                t = residuals[m] @ w
                scores.append(t)
                residuals[m] = residuals[m] - np.outer(t, p_load)
        return np.column_stack(scores)

    def predict_proba(self, mods, clinical) -> np.ndarray:
        assert self.head_ is not None
        return self.head_.predict_proba(self._transform(mods))[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class JointFactorLogit:
    """Tier 3 MOFA+-inspired joint latent factor model across balanced omics blocks."""

    def __init__(self, n_factors: int = 12, seed: int = 42) -> None:
        self.spec = ModelSpec(
            name="joint_factor",
            tier=3,
            family="joint_stats",
            description="Balanced multi-omics joint latent factors (MOFA+-style) + Logistic head",
        )
        self.n_factors = n_factors
        self.seed = seed
        self.order_: list[str] = []
        self.block_scales_: dict[str, float] = {}
        self.components_: np.ndarray | None = None
        self.head_: LogisticRegression | None = None
        self.weights_: dict[str, float] = {}

    def _balance_concat(self, mods: dict[str, np.ndarray]) -> np.ndarray:
        return np.hstack([mods[m] / self.block_scales_[m] for m in self.order_])

    def fit(self, mods, clinical, y, feature_names):
        self.order_ = sorted(mods.keys())
        # Normalize each block by Frobenius norm / sqrt(n) so large blocks never dominate.
        self.block_scales_ = {
            m: float(np.sqrt(np.mean(mods[m] ** 2) * mods[m].shape[1]) + 1e-8)
            for m in self.order_
        }
        X_bal = self._balance_concat(mods)
        k = min(self.n_factors, X_bal.shape[0] - 1, X_bal.shape[1])
        _, _, vt = np.linalg.svd(X_bal, full_matrices=False)
        self.components_ = vt[:k].T  # (sum p_m, k)
        Z = X_bal @ self.components_

        self.head_ = _make_logit(c=4.0, seed=self.seed)
        self.head_.fit(Z, y)

        # Back-project linear factor head weights into gene-space biomarker scores.
        gene_coef = np.abs(self.components_ @ self.head_.coef_[0])
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(w) for n, w in zip(names, gene_coef)}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        assert self.components_ is not None and self.head_ is not None
        Z = self._balance_concat(mods) @ self.components_
        return self.head_.predict_proba(Z)[:, 1]

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class BlockWeightedElasticNet:
    """Tier 4 modality-aware ElasticNet scaling each block by 1 / sqrt(p_m)."""

    def __init__(self, seed: int = 42, c: float = 3.5) -> None:
        self.spec = ModelSpec(
            name="block_weighted_enet",
            tier=4,
            family="modality_aware",
            description="Block-size-balanced multi-omics ElasticNet (1/sqrt(p_m) weighting)",
        )
        self.clf = _make_logit(c=c, seed=seed, l1_ratio=0.5)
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
        self.weights_ = {n: float(abs(w)) for n, w in zip(names, self.clf.coef_[0])}
        return self

    def predict_proba(self, mods, clinical) -> np.ndarray:
        return self.clf.predict_proba(self._transform(mods))[:, 1]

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
        ]
    )
    return models
