"""Right-censored survival benchmark ladder using penalized Cox Proportional Hazards."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

from gliomabench.models.base import ModelSpec


def _fit_ridge_cox(
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    l2_penalty: float = 15.0,
    block_penalties: np.ndarray | None = None,
) -> np.ndarray:
    """Fit L2-penalized Cox PH via exact vectorized Breslow partial log-likelihood."""
    X_arr = np.asarray(X, dtype=float)
    t_arr = np.asarray(time, dtype=float)
    e_arr = np.asarray(event, dtype=float)
    n, p = X_arr.shape
    if p == 0 or e_arr.sum() < 2:
        return np.zeros(p, dtype=float)

    # Sort descending by time so cumulative sum gives risk set sum exp(eta).
    order = np.argsort(-t_arr, kind="mergesort")
    Xs = X_arr[order]
    es = e_arr[order]
    n_events = float(np.sum(es))
    pen = block_penalties if block_penalties is not None else np.full(p, l2_penalty, dtype=float)

    def loss_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Xs @ beta, -25.0, 25.0)
        exp_eta = np.exp(eta)
        risk_sum = np.cumsum(exp_eta)
        log_risk = np.log(risk_sum + 1e-15)

        neg_ll = -float(np.sum(es * (eta - log_risk))) / n_events
        reg = 0.5 * float(np.sum(pen * beta * beta)) / n

        # Vectorized gradient of negative Breslow partial log-likelihood.
        w = es / (risk_sum + 1e-15)
        cum_w = np.cumsum(w[::-1])[::-1]
        grad_eta = (exp_eta * cum_w - es) / n_events
        grad = Xs.T @ grad_eta + (pen * beta) / n
        return neg_ll + reg, grad

    res = minimize(
        loss_and_grad,
        x0=np.zeros(p, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-9},
    )
    return np.asarray(res.x, dtype=float)


def _flatten_names(feature_names: dict[str, list[str]], order: list[str]) -> list[str]:
    names: list[str] = []
    for m in order:
        names.extend(feature_names[m])
    return names


class ClinicalCoxModel:
    """Tier 0 survival baseline: Ridge Cox PH on clinical covariates only."""

    def __init__(self, l2_penalty: float = 2.0) -> None:
        self.spec = ModelSpec(
            name="clinical_cox",
            tier=0,
            family="clinical_baseline",
            description="Ridge Cox PH on clinical covariates only",
        )
        self.l2_penalty = l2_penalty
        self.beta_: np.ndarray | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, time, event, feature_names):
        self.beta_ = _fit_ridge_cox(clinical, time, event, l2_penalty=self.l2_penalty)
        self.weights_ = {f"clinical__var_{i}": float(abs(b)) for i, b in enumerate(self.beta_)}
        return self

    def predict_risk(self, mods, clinical) -> np.ndarray:
        assert self.beta_ is not None
        return np.asarray(clinical @ self.beta_, dtype=float)

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class SingleOmicCoxModel:
    """Tier 1 survival baseline fitting Ridge Cox PH on one omics modality."""

    def __init__(self, modality: str, l2_penalty: float = 280.0) -> None:
        self.modality = modality
        self.l2_penalty = l2_penalty
        self.spec = ModelSpec(
            name=f"single_{modality}",
            tier=1,
            family="single_omic",
            description=f"Ridge Cox PH on {modality} only",
            modality=modality,
        )
        self.beta_: np.ndarray | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, time, event, feature_names):
        X = mods[self.modality]
        self.beta_ = _fit_ridge_cox(X, time, event, l2_penalty=self.l2_penalty)
        self.weights_ = {
            n: float(abs(b)) for n, b in zip(feature_names[self.modality], self.beta_)
        }
        return self

    def predict_risk(self, mods, clinical) -> np.ndarray:
        assert self.beta_ is not None
        return np.asarray(mods[self.modality] @ self.beta_, dtype=float)

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class EarlyFusionCoxModel:
    """Tier 2 early fusion: concatenated multi-omics Ridge Cox PH."""

    def __init__(self, l2_penalty: float = 600.0) -> None:
        self.l2_penalty = l2_penalty
        self.spec = ModelSpec(
            name="early_cox",
            tier=2,
            family="early_fusion",
            description="Concatenated multi-omics Ridge Cox PH",
        )
        self.order_: list[str] = []
        self.beta_: np.ndarray | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, time, event, feature_names):
        self.order_ = sorted(mods.keys())
        X = np.hstack([mods[m] for m in self.order_])
        self.beta_ = _fit_ridge_cox(X, time, event, l2_penalty=self.l2_penalty)
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(abs(b)) for n, b in zip(names, self.beta_)}
        return self

    def predict_risk(self, mods, clinical) -> np.ndarray:
        assert self.beta_ is not None
        X = np.hstack([mods[m] for m in self.order_])
        return np.asarray(X @ self.beta_, dtype=float)

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class LateFusionCoxStacker:
    """Tier 2 late fusion: per-omic Cox risk scores combined via inner-CV meta Cox."""

    def __init__(self, l2_penalty: float = 280.0, seed: int = 42) -> None:
        self.l2_penalty = l2_penalty
        self.seed = seed
        self.spec = ModelSpec(
            name="late_cox_stack",
            tier=2,
            family="late_fusion",
            description="Per-modality Ridge Cox PH stacker via inner-CV OOF risk scores",
        )
        self.order_: list[str] = []
        self.betas_: dict[str, np.ndarray] = {}
        self.meta_beta_: np.ndarray | None = None
        self.meta_mean_: np.ndarray | None = None
        self.meta_std_: np.ndarray | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, time, event, feature_names):
        self.order_ = sorted(mods.keys())
        n = len(time)
        oof_risk = np.zeros((n, len(self.order_)), dtype=float)
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=self.seed)

        for j, m in enumerate(self.order_):
            X = mods[m]
            for tr, va in skf.split(X, event):
                b = _fit_ridge_cox(X[tr], time[tr], event[tr], l2_penalty=self.l2_penalty)
                oof_risk[va, j] = X[va] @ b
            self.betas_[m] = _fit_ridge_cox(X, time, event, l2_penalty=self.l2_penalty)

        self.meta_mean_ = oof_risk.mean(axis=0)
        self.meta_std_ = np.where(oof_risk.std(axis=0) < 1e-8, 1.0, oof_risk.std(axis=0))
        oof_std = (oof_risk - self.meta_mean_) / self.meta_std_
        self.meta_beta_ = _fit_ridge_cox(oof_std, time, event, l2_penalty=3.0)

        meta_w = np.abs(self.meta_beta_)
        meta_w = meta_w / (meta_w.sum() + 1e-12)
        self.weights_ = {}
        for j, m in enumerate(self.order_):
            for name, val in zip(feature_names[m], np.abs(self.betas_[m]) * meta_w[j]):
                self.weights_[name] = float(val)
        return self

    def predict_risk(self, mods, clinical) -> np.ndarray:
        assert self.meta_beta_ is not None and self.meta_mean_ is not None and self.meta_std_ is not None
        raw = np.column_stack([mods[m] @ self.betas_[m] for m in self.order_])
        scaled = (raw - self.meta_mean_) / self.meta_std_
        return np.asarray(scaled @ self.meta_beta_, dtype=float)

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class JointFactorCoxModel:
    """Tier 3 MOFA+-inspired joint latent factors fed into a Ridge Cox PH head."""

    def __init__(self, n_factors: int = 12, l2_penalty: float = 5.0) -> None:
        self.n_factors = n_factors
        self.l2_penalty = l2_penalty
        self.spec = ModelSpec(
            name="joint_factor_cox",
            tier=3,
            family="joint_stats",
            description="Balanced multi-omics joint latent factors (MOFA+-style) + Cox head",
        )
        self.order_: list[str] = []
        self.block_scales_: dict[str, float] = {}
        self.components_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.weights_: dict[str, float] = {}

    def _balance_concat(self, mods: dict[str, np.ndarray]) -> np.ndarray:
        return np.hstack([mods[m] / self.block_scales_[m] for m in self.order_])

    def fit(self, mods, clinical, time, event, feature_names):
        self.order_ = sorted(mods.keys())
        self.block_scales_ = {
            m: float(np.sqrt(np.mean(mods[m] ** 2) * mods[m].shape[1]) + 1e-8)
            for m in self.order_
        }
        X_bal = self._balance_concat(mods)
        k = min(self.n_factors, X_bal.shape[0] - 1, X_bal.shape[1])
        _, _, vt = np.linalg.svd(X_bal, full_matrices=False)
        self.components_ = vt[:k].T
        Z = X_bal @ self.components_
        self.beta_ = _fit_ridge_cox(Z, time, event, l2_penalty=self.l2_penalty)

        gene_coef = np.abs(self.components_ @ self.beta_)
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(w) for n, w in zip(names, gene_coef)}
        return self

    def predict_risk(self, mods, clinical) -> np.ndarray:
        assert self.components_ is not None and self.beta_ is not None
        Z = self._balance_concat(mods) @ self.components_
        return np.asarray(Z @ self.beta_, dtype=float)

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class BlockWeightedCoxModel:
    """Tier 4 modality-aware Cox PH applying block-size-proportional penalties."""

    def __init__(self, base_penalty: float = 4.5) -> None:
        self.base_penalty = base_penalty
        self.spec = ModelSpec(
            name="block_weighted_cox",
            tier=4,
            family="modality_aware",
            description="Modality-size-penalized Ridge Cox PH (priority/block weighting)",
        )
        self.order_: list[str] = []
        self.beta_: np.ndarray | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, time, event, feature_names):
        self.order_ = sorted(mods.keys())
        X = np.hstack([mods[m] for m in self.order_])
        pen_blocks = [
            np.full(mods[m].shape[1], self.base_penalty * max(mods[m].shape[1], 1), dtype=float)
            for m in self.order_
        ]
        penalties = np.concatenate(pen_blocks)
        self.beta_ = _fit_ridge_cox(X, time, event, block_penalties=penalties)
        names = _flatten_names(feature_names, self.order_)
        self.weights_ = {n: float(abs(b)) for n, b in zip(names, self.beta_)}
        return self

    def predict_risk(self, mods, clinical) -> np.ndarray:
        assert self.beta_ is not None
        X = np.hstack([mods[m] for m in self.order_])
        return np.asarray(X @ self.beta_, dtype=float)

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


class ClinicalPlusMultiOmicsCox:
    """Tier 4 incremental survival model: clinical covariates + inner-CV stacked omics risk."""

    def __init__(self, l2_penalty: float = 280.0, seed: int = 42) -> None:
        self.l2_penalty = l2_penalty
        self.seed = seed
        self.spec = ModelSpec(
            name="combined_cox",
            tier=4,
            family="clinical_plus_omics",
            description="Clinical covariates + per-modality Ridge Cox PH risk (incremental model)",
        )
        self.order_: list[str] = []
        self.betas_: dict[str, np.ndarray] = {}
        self.meta_beta_: np.ndarray | None = None
        self.meta_mean_: np.ndarray | None = None
        self.meta_std_: np.ndarray | None = None
        self.weights_: dict[str, float] = {}

    def fit(self, mods, clinical, time, event, feature_names):
        self.order_ = sorted(mods.keys())
        n = len(time)
        n_clin = clinical.shape[1]
        oof_risk = np.zeros((n, len(self.order_)), dtype=float)
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=self.seed)

        for j, m in enumerate(self.order_):
            X = mods[m]
            for tr, va in skf.split(X, event):
                b = _fit_ridge_cox(X[tr], time[tr], event[tr], l2_penalty=self.l2_penalty)
                oof_risk[va, j] = X[va] @ b
            self.betas_[m] = _fit_ridge_cox(X, time, event, l2_penalty=self.l2_penalty)

        meta_raw = np.hstack([clinical, oof_risk]) if n_clin > 0 else oof_risk
        self.meta_mean_ = meta_raw.mean(axis=0)
        self.meta_std_ = np.where(meta_raw.std(axis=0) < 1e-8, 1.0, meta_raw.std(axis=0))
        meta_std = (meta_raw - self.meta_mean_) / self.meta_std_
        self.meta_beta_ = _fit_ridge_cox(meta_std, time, event, l2_penalty=3.0)

        omic_meta_w = np.abs(self.meta_beta_[n_clin:])
        omic_meta_w = omic_meta_w / (omic_meta_w.sum() + 1e-12)
        self.weights_ = {}
        for j, m in enumerate(self.order_):
            for name, val in zip(feature_names[m], np.abs(self.betas_[m]) * omic_meta_w[j]):
                self.weights_[name] = float(val)
        return self

    def predict_risk(self, mods, clinical) -> np.ndarray:
        assert self.meta_beta_ is not None and self.meta_mean_ is not None and self.meta_std_ is not None
        omic_raw = np.column_stack([mods[m] @ self.betas_[m] for m in self.order_])
        meta_raw = np.hstack([clinical, omic_raw]) if clinical.shape[1] > 0 else omic_raw
        scaled = (meta_raw - self.meta_mean_) / self.meta_std_
        return np.asarray(scaled @ self.meta_beta_, dtype=float)

    def biomarker_weights(self) -> dict[str, float]:
        return dict(self.weights_)


def build_survival_models(modalities: list[str], seed: int = 42) -> list:
    """Instantiate the full tiered glioma overall-survival benchmark ladder."""
    models: list = [ClinicalCoxModel()]
    for mod in modalities:
        models.append(SingleOmicCoxModel(modality=mod))
    models.extend(
        [
            EarlyFusionCoxModel(),
            LateFusionCoxStacker(seed=seed),
            JointFactorCoxModel(),
            BlockWeightedCoxModel(),
            ClinicalPlusMultiOmicsCox(seed=seed),
        ]
    )
    return models
