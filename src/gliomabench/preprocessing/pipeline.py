"""Fold-safe single-omic and multi-omics preprocessing transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

from gliomabench.preprocessing.batch import BatchAdjuster


class OmicBlockPreprocessor:
    """Leakage-free transformer for one omics matrix.

    Steps fit strictly on training samples:
      1. Drop all-missing and near-zero-variance features.
      2. Median impute missing values.
      3. Select top-k features by Median Absolute Deviation (or variance fallback
         for sparse binary mutations).
      4. Scale features (standard or robust).
      5. Optional train-only Empirical Bayes batch adjustment.
    """

    def __init__(
        self,
        top_k: int | None = None,
        scaler: str = "standard",
        apply_batch_correction: bool = True,
        min_variance: float = 1e-8,
        is_binary: bool = False,
    ) -> None:
        self.top_k = top_k
        self.scaler = scaler
        self.apply_batch_correction = apply_batch_correction
        self.min_variance = min_variance
        self.is_binary = is_binary

        self.feature_names_in_: list[str] = []
        self.keep_mask_: np.ndarray | None = None
        self.selected_indices_: np.ndarray | None = None
        self.feature_names_out_: list[str] = []
        self.imputer_: SimpleImputer | None = None
        self.scaler_obj_: StandardScaler | RobustScaler | None = None
        self.batch_adjuster_: BatchAdjuster | None = None
        self.fit_sample_count_: int = 0

    def fit(self, df: pd.DataFrame, batch: np.ndarray | None = None) -> "OmicBlockPreprocessor":
        self.feature_names_in_ = list(df.columns)
        self.fit_sample_count_ = int(len(df))
        X_raw = df.to_numpy(dtype=float)

        # Remove columns that are completely NaN or constant in the training fold.
        col_all_nan = np.all(np.isnan(X_raw), axis=0)
        col_var = np.where(col_all_nan, 0.0, np.nanvar(X_raw, axis=0))
        self.keep_mask_ = (~col_all_nan) & (col_var > self.min_variance)
        if not np.any(self.keep_mask_):
            raise ValueError("No informative features left in omic block after variance filter.")

        X_kept = X_raw[:, self.keep_mask_]
        kept_names = [n for n, k in zip(self.feature_names_in_, self.keep_mask_) if k]

        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X_kept)

        # MAD selection for continuous omics; variance for sparse binary mutations.
        if self.top_k is not None and X_imp.shape[1] > self.top_k:
            if self.is_binary:
                scores = np.var(X_imp, axis=0)
            else:
                med = np.median(X_imp, axis=0, keepdims=True)
                scores = np.median(np.abs(X_imp - med), axis=0)
                if np.all(scores < 1e-8):
                    scores = np.var(X_imp, axis=0)
            self.selected_indices_ = np.sort(np.argsort(scores)[::-1][: self.top_k])
        else:
            self.selected_indices_ = np.arange(X_imp.shape[1], dtype=int)

        X_sel = X_imp[:, self.selected_indices_]
        self.feature_names_out_ = [kept_names[i] for i in self.selected_indices_]

        if self.scaler == "robust" and not self.is_binary:
            self.scaler_obj_ = RobustScaler()
        else:
            self.scaler_obj_ = StandardScaler()
        X_scaled = self.scaler_obj_.fit_transform(X_sel)

        if self.apply_batch_correction and batch is not None and not self.is_binary:
            self.batch_adjuster_ = BatchAdjuster().fit(X_scaled, batch)
        else:
            self.batch_adjuster_ = None
        return self

    def transform(self, df: pd.DataFrame, batch: np.ndarray | None = None) -> np.ndarray:
        if self.keep_mask_ is None or self.imputer_ is None or self.selected_indices_ is None:
            raise RuntimeError("OmicBlockPreprocessor must be fit before transform.")
        # Align columns strictly to training schema; unseen columns ignored, missing filled NaN.
        aligned = df.reindex(columns=self.feature_names_in_)
        X_raw = aligned.to_numpy(dtype=float)
        X_kept = X_raw[:, self.keep_mask_]
        X_imp = self.imputer_.transform(X_kept)
        X_sel = X_imp[:, self.selected_indices_]
        X_scaled = self.scaler_obj_.transform(X_sel)
        if self.batch_adjuster_ is not None and batch is not None:
            X_scaled = self.batch_adjuster_.transform(X_scaled, batch)
        return np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, df: pd.DataFrame, batch: np.ndarray | None = None) -> np.ndarray:
        return self.fit(df, batch=batch).transform(df, batch=batch)


class MultiOmicsPreprocessor:
    """Fits one OmicBlockPreprocessor per modality strictly on training indices."""

    def __init__(
        self,
        top_k_per_omic: dict[str, int] | None = None,
        scaler: str = "standard",
        apply_batch_correction: bool = True,
    ) -> None:
        self.top_k_per_omic = top_k_per_omic or {}
        self.scaler = scaler
        self.apply_batch_correction = apply_batch_correction
        self.blocks_: dict[str, OmicBlockPreprocessor] = {}
        self.clinical_cols_: list[str] = []
        self.clinical_imputer_: SimpleImputer | None = None
        self.clinical_scaler_: StandardScaler | None = None

    def fit(
        self,
        modalities: dict[str, pd.DataFrame],
        clinical_features: pd.DataFrame,
        batch: np.ndarray | None = None,
    ) -> "MultiOmicsPreprocessor":
        self.blocks_ = {}
        for mod, df in modalities.items():
            prep = OmicBlockPreprocessor(
                top_k=self.top_k_per_omic.get(mod),
                scaler=self.scaler,
                apply_batch_correction=self.apply_batch_correction,
                is_binary=(mod == "mutation"),
            )
            prep.fit(df, batch=batch)
            self.blocks_[mod] = prep

        self.clinical_cols_ = list(clinical_features.columns)
        if self.clinical_cols_:
            self.clinical_imputer_ = SimpleImputer(strategy="median")
            Xc = self.clinical_imputer_.fit_transform(clinical_features.to_numpy(dtype=float))
            self.clinical_scaler_ = StandardScaler().fit(Xc)
        return self

    def transform(
        self,
        modalities: dict[str, pd.DataFrame],
        clinical_features: pd.DataFrame,
        batch: np.ndarray | None = None,
        drop_modality: str | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        out_mods: dict[str, np.ndarray] = {}
        n_rows = len(clinical_features)
        for mod, prep in self.blocks_.items():
            if drop_modality == mod or mod not in modalities:
                out_mods[mod] = np.zeros((n_rows, len(prep.feature_names_out_)), dtype=float)
            else:
                out_mods[mod] = prep.transform(modalities[mod], batch=batch)

        if self.clinical_cols_ and self.clinical_imputer_ and self.clinical_scaler_:
            Xc = clinical_features.reindex(columns=self.clinical_cols_).to_numpy(dtype=float)
            Xc = self.clinical_scaler_.transform(self.clinical_imputer_.transform(Xc))
        else:
            Xc = np.zeros((n_rows, 0), dtype=float)
        return out_mods, np.nan_to_num(Xc, nan=0.0)

    def fit_transform(
        self,
        modalities: dict[str, pd.DataFrame],
        clinical_features: pd.DataFrame,
        batch: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        return self.fit(modalities, clinical_features, batch=batch).transform(
            modalities, clinical_features, batch=batch
        )

    @property
    def feature_names(self) -> dict[str, list[str]]:
        return {mod: list(prep.feature_names_out_) for mod, prep in self.blocks_.items()}
