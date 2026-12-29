"""Cohort container and patient-level multi-omics harmonization utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def normalize_patient_id(barcode: str) -> str:
    """Normalize TCGA-style sample barcodes to the 12-char patient ID when applicable."""
    s = str(barcode).strip()
    if s.startswith("TCGA-") and len(s) >= 12:
        return s[:12]
    return s


@dataclass
class GliomaCohort:
    """Aligned multi-omics glioma cohort with clinical and survival endpoints."""

    name: str
    clinical: pd.DataFrame
    modalities: dict[str, pd.DataFrame]
    target_col: str = "idh_status"
    subtype_col: str = "subtype"
    time_col: str = "os_time"
    event_col: str = "os_event"
    batch_col: str = "batch"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(len(self.clinical))

    @property
    def sample_ids(self) -> pd.Index:
        return self.clinical.index

    @property
    def y(self) -> np.ndarray:
        return self.clinical[self.target_col].to_numpy(dtype=int)

    @property
    def subtype(self) -> np.ndarray:
        return self.clinical[self.subtype_col].to_numpy()

    @property
    def time(self) -> np.ndarray:
        return self.clinical[self.time_col].to_numpy(dtype=float)

    @property
    def event(self) -> np.ndarray:
        return self.clinical[self.event_col].to_numpy(dtype=int)

    @property
    def batch(self) -> np.ndarray:
        if self.batch_col in self.clinical.columns:
            return self.clinical[self.batch_col].to_numpy()
        return np.zeros(self.n_samples, dtype=object)

    def subset(self, indices: np.ndarray | list[int]) -> "GliomaCohort":
        """Return a new cohort subsetted cleanly by integer row positions."""
        pos = np.asarray(indices, dtype=int)
        clin = self.clinical.iloc[pos].copy()
        mods = {k: v.iloc[pos].copy() for k, v in self.modalities.items()}
        return GliomaCohort(
            name=self.name,
            clinical=clin,
            modalities=mods,
            target_col=self.target_col,
            subtype_col=self.subtype_col,
            time_col=self.time_col,
            event_col=self.event_col,
            batch_col=self.batch_col,
            metadata=dict(self.metadata),
        )

    def clinical_features(self) -> pd.DataFrame:
        """Return numeric clinical covariates eligible as predictors (no endpoints/IDs)."""
        exclude = {
            self.target_col,
            self.subtype_col,
            self.time_col,
            self.event_col,
            self.batch_col,
            "patient_id",
        }
        cols = [c for c in self.clinical.columns if c not in exclude]
        return self.clinical[cols].select_dtypes(include=[np.number]).copy()

    def qc_summary(self) -> dict[str, Any]:
        """Compute CONSORT-style sample, missingness, and endpoint QC statistics."""
        mod_stats: dict[str, Any] = {}
        for name, df in self.modalities.items():
            missing_frac = float(df.isna().to_numpy().mean()) if df.size else 0.0
            mod_stats[name] = {
                "n_samples": int(len(df)),
                "n_features": int(df.shape[1]),
                "missing_fraction": round(missing_frac, 4),
            }

        event_arr = self.event
        subtype_counts = (
            self.clinical[self.subtype_col].value_counts(dropna=False).to_dict()
            if self.subtype_col in self.clinical.columns
            else {}
        )
        return {
            "cohort": self.name,
            "n_patients": self.n_samples,
            "idh_mutant_count": int(self.y.sum()),
            "idh_mutant_fraction": round(float(self.y.mean()), 4),
            "os_events": int(event_arr.sum()),
            "censoring_rate": round(float(1.0 - event_arr.mean()), 4),
            "median_followup_days": round(float(np.median(self.time)), 1),
            "subtype_counts": {str(k): int(v) for k, v in subtype_counts.items()},
            "modalities": mod_stats,
        }

    def save(self, directory: str | Path) -> None:
        """Persist cohort tables to disk as CSV files."""
        out = Path(directory) / self.name
        out.mkdir(parents=True, exist_ok=True)
        self.clinical.to_csv(out / "clinical.csv")
        for mod, df in self.modalities.items():
            df.to_csv(out / f"{mod}.csv")

    @classmethod
    def load(cls, directory: str | Path, name: str, modalities: list[str]) -> "GliomaCohort":
        """Load a previously saved cohort from CSV files."""
        base = Path(directory) / name
        clinical = pd.read_csv(base / "clinical.csv", index_col=0)
        mods = {m: pd.read_csv(base / f"{m}.csv", index_col=0) for m in modalities}
        return harmonize_cohort(name=name, clinical=clinical, modalities=mods)


def harmonize_cohort(
    name: str,
    clinical: pd.DataFrame,
    modalities: dict[str, pd.DataFrame],
    target_col: str = "idh_status",
    subtype_col: str = "subtype",
    time_col: str = "os_time",
    event_col: str = "os_event",
    batch_col: str = "batch",
) -> GliomaCohort:
    """Align all omics tables to unique primary tumor patient IDs with valid endpoints."""
    clin = clinical.copy()
    clin.index = [normalize_patient_id(i) for i in clin.index]
    clin = clin[~clin.index.duplicated(keep="first")]

    # Keep only rows with valid classification and positive survival time.
    required = [target_col, time_col, event_col]
    clin = clin.dropna(subset=[c for c in required if c in clin.columns])
    if time_col in clin.columns:
        clin = clin[clin[time_col].astype(float) > 0]

    common_ids = set(clin.index)
    cleaned_mods: dict[str, pd.DataFrame] = {}
    for mod, df in modalities.items():
        m = df.copy()
        m.index = [normalize_patient_id(i) for i in m.index]
        m = m[~m.index.duplicated(keep="first")]
        # Prefix feature names with modality to avoid cross-omic gene name collisions.
        if not all(str(c).startswith(f"{mod}__") for c in m.columns):
            m.columns = [f"{mod}__{c}" for c in m.columns]
        common_ids &= set(m.index)
        cleaned_mods[mod] = m

    ordered_ids = sorted(common_ids)
    if not ordered_ids:
        raise ValueError(f"Cohort '{name}' has zero overlapping patients across modalities.")

    clin = clin.loc[ordered_ids].copy()
    if subtype_col not in clin.columns and target_col in clin.columns:
        clin[subtype_col] = np.where(clin[target_col].astype(int) == 1, "IDH_mut", "IDH_wt")

    aligned_mods = {mod: df.loc[ordered_ids].astype(float) for mod, df in cleaned_mods.items()}

    return GliomaCohort(
        name=name,
        clinical=clin,
        modalities=aligned_mods,
        target_col=target_col,
        subtype_col=subtype_col,
        time_col=time_col,
        event_col=event_col,
        batch_col=batch_col,
        metadata={
            "raw_clinical_n": int(len(clinical)),
            "aligned_n": int(len(ordered_ids)),
            "modality_raw_n": {k: int(len(v)) for k, v in modalities.items()},
        },
    )
