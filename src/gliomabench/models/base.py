"""Shared model interfaces and biomarker metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tier: int
    family: str
    description: str
    modality: str | None = None  # Set for single-omic baselines.


class ClassificationModel(Protocol):
    spec: ModelSpec

    def fit(
        self,
        mods: dict[str, np.ndarray],
        clinical: np.ndarray,
        y: np.ndarray,
        feature_names: dict[str, list[str]],
    ) -> "ClassificationModel": ...

    def predict_proba(
        self,
        mods: dict[str, np.ndarray],
        clinical: np.ndarray,
    ) -> np.ndarray: ...

    def biomarker_weights(self) -> dict[str, float]: ...


class SurvivalModel(Protocol):
    spec: ModelSpec

    def fit(
        self,
        mods: dict[str, np.ndarray],
        clinical: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        feature_names: dict[str, list[str]],
    ) -> "SurvivalModel": ...

    def predict_risk(
        self,
        mods: dict[str, np.ndarray],
        clinical: np.ndarray,
    ) -> np.ndarray: ...

    def biomarker_weights(self) -> dict[str, float]: ...
