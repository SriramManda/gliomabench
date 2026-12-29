"""Model registry for multi-omics glioma classification and survival benchmarks."""

from gliomabench.models.classification import build_classification_models
from gliomabench.models.survival import build_survival_models

__all__ = ["build_classification_models", "build_survival_models"]
