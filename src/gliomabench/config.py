"""Configuration schema and YAML loader for gliomabench."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    output_dir: str = "reports"
    n_discovery: int = 520
    n_external: int = 280
    n_noise_rna: int = 260
    n_noise_meth: int = 300
    n_noise_cnv: int = 180
    n_noise_mut: int = 120
    batch_shift_strength: float = 0.45
    censoring_rate: float = 0.38
    modalities: list[str] = field(
        default_factory=lambda: ["rna", "methylation", "cnv", "mutation"]
    )
    cbioportal_base: str = "https://www.cbioportal.org/api"
    discovery_study: str = "lgggbm_tcga_pub"
    external_study: str = "gbm_tcga_pan_can_atlas_2018"


@dataclass
class CVConfig:
    n_splits: int = 5
    n_repeats: int = 1
    stratify_col: str = "subtype"


@dataclass
class PreprocessingConfig:
    top_k_per_omic: dict[str, int] = field(
        default_factory=lambda: {
            "rna": 160,
            "methylation": 180,
            "cnv": 120,
            "mutation": 90,
        }
    )
    scaler: str = "standard"
    apply_batch_correction: bool = True


@dataclass
class EvalConfig:
    task: str = "both"
    bootstrap_resamples: int = 500
    top_k_biomarkers: int = 25
    survival_horizons_days: list[int] = field(default_factory=lambda: [365, 1095, 1825])
    dca_thresholds: list[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    )
    reference_model: str = "early_enet"
    run_stress_tests: bool = True


@dataclass
class BenchmarkConfig:
    seed: int = 42
    mode: str = "synthetic"
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    benchmark: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "mode": self.mode,
            "data": vars(self.data),
            "cv": vars(self.cv),
            "preprocessing": vars(self.preprocessing),
            "benchmark": vars(self.benchmark),
        }


def load_config(path: str | Path) -> BenchmarkConfig:
    """Load a YAML configuration file into typed dataclasses."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return BenchmarkConfig(
        seed=int(raw.get("seed", 42)),
        mode=str(raw.get("mode", "synthetic")),
        data=DataConfig(**(raw.get("data") or {})),
        cv=CVConfig(**(raw.get("cv") or {})),
        preprocessing=PreprocessingConfig(**(raw.get("preprocessing") or {})),
        benchmark=EvalConfig(**(raw.get("benchmark") or {})),
    )
