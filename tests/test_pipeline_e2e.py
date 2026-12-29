"""End-to-end benchmark execution test producing all expected artifacts."""

from __future__ import annotations

from pathlib import Path

from gliomabench.benchmark import run_benchmark
from gliomabench.config import BenchmarkConfig


def test_end_to_end_pipeline(tmp_path: Path):
    cfg = BenchmarkConfig(seed=9)
    cfg.data.output_dir = str(tmp_path / "reports")
    cfg.data.n_discovery = 140
    cfg.data.n_external = 70
    cfg.data.n_noise_rna = 40
    cfg.data.n_noise_meth = 40
    cfg.data.n_noise_cnv = 30
    cfg.data.n_noise_mut = 25
    cfg.cv.n_splits = 3
    cfg.benchmark.bootstrap_resamples = 40

    result = run_benchmark(cfg)
    assert Path(result["report_path"]).exists()
    out = tmp_path / "reports"
    assert (out / "metrics" / "qc_summary.json").exists()
    assert (out / "metrics" / "classification_leaderboard.csv").exists()
    assert (out / "metrics" / "survival_leaderboard.csv").exists()
    assert (out / "metrics" / "classification_delong.csv").exists()
    assert (out / "metrics" / "missing_modality_ablation.csv").exists()
    assert (out / "biomarkers" / "idh_consensus_biomarkers.csv").exists()
    assert (out / "biomarkers" / "survival_consensus_biomarkers.csv").exists()
    assert (out / "figures" / "idh_forest.png").exists()
    assert (out / "figures" / "survival_forest_km.png").exists()
