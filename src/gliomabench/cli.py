"""Command-line interface for gliomabench."""

from __future__ import annotations

import json

import click

from gliomabench.benchmark import _load_cohorts, run_benchmark
from gliomabench.config import load_config
from gliomabench.data.fetch import fetch_cbioportal_glioma


@click.group()
def main() -> None:
    """gliomabench: Multi-omics glioma biomarker statistical benchmark."""


@main.command()
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
def run(config_path: str) -> None:
    """Run the full multi-omics benchmark suite."""
    cfg = load_config(config_path)
    result = run_benchmark(cfg)
    click.echo(f"Benchmark complete. Report saved to: {result['report_path']}")
    if result["classification"] is not None:
        top_cls = result["classification"]["leaderboard"].iloc[0]
        click.echo(
            f"Top IDH model: {top_cls['model']} "
            f"(OOF AUC={top_cls['oof_roc_auc']:.4f}, External AUC={top_cls['ext_roc_auc']:.4f})"
        )
    if result["survival"] is not None:
        top_surv = result["survival"]["leaderboard"].iloc[0]
        click.echo(
            f"Top OS model:  {top_surv['model']} "
            f"(OOF C-index={top_surv['oof_c_index']:.4f}, External C-index={top_surv['ext_c_index']:.4f})"
        )


@main.command()
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
def qc(config_path: str) -> None:
    """Print CONSORT-style QC statistics for discovery and external cohorts."""
    cfg = load_config(config_path)
    disc, ext = _load_cohorts(cfg)
    payload = {"discovery": disc.qc_summary(), "external": ext.qc_summary()}
    click.echo(json.dumps(payload, indent=2))


@main.command()
@click.option("--config", "config_path", default="configs/real_tcga.yaml", show_default=True)
def fetch(config_path: str) -> None:
    """Download real TCGA glioma multi-omics cohorts via cBioPortal REST API."""
    cfg = load_config(config_path)
    click.echo(f"Downloading discovery study '{cfg.data.discovery_study}'...")
    disc = fetch_cbioportal_glioma(
        study_id=cfg.data.discovery_study,
        base_url=cfg.data.cbioportal_base,
        save_dir=cfg.data.processed_dir,
    )
    click.echo(f"Saved {disc.n_samples} aligned patients.")
    if cfg.data.external_study:
        click.echo(f"Downloading external study '{cfg.data.external_study}'...")
        ext = fetch_cbioportal_glioma(
            study_id=cfg.data.external_study,
            base_url=cfg.data.cbioportal_base,
            save_dir=cfg.data.processed_dir,
            exclude_patient_ids=set(disc.sample_ids),
        )
        click.echo(f"Saved {ext.n_samples} non-overlapping external patients.")
    else:
        click.echo(
            "No external_study configured; `gliomabench run` will create a clean disjoint "
            "75/25 stratified holdout split."
        )


if __name__ == "__main__":
    main()
