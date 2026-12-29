"""Auto-generated statistical benchmark report aligned with TRIPOD+AI & REMARK."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from gliomabench.config import BenchmarkConfig


def _df_to_md(df: pd.DataFrame, max_rows: int = 15, float_digits: int = 4) -> str:
    if df.empty:
        return "_No records._"
    sub = df.head(max_rows).copy()
    for col in sub.select_dtypes(include="floating").columns:
        sub[col] = sub[col].map(lambda v: f"{v:.{float_digits}f}" if pd.notna(v) else "—")
    headers = list(sub.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in sub.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
    return "\n".join(lines)


def write_benchmark_report(
    report_path: Path,
    cfg: BenchmarkConfig,
    qc: dict[str, Any],
    cls_res: dict[str, Any] | None,
    surv_res: dict[str, Any] | None,
    figures: list[str],
    ph_result: dict[str, Any] | None = None,
    fairness_df: pd.DataFrame | None = None,
) -> Path:
    """Write a complete Markdown benchmark report including TRIPOD+AI checklist."""
    disc = qc["discovery"]
    ext = qc["external"]
    mode_banner = (
        "> **NOTE — Synthetic Benchmark Demo:** Results below were generated from the biologically "
        "grounded synthetic glioma simulator (`tcga_glioma` -> `cgga_validation`) with injected batch "
        "shifts, missingness, and platform shift. Run `gliomabench fetch --config configs/real_tcga.yaml` "
        "for real public TCGA-LGG/GBM data."
        if cfg.mode == "synthetic"
        else "> **Real Public Cohort Run:** Results below were generated from live downloaded TCGA glioma data."
    )
    lines: list[str] = [
        "# gliomabench Statistical Benchmark Report",
        "",
        mode_banner,
        "",
        f"- **Data mode:** `{cfg.mode}` | **Seed:** `{cfg.seed}` | **CV:** `{cfg.cv.n_splits}x{cfg.cv.n_repeats}` stratified by `{cfg.cv.stratify_col}` + event",
        f"- **Discovery cohort (`{disc['cohort']}`):** n={disc['n_patients']} patients, IDH-mut={disc['idh_mutant_count']} ({disc['idh_mutant_fraction']:.1%}), OS events={disc['os_events']} (censoring={disc['censoring_rate']:.1%})",
        f"- **External cohort (`{ext['cohort']}`):** n={ext['n_patients']} patients, IDH-mut={ext['idh_mutant_count']} ({ext['idh_mutant_fraction']:.1%}), OS events={ext['os_events']} (censoring={ext['censoring_rate']:.1%})",
        "",
        "## 1. Batch-Effect & Biology Preservation Diagnostics (Top-3 PC R²)",
        "",
        "_In-sample residual batch R² measures technical variance removed; subtype R² checks that biological signal is preserved._",
        "",
        "| Modality | Batch R² (Before) | Batch R² (After EB) | Subtype R² (Before) | Subtype R² (After EB) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mod, st in qc["batch_effect_r2"].items():
        lines.append(
            f"| `{mod}` | {st['before_r2']:.4f} | {st['after_r2']:.4f} | "
            f"{st.get('subtype_before_r2', 0.0):.4f} | {st.get('subtype_after_r2', 0.0):.4f} |"
        )

    if cls_res is not None:
        lines.extend(
            [
                "",
                "## 2. IDH Classification Leaderboard (OOF vs External Validation)",
                "",
                _df_to_md(
                    cls_res["leaderboard"][
                        [
                            "model",
                            "tier",
                            "oof_roc_auc",
                            "oof_auc_ci_low",
                            "oof_auc_ci_high",
                            "oof_brier",
                            "oof_cal_slope",
                            "ext_roc_auc",
                            "kuncheva_stability",
                            "driver_recall",
                        ]
                    ]
                ),
                "",
                "### Paired DeLong Tests vs Clinical Baseline & Best Single Omic (BH-FDR Adjusted)",
                "",
                _df_to_md(cls_res["comparisons"]),
                "",
                "### Top 15 Consensus Biomarkers (IDH Classification)",
                "",
                "_Descriptive rank aggregation across multi-omic CV models; univariate FDR screens are saved separately as exploratory reference tables._",
                "",
                _df_to_md(cls_res["consensus"].head(15)),
                "",
                "### Pathway Enrichment (Hypergeometric + BH-FDR)",
                "",
                _df_to_md(cls_res["enrichment"]),
            ]
        )

    if surv_res is not None:
        lines.extend(
            [
                "",
                "## 3. Overall Survival Leaderboard (Right-Censored OS)",
                "",
                _df_to_md(
                    surv_res["leaderboard"][
                        [
                            "model",
                            "tier",
                            "oof_c_index",
                            "oof_c_ci_low",
                            "oof_c_ci_high",
                            "oof_ibs",
                            "ext_c_index",
                            "ext_logrank_p",
                            "kuncheva_stability",
                        ]
                    ]
                ),
                "",
                "### Paired Bootstrap ΔC-index vs Clinical Baseline (BH-FDR Adjusted)",
                "",
                _df_to_md(surv_res["comparisons"]),
                "",
                "### Top 15 Consensus Prognostic Biomarkers (Survival)",
                "",
                _df_to_md(surv_res["consensus"].head(15)),
            ]
        )

    if figures:
        lines.extend(["", "## 4. Generated Figures", ""])
        for fig in figures:
            lines.append(f"- `figures/{fig}`")

    if ph_result or (fairness_df is not None and not fairness_df.empty):
        lines.extend(["", "## 5. Regulatory Diagnostics (PH Assumption & Subgroup Fairness)", ""])
        if ph_result:
            oof_ph = ph_result.get("oof", {})
            ext_ph = ph_result.get("external", {})
            lines.append(
                f"- **Schoenfeld PH test (`{ph_result.get('model')}`):** "
                f"OOF p={oof_ph.get('p_value', float('nan')):.4f} (supported={oof_ph.get('ph_supported')}), "
                f"External p={ext_ph.get('p_value', float('nan')):.4f} (supported={ext_ph.get('ph_supported')})"
            )
            lines.append("")
        if fairness_df is not None and not fairness_df.empty:
            lines.append(_df_to_md(fairness_df))
            lines.append("")

    lines.extend(
        [
            "",
            "## 6. TRIPOD+AI (BMJ 2024) & REMARK Alignment Checklist",
            "",
            "| Domain | Requirement | Status | Evidence in `gliomabench` |",
            "| --- | --- | --- | --- |",
            "| **Study design** | Clear target & clinical population | ✅ | IDH status + OS in glioma (`TCGA-LGG/GBM` -> `CGGA`) |",
            "| **Data leakage** | Fold-isolated preprocessing & selection | ✅ | `MultiOmicsPreprocessor` + `tests/test_no_leakage.py` |",
            "| **Baselines** | Compare vs clinical & single-omics | ✅ | Tier 0 (`clinical_*`) and Tier 1 (`single_*`) |",
            "| **Calibration** | Beyond discrimination (Brier, slope, IBS) | ✅ | `evaluation/metrics.py` + `idh_roc_calibration.png` |",
            "| **Inference** | Formal uncertainty & multiple testing | ✅ | DeLong test, paired bootstrap 95% CIs, BH-FDR |",
            "| **External validity** | Zero-retuning independent cohort | ✅ | Refit discovery once, evaluate directly on external |",
            "| **Clinical utility** | Net benefit across thresholds | ✅ | Decision Curve Analysis (`idh_dca.png`) |",
            "| **Biomarker rigor** | Stability & biological plausibility | ✅ | Jaccard/Kuncheva + WHO driver recall + pathways |",
            "| **Reproducibility** | Config, seed, Docker, CI, tests | ✅ | `configs/*.yaml`, `Dockerfile`, `.github/workflows/ci.yml` |",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
