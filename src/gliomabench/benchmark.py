"""End-to-end leakage-free multi-omics glioma benchmark orchestrator."""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lifelines
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from gliomabench.config import BenchmarkConfig
from gliomabench.data.cohort import GliomaCohort
from gliomabench.data.fetch import fetch_cbioportal_glioma
from gliomabench.data.synthetic import make_synthetic_pair
from gliomabench.evaluation.biology import pathway_enrichment
from gliomabench.evaluation.metrics import (
    check_proportional_hazards,
    classification_metrics,
    harrell_c_index,
    subgroup_performance_audit,
    survival_metrics,
)
from gliomabench.evaluation.stability import (
    consensus_biomarkers,
    driver_gene_recall,
    driver_precision,
    jaccard_stability,
    kuncheva_stability,
)
from gliomabench.evaluation.stat_tests import (
    bh_fdr,
    decision_curve_analysis,
    delong_roc_test,
    paired_bootstrap_ci,
    univariate_classification_screen,
    univariate_survival_screen,
)
from gliomabench.models.classification import build_classification_models
from gliomabench.models.survival import build_survival_models
from gliomabench.preprocessing.batch import batch_variance_ratio
from gliomabench.preprocessing.pipeline import MultiOmicsPreprocessor
from gliomabench.preprocessing.splits import make_cv_splits
from gliomabench.reporting.plots import generate_all_figures
from gliomabench.reporting.report import write_benchmark_report

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


def assert_disjoint_cohorts(discovery: GliomaCohort, external: GliomaCohort) -> None:
    """Abort if any patient barcode appears in both discovery and external cohorts."""
    overlap = set(discovery.sample_ids) & set(external.sample_ids)
    if overlap:
        raise ValueError(
            f"External validation leakage: {len(overlap)} overlapping patient IDs "
            f"(e.g. {sorted(overlap)[:5]}) between '{discovery.name}' and '{external.name}'."
        )


def _load_cohorts(cfg: BenchmarkConfig) -> tuple[GliomaCohort, GliomaCohort]:
    if cfg.mode == "real":
        full_disc = fetch_cbioportal_glioma(
            study_id=cfg.data.discovery_study,
            base_url=cfg.data.cbioportal_base,
            save_dir=cfg.data.processed_dir,
        )
        if cfg.data.external_study:
            external = fetch_cbioportal_glioma(
                study_id=cfg.data.external_study,
                base_url=cfg.data.cbioportal_base,
                save_dir=cfg.data.processed_dir,
                exclude_patient_ids=set(full_disc.sample_ids),
            )
            assert_disjoint_cohorts(full_disc, external)
            return full_disc, external

        # Safe disjoint 75/25 stratified patient holdout when no non-TCGA cohort is configured.
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=cfg.seed)
        tr_idx, ex_idx = next(sss.split(np.zeros(full_disc.n_samples), full_disc.y))
        disc = full_disc.subset(tr_idx)
        ext = full_disc.subset(ex_idx)
        ext.name = f"{full_disc.name}_holdout"
        assert_disjoint_cohorts(disc, ext)
        return disc, ext

    discovery, external = make_synthetic_pair(
        n_discovery=cfg.data.n_discovery,
        n_external=cfg.data.n_external,
        seed=cfg.seed,
        n_noise_rna=cfg.data.n_noise_rna,
        n_noise_meth=cfg.data.n_noise_meth,
        n_noise_cnv=cfg.data.n_noise_cnv,
        n_noise_mut=cfg.data.n_noise_mut,
        batch_shift_strength=cfg.data.batch_shift_strength,
        censoring_rate=cfg.data.censoring_rate,
    )
    assert_disjoint_cohorts(discovery, external)
    return discovery, external


def _measure_batch_effect(
    cohort: GliomaCohort,
    cfg: BenchmarkConfig,
) -> dict[str, dict[str, float]]:
    """Quantify technical batch R^2 removal AND biological subtype R^2 preservation."""
    prep_no_bc = MultiOmicsPreprocessor(
        top_k_per_omic=cfg.preprocessing.top_k_per_omic,
        scaler=cfg.preprocessing.scaler,
        apply_batch_correction=False,
    )
    X_raw, _ = prep_no_bc.fit_transform(
        cohort.modalities, cohort.clinical_features(), batch=cohort.batch
    )
    prep_bc = MultiOmicsPreprocessor(
        top_k_per_omic=cfg.preprocessing.top_k_per_omic,
        scaler=cfg.preprocessing.scaler,
        apply_batch_correction=True,
    )
    X_clean, _ = prep_bc.fit_transform(
        cohort.modalities, cohort.clinical_features(), batch=cohort.batch
    )
    stats = {}
    for mod in cohort.modalities:
        stats[mod] = {
            "before_r2": round(batch_variance_ratio(X_raw[mod], cohort.batch), 4),
            "after_r2": round(batch_variance_ratio(X_clean[mod], cohort.batch), 4),
            "subtype_before_r2": round(batch_variance_ratio(X_raw[mod], cohort.subtype), 4),
            "subtype_after_r2": round(batch_variance_ratio(X_clean[mod], cohort.subtype), 4),
        }
    return stats


def _aggregate_patient_oof(
    n_patients: int,
    patient_indices: list[int],
    preds_by_model: dict[str, list[float]],
) -> dict[str, np.ndarray]:
    """Average repeated-CV predictions per unique patient ID (prevents pseudo-replication)."""
    idx = np.asarray(patient_indices, dtype=int)
    counts = np.bincount(idx, minlength=n_patients).astype(float)
    safe_counts = np.where(counts == 0, 1.0, counts)
    out: dict[str, np.ndarray] = {}
    for name, vals in preds_by_model.items():
        sums = np.bincount(idx, weights=np.asarray(vals, dtype=float), minlength=n_patients)
        out[name] = sums / safe_counts
    return out


def _run_classification_task(
    discovery: GliomaCohort,
    external: GliomaCohort,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: BenchmarkConfig,
) -> dict[str, Any]:
    modalities = list(discovery.modalities.keys())
    template_models = build_classification_models(modalities, seed=cfg.seed)
    model_names = [m.spec.name for m in template_models]
    model_specs = {m.spec.name: m.spec for m in template_models}

    oof_preds: dict[str, list[float]] = {n: [] for n in model_names}
    oof_patient_indices: list[int] = []
    runtimes: dict[str, float] = {n: 0.0 for n in model_names}
    fold_weights: dict[str, list[dict[str, float]]] = {n: [] for n in model_names}
    fold_top_sets: dict[str, list[set[str]]] = {n: [] for n in model_names}
    total_features_seen = 0

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr = discovery.subset(tr_idx)
        va = discovery.subset(va_idx)

        prep = MultiOmicsPreprocessor(
            top_k_per_omic=cfg.preprocessing.top_k_per_omic,
            scaler=cfg.preprocessing.scaler,
            apply_batch_correction=cfg.preprocessing.apply_batch_correction,
        )
        X_tr, C_tr = prep.fit_transform(tr.modalities, tr.clinical_features(), batch=tr.batch)
        X_va, C_va = prep.transform(va.modalities, va.clinical_features(), batch=va.batch)
        fnames = prep.feature_names
        total_features_seen = sum(len(v) for v in fnames.values())
        oof_patient_indices.extend(va_idx.tolist())

        for model in build_classification_models(modalities, seed=cfg.seed + fold_idx):
            t0 = time.perf_counter()
            model.fit(X_tr, C_tr, tr.y, fnames)
            probs = model.predict_proba(X_va, C_va)
            runtimes[model.spec.name] += time.perf_counter() - t0
            oof_preds[model.spec.name].extend(probs.tolist())

            w = model.biomarker_weights()
            fold_weights[model.spec.name].append(w)
            top_feats = {
                f
                for f, _ in sorted(w.items(), key=lambda kv: kv[1], reverse=True)[
                    : cfg.benchmark.top_k_biomarkers
                ]
            }
            fold_top_sets[model.spec.name].append(top_feats)

    # Deduplicate/average per unique patient so repeated CV never inflates DeLong or CIs.
    y_oof = discovery.y
    oof_arrays = _aggregate_patient_oof(discovery.n_samples, oof_patient_indices, oof_preds)

    # External validation: refit ONCE on full discovery cohort (zero retuning!).
    prep_full = MultiOmicsPreprocessor(
        top_k_per_omic=cfg.preprocessing.top_k_per_omic,
        scaler=cfg.preprocessing.scaler,
        apply_batch_correction=cfg.preprocessing.apply_batch_correction,
    )
    X_full, C_full = prep_full.fit_transform(
        discovery.modalities, discovery.clinical_features(), batch=discovery.batch
    )
    X_ext, C_ext = prep_full.transform(
        external.modalities, external.clinical_features(), batch=external.batch
    )
    ext_preds: dict[str, np.ndarray] = {}
    full_models: dict[str, Any] = {}
    for model in build_classification_models(modalities, seed=cfg.seed):
        model.fit(X_full, C_full, discovery.y, prep_full.feature_names)
        ext_preds[model.spec.name] = model.predict_proba(X_ext, C_ext)
        full_models[model.spec.name] = model

    rows = []
    for name in model_names:
        spec = model_specs[name]
        is_clin = name.startswith("clinical")
        m_oof = classification_metrics(y_oof, oof_arrays[name])
        m_ext = classification_metrics(external.y, ext_preds[name])
        ci = paired_bootstrap_ci(
            lambda yt, yp: float(roc_auc_score(yt, yp)),
            y_oof,
            oof_arrays[name],
            n_resamples=cfg.benchmark.bootstrap_resamples,
            seed=cfg.seed,
        )
        union_top = set().union(*fold_top_sets[name]) if fold_top_sets[name] else set()
        rows.append(
            {
                "model": name,
                "tier": spec.tier,
                "family": spec.family,
                "oof_roc_auc": m_oof["roc_auc"],
                "oof_auc_ci_low": ci["ci_low"],
                "oof_auc_ci_high": ci["ci_high"],
                "oof_pr_auc": m_oof["pr_auc"],
                "oof_macro_f1": m_oof["macro_f1"],
                "oof_balanced_acc": m_oof["balanced_acc"],
                "oof_brier": m_oof["brier_score"],
                "oof_ece": m_oof["ece"],
                "oof_cal_slope": m_oof["cal_slope"],
                "ext_roc_auc": m_ext["roc_auc"],
                "ext_pr_auc": m_ext["pr_auc"],
                "ext_brier": m_ext["brier_score"],
                "jaccard_stability": np.nan if is_clin else jaccard_stability(fold_top_sets[name]),
                "kuncheva_stability": (
                    np.nan
                    if is_clin
                    else kuncheva_stability(fold_top_sets[name], max(total_features_seen, 2))
                ),
                "driver_recall": np.nan if is_clin else driver_gene_recall(union_top),
                "driver_precision": np.nan if is_clin else driver_precision(union_top),
                "runtime_sec": round(runtimes[name], 3),
            }
        )
    leaderboard = pd.DataFrame(rows).sort_values("oof_roc_auc", ascending=False).reset_index(drop=True)

    # Paired DeLong tests against BOTH clinical baseline AND best single omic!
    single_df = leaderboard[leaderboard["tier"] == 1]
    best_single = str(single_df.iloc[0]["model"]) if not single_df.empty else "single_rna"
    anchors = [a for a in dict.fromkeys(["clinical_logit", best_single]) if a in oof_arrays]

    comp_rows = []
    for anchor in anchors:
        for name in model_names:
            if name == anchor:
                continue
            dl = delong_roc_test(y_oof, oof_arrays[name], oof_arrays[anchor])
            comp_rows.append(
                {
                    "model": name,
                    "vs_baseline": anchor,
                    "auc_model": dl["auc_a"],
                    "auc_baseline": dl["auc_b"],
                    "delta_auc": dl["diff"],
                    "delong_z": dl["z"],
                    "p_value": dl["p_value"],
                }
            )
    comparisons = pd.DataFrame(comp_rows)
    if not comparisons.empty:
        comparisons["fdr_q"] = bh_fdr(comparisons["p_value"].to_numpy())
        comparisons = comparisons.sort_values(["vs_baseline", "delta_auc"], ascending=[True, False]).reset_index(drop=True)

    # Decision Curve Analysis for clinical, best single omic, combined, and joint models.
    ref_name = cfg.benchmark.reference_model
    if ref_name not in oof_arrays:
        ref_name = str(leaderboard.iloc[0]["model"])
    dca_frames = []
    for m_name in dict.fromkeys(["clinical_logit", best_single, ref_name, "multiblock_splsda", "late_stack", "combined_enet"]):
        if m_name in oof_arrays:
            df_d = decision_curve_analysis(y_oof, oof_arrays[m_name], cfg.benchmark.dca_thresholds)
            df_d["model"] = m_name
            dca_frames.append(df_d)
    dca_df = pd.concat(dca_frames, ignore_index=True) if dca_frames else pd.DataFrame()

    consensus_df = consensus_biomarkers(fold_weights, top_k=cfg.benchmark.top_k_biomarkers)
    universe = [f for cols in prep_full.feature_names.values() for f in cols]
    top_genes = consensus_df["feature"].head(cfg.benchmark.top_k_biomarkers).tolist()
    enrich_df = pathway_enrichment(top_genes, universe)
    screen_df = univariate_classification_screen(discovery.modalities, discovery.y)

    # Stress test: missing-modality ablation on external validation cohort.
    ablation_rows = []
    if cfg.benchmark.run_stress_tests:
        ablation_models = [
            m for m in ["early_enet", "late_stack", "multiblock_splsda", "joint_factor", "combined_enet"] if m in full_models
        ]
        for drop_mod in [None] + modalities:
            X_e, C_e = prep_full.transform(
                external.modalities,
                external.clinical_features(),
                batch=external.batch,
                drop_modality=drop_mod,
            )
            for m_name in ablation_models:
                p_e = full_models[m_name].predict_proba(X_e, C_e)
                ablation_rows.append(
                    {
                        "model": m_name,
                        "dropped_modality": drop_mod or "none (full)",
                        "ext_roc_auc": float(roc_auc_score(external.y, p_e)),
                    }
                )
    ablation_df = pd.DataFrame(ablation_rows)

    return {
        "leaderboard": leaderboard,
        "comparisons": comparisons,
        "dca": dca_df,
        "consensus": consensus_df,
        "enrichment": enrich_df,
        "univariate_screen": screen_df,
        "ablation": ablation_df,
        "y_oof": y_oof,
        "oof_preds": oof_arrays,
        "ext_preds": ext_preds,
        "reference_model": ref_name,
        "best_single_model": best_single,
    }


def _run_survival_task(
    discovery: GliomaCohort,
    external: GliomaCohort,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: BenchmarkConfig,
) -> dict[str, Any]:
    modalities = list(discovery.modalities.keys())
    template_models = build_survival_models(modalities, seed=cfg.seed)
    model_names = [m.spec.name for m in template_models]
    model_specs = {m.spec.name: m.spec for m in template_models}

    oof_risks: dict[str, list[float]] = {n: [] for n in model_names}
    oof_patient_indices: list[int] = []
    runtimes: dict[str, float] = {n: 0.0 for n in model_names}
    fold_weights: dict[str, list[dict[str, float]]] = {n: [] for n in model_names}
    fold_top_sets: dict[str, list[set[str]]] = {n: [] for n in model_names}
    total_features_seen = 0

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr = discovery.subset(tr_idx)
        va = discovery.subset(va_idx)

        prep = MultiOmicsPreprocessor(
            top_k_per_omic=cfg.preprocessing.top_k_per_omic,
            scaler=cfg.preprocessing.scaler,
            apply_batch_correction=cfg.preprocessing.apply_batch_correction,
        )
        X_tr, C_tr = prep.fit_transform(tr.modalities, tr.clinical_features(), batch=tr.batch)
        X_va, C_va = prep.transform(va.modalities, va.clinical_features(), batch=va.batch)
        fnames = prep.feature_names
        total_features_seen = sum(len(v) for v in fnames.values())
        oof_patient_indices.extend(va_idx.tolist())

        for model in build_survival_models(modalities, seed=cfg.seed + fold_idx):
            t0 = time.perf_counter()
            model.fit(X_tr, C_tr, tr.time, tr.event, fnames)
            risk = model.predict_risk(X_va, C_va)
            runtimes[model.spec.name] += time.perf_counter() - t0
            oof_risks[model.spec.name].extend(risk.tolist())

            w = model.biomarker_weights()
            fold_weights[model.spec.name].append(w)
            top_feats = {
                f
                for f, _ in sorted(w.items(), key=lambda kv: kv[1], reverse=True)[
                    : cfg.benchmark.top_k_biomarkers
                ]
            }
            fold_top_sets[model.spec.name].append(top_feats)

    t_oof = discovery.time
    e_oof = discovery.event
    oof_arrays = _aggregate_patient_oof(discovery.n_samples, oof_patient_indices, oof_risks)

    # External validation: refit ONCE on discovery and pass discovery baseline hazard &
    # censoring distribution G(t) to survival_metrics() to prevent external IBS/AUC leakage!
    prep_full = MultiOmicsPreprocessor(
        top_k_per_omic=cfg.preprocessing.top_k_per_omic,
        scaler=cfg.preprocessing.scaler,
        apply_batch_correction=cfg.preprocessing.apply_batch_correction,
    )
    X_full, C_full = prep_full.fit_transform(
        discovery.modalities, discovery.clinical_features(), batch=discovery.batch
    )
    X_ext, C_ext = prep_full.transform(
        external.modalities, external.clinical_features(), batch=external.batch
    )
    disc_risks: dict[str, np.ndarray] = {}
    ext_risks: dict[str, np.ndarray] = {}
    for model in build_survival_models(modalities, seed=cfg.seed):
        model.fit(X_full, C_full, discovery.time, discovery.event, prep_full.feature_names)
        disc_risks[model.spec.name] = model.predict_risk(X_full, C_full)
        ext_risks[model.spec.name] = model.predict_risk(X_ext, C_ext)

    rows = []
    for name in model_names:
        spec = model_specs[name]
        is_clin = name.startswith("clinical")
        m_oof = survival_metrics(
            t_oof,
            e_oof,
            oof_arrays[name],
            cfg.benchmark.survival_horizons_days,
            ref_time=t_oof,
            ref_event=e_oof,
            ref_risk=oof_arrays[name],
        )
        # Strict external evaluation using discovery baseline hazard and censoring KM!
        m_ext = survival_metrics(
            external.time,
            external.event,
            ext_risks[name],
            cfg.benchmark.survival_horizons_days,
            ref_time=discovery.time,
            ref_event=discovery.event,
            ref_risk=disc_risks[name],
        )
        packed = np.column_stack([t_oof, e_oof])
        ci = paired_bootstrap_ci(
            lambda te, rk: harrell_c_index(te[:, 0], te[:, 1].astype(int), rk),
            packed,
            oof_arrays[name],
            n_resamples=max(200, cfg.benchmark.bootstrap_resamples // 2),
            seed=cfg.seed,
        )
        union_top = set().union(*fold_top_sets[name]) if fold_top_sets[name] else set()
        rows.append(
            {
                "model": name,
                "tier": spec.tier,
                "family": spec.family,
                "oof_c_index": m_oof["c_index"],
                "oof_c_ci_low": ci["ci_low"],
                "oof_c_ci_high": ci["ci_high"],
                "oof_ibs": m_oof["ibs"],
                "oof_auc_1y": m_oof.get("auc_1y", np.nan),
                "oof_auc_3y": m_oof.get("auc_3y", np.nan),
                "oof_auc_5y": m_oof.get("auc_5y", np.nan),
                "oof_logrank_p": m_oof["logrank_p"],
                "ext_c_index": m_ext["c_index"],
                "ext_ibs": m_ext["ibs"],
                "ext_logrank_p": m_ext["logrank_p"],
                "jaccard_stability": np.nan if is_clin else jaccard_stability(fold_top_sets[name]),
                "kuncheva_stability": (
                    np.nan
                    if is_clin
                    else kuncheva_stability(fold_top_sets[name], max(total_features_seen, 2))
                ),
                "driver_recall": np.nan if is_clin else driver_gene_recall(union_top),
                "runtime_sec": round(runtimes[name], 3),
            }
        )
    leaderboard = pd.DataFrame(rows).sort_values("oof_c_index", ascending=False).reset_index(drop=True)

    packed = np.column_stack([t_oof, e_oof])
    comp_rows = []
    ref = "clinical_cox" if "clinical_cox" in oof_arrays else model_names[0]
    for name in model_names:
        if name == ref:
            continue
        res = paired_bootstrap_ci(
            lambda te, rk: harrell_c_index(te[:, 0], te[:, 1].astype(int), rk),
            packed,
            oof_arrays[name],
            oof_arrays[ref],
            n_resamples=max(200, cfg.benchmark.bootstrap_resamples // 2),
            seed=cfg.seed,
        )
        comp_rows.append(
            {
                "model": name,
                "vs_baseline": ref,
                "delta_c_index": res["estimate"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
                "p_value": res["p_value"],
            }
        )
    comparisons = pd.DataFrame(comp_rows)
    if not comparisons.empty:
        comparisons["fdr_q"] = bh_fdr(comparisons["p_value"].to_numpy())
        comparisons = comparisons.sort_values("delta_c_index", ascending=False).reset_index(drop=True)

    consensus_df = consensus_biomarkers(fold_weights, top_k=cfg.benchmark.top_k_biomarkers)
    universe = [f for cols in prep_full.feature_names.values() for f in cols]
    enrich_df = pathway_enrichment(
        consensus_df["feature"].head(cfg.benchmark.top_k_biomarkers).tolist(), universe
    )
    screen_df = univariate_survival_screen(discovery.modalities, discovery.time, discovery.event)

    return {
        "leaderboard": leaderboard,
        "comparisons": comparisons,
        "consensus": consensus_df,
        "enrichment": enrich_df,
        "univariate_screen": screen_df,
        "t_oof": t_oof,
        "e_oof": e_oof,
        "oof_risks": oof_arrays,
        "ext_risks": ext_risks,
        "best_model": str(leaderboard.iloc[0]["model"]),
    }


def run_benchmark(cfg: BenchmarkConfig) -> dict[str, Any]:
    """Run the full reproducible gliomabench suite and persist all artifacts."""
    out_dir = Path(cfg.data.output_dir)
    metrics_dir = out_dir / "metrics"
    bio_dir = out_dir / "biomarkers"
    fig_dir = out_dir / "figures"
    for d in (metrics_dir, bio_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    discovery, external = _load_cohorts(cfg)
    assert_disjoint_cohorts(discovery, external)

    qc = {
        "mode": cfg.mode,
        "seed": cfg.seed,
        "provenance": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "lifelines": lifelines.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "discovery": discovery.qc_summary(),
        "external": external.qc_summary(),
        "batch_effect_r2": _measure_batch_effect(discovery, cfg),
    }
    with (metrics_dir / "qc_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(qc, fh, indent=2)

    splits = make_cv_splits(
        discovery,
        n_splits=cfg.cv.n_splits,
        n_repeats=cfg.cv.n_repeats,
        seed=cfg.seed,
        stratify_col=cfg.cv.stratify_col,
    )

    cls_res: dict[str, Any] | None = None
    surv_res: dict[str, Any] | None = None

    if cfg.benchmark.task in ("idh", "both"):
        cls_res = _run_classification_task(discovery, external, splits, cfg)
        cls_res["leaderboard"].to_csv(metrics_dir / "classification_leaderboard.csv", index=False)
        cls_res["comparisons"].to_csv(metrics_dir / "classification_delong.csv", index=False)
        if not cls_res["dca"].empty:
            cls_res["dca"].to_csv(metrics_dir / "classification_dca.csv", index=False)
        if not cls_res["ablation"].empty:
            cls_res["ablation"].to_csv(metrics_dir / "missing_modality_ablation.csv", index=False)
        cls_res["consensus"].to_csv(bio_dir / "idh_consensus_biomarkers.csv", index=False)
        cls_res["enrichment"].to_csv(bio_dir / "idh_pathway_enrichment.csv", index=False)
        cls_res["univariate_screen"].to_csv(bio_dir / "idh_univariate_fdr.csv", index=False)

    if cfg.benchmark.task in ("survival", "both"):
        surv_res = _run_survival_task(discovery, external, splits, cfg)
        surv_res["leaderboard"].to_csv(metrics_dir / "survival_leaderboard.csv", index=False)
        surv_res["comparisons"].to_csv(metrics_dir / "survival_vs_clinical.csv", index=False)
        surv_res["consensus"].to_csv(bio_dir / "survival_consensus_biomarkers.csv", index=False)
        surv_res["enrichment"].to_csv(bio_dir / "survival_pathway_enrichment.csv", index=False)
        surv_res["univariate_screen"].to_csv(bio_dir / "survival_univariate_fdr.csv", index=False)

    # Regulatory diagnostics: Cox PH Schoenfeld test & Age/Sex subgroup fairness audit.
    ph_result: dict[str, Any] = {}
    fairness_df = pd.DataFrame()
    if surv_res is not None:
        best_surv = surv_res["best_model"]
        ph_result = {
            "model": best_surv,
            "oof": check_proportional_hazards(surv_res["t_oof"], surv_res["e_oof"], surv_res["oof_risks"][best_surv]),
            "external": check_proportional_hazards(external.time, external.event, surv_res["ext_risks"][best_surv]),
        }
        with (metrics_dir / "ph_assumption.json").open("w", encoding="utf-8") as fh:
            json.dump(ph_result, fh, indent=2)

    if cls_res is not None:
        best_cls = str(cls_res["leaderboard"].iloc[0]["model"])
        best_surv_ext = surv_res["ext_risks"][surv_res["best_model"]] if surv_res is not None else None
        fairness_df = subgroup_performance_audit(
            external.clinical,
            external.y,
            cls_res["ext_preds"][best_cls],
            time=external.time if best_surv_ext is not None else None,
            event=external.event if best_surv_ext is not None else None,
            risk=best_surv_ext,
        )
        if not fairness_df.empty:
            fairness_df.to_csv(metrics_dir / "subgroup_fairness.csv", index=False)

    figures = generate_all_figures(
        fig_dir=fig_dir,
        cls_res=cls_res,
        surv_res=surv_res,
        external=external,
        qc=qc,
    )
    report_path = write_benchmark_report(
        report_path=out_dir / "benchmark_report.md",
        cfg=cfg,
        qc=qc,
        cls_res=cls_res,
        surv_res=surv_res,
        figures=figures,
        ph_result=ph_result,
        fairness_df=fairness_df,
    )

    return {
        "qc": qc,
        "classification": cls_res,
        "survival": surv_res,
        "ph_assumption": ph_result,
        "subgroup_fairness": fairness_df,
        "figures": figures,
        "report_path": str(report_path),
    }
