"""Publication-grade matplotlib benchmark figures for gliomabench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from gliomabench.data.cohort import GliomaCohort

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    }
)

PALETTE = {
    0: "#6B7280",  # Clinical
    1: "#2563EB",  # Single-omic
    2: "#059669",  # Early/late fusion
    3: "#7C3AED",  # Joint stats
    4: "#D97706",  # Modality-aware
}


def _plot_cls_forest(lb: pd.DataFrame, path: Path) -> None:
    df = lb.sort_values("oof_roc_auc", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    y_pos = np.arange(len(df))
    colors = [PALETTE.get(int(t), "#374151") for t in df["tier"]]
    x = df["oof_roc_auc"].to_numpy()
    err_lo = np.maximum(x - df["oof_auc_ci_low"].to_numpy(), 0.0)
    err_hi = np.maximum(df["oof_auc_ci_high"].to_numpy() - x, 0.0)

    ax.errorbar(
        x, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#111827", ecolor="#9CA3AF", elinewidth=2, capsize=3
    )
    ax.scatter(x, y_pos, s=75, c=colors, zorder=4)
    ax.scatter(
        df["ext_roc_auc"], y_pos, s=55, marker="D", facecolors="none", edgecolors="#DC2626", linewidths=1.6, zorder=5, label="External validation"
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["model"])
    ax.set_xlabel("ROC-AUC (OOF 95% Bootstrap CI vs. External Cohort)")
    ax.set_title("IDH Classification Benchmark Across Model Tiers")
    ax.set_xlim(max(0.45, float(df["ext_roc_auc"].min()) - 0.08), 1.02)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_roc_and_calibration(cls_res: dict[str, Any], path: Path) -> None:
    y = cls_res["y_oof"]
    preds = cls_res["oof_preds"]
    picks = [
        m
        for m in ["clinical_logit", cls_res["best_single_model"], "early_enet", "late_stack", "multiblock_splsda", "block_weighted_enet"]
        if m in preds
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for m in dict.fromkeys(picks):
        fpr, tpr, _ = roc_curve(y, preds[m])
        ax1.plot(fpr, tpr, lw=1.9, label=m)
        frac_pos, mean_pred = calibration_curve(y, preds[m], n_bins=8, strategy="quantile")
        ax2.plot(mean_pred, frac_pos, marker="o", lw=1.5, ms=4, label=m)

    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("OOF ROC Curves (IDH Status)")
    ax1.legend(loc="lower right", fontsize=8)

    ax2.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Ideal")
    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Observed Event Frequency")
    ax2.set_title("Calibration Curve (Quantile Bins)")
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_dca(dca: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for model_name, grp in dca.groupby("model"):
        ax.plot(grp["threshold"], grp["net_benefit_model"], marker="o", ms=3.5, lw=1.8, label=model_name)
    first = dca.groupby("model").first().index[0]
    ref = dca[dca["model"] == first]
    ax.plot(ref["threshold"], ref["net_benefit_all"], "k--", lw=1.2, alpha=0.6, label="Treat all")
    ax.axhline(0.0, color="#6B7280", linestyle=":", lw=1.2, label="Treat none")
    ax.set_ylim(-0.08, max(0.55, float(dca["net_benefit_model"].max()) + 0.08))
    ax.set_xlabel("Clinical Decision Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Decision Curve Analysis (Clinical Utility)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_survival_forest_and_km(surv_res: dict[str, Any], external: GliomaCohort, path: Path) -> None:
    lb = surv_res["leaderboard"].sort_values("oof_c_index", ascending=True).reset_index(drop=True)
    best_model = surv_res["best_model"]
    ext_risk = surv_res["ext_risks"][best_model]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8))
    y_pos = np.arange(len(lb))
    colors = [PALETTE.get(int(t), "#374151") for t in lb["tier"]]
    x = lb["oof_c_index"].to_numpy()
    err_lo = np.maximum(x - lb["oof_c_ci_low"].to_numpy(), 0.0)
    err_hi = np.maximum(lb["oof_c_ci_high"].to_numpy() - x, 0.0)

    ax1.errorbar(x, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#111827", ecolor="#9CA3AF", elinewidth=2, capsize=3)
    ax1.scatter(x, y_pos, s=70, c=colors, zorder=4)
    ax1.scatter(lb["ext_c_index"], y_pos, s=50, marker="D", facecolors="none", edgecolors="#DC2626", linewidths=1.5, zorder=5, label="External validation")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lb["model"])
    ax1.set_xlabel("Harrell's C-index (95% Bootstrap CI)")
    ax1.set_title("Overall Survival Benchmark")
    ax1.set_xlim(0.45, min(1.0, float(max(lb["oof_c_ci_high"].max(), lb["ext_c_index"].max())) + 0.05))
    ax1.legend(loc="lower right", fontsize=8)

    # External cohort Kaplan-Meier stratification.
    median_r = float(np.median(ext_risk))
    high = ext_risk >= median_r
    low = ~high
    kmf = KaplanMeierFitter()
    kmf.fit(external.time[low], event_observed=external.event[low], label="Low predicted risk")
    kmf.plot_survival_function(ax=ax2, ci_show=True, color="#059669", lw=2)
    kmf.fit(external.time[high], event_observed=external.event[high], label="High predicted risk")
    kmf.plot_survival_function(ax=ax2, ci_show=True, color="#DC2626", lw=2)
    p_ext = float(lb[lb["model"] == best_model]["ext_logrank_p"].iloc[0])
    ax2.set_title(f"External Cohort KM ({best_model}, log-rank p={p_ext:.2e})")
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Survival Probability")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_ablation_and_stability(cls_res: dict[str, Any], path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    lb = cls_res["leaderboard"]
    multi = lb[lb["tier"] >= 1].sort_values("kuncheva_stability", ascending=True)
    y_pos = np.arange(len(multi))
    ax1.barh(y_pos - 0.17, multi["kuncheva_stability"], height=0.34, color="#7C3AED", label="Kuncheva stability")
    ax1.barh(y_pos + 0.17, multi["driver_recall"], height=0.34, color="#059669", label="WHO driver recall")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(multi["model"])
    ax1.set_xlabel("Score")
    ax1.set_title("Biomarker Stability & Driver Recall")
    ax1.set_xlim(0, 1.05)
    ax1.legend(loc="lower right", fontsize=8)

    ab = cls_res.get("ablation")
    if ab is not None and not ab.empty:
        piv = ab.pivot(index="model", columns="dropped_modality", values="ext_roc_auc")
        im = ax2.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", vmin=max(0.5, float(piv.min().min()) - 0.05), vmax=1.0)
        ax2.set_xticks(np.arange(len(piv.columns)))
        ax2.set_xticklabels(piv.columns, rotation=25, ha="right", fontsize=8)
        ax2.set_yticks(np.arange(len(piv.index)))
        ax2.set_yticklabels(piv.index, fontsize=8)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.iloc[i, j]
                ax2.text(j, i, f"{val:.3f}", ha="center", va="center", color="white", fontsize=7.5)
        ax2.set_title("Missing-Modality Ablation (External AUC)")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    else:
        ax2.axis("off")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_top_biomarkers_and_batch(cls_res: dict[str, Any], qc: dict[str, Any], path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.8))
    cons = cls_res["consensus"].head(18).iloc[::-1]
    colors = ["#DC2626" if d else "#2563EB" for d in cons["is_known_driver"]]
    ax1.barh(cons["feature"], cons["selection_freq"], color=colors)
    ax1.set_xlabel("Selection Frequency Across Models & Folds")
    ax1.set_title("Top Consensus Biomarkers (Red = WHO Driver)")
    ax1.set_xlim(0, 1.05)

    be = qc.get("batch_effect_r2", {})
    mods = list(be.keys())
    before = [be[m]["before_r2"] for m in mods]
    after = [be[m]["after_r2"] for m in mods]
    x = np.arange(len(mods))
    ax2.bar(x - 0.18, before, width=0.35, color="#F59E0B", label="Before ComBat-style EB")
    ax2.bar(x + 0.18, after, width=0.35, color="#059669", label="After train-only EB")
    ax2.set_xticks(x)
    ax2.set_xticklabels(mods)
    ax2.set_ylabel("Mean Top-3 PC R² Explained by Batch")
    ax2.set_title("Batch-Effect Reduction Check")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def generate_all_figures(
    fig_dir: Path,
    cls_res: dict[str, Any] | None,
    surv_res: dict[str, Any] | None,
    external: GliomaCohort,
    qc: dict[str, Any],
) -> list[str]:
    """Generate all summary figures and return saved relative filenames."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    if cls_res is not None:
        p1 = fig_dir / "idh_forest.png"
        _plot_cls_forest(cls_res["leaderboard"], p1)
        saved.append(p1.name)

        p2 = fig_dir / "idh_roc_calibration.png"
        _plot_roc_and_calibration(cls_res, p2)
        saved.append(p2.name)

        if not cls_res["dca"].empty:
            p3 = fig_dir / "idh_dca.png"
            _plot_dca(cls_res["dca"], p3)
            saved.append(p3.name)

        p4 = fig_dir / "stability_and_ablation.png"
        _plot_ablation_and_stability(cls_res, p4)
        saved.append(p4.name)

        p5 = fig_dir / "consensus_biomarkers_batch.png"
        _plot_top_biomarkers_and_batch(cls_res, qc, p5)
        saved.append(p5.name)

    if surv_res is not None:
        p6 = fig_dir / "survival_forest_km.png"
        _plot_survival_forest_and_km(surv_res, external, p6)
        saved.append(p6.name)

    return saved
