"""Interactive Streamlit dashboard for reviewing gliomabench results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="gliomabench", layout="wide")

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
BIOMARKERS = REPORTS / "biomarkers"
FIGURES = REPORTS / "figures"

st.title("gliomabench — Multi-Omics Glioma Biomarker Benchmark")
st.caption(
    "Leakage-free statistical benchmark for WHO 2021 glioma subtyping (IDH status) "
    "and overall survival (TCGA-LGG/GBM -> CGGA external validation)."
)

st.sidebar.header("Codebase Intelligence")
st.sidebar.markdown(
    "- [GitDiagram Interactive Map](https://gitdiagram.com/SriramManda/gliomabench)\n"
    "- [GitDiagram Video Explainer](https://gitdiagram.com/SriramManda/gliomabench/video)\n"
    "- [GitIngest LLM Digest](https://gitingest.com/SriramManda/gliomabench)"
)

qc_path = METRICS / "qc_summary.json"
if not qc_path.exists():
    st.warning("No benchmark results found yet. Run `gliomabench run --config configs/default.yaml`.")
    st.stop()

qc = json.loads(qc_path.read_text(encoding="utf-8"))
cls_lb = pd.read_csv(METRICS / "classification_leaderboard.csv")
surv_lb = pd.read_csv(METRICS / "survival_leaderboard.csv")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Discovery Patients", qc["discovery"]["n_patients"])
c2.metric("External Patients", qc["external"]["n_patients"])
c3.metric("Top IDH OOF AUC", f"{cls_lb['oof_roc_auc'].max():.3f}")
c4.metric("Top OS OOF C-index", f"{surv_lb['oof_c_index'].max():.3f}")

tab_cls, tab_surv, tab_bio, tab_stress, tab_arch = st.tabs(
    ["IDH Classification", "Survival (OS)", "Biomarkers & Pathways", "Stability & Ablation", "Architecture & Docs"]
)

with tab_cls:
    st.subheader("IDH Mutation Status Leaderboard")
    st.dataframe(cls_lb, use_container_width=True)
    cls_plot = cls_lb.copy()
    cls_plot["bubble_size"] = cls_plot["driver_recall"].fillna(0.05).clip(lower=0.05)
    fig = px.scatter(
        cls_plot,
        x="oof_roc_auc",
        y="ext_roc_auc",
        color="family",
        hover_name="model",
        size="bubble_size",
        title="OOF vs External Validation ROC-AUC (Bubble size = WHO Driver Recall)",
    )
    st.plotly_chart(fig, use_container_width=True)

    delong_path = METRICS / "classification_delong.csv"
    if delong_path.exists():
        st.subheader("Paired DeLong Tests (BH-FDR Adjusted)")
        st.dataframe(pd.read_csv(delong_path), use_container_width=True)

    for fname in ("idh_forest.png", "idh_roc_calibration.png", "idh_dca.png"):
        p = FIGURES / fname
        if p.exists():
            st.image(str(p), caption=fname, use_container_width=True)

with tab_surv:
    st.subheader("Overall Survival Leaderboard (Right-Censored OS)")
    st.dataframe(surv_lb, use_container_width=True)
    vs_path = METRICS / "survival_vs_clinical.csv"
    if vs_path.exists():
        st.subheader("Paired Bootstrap ΔC-index vs Clinical Baseline")
        st.dataframe(pd.read_csv(vs_path), use_container_width=True)
    km_path = FIGURES / "survival_forest_km.png"
    if km_path.exists():
        st.image(str(km_path), caption="Survival Benchmark & External KM Stratification", use_container_width=True)

with tab_bio:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top Consensus IDH Biomarkers")
        p = BIOMARKERS / "idh_consensus_biomarkers.csv"
        if p.exists():
            df = pd.read_csv(p)
            only_drv = st.checkbox("Filter WHO 2021 drivers only", value=False)
            if only_drv:
                df = df[df["is_known_driver"]]
            st.dataframe(df.head(30), use_container_width=True)
    with col2:
        st.subheader("Pathway Enrichment (Hypergeometric + FDR)")
        p = BIOMARKERS / "idh_pathway_enrichment.csv"
        if p.exists():
            st.dataframe(pd.read_csv(p), use_container_width=True)
    bp = FIGURES / "consensus_biomarkers_batch.png"
    if bp.exists():
        st.image(str(bp), caption="Top Consensus Biomarkers & Batch Reduction", use_container_width=True)

with tab_stress:
    ab_path = METRICS / "missing_modality_ablation.csv"
    if ab_path.exists():
        ab = pd.read_csv(ab_path)
        st.subheader("Missing-Modality Ablation (External Cohort)")
        st.dataframe(ab, use_container_width=True)
        fig = px.bar(
            ab, x="dropped_modality", y="ext_roc_auc", color="model", barmode="group",
            title="External ROC-AUC When Dropping Each Modality at Inference Time",
        )
        st.plotly_chart(fig, use_container_width=True)
    sp = FIGURES / "stability_and_ablation.png"
    if sp.exists():
        st.image(str(sp), caption="Stability, Driver Recall & Ablation", use_container_width=True)

with tab_arch:
    arch_path = ROOT / "docs" / "architecture.md"
    if arch_path.exists():
        st.markdown(arch_path.read_text(encoding="utf-8"))
    summary_path = ROOT / "docs" / "digest" / "summary.txt"
    if summary_path.exists():
        st.subheader("GitIngest Summary")
        st.code(summary_path.read_text(encoding="utf-8"))
