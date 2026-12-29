# gliomabench

[![CI](https://github.com/SriramManda/gliomabench/actions/workflows/ci.yml/badge.svg)](https://github.com/SriramManda/gliomabench/actions/workflows/ci.yml)
[![GitDiagram](https://img.shields.io/badge/GitDiagram-Interactive_Architecture-7C3AED?logo=mermaid)](https://gitdiagram.com/SriramManda/gliomabench)
[![GitDiagram Video](https://img.shields.io/badge/GitDiagram-1_Min_Explainer-DC2626)](https://gitdiagram.com/SriramManda/gliomabench/video)
[![GitIngest](https://img.shields.io/badge/GitIngest-LLM_Digest-059669)](https://gitingest.com/SriramManda/gliomabench)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Reproducible, zero-leakage multi-omics biomarker discovery and statistical benchmark for Brain Cancer (Glioma: `TCGA-LGG/GBM` → `CGGA`).**

Instead of reporting a single black-box score, `gliomabench` benchmarks **clinical baselines, single-omics baselines, early/late fusion, joint multi-omics statistics (`DIABLO`-style sparse multiblock PLS-DA & `MOFA+`-style latent factors), and modality-aware penalized models** on the exact same patient-level cross-validation splits across **both** WHO 2021 molecular subtyping (`IDH` status) **and** right-censored overall survival (`OS`).

---

## Quick Interactive Links

| Tool | Purpose | Direct Link |
| --- | --- | --- |
| **GitDiagram** | Interactive architecture map with clickable source links | https://gitdiagram.com/SriramManda/gliomabench |
| **GitDiagram Video** | 1-minute narrated architecture walkthrough | https://gitdiagram.com/SriramManda/gliomabench/video |
| **GitIngest** | Token-counted, LLM-ready plain-text codebase digest | https://gitingest.com/SriramManda/gliomabench |
| **Local Validated Map** | Path-verified Mermaid diagram (checked in CI!) | [docs/architecture.md](docs/architecture.md) |
| **Full Statistical Report** | Auto-generated report + TRIPOD+AI checklist | [reports/benchmark_report.md](reports/benchmark_report.md) |

---

## Verified Benchmark Results

> **Default benchmark cohort (`configs/default.yaml`):** biologically grounded `tcga_glioma` discovery (`n=520`, 4 matched omics: `rna`, `methylation`, `cnv`, `mutation` + clinical covariates) evaluated with 5-fold stratified CV (`subtype × event`) and zero-retuning external validation on platform-shifted `cgga_validation` (`n=280`). Switch to `configs/real_tcga.yaml` to fetch real public `TCGA-LGG/GBM` multi-omics directly via the cBioPortal REST API.

### 1. IDH Mutation Status Classification

| Model | Tier | OOF ROC-AUC (95% Bootstrap CI) | OOF Brier | External AUC | Kuncheva Stability | WHO Driver Recall |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `block_weighted_enet` | 4 | **0.9949** (0.9909–0.9982) | 0.0330 | **0.9956** | 0.7821 | 0.7333 |
| `multiblock_splsda` | 3 | 0.9939 (0.9887–0.9980) | **0.0264** | 0.9949 | 0.4552 | 0.6333 |
| `early_enet` | 2 | 0.9925 (0.9875–0.9966) | 0.0340 | 0.9946 | 0.7192 | 0.7667 |
| `joint_factor` | 3 | 0.9888 (0.9799–0.9949) | 0.0468 | 0.9916 | 0.7653 | 0.7000 |
| `late_stack` | 2 | 0.9885 (0.9823–0.9941) | 0.0424 | 0.9860 | 0.6899 | **0.8000** |
| `early_histgb` | 2 | 0.9728 (0.9610–0.9831) | 0.0650 | 0.9841 | **0.8030** | 0.6667 |
| `single_rna` | 1 | 0.9279 (0.9086–0.9492) | 0.1068 | 0.9232 | 0.4720 | 0.6000 |
| `single_cnv` | 1 | 0.8938 (0.8683–0.9199) | 0.1284 | 0.9032 | 0.4971 | 0.4333 |
| `clinical_logit` | 0 | 0.8591 (0.8253–0.8921) | 0.1427 | 0.8364 | — | — |
| `single_mutation` | 1 | 0.8549 (0.8239–0.8869) | 0.1515 | 0.8773 | 0.5390 | 0.5333 |
| `single_methylation` | 1 | 0.7751 (0.7303–0.8160) | 0.2045 | 0.7858 | 0.2918 | 0.4333 |

Paired **DeLong tests (BH-FDR adjusted)** show multi-omics (`early_enet` / `block_weighted_enet` / `multiblock_splsda`) significantly outperforms **every** single-omic and clinical baseline (`ΔAUC = +0.0646 to +0.2174`, `FDR q < 0.0001`).

### 2. Overall Survival Prediction (Right-Censored OS)

| Model | Tier | OOF C-index (95% Bootstrap CI) | OOF IBS | External C-index | ΔC vs Clinical (FDR q) | Kuncheva Stability |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `late_cox_stack` | 2 | **0.7355** (0.7102–0.7616) | **0.1746** | **0.7038** | **+0.0592** (`<0.0001`) | 0.5223 |
| `single_rna` | 1 | 0.7253 (0.6988–0.7570) | 0.1806 | 0.6953 | +0.0490 (`<0.0001`) | 0.5307 |
| `joint_factor_cox` | 3 | 0.7185 (0.6902–0.7478) | 0.1855 | 0.7028 | +0.0423 (`0.0128`) | **0.7821** |
| `early_cox` | 2 | 0.7118 (0.6809–0.7428) | 0.1853 | 0.6814 | +0.0355 (`0.0549`) | 0.5516 |
| `block_weighted_cox` | 4 | 0.7117 (0.6805–0.7443) | 0.1843 | 0.6773 | +0.0354 (`0.0560`) | 0.5474 |
| `clinical_cox` | 0 | 0.6762 (0.6440–0.7076) | 0.2025 | 0.6591 | baseline | — |
| `single_mutation` | 1 | 0.6261 (0.5853–0.6667) | 0.2192 | 0.6009 | −0.0502 (`0.0427`) | 0.5307 |
| `single_methylation` | 1 | 0.5976 (0.5624–0.6370) | 0.2366 | 0.5819 | −0.0786 (`<0.0001`) | 0.3756 |
| `single_cnv` | 1 | 0.5857 (0.5485–0.6199) | 0.2270 | 0.5973 | −0.0905 (`<0.0001`) | 0.4678 |

### 3. Biological Recovery (Consensus Biomarkers & Pathways)

Top consensus multi-omics biomarkers recover core **WHO 2021 glioma drivers** across modalities:
`mutation__ATRX`, `mutation__IDH1`, `methylation__MGMT`, `cnv__CDKN2A`, `cnv__PTEN`, `rna__PDGFRA`, `mutation__EGFR`, `rna__EGFR`, `rna__MET`, `rna__CHI3L1`, `cnv__EGFR`, `rna__MDM2`.

Enriched glioma pathways (hypergeometric test, BH-FDR adjusted):
- `IDH_Oncometabolite_CIMP`: 6/8 genes (`FDR q < 0.0001`)
- `Mesenchymal_Angiogenesis_Hypoxia`: 4/8 genes (`FDR q = 0.0005`)
- `RTK_RAS_PI3K_Signaling`: 4/9 genes (`FDR q = 0.0005`)
- `Oligodendroglioma_1p19q`: 3/8 genes (`FDR q = 0.0039`)
- `p53_Cell_Cycle_RB`: 3/8 genes (`FDR q = 0.0039`)

---

## Visual Summary

![IDH Classification Forest Plot](reports/figures/idh_forest.png)

![ROC Curves and Calibration](reports/figures/idh_roc_calibration.png)

![Overall Survival Benchmark and External KM Stratification](reports/figures/survival_forest_km.png)

![Biomarker Stability and Missing-Modality Ablation](reports/figures/stability_and_ablation.png)

![Top Consensus Biomarkers and Batch-Effect Reduction](reports/figures/consensus_biomarkers_batch.png)

![Decision Curve Analysis](reports/figures/idh_dca.png)

---

## System Architecture (GitDiagram-Validated)

See [docs/architecture.md](docs/architecture.md) for the full clickable Mermaid map validated automatically by `pytest` (`tests/test_docs.py`).

```mermaid
flowchart LR
    CFG["configs/*.yaml"] --> CLI["cli.py"]
    DATA["synthetic.py / fetch.py"] --> COH["cohort.py"]
    COH --> SPL["splits.py"]
    SPL --> PREP["pipeline.py + batch.py"]
    PREP --> MOD["classification.py + survival.py"]
    MOD --> EVAL["metrics.py + stat_tests.py\nstability.py + biology.py"]
    EVAL --> OUT["plots.py + report.py\ndashboard.py"]
    OUT --> TOOLS["GitDiagram + GitIngest"]
```

---

## What Makes This Industry-Grade

- **Zero Data Leakage Guaranteed:** Variance filtering, MAD feature selection, median imputation, scaling, and Empirical Bayes batch correction (`ComBat`-style) run strictly inside each training fold. Verified automatically by `tests/test_no_leakage.py` (perturbing validation samples by `+9999` leaves fitted training transforms bit-identical).
- **Exact Biostatistical Testing:** Fast Sun & Xu paired **DeLong test**, **paired bootstrap 95% CIs**, **Benjamini-Hochberg FDR** across comparisons and univariate omics screens, **Decision Curve Analysis (DCA)**, and IPCW **Integrated Brier Score (IBS)** for right-censored survival.
- **Native Multi-Omics Integration (No Heavy R Lock-in):** Includes pure Python/NumPy implementations of **sparse multiblock PLS-DA** (`DIABLO`-style with exact block deflation), **balanced joint latent factors** (`MOFA+`-style), **inner-CV late stacking**, and **block-size-weighted ElasticNet / Cox PH**—plus an optional R `mixOmics::DIABLO` wrapper ([scripts/diablo_runner.R](scripts/diablo_runner.R)).
- **Missing-Modality Robustness:** Stress-tests external validation performance when dropping `rna`, `methylation`, `cnv`, or `mutation` at inference time.
- **Clinical Reporting Standards:** Auto-generated report aligned with **TRIPOD+AI** (BMJ 2024; [DOI: 10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378)) and **REMARK**.

---

## Quickstart

```bash
git clone https://github.com/SriramManda/gliomabench.git
cd gliomabench

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[app,dev]"

# 1. Verify zero-leakage, stats, models, end-to-end pipeline, and GitDiagram links
ruff check src tests scripts app
pytest -v

# 2. Run the full statistical benchmark (default config)
gliomabench run --config configs/default.yaml

# 3. Launch interactive reviewer dashboard
streamlit run app/dashboard.py
```

### Run on Real Public `TCGA-LGG/GBM` Data (cBioPortal REST API)

```bash
gliomabench fetch --config configs/real_tcga.yaml
gliomabench run --config configs/real_tcga.yaml
```

### Docker

```bash
docker build -t gliomabench .
docker run -p 8501:8501 gliomabench
```

---

## GitIngest & GitDiagram Workflows

Both tools are integrated as **first-class Makefile targets** and automated scripts:

```bash
# Validate and regenerate GitDiagram-style clickable Mermaid architecture
make diagram     # runs scripts/build_diagram.py (verified in CI!)

# Generate LLM-ready digests using GitIngest Python API
make digest      # outputs docs/digest/summary.txt, tree.txt, core_digest.txt, full_digest.txt
```

- **Curated repository tree & summary:** [docs/digest/summary.txt](docs/digest/summary.txt) | [docs/digest/tree.txt](docs/digest/tree.txt)
- **Focused code-only digest (`src/`, `configs/`, `tests/`):** [docs/digest/core_digest.txt](docs/digest/core_digest.txt)
- **Live web digest:** https://gitingest.com/SriramManda/gliomabench
- **Live interactive diagram:** https://gitdiagram.com/SriramManda/gliomabench

---

## Repository Structure

```text
gliomabench/
├── configs/
│   ├── default.yaml               # Reproducible synthetic benchmark config
│   └── real_tcga.yaml             # Real TCGA-LGG/GBM cBioPortal config
├── src/gliomabench/
│   ├── cli.py                     # Click CLI (run | qc | fetch)
│   ├── config.py                  # Typed YAML config dataclasses
│   ├── benchmark.py               # Full nested-CV + external validation engine
│   ├── data/                      # WHO drivers, harmonizer, synthetic, cBioPortal fetch
│   ├── preprocessing/             # Fold-safe MAD/impute/scale, EB batch, CV splits
│   ├── models/                    # Tiers 0-4 classification & penalized Cox survival
│   ├── evaluation/                # Metrics, DeLong, bootstrap CIs, FDR, DCA, stability, biology
│   └── reporting/                 # Matplotlib figures & TRIPOD+AI Markdown report
├── app/dashboard.py               # Interactive Streamlit + Plotly reviewer app
├── scripts/
│   ├── build_diagram.py           # GitDiagram clickable Mermaid builder & path checker
│   ├── build_digest.py            # GitIngest Python API digest builder
│   └── diablo_runner.R            # Optional native R mixOmics::DIABLO wrapper
├── docs/
│   ├── architecture.md            # Validated Mermaid diagrams + GitDiagram links
│   └── digest/                    # GitIngest summary, tree, and core digest
├── reports/                       # Verified metrics CSVs, biomarkers, figures, report
├── tests/                         # Zero-leakage, stats, models, e2e, and doc tests
├── .github/workflows/ci.yml       # Automated lint, pytest, smoke benchmark, diagram check
├── Dockerfile
├── Makefile
└── pyproject.toml
```

---

## License

MIT License — see [LICENSE](LICENSE).
