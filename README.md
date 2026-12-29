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

> **Transparency Note — Synthetic Benchmark Demo:** The tables below are produced from the biologically grounded synthetic glioma simulator (`tcga_glioma` → platform-shifted `cgga_validation`) with injected batch shifts, missingness, and right-censored survival so the entire benchmark is reproducible offline and in CI. **Do not cite these synthetic numbers as real clinical cohort accuracy.** Run `gliomabench fetch --config configs/real_tcga.yaml && gliomabench run --config configs/real_tcga.yaml` to benchmark live public `TCGA-LGG/GBM` data (cBioPortal REST API).

### 1. IDH Mutation Status Classification

| Model | Tier | OOF ROC-AUC (95% CI) | OOF Brier | Cal Slope | External AUC | Kuncheva | Driver Recall |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `block_weighted_enet` | 4 | **0.9934** (0.9875–0.9979) | 0.0292 | 1.4462 | 0.9932 | **0.7821** | 0.7000 |
| `combined_enet` | 4 | **0.9934** (0.9882–0.9975) | **0.0276** | 1.2593 | 0.9936 | 0.7444 | **0.8000** |
| `multiblock_splsda` | 3 | 0.9933 (0.9885–0.9975) | 0.0299 | 0.8496 | **0.9946** | 0.4594 | 0.6333 |
| `early_enet` | 2 | 0.9910 (0.9842–0.9957) | 0.0329 | **0.9448** | 0.9942 | 0.6815 | 0.7333 |
| `late_stack` | 2 | 0.9898 (0.9842–0.9950) | 0.0486 | 2.3268 | 0.9858 | 0.6815 | 0.7667 |
| `joint_factor` | 3 | 0.9889 (0.9805–0.9957) | 0.0364 | 1.3594 | 0.9908 | **0.7821** | 0.7333 |
| `early_histgb` | 2 | 0.9728 (0.9613–0.9830) | 0.0650 | 1.2588 | 0.9841 | 0.7737 | 0.7667 |
| `single_rna` | 1 | 0.9309 (0.9109–0.9497) | 0.1022 | 0.9390 | 0.9276 | 0.4678 | 0.6000 |
| `single_cnv` | 1 | 0.9082 (0.8798–0.9333) | 0.1223 | 1.6154 | 0.9349 | 0.5181 | 0.3667 |
| `single_mutation` | 1 | 0.8793 (0.8491–0.9077) | 0.1397 | 1.4445 | 0.8967 | 0.5810 | 0.5667 |
| `clinical_logit` | 0 | 0.8589 (0.8256–0.8944) | 0.1428 | 0.9677 | 0.8365 | — | — |
| `single_methylation` | 1 | 0.8324 (0.7975–0.8632) | 0.1582 | 1.0194 | 0.8540 | 0.4552 | 0.5333 |

Paired **DeLong tests (BH-FDR adjusted)** show multi-omics (`combined_enet` / `block_weighted_enet` / `multiblock_splsda`) significantly outperforms **both** standard-of-care `clinical_logit` (`ΔAUC = +0.1345`, `FDR q < 0.0001`) **and** best single omic `single_rna` (`ΔAUC = +0.0624`, `FDR q < 0.0001`).

### 2. Overall Survival Prediction (Right-Censored OS)

| Model | Tier | OOF C-index (95% CI) | OOF IBS | External C-index | ΔC vs Clinical (FDR q) | Kuncheva |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `combined_cox` | 4 | **0.7432** (0.7106–0.7697) | **0.1698** | **0.7095** | **+0.0669** (`<0.0001`) | 0.5013 |
| `late_cox_stack` | 2 | 0.7355 (0.7040–0.7616) | 0.1746 | 0.7038 | +0.0592 (`<0.0001`) | 0.5223 |
| `single_rna` | 1 | 0.7253 (0.6973–0.7566) | 0.1806 | 0.6953 | +0.0490 (`0.0120`) | 0.5307 |
| `joint_factor_cox` | 3 | 0.7185 (0.6815–0.7500) | 0.1855 | 0.7028 | +0.0423 (`0.0120`) | **0.7821** |
| `early_cox` | 2 | 0.7118 (0.6775–0.7433) | 0.1853 | 0.6814 | +0.0355 (`0.0450`) | 0.5516 |
| `block_weighted_cox` | 4 | 0.7117 (0.6760–0.7436) | 0.1843 | 0.6773 | +0.0354 (`0.0480`) | 0.5474 |
| `clinical_cox` | 0 | 0.6762 (0.6435–0.7088) | 0.2025 | 0.6591 | baseline | — |
| `single_mutation` | 1 | 0.6261 (0.5868–0.6653) | 0.2192 | 0.6009 | −0.0502 (`0.0450`) | 0.5307 |
| `single_methylation` | 1 | 0.5976 (0.5650–0.6378) | 0.2366 | 0.5819 | −0.0786 (`<0.0001`) | 0.3756 |
| `single_cnv` | 1 | 0.5857 (0.5507–0.6216) | 0.2270 | 0.5973 | −0.0905 (`<0.0001`) | 0.4678 |

### 3. Batch-Effect Removal & Biological Preservation

| Modality | Batch R² (Before → After EB) | Subtype R² (Before → After EB) |
| --- | :---: | :---: |
| `rna` | `0.2150` → `0.0000` | `0.1868` → `0.1821` |
| `methylation` | `0.2059` → `0.0000` | `0.1113` → `0.1111` |
| `cnv` | `0.1201` → `0.0000` | `0.0999` → `0.1056` |
| `mutation` | `0.0026` → `0.0026` | `0.1827` → `0.1827` |

### 4. Biological Recovery (Consensus Biomarkers & Pathways)

**15/15** top consensus IDH biomarkers are canonical **WHO 2021 glioma drivers**:
`cnv__CDKN2A`, `cnv__PTEN`, `methylation__MGMT`, `mutation__ATRX`, `mutation__IDH1`, `rna__PDGFRA`, `mutation__EGFR`, `cnv__EGFR`, `rna__MET`, `cnv__CDK4`, `rna__EGFR`, `rna__MDM2`, `rna__FUBP1`, `rna__CHI3L1`, `mutation__CIC`.

Enriched glioma pathways (hypergeometric test, BH-FDR adjusted):
- `IDH_Oncometabolite_CIMP`: 4/8 genes (`FDR q = 0.0002`)
- `p53_Cell_Cycle_RB`: 4/8 genes (`FDR q = 0.0002`)
- `Mesenchymal_Angiogenesis_Hypoxia`: 4/8 genes (`FDR q = 0.0002`)
- `RTK_RAS_PI3K_Signaling`: 4/9 genes (`FDR q = 0.0003`)
- `Oligodendroglioma_1p19q`: 3/8 genes (`FDR q = 0.0034`)

### 5. Verified Live Real-Cohort Run (`TCGA-LGG` via cBioPortal API)

Running `gliomabench fetch --config configs/real_tcga.yaml && gliomabench run --config configs/real_tcga.yaml` downloads **`n=281` real aligned 4-omic `TCGA-LGG` patients** (`rna`: 30, `methylation`: 27, `cnv`: 30 via `lgg_tcga_cna` diploid-filled, `mutation`: 28 via `lgg_tcga_sequenced` with **`IDH1`/`IDH2` removed** to prevent circular leakage; 75/25 disjoint stratified holdout):

| Task | Top Model | OOF Score | OOF Calibration / IBS | Holdout Score |
| --- | --- | :---: | :---: | :---: |
| **IDH Status** | `multiblock_splsda` (DIABLO-style) | **0.9751** AUC | Brier `0.0458` · Slope **`1.0128`** | 0.9705 AUC |
| **IDH Status** | `block_weighted_enet` | 0.9612 AUC | Brier `0.0558` · Slope `0.8083` | **0.9898** AUC |
| **Overall Survival** | `combined_cox` (Clinical + Omics) | **0.8422** C-index | IBS **`0.1071`** | 0.7932 C-index |
| **Overall Survival** | `early_cox` | 0.8107 C-index | IBS `0.1285` | **0.8060** C-index |
| **Overall Survival** | `clinical_cox` (baseline) | 0.7975 C-index | IBS `0.1158` | 0.6972 C-index |

*(Numerical verification: analytical Breslow Cox gradient max error `8.79e-08`, exact `harrell_c_index` vs `lifelines` tie difference `0.00e+00`, paired DeLong symmetry `0.00e+00`.)*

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
