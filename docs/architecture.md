# Architecture & Codebase Map

Interactive views powered by **GitDiagram** and **GitIngest**:

- **GitDiagram (interactive map):** https://gitdiagram.com/SriramManda/gliomabench
- **GitDiagram (1-min explainer):** https://gitdiagram.com/SriramManda/gliomabench/video
- **GitIngest (LLM-ready digest):** https://gitingest.com/SriramManda/gliomabench

## Validated System Architecture (Click-Verified Nodes)

```mermaid
flowchart TD
    subgraph IN["1. Configuration & Entrypoint"]
        CFG["YAML Configs\n(configs/default.yaml)"]
        REALCFG["Real TCGA Config\n(configs/real_tcga.yaml)"]
        CLI["CLI Entrypoint\n(src/gliomabench/cli.py)"]
    end

    subgraph DATA["2. Multi-Omics Data Layer"]
        SYN["Synthetic Cohort\n(TCGA + CGGA shift)"]
        FETCH["cBioPortal API\n(TCGA-LGG/GBM)"]
        DRV["WHO 2021 Drivers\n& Pathways"]
        COH["Cohort Harmonizer\n(Unique Patient IDs)"]
    end

    subgraph PP["3. Zero-Leakage Preprocessing"]
        SPL["Stratified CV Splits\n(subtype x event)"]
        PREP["Fold-Safe Preprocessor\n(MAD + Impute + Scale)"]
        BAT["EB Batch Adjuster\n(Train-only ComBat-style)"]
    end

    subgraph MOD["4. Tiered Model Ladder"]
        CLS["IDH Classification\n(Clinical, Single, Fusion, DIABLO, MOFA+)"]
        SRV["Survival Models\n(Ridge Cox, Late Stack, Factors, Block)"]
    end

    subgraph EVAL["5. Statistical Benchmark Engine"]
        BENCH["Benchmark Orchestrator\n(benchmark.py)"]
        MET["Metrics\n(AUC, Brier, C-index, IBS)"]
        STAT["Statistical Inference\n(DeLong, Bootstrap CI, FDR, DCA)"]
        STAB["Stability & Recall\n(Jaccard, Kuncheva)"]
        BIO["Pathway Enrichment\n(Hypergeometric + FDR)"]
    end

    subgraph OUT["6. Reporting, App & Code Intelligence"]
        PLT["Publication Figures"]
        REP["TRIPOD+AI Report"]
        APP["Streamlit Dashboard"]
        ING["GitIngest Digest"]
        DGM["GitDiagram Check"]
        TST["Automated Pytest Suite"]
    end

    CFG --> CLI
    REALCFG --> CLI
    CLI --> BENCH
    SYN --> COH
    FETCH --> COH
    DRV --> SYN
    DRV --> BIO
    DRV --> STAB
    COH --> SPL
    SPL --> PREP
    PREP --> BAT
    BAT --> BENCH
    BENCH --> CLS
    BENCH --> SRV
    CLS --> MET
    SRV --> MET
    CLS --> STAT
    SRV --> STAT
    CLS --> STAB
    SRV --> STAB
    STAB --> BIO
    MET --> PLT
    STAT --> REP
    BIO --> REP
    PLT --> APP
    REP --> APP
    TST -. guards .-> PREP
    ING -. indexes .-> BENCH
    DGM -. validates .-> CLI

    click CFG "https://github.com/SriramManda/gliomabench/blob/main/configs/default.yaml" "YAML Configs"
    click REALCFG "https://github.com/SriramManda/gliomabench/blob/main/configs/real_tcga.yaml" "Real TCGA Config"
    click CLI "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/cli.py" "CLI Entrypoint"
    click SYN "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/data/synthetic.py" "Synthetic Cohort"
    click FETCH "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/data/fetch.py" "cBioPortal Fetcher"
    click DRV "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/data/drivers.py" "WHO 2021 Drivers"
    click COH "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/data/cohort.py" "Cohort Harmonizer"
    click SPL "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/preprocessing/splits.py" "Stratified CV Splits"
    click PREP "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/preprocessing/pipeline.py" "Fold-Safe Preprocessor"
    click BAT "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/preprocessing/batch.py" "EB Batch Adjuster"
    click CLS "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/models/classification.py" "IDH Models (Tiers 0-4)"
    click SRV "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/models/survival.py" "Cox Models (Tiers 0-4)"
    click BENCH "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/benchmark.py" "Benchmark Orchestrator"
    click MET "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/evaluation/metrics.py" "Metrics (AUC, C-index, IBS)"
    click STAT "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/evaluation/stat_tests.py" "DeLong, Bootstrap, FDR, DCA"
    click STAB "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/evaluation/stability.py" "Jaccard & Kuncheva"
    click BIO "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/evaluation/biology.py" "Pathway Enrichment"
    click PLT "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/reporting/plots.py" "Publication Figures"
    click REP "https://github.com/SriramManda/gliomabench/blob/main/src/gliomabench/reporting/report.py" "TRIPOD+AI Report"
    click APP "https://github.com/SriramManda/gliomabench/blob/main/app/dashboard.py" "Streamlit Dashboard"
    click ING "https://github.com/SriramManda/gliomabench/blob/main/scripts/build_digest.py" "GitIngest Builder"
    click DGM "https://github.com/SriramManda/gliomabench/blob/main/scripts/build_diagram.py" "GitDiagram Validator"
    click TST "https://github.com/SriramManda/gliomabench/blob/main/tests/test_no_leakage.py" "Leakage & Stats Tests"
```

## Zero-Leakage Cross-Validation Flow

```mermaid
sequenceDiagram
    participant C as GliomaCohort
    participant S as StratifiedKFold
    participant P as MultiOmicsPreprocessor
    participant M as Model Tiers 0 to 4
    participant E as DeLong / Bootstrap / Stability

    C->>S: Unique patients (subtype x event)
    loop Each Fold (k = 1..5)
        S->>P: Train IDs ONLY (fit filter, impute, scale, EB batch)
        P->>M: Transform Train & Locked Val separately
        M-->>E: Out-of-fold probabilities / Cox risk + top-k biomarkers
    end
    C->>P: Refit once on full Discovery cohort
    P->>M: Transform shifted External cohort (zero retuning)
    M-->>E: External ROC-AUC, C-index, KM log-rank, Ablation
```

## Verified Node Inventory

| Node ID | Component | Repository Path | Status |
| --- | --- | --- | --- |
| `CFG` | YAML Configs | `configs/default.yaml` | verified |
| `REALCFG` | Real TCGA Config | `configs/real_tcga.yaml` | verified |
| `CLI` | CLI Entrypoint | `src/gliomabench/cli.py` | verified |
| `SYN` | Synthetic Cohort | `src/gliomabench/data/synthetic.py` | verified |
| `FETCH` | cBioPortal Fetcher | `src/gliomabench/data/fetch.py` | verified |
| `DRV` | WHO 2021 Drivers | `src/gliomabench/data/drivers.py` | verified |
| `COH` | Cohort Harmonizer | `src/gliomabench/data/cohort.py` | verified |
| `SPL` | Stratified CV Splits | `src/gliomabench/preprocessing/splits.py` | verified |
| `PREP` | Fold-Safe Preprocessor | `src/gliomabench/preprocessing/pipeline.py` | verified |
| `BAT` | EB Batch Adjuster | `src/gliomabench/preprocessing/batch.py` | verified |
| `CLS` | IDH Models (Tiers 0-4) | `src/gliomabench/models/classification.py` | verified |
| `SRV` | Cox Models (Tiers 0-4) | `src/gliomabench/models/survival.py` | verified |
| `BENCH` | Benchmark Orchestrator | `src/gliomabench/benchmark.py` | verified |
| `MET` | Metrics (AUC, C-index, IBS) | `src/gliomabench/evaluation/metrics.py` | verified |
| `STAT` | DeLong, Bootstrap, FDR, DCA | `src/gliomabench/evaluation/stat_tests.py` | verified |
| `STAB` | Jaccard & Kuncheva | `src/gliomabench/evaluation/stability.py` | verified |
| `BIO` | Pathway Enrichment | `src/gliomabench/evaluation/biology.py` | verified |
| `PLT` | Publication Figures | `src/gliomabench/reporting/plots.py` | verified |
| `REP` | TRIPOD+AI Report | `src/gliomabench/reporting/report.py` | verified |
| `APP` | Streamlit Dashboard | `app/dashboard.py` | verified |
| `ING` | GitIngest Builder | `scripts/build_digest.py` | verified |
| `DGM` | GitDiagram Validator | `scripts/build_diagram.py` | verified |
| `TST` | Leakage & Stats Tests | `tests/test_no_leakage.py` | verified |
