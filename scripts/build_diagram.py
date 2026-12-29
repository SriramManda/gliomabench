"""GitDiagram-style validated Mermaid architecture generator & path checker.

Generates docs/architecture.md with interactive clickable node mappings pointing
to verified repository paths on disk (the same path-validation guarantee used by
GitDiagram) plus direct GitDiagram interactive and explainer-video links.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_SLUG = "SriramManda/gliomabench"
GITHUB_BLOB = f"https://github.com/{REPO_SLUG}/blob/main"

# (node_id, label, relative_path)
CLICK_TARGETS: list[tuple[str, str, str]] = [
    ("CFG", "YAML Configs", "configs/default.yaml"),
    ("REALCFG", "Real TCGA Config", "configs/real_tcga.yaml"),
    ("CLI", "CLI Entrypoint", "src/gliomabench/cli.py"),
    ("SYN", "Synthetic Cohort", "src/gliomabench/data/synthetic.py"),
    ("FETCH", "cBioPortal Fetcher", "src/gliomabench/data/fetch.py"),
    ("DRV", "WHO 2021 Drivers", "src/gliomabench/data/drivers.py"),
    ("COH", "Cohort Harmonizer", "src/gliomabench/data/cohort.py"),
    ("SPL", "Stratified CV Splits", "src/gliomabench/preprocessing/splits.py"),
    ("PREP", "Fold-Safe Preprocessor", "src/gliomabench/preprocessing/pipeline.py"),
    ("BAT", "EB Batch Adjuster", "src/gliomabench/preprocessing/batch.py"),
    ("CLS", "IDH Models (Tiers 0-4)", "src/gliomabench/models/classification.py"),
    ("SRV", "Cox Models (Tiers 0-4)", "src/gliomabench/models/survival.py"),
    ("BENCH", "Benchmark Orchestrator", "src/gliomabench/benchmark.py"),
    ("MET", "Metrics (AUC, C-index, IBS)", "src/gliomabench/evaluation/metrics.py"),
    ("STAT", "DeLong, Bootstrap, FDR, DCA", "src/gliomabench/evaluation/stat_tests.py"),
    ("STAB", "Jaccard & Kuncheva", "src/gliomabench/evaluation/stability.py"),
    ("BIO", "Pathway Enrichment", "src/gliomabench/evaluation/biology.py"),
    ("PLT", "Publication Figures", "src/gliomabench/reporting/plots.py"),
    ("REP", "TRIPOD+AI Report", "src/gliomabench/reporting/report.py"),
    ("APP", "Streamlit Dashboard", "app/dashboard.py"),
    ("ING", "GitIngest Builder", "scripts/build_digest.py"),
    ("DGM", "GitDiagram Validator", "scripts/build_diagram.py"),
    ("TST", "Leakage & Stats Tests", "tests/test_no_leakage.py"),
]


def build_markdown() -> str:
    clicks = "\n".join(
        f'    click {nid} "{GITHUB_BLOB}/{rel}" "{label}"'
        for nid, label, rel in CLICK_TARGETS
    )
    return f"""# Architecture & Codebase Map

Interactive views powered by **GitDiagram** and **GitIngest**:

- **GitDiagram (interactive map):** https://gitdiagram.com/{REPO_SLUG}
- **GitDiagram (1-min explainer):** https://gitdiagram.com/{REPO_SLUG}/video
- **GitIngest (LLM-ready digest):** https://gitingest.com/{REPO_SLUG}

## Validated System Architecture (Click-Verified Nodes)

```mermaid
flowchart TD
    subgraph IN["1. Configuration & Entrypoint"]
        CFG["YAML Configs\\n(configs/default.yaml)"]
        REALCFG["Real TCGA Config\\n(configs/real_tcga.yaml)"]
        CLI["CLI Entrypoint\\n(src/gliomabench/cli.py)"]
    end

    subgraph DATA["2. Multi-Omics Data Layer"]
        SYN["Synthetic Cohort\\n(TCGA + CGGA shift)"]
        FETCH["cBioPortal API\\n(TCGA-LGG/GBM)"]
        DRV["WHO 2021 Drivers\\n& Pathways"]
        COH["Cohort Harmonizer\\n(Unique Patient IDs)"]
    end

    subgraph PP["3. Zero-Leakage Preprocessing"]
        SPL["Stratified CV Splits\\n(subtype x event)"]
        PREP["Fold-Safe Preprocessor\\n(MAD + Impute + Scale)"]
        BAT["EB Batch Adjuster\\n(Train-only ComBat-style)"]
    end

    subgraph MOD["4. Tiered Model Ladder"]
        CLS["IDH Classification\\n(Clinical, Single, Fusion, DIABLO, MOFA+)"]
        SRV["Survival Models\\n(Ridge Cox, Late Stack, Factors, Block)"]
    end

    subgraph EVAL["5. Statistical Benchmark Engine"]
        BENCH["Benchmark Orchestrator\\n(benchmark.py)"]
        MET["Metrics\\n(AUC, Brier, C-index, IBS)"]
        STAT["Statistical Inference\\n(DeLong, Bootstrap CI, FDR, DCA)"]
        STAB["Stability & Recall\\n(Jaccard, Kuncheva)"]
        BIO["Pathway Enrichment\\n(Hypergeometric + FDR)"]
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

{clicks}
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
""" + "\n".join(
        f"| `{nid}` | {label} | `{rel}` | verified |" for nid, label, rel in CLICK_TARGETS
    ) + "\n"


def validate_paths(md_text: str) -> list[str]:
    """Verify every click URL path inside the Mermaid block exists on disk."""
    missing: list[str] = []
    prefix = f"{GITHUB_BLOB}/"
    for match in re.findall(rf'click\s+\w+\s+"({re.escape(prefix)}[^"]+)"', md_text):
        rel = match[len(prefix) :]
        if not (ROOT / rel).exists():
            missing.append(rel)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and validate GitDiagram Mermaid map.")
    parser.add_argument("--check", action="store_true", help="Only validate existing architecture.md")
    args = parser.parse_args()

    out_path = ROOT / "docs" / "architecture.md"
    if args.check:
        if not out_path.exists():
            print(f"ERROR: {out_path} does not exist.", file=sys.stderr)
            return 1
        missing = validate_paths(out_path.read_text(encoding="utf-8"))
        if missing:
            print(f"ERROR: Broken GitDiagram paths: {missing}", file=sys.stderr)
            return 1
        print(f"OK: All {len(CLICK_TARGETS)} GitDiagram click links verified.")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_markdown()
    missing = validate_paths(content)
    if missing:
        print(f"ERROR: Missing target files: {missing}", file=sys.stderr)
        return 1
    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote {out_path} ({len(CLICK_TARGETS)} verified clickable nodes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
