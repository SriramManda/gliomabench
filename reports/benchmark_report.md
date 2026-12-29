# gliomabench Statistical Benchmark Report

- **Data mode:** `synthetic` | **Seed:** `42` | **CV:** `5x1` stratified by `subtype` + event
- **Discovery cohort (`tcga_glioma`):** n=520 patients, IDH-mut=322 (61.9%), OS events=277 (censoring=46.7%)
- **External cohort (`cgga_validation`):** n=280 patients, IDH-mut=151 (53.9%), OS events=155 (censoring=44.6%)

## 1. Batch-Effect Diagnostics (Top-3 PC R²)

| Modality | Before EB Adjustment | After Train-Only EB Adjustment |
| --- | --- | --- |
| `rna` | 0.2150 | 0.0000 |
| `methylation` | 0.2059 | 0.0000 |
| `cnv` | 0.1201 | 0.0000 |
| `mutation` | 0.0026 | 0.0026 |

## 2. IDH Classification Leaderboard (OOF vs External Validation)

| model | tier | oof_roc_auc | oof_auc_ci_low | oof_auc_ci_high | oof_brier | ext_roc_auc | kuncheva_stability | driver_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| block_weighted_enet | 4 | 0.9949 | 0.9909 | 0.9982 | 0.0330 | 0.9956 | 0.7821 | 0.7333 |
| multiblock_splsda | 3 | 0.9939 | 0.9887 | 0.9980 | 0.0264 | 0.9949 | 0.4552 | 0.6333 |
| early_enet | 2 | 0.9925 | 0.9875 | 0.9966 | 0.0340 | 0.9946 | 0.7192 | 0.7667 |
| joint_factor | 3 | 0.9888 | 0.9799 | 0.9949 | 0.0468 | 0.9916 | 0.7653 | 0.7000 |
| late_stack | 2 | 0.9885 | 0.9823 | 0.9941 | 0.0424 | 0.9860 | 0.6899 | 0.8000 |
| early_histgb | 2 | 0.9728 | 0.9610 | 0.9831 | 0.0650 | 0.9841 | 0.8030 | 0.6667 |
| single_rna | 1 | 0.9279 | 0.9086 | 0.9492 | 0.1068 | 0.9232 | 0.4720 | 0.6000 |
| single_cnv | 1 | 0.8938 | 0.8683 | 0.9199 | 0.1284 | 0.9032 | 0.4971 | 0.4333 |
| clinical_logit | 0 | 0.8591 | 0.8253 | 0.8921 | 0.1427 | 0.8364 | 1.0000 | 0.0000 |
| single_mutation | 1 | 0.8549 | 0.8239 | 0.8869 | 0.1515 | 0.8773 | 0.5390 | 0.5333 |
| single_methylation | 1 | 0.7751 | 0.7303 | 0.8160 | 0.2045 | 0.7858 | 0.2918 | 0.4333 |

### Paired DeLong Tests vs `early_enet` (BH-FDR Adjusted)

| model_a | model_b | auc_a | auc_b | delta_auc | delong_z | p_value | fdr_q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| early_enet | single_methylation | 0.9925 | 0.7751 | 0.2174 | 10.7379 | 0.0000 | 0.0000 |
| early_enet | single_mutation | 0.9925 | 0.8549 | 0.1376 | 8.4127 | 0.0000 | 0.0000 |
| early_enet | clinical_logit | 0.9925 | 0.8591 | 0.1334 | 7.6075 | 0.0000 | 0.0000 |
| early_enet | single_cnv | 0.9925 | 0.8938 | 0.0987 | 7.3867 | 0.0000 | 0.0000 |
| early_enet | single_rna | 0.9925 | 0.9279 | 0.0646 | 6.2472 | 0.0000 | 0.0000 |
| early_enet | early_histgb | 0.9925 | 0.9728 | 0.0196 | 4.4098 | 0.0000 | 0.0000 |
| early_enet | block_weighted_enet | 0.9925 | 0.9949 | -0.0025 | -2.0496 | 0.0404 | 0.0577 |
| early_enet | late_stack | 0.9925 | 0.9885 | 0.0040 | 1.9168 | 0.0553 | 0.0691 |
| early_enet | joint_factor | 0.9925 | 0.9888 | 0.0037 | 1.4434 | 0.1489 | 0.1654 |
| early_enet | multiblock_splsda | 0.9925 | 0.9939 | -0.0015 | -0.9452 | 0.3445 | 0.3445 |

### Top 15 Consensus Biomarkers (IDH Classification)

| feature | modality | gene | is_known_driver | selection_freq | mean_norm_weight | mean_rank |
| --- | --- | --- | --- | --- | --- | --- |
| mutation__ATRX | mutation | ATRX | True | 0.7000 | 0.8605 | 6.6286 |
| mutation__IDH1 | mutation | IDH1 | True | 0.7000 | 0.8539 | 4.0857 |
| methylation__MGMT | methylation | MGMT | True | 0.7000 | 0.8347 | 5.1429 |
| cnv__CDKN2A | cnv | CDKN2A | True | 0.7000 | 0.8104 | 5.1429 |
| cnv__PTEN | cnv | PTEN | True | 0.7000 | 0.7755 | 6.3429 |
| rna__PDGFRA | rna | PDGFRA | True | 0.7000 | 0.7377 | 7.4000 |
| mutation__EGFR | mutation | EGFR | True | 0.6600 | 0.6376 | 12.0857 |
| rna__EGFR | rna | EGFR | True | 0.6400 | 0.5711 | 14.3143 |
| rna__MET | rna | MET | True | 0.6000 | 0.5975 | 13.2286 |
| rna__CHI3L1 | rna | CHI3L1 | True | 0.5800 | 0.5576 | 15.9429 |
| cnv__EGFR | cnv | EGFR | True | 0.5600 | 0.8406 | 4.7143 |
| rna__MDM2 | rna | MDM2 | True | 0.5600 | 0.5336 | 18.8857 |
| rna__VIM | rna | VIM | True | 0.5200 | 0.4808 | 23.8571 |
| rna__CDK4 | rna | CDK4 | True | 0.5000 | 0.4857 | 19.8000 |
| rna__MAP2 | rna | MAP2 | False | 0.4800 | 0.7392 | 12.6786 |

### Pathway Enrichment (Hypergeometric + BH-FDR)

| pathway | overlap_count | pathway_size | expected | p_value | genes | fdr_q |
| --- | --- | --- | --- | --- | --- | --- |
| IDH_Oncometabolite_CIMP | 6 | 8 | 0.3400 | 0.0000 | DNMT3A, IDH1, MGMT, SLC2A1, SOX2, TET2 | 0.0000 |
| Mesenchymal_Angiogenesis_Hypoxia | 4 | 8 | 0.3400 | 0.0002 | CHI3L1, NES, VEGFA, VIM | 0.0005 |
| RTK_RAS_PI3K_Signaling | 4 | 9 | 0.3800 | 0.0003 | EGFR, MET, PDGFRA, PTEN | 0.0005 |
| Oligodendroglioma_1p19q | 3 | 8 | 0.3400 | 0.0032 | CIC, FUBP1, MAP2 | 0.0039 |
| p53_Cell_Cycle_RB | 3 | 8 | 0.3400 | 0.0032 | CDK4, CDKN2A, MDM2 | 0.0039 |
| Chromatin_Telomere_Maintenance | 1 | 6 | 0.2600 | 0.2305 | ATRX | 0.2305 |

## 3. Overall Survival Leaderboard (Right-Censored OS)

| model | tier | oof_c_index | oof_c_ci_low | oof_c_ci_high | oof_ibs | ext_c_index | ext_logrank_p | kuncheva_stability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| late_cox_stack | 2 | 0.7355 | 0.7102 | 0.7616 | 0.1746 | 0.7038 | 0.0000 | 0.5223 |
| single_rna | 1 | 0.7253 | 0.6988 | 0.7570 | 0.1806 | 0.6953 | 0.0000 | 0.5307 |
| joint_factor_cox | 3 | 0.7185 | 0.6902 | 0.7478 | 0.1855 | 0.7028 | 0.0000 | 0.7821 |
| early_cox | 2 | 0.7118 | 0.6809 | 0.7428 | 0.1853 | 0.6814 | 0.0000 | 0.5516 |
| block_weighted_cox | 4 | 0.7117 | 0.6805 | 0.7443 | 0.1843 | 0.6773 | 0.0000 | 0.5474 |
| clinical_cox | 0 | 0.6762 | 0.6440 | 0.7076 | 0.2025 | 0.6591 | 0.0000 | 1.0000 |
| single_mutation | 1 | 0.6261 | 0.5853 | 0.6667 | 0.2192 | 0.6009 | 0.0000 | 0.5307 |
| single_methylation | 1 | 0.5976 | 0.5624 | 0.6370 | 0.2366 | 0.5819 | 0.0072 | 0.3756 |
| single_cnv | 1 | 0.5857 | 0.5485 | 0.6199 | 0.2270 | 0.5973 | 0.0000 | 0.4678 |

### Paired Bootstrap ΔC-index vs Clinical Baseline (BH-FDR Adjusted)

| model | vs_baseline | delta_c_index | ci_low | ci_high | p_value | fdr_q |
| --- | --- | --- | --- | --- | --- | --- |
| late_cox_stack | clinical_cox | 0.0592 | 0.0242 | 0.0981 | 0.0000 | 0.0000 |
| single_rna | clinical_cox | 0.0490 | 0.0140 | 0.0917 | 0.0000 | 0.0000 |
| joint_factor_cox | clinical_cox | 0.0423 | 0.0068 | 0.0738 | 0.0080 | 0.0128 |
| early_cox | clinical_cox | 0.0355 | 0.0005 | 0.0685 | 0.0480 | 0.0549 |
| block_weighted_cox | clinical_cox | 0.0354 | -0.0008 | 0.0677 | 0.0560 | 0.0560 |
| single_mutation | clinical_cox | -0.0502 | -0.0929 | -0.0051 | 0.0320 | 0.0427 |
| single_methylation | clinical_cox | -0.0786 | -0.1230 | -0.0363 | 0.0000 | 0.0000 |
| single_cnv | clinical_cox | -0.0905 | -0.1336 | -0.0493 | 0.0000 | 0.0000 |

### Top 15 Consensus Prognostic Biomarkers (Survival)

| feature | modality | gene | is_known_driver | selection_freq | mean_norm_weight | mean_rank |
| --- | --- | --- | --- | --- | --- | --- |
| rna__CHI3L1 | rna | CHI3L1 | True | 0.6250 | 0.8938 | 3.8800 |
| rna__PDGFRA | rna | PDGFRA | True | 0.6250 | 0.8685 | 4.2000 |
| rna__CDK4 | rna | CDK4 | True | 0.6250 | 0.8522 | 4.6800 |
| rna__EGFR | rna | EGFR | True | 0.6250 | 0.8394 | 4.8800 |
| rna__MDM2 | rna | MDM2 | True | 0.6250 | 0.7796 | 6.7600 |
| rna__VEGFA | rna | VEGFA | True | 0.6250 | 0.7081 | 9.7600 |
| rna__MET | rna | MET | True | 0.6000 | 0.6370 | 13.3600 |
| rna__NES | rna | NES | True | 0.5750 | 0.5810 | 16.8800 |
| mutation__CIC | mutation | CIC | True | 0.5250 | 0.7233 | 12.8400 |
| mutation__IDH1 | mutation | IDH1 | True | 0.5250 | 0.7112 | 14.8400 |
| rna__MAP2 | rna | MAP2 | False | 0.4750 | 0.7663 | 9.9500 |
| methylation__MGMT | methylation | MGMT | True | 0.4750 | 0.6821 | 27.5200 |
| mutation__EGFR | mutation | EGFR | True | 0.4000 | 0.5310 | 29.8800 |
| rna__NOISE_RNA_062 | rna | NOISE_RNA_062 | False | 0.3750 | 0.4586 | 66.1200 |
| mutation__PTEN | mutation | PTEN | True | 0.3250 | 0.4987 | 41.3600 |

## 4. Generated Figures

- `figures/idh_forest.png`
- `figures/idh_roc_calibration.png`
- `figures/idh_dca.png`
- `figures/stability_and_ablation.png`
- `figures/consensus_biomarkers_batch.png`
- `figures/survival_forest_km.png`

## 5. TRIPOD+AI (BMJ 2024) & REMARK Alignment Checklist

| Domain | Requirement | Status | Evidence in `gliomabench` |
| --- | --- | --- | --- |
| **Study design** | Clear target & clinical population | ✅ | IDH status + OS in glioma (`TCGA-LGG/GBM` -> `CGGA`) |
| **Data leakage** | Fold-isolated preprocessing & selection | ✅ | `MultiOmicsPreprocessor` + `tests/test_no_leakage.py` |
| **Baselines** | Compare vs clinical & single-omics | ✅ | Tier 0 (`clinical_*`) and Tier 1 (`single_*`) |
| **Calibration** | Beyond discrimination (Brier, slope, IBS) | ✅ | `evaluation/metrics.py` + `idh_roc_calibration.png` |
| **Inference** | Formal uncertainty & multiple testing | ✅ | DeLong test, paired bootstrap 95% CIs, BH-FDR |
| **External validity** | Zero-retuning independent cohort | ✅ | Refit discovery once, evaluate directly on external |
| **Clinical utility** | Net benefit across thresholds | ✅ | Decision Curve Analysis (`idh_dca.png`) |
| **Biomarker rigor** | Stability & biological plausibility | ✅ | Jaccard/Kuncheva + WHO driver recall + pathways |
| **Reproducibility** | Config, seed, Docker, CI, tests | ✅ | `configs/*.yaml`, `Dockerfile`, `.github/workflows/ci.yml` |
