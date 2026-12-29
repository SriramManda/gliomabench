# gliomabench Statistical Benchmark Report

> **NOTE — Synthetic Benchmark Demo:** Results below were generated from the biologically grounded synthetic glioma simulator (`tcga_glioma` -> `cgga_validation`) with injected batch shifts, missingness, and platform shift. Run `gliomabench fetch --config configs/real_tcga.yaml` for real public TCGA-LGG/GBM data.

- **Data mode:** `synthetic` | **Seed:** `42` | **CV:** `5x1` stratified by `subtype` + event
- **Discovery cohort (`tcga_glioma`):** n=520 patients, IDH-mut=322 (61.9%), OS events=277 (censoring=46.7%)
- **External cohort (`cgga_validation`):** n=280 patients, IDH-mut=151 (53.9%), OS events=155 (censoring=44.6%)

## 1. Batch-Effect & Biology Preservation Diagnostics (Top-3 PC R²)

_In-sample residual batch R² measures technical variance removed; subtype R² checks that biological signal is preserved._

| Modality | Batch R² (Before) | Batch R² (After EB) | Subtype R² (Before) | Subtype R² (After EB) |
| --- | --- | --- | --- | --- |
| `rna` | 0.2150 | 0.0000 | 0.1868 | 0.1821 |
| `methylation` | 0.2059 | 0.0000 | 0.1113 | 0.1111 |
| `cnv` | 0.1201 | 0.0000 | 0.0999 | 0.1056 |
| `mutation` | 0.0026 | 0.0026 | 0.1827 | 0.1827 |

## 2. IDH Classification Leaderboard (OOF vs External Validation)

| model | tier | oof_roc_auc | oof_auc_ci_low | oof_auc_ci_high | oof_brier | oof_cal_slope | ext_roc_auc | kuncheva_stability | driver_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| block_weighted_enet | 4 | 0.9934 | 0.9875 | 0.9979 | 0.0292 | 1.4462 | 0.9932 | 0.7821 | 0.7000 |
| combined_enet | 4 | 0.9934 | 0.9882 | 0.9975 | 0.0276 | 1.2593 | 0.9936 | 0.7444 | 0.8000 |
| multiblock_splsda | 3 | 0.9933 | 0.9885 | 0.9975 | 0.0299 | 0.8496 | 0.9946 | 0.4594 | 0.6333 |
| early_enet | 2 | 0.9910 | 0.9842 | 0.9957 | 0.0329 | 0.9448 | 0.9942 | 0.6815 | 0.7333 |
| late_stack | 2 | 0.9898 | 0.9842 | 0.9951 | 0.0481 | 2.3114 | 0.9858 | 0.6899 | 0.7667 |
| joint_factor | 3 | 0.9889 | 0.9805 | 0.9957 | 0.0364 | 1.3594 | 0.9908 | 0.7821 | 0.7333 |
| early_histgb | 2 | 0.9728 | 0.9613 | 0.9830 | 0.0650 | 1.2588 | 0.9841 | 0.4804 | 0.7333 |
| single_rna | 1 | 0.9309 | 0.9109 | 0.9497 | 0.1022 | 0.9390 | 0.9276 | 0.4678 | 0.6000 |
| single_cnv | 1 | 0.9082 | 0.8798 | 0.9333 | 0.1223 | 1.6154 | 0.9349 | 0.5181 | 0.3667 |
| single_mutation | 1 | 0.8793 | 0.8491 | 0.9077 | 0.1397 | 1.4445 | 0.8967 | 0.5810 | 0.5667 |
| clinical_logit | 0 | 0.8589 | 0.8256 | 0.8944 | 0.1428 | 0.9677 | 0.8365 | — | — |
| single_methylation | 1 | 0.8324 | 0.7975 | 0.8632 | 0.1582 | 1.0194 | 0.8540 | 0.4552 | 0.5333 |

### Paired DeLong Tests vs Clinical Baseline & Best Single Omic (BH-FDR Adjusted)

| model | vs_baseline | auc_model | auc_baseline | delta_auc | delong_z | p_value | fdr_q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| block_weighted_enet | clinical_logit | 0.9934 | 0.8589 | 0.1345 | 7.6429 | 0.0000 | 0.0000 |
| combined_enet | clinical_logit | 0.9934 | 0.8589 | 0.1345 | 8.2927 | 0.0000 | 0.0000 |
| multiblock_splsda | clinical_logit | 0.9933 | 0.8589 | 0.1345 | 7.6978 | 0.0000 | 0.0000 |
| early_enet | clinical_logit | 0.9910 | 0.8589 | 0.1322 | 7.4905 | 0.0000 | 0.0000 |
| late_stack | clinical_logit | 0.9898 | 0.8589 | 0.1309 | 7.4772 | 0.0000 | 0.0000 |
| joint_factor | clinical_logit | 0.9889 | 0.8589 | 0.1300 | 7.2823 | 0.0000 | 0.0000 |
| early_histgb | clinical_logit | 0.9728 | 0.8589 | 0.1140 | 6.1673 | 0.0000 | 0.0000 |
| single_rna | clinical_logit | 0.9309 | 0.8589 | 0.0721 | 3.7147 | 0.0002 | 0.0003 |
| single_cnv | clinical_logit | 0.9082 | 0.8589 | 0.0494 | 2.3670 | 0.0179 | 0.0208 |
| single_mutation | clinical_logit | 0.8793 | 0.8589 | 0.0205 | 0.8547 | 0.3927 | 0.3927 |
| single_methylation | clinical_logit | 0.8324 | 0.8589 | -0.0265 | -1.0812 | 0.2796 | 0.2929 |
| block_weighted_enet | single_rna | 0.9934 | 0.9309 | 0.0625 | 6.0514 | 0.0000 | 0.0000 |
| combined_enet | single_rna | 0.9934 | 0.9309 | 0.0624 | 5.9685 | 0.0000 | 0.0000 |
| multiblock_splsda | single_rna | 0.9933 | 0.9309 | 0.0624 | 6.1161 | 0.0000 | 0.0000 |
| early_enet | single_rna | 0.9910 | 0.9309 | 0.0601 | 5.9616 | 0.0000 | 0.0000 |

### Top 15 Consensus Biomarkers (IDH Classification)

_Descriptive rank aggregation across multi-omic CV models; univariate FDR screens are saved separately as exploratory reference tables._

| feature | modality | gene | is_known_driver | selection_freq | mean_norm_weight | mean_rank |
| --- | --- | --- | --- | --- | --- | --- |
| mutation__ATRX | mutation | ATRX | True | 0.7273 | 0.8362 | 4.3500 |
| mutation__IDH1 | mutation | IDH1 | True | 0.7273 | 0.8163 | 3.3250 |
| methylation__MGMT | methylation | MGMT | True | 0.7273 | 0.7783 | 6.0000 |
| cnv__CDKN2A | cnv | CDKN2A | True | 0.7273 | 0.7101 | 6.2750 |
| cnv__PTEN | cnv | PTEN | True | 0.7273 | 0.6881 | 6.7000 |
| rna__PDGFRA | rna | PDGFRA | True | 0.7091 | 0.6397 | 9.4250 |
| mutation__EGFR | mutation | EGFR | True | 0.6545 | 0.5586 | 27.3500 |
| rna__MET | rna | MET | True | 0.6545 | 0.5142 | 13.7000 |
| rna__EGFR | rna | EGFR | True | 0.6182 | 0.4941 | 24.3500 |
| rna__MDM2 | rna | MDM2 | True | 0.6182 | 0.4593 | 28.2500 |
| cnv__EGFR | cnv | EGFR | True | 0.5636 | 0.7553 | 5.6562 |
| rna__CHI3L1 | rna | CHI3L1 | True | 0.5636 | 0.4650 | 27.5500 |
| rna__FUBP1 | rna | FUBP1 | True | 0.5455 | 0.4739 | 30.4750 |
| cnv__CDK4 | cnv | CDK4 | True | 0.5273 | 0.5374 | 13.5625 |
| mutation__CIC | mutation | CIC | True | 0.5091 | 0.4494 | 44.2750 |

### Pathway Enrichment (Hypergeometric + BH-FDR)

| pathway | overlap_count | pathway_size | expected | p_value | genes | fdr_q |
| --- | --- | --- | --- | --- | --- | --- |
| IDH_Oncometabolite_CIMP | 6 | 8 | 0.3400 | 0.0000 | IDH1, MGMT, OLIG2, SLC2A1, SOX2, TET2 | 0.0000 |
| Oligodendroglioma_1p19q | 4 | 8 | 0.3400 | 0.0002 | CIC, FUBP1, MAP2, OLIG2 | 0.0003 |
| Mesenchymal_Angiogenesis_Hypoxia | 4 | 8 | 0.3400 | 0.0002 | CHI3L1, NES, VEGFA, VIM | 0.0003 |
| RTK_RAS_PI3K_Signaling | 4 | 9 | 0.3800 | 0.0003 | EGFR, MET, PDGFRA, PTEN | 0.0004 |
| p53_Cell_Cycle_RB | 3 | 8 | 0.3400 | 0.0032 | CDK4, CDKN2A, MDM2 | 0.0039 |
| Chromatin_Telomere_Maintenance | 1 | 6 | 0.2600 | 0.2305 | ATRX | 0.2305 |

## 3. Overall Survival Leaderboard (Right-Censored OS)

| model | tier | oof_c_index | oof_c_ci_low | oof_c_ci_high | oof_ibs | ext_c_index | ext_logrank_p | kuncheva_stability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined_cox | 4 | 0.7432 | 0.7106 | 0.7697 | 0.1698 | 0.7095 | 0.0000 | 0.5013 |
| late_cox_stack | 2 | 0.7355 | 0.7040 | 0.7616 | 0.1746 | 0.7038 | 0.0000 | 0.5223 |
| single_rna | 1 | 0.7253 | 0.6973 | 0.7566 | 0.1806 | 0.6952 | 0.0000 | 0.5307 |
| joint_factor_cox | 3 | 0.7185 | 0.6815 | 0.7500 | 0.1855 | 0.7027 | 0.0000 | 0.7821 |
| early_cox | 2 | 0.7118 | 0.6775 | 0.7434 | 0.1853 | 0.6814 | 0.0000 | 0.5516 |
| block_weighted_cox | 4 | 0.7117 | 0.6760 | 0.7436 | 0.1843 | 0.6773 | 0.0000 | 0.5474 |
| clinical_cox | 0 | 0.6763 | 0.6435 | 0.7088 | 0.2025 | 0.6591 | 0.0000 | — |
| single_mutation | 1 | 0.6260 | 0.5868 | 0.6653 | 0.2192 | 0.6009 | 0.0000 | 0.5307 |
| single_methylation | 1 | 0.5976 | 0.5650 | 0.6378 | 0.2366 | 0.5819 | 0.0072 | 0.3756 |
| single_cnv | 1 | 0.5857 | 0.5507 | 0.6216 | 0.2270 | 0.5973 | 0.0000 | 0.4678 |

### Paired Bootstrap ΔC-index vs Clinical Baseline (BH-FDR Adjusted)

| model | vs_baseline | delta_c_index | ci_low | ci_high | p_value | fdr_q |
| --- | --- | --- | --- | --- | --- | --- |
| combined_cox | clinical_cox | 0.0669 | 0.0480 | 0.0869 | 0.0000 | 0.0000 |
| late_cox_stack | clinical_cox | 0.0592 | 0.0295 | 0.0918 | 0.0000 | 0.0000 |
| single_rna | clinical_cox | 0.0490 | 0.0175 | 0.0846 | 0.0080 | 0.0120 |
| joint_factor_cox | clinical_cox | 0.0423 | 0.0091 | 0.0754 | 0.0080 | 0.0120 |
| early_cox | clinical_cox | 0.0355 | 0.0019 | 0.0712 | 0.0400 | 0.0450 |
| block_weighted_cox | clinical_cox | 0.0354 | 0.0002 | 0.0700 | 0.0560 | 0.0560 |
| single_mutation | clinical_cox | -0.0502 | -0.0912 | -0.0042 | 0.0400 | 0.0450 |
| single_methylation | clinical_cox | -0.0786 | -0.1177 | -0.0266 | 0.0000 | 0.0000 |
| single_cnv | clinical_cox | -0.0905 | -0.1286 | -0.0477 | 0.0000 | 0.0000 |

### Top 15 Consensus Prognostic Biomarkers (Survival)

| feature | modality | gene | is_known_driver | selection_freq | mean_norm_weight | mean_rank |
| --- | --- | --- | --- | --- | --- | --- |
| rna__CHI3L1 | rna | CHI3L1 | True | 0.6667 | 0.8943 | 3.7333 |
| rna__PDGFRA | rna | PDGFRA | True | 0.6667 | 0.8787 | 3.8000 |
| rna__CDK4 | rna | CDK4 | True | 0.6667 | 0.8451 | 4.7000 |
| rna__EGFR | rna | EGFR | True | 0.6667 | 0.8387 | 4.8333 |
| rna__MDM2 | rna | MDM2 | True | 0.6667 | 0.7781 | 6.5333 |
| rna__VEGFA | rna | VEGFA | True | 0.6667 | 0.7055 | 9.4000 |
| rna__MET | rna | MET | True | 0.6222 | 0.6218 | 13.6667 |
| rna__NES | rna | NES | True | 0.6000 | 0.5696 | 16.7667 |
| rna__MAP2 | rna | MAP2 | False | 0.5111 | 0.7922 | 8.7917 |
| mutation__CIC | mutation | CIC | True | 0.5111 | 0.6705 | 15.6667 |
| mutation__IDH1 | mutation | IDH1 | True | 0.4889 | 0.6506 | 19.0000 |
| rna__NOISE_RNA_062 | rna | NOISE_RNA_062 | False | 0.4444 | 0.4811 | 57.0667 |
| methylation__MGMT | methylation | MGMT | True | 0.4222 | 0.5908 | 44.1333 |
| mutation__EGFR | mutation | EGFR | True | 0.3778 | 0.4846 | 34.4667 |
| rna__VIM | rna | VIM | True | 0.3333 | 0.4641 | 29.5333 |

## 4. Generated Figures

- `figures/idh_forest.png`
- `figures/idh_roc_calibration.png`
- `figures/idh_dca.png`
- `figures/stability_and_ablation.png`
- `figures/consensus_biomarkers_batch.png`
- `figures/survival_forest_km.png`

## 5. Regulatory Diagnostics (PH Assumption & Subgroup Fairness)

- **Schoenfeld PH test (`combined_cox`):** OOF p=0.3183 (supported=True), External p=0.1590 (supported=True)

| subgroup | n_patients | idh_roc_auc | os_c_index |
| --- | --- | --- | --- |
| sex_female | 123 | 0.9904 | 0.7133 |
| sex_male | 157 | 0.9946 | 0.7200 |
| age_lt_48 | 140 | 0.9959 | 0.7296 |
| age_ge_48 | 140 | 0.9906 | 0.6776 |


## 6. TRIPOD+AI (BMJ 2024) & REMARK Alignment Checklist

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
