"""Biologically grounded synthetic glioma multi-omics cohort generator.

Simulates WHO 2021 CNS glioma molecular structure with realistic cross-omic
coupling:
  - IDH_mut_codel (oligodendroglioma): IDH1/2 mut, 1p/19q codeletion, CIC/FUBP1,
    TERT promoter, G-CIMP hypermethylation, best overall survival.
  - IDH_mut_noncodel (astrocytoma): IDH1 mut, TP53 + ATRX mut, G-CIMP,
    intermediate overall survival.
  - IDH_wt (glioblastoma-like): EGFR amp/overexpression, PTEN & CDKN2A loss,
    unmethylated MGMT, mesenchymal genes (CHI3L1, VEGFA, CD44), worst survival.

Also injects hospital/platform batch shifts, missing entries, correlated noise
genes, and right-censored survival times so benchmarks mirror real TCGA -> CGGA
validation challenges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gliomabench.data.cohort import GliomaCohort, harmonize_cohort
from gliomabench.data.drivers import GLIOMA_DRIVERS

SUBTYPES = ("IDH_mut_codel", "IDH_mut_noncodel", "IDH_wt")

# Additional real pathway genes (signal slightly weaker than primary drivers).
SECONDARY_GENES = [
    "TET2",
    "DNMT3A",
    "SLC2A1",
    "MAP2",
    "ZBTB20",
    "DNALI1",
    "AKT1",
    "CCND1",
    "E2F1",
    "DAXX",
    "H3F3A",
    "SETD2",
    "SMARCB1",
    "HIF1A",
    "STAT3",
]


def _simulate_single_cohort(
    name: str,
    n_samples: int,
    rng: np.random.Generator,
    n_noise_rna: int,
    n_noise_meth: int,
    n_noise_cnv: int,
    n_noise_mut: int,
    batch_shift_strength: float,
    censoring_rate: float,
    platform_shift: float = 0.0,
    n_batches: int = 3,
    missing_rate: float = 0.015,
) -> GliomaCohort:
    patient_ids = [f"{name.upper()}_{i:04d}" for i in range(n_samples)]

    # Slightly shifted subtype prevalence in external cohort for realism.
    probs = np.array([0.27, 0.36, 0.37]) if platform_shift == 0 else np.array([0.22, 0.33, 0.45])
    subtype_idx = rng.choice(len(SUBTYPES), size=n_samples, p=probs)
    subtype = np.array([SUBTYPES[i] for i in subtype_idx])

    is_codel = (subtype == "IDH_mut_codel").astype(float)
    is_astro = (subtype == "IDH_mut_noncodel").astype(float)
    is_idh_mut = (is_codel + is_astro).astype(float)
    is_idh_wt = (subtype == "IDH_wt").astype(float)

    batches = np.array([f"B{b}" for b in rng.integers(0, n_batches, size=n_samples)])
    batch_effects = rng.normal(0.0, batch_shift_strength, size=n_batches)
    sample_batch_shift = np.array([batch_effects[int(b[1:])] for b in batches])

    # Clinical covariates (realistic overlap: Grade 3/4 and age distributions overlap across IDH groups).
    age = (
        45.0 * is_codel
        + 44.0 * is_astro
        + 55.0 * is_idh_wt
        + rng.normal(0.0, 12.5, size=n_samples)
    )
    age = np.clip(age, 18.0, 88.0)
    sex = rng.binomial(1, 0.56, size=n_samples).astype(float)
    grade = np.clip(
        np.round(2.7 * is_codel + 2.9 * is_astro + 3.55 * is_idh_wt + rng.normal(0, 0.65, n_samples)),
        2,
        4,
    )
    karnofsky = np.clip(
        85.0 * is_codel + 83.0 * is_astro + 77.0 * is_idh_wt + rng.normal(0, 13.0, n_samples),
        40.0,
        100.0,
    )

    # Latent tumor aggressiveness factor shared across omics and survival.
    aggressiveness = (
        -0.95 * is_codel
        - 0.25 * is_astro
        + 1.05 * is_idh_wt
        + 0.02 * (age - 48.0)
        + rng.normal(0.0, 0.70, size=n_samples)
    )
    cimp_factor = 0.75 * is_idh_mut - 0.70 * is_idh_wt + rng.normal(0.0, 0.95, size=n_samples)
    codel_factor = 1.05 * is_codel - 0.35 * (1.0 - is_codel) + rng.normal(0.0, 0.85, size=n_samples)

    # Right-censored survival times from a Weibull/exponential proportional hazards model.
    log_hazard = (
        0.95 * aggressiveness
        + 0.30 * (grade - 3.0)
        - 0.012 * (karnofsky - 80.0)
        + rng.normal(0.0, 0.25, size=n_samples)
    )
    base_rate = 0.00075
    event_time = rng.exponential(scale=1.0 / (base_rate * np.exp(log_hazard)))
    event_time = np.clip(event_time, 14.0, 4200.0)

    # Random censoring tuned to achieve target censoring rate.
    censor_scale = float(np.quantile(event_time, 1.0 - censoring_rate) * 1.45)
    censor_time = rng.exponential(scale=max(censor_scale, 300.0), size=n_samples)
    os_time = np.minimum(event_time, censor_time)
    os_event = (event_time <= censor_time).astype(int)

    # Shared signal gene list.
    signal_genes = list(dict.fromkeys(GLIOMA_DRIVERS + SECONDARY_GENES))

    # --- 1. MUTATION (sparse binary matrix: 0/1, realistic incomplete penetrance) ---
    mut_cols = signal_genes + [f"NOISE_MUT_{i:03d}" for i in range(n_noise_mut)]
    mut_mat = rng.binomial(1, 0.055, size=(n_samples, len(mut_cols))).astype(float)
    mut_idx = {g: i for i, g in enumerate(mut_cols)}

    def _set_mut(gene: str, p_vec: np.ndarray) -> None:
        if gene in mut_idx:
            mut_mat[:, mut_idx[gene]] = rng.binomial(1, np.clip(p_vec, 0.02, 0.92)).astype(float)

    _set_mut("IDH1", 0.56 * is_idh_mut + 0.14 * is_idh_wt)
    _set_mut("IDH2", 0.12 * is_idh_mut + 0.03 * is_idh_wt)
    _set_mut("TP53", 0.16 * is_codel + 0.62 * is_astro + 0.28 * is_idh_wt)
    _set_mut("ATRX", 0.08 * is_codel + 0.52 * is_astro + 0.09 * is_idh_wt)
    _set_mut("CIC", 0.48 * is_codel + 0.06 * (1 - is_codel))
    _set_mut("FUBP1", 0.26 * is_codel + 0.05 * (1 - is_codel))
    _set_mut("NOTCH1", 0.22 * is_codel + 0.05 * (1 - is_codel))
    _set_mut("TERT", 0.62 * is_codel + 0.10 * is_astro + 0.58 * is_idh_wt)
    _set_mut("EGFR", 0.06 * is_idh_mut + 0.34 * is_idh_wt)
    _set_mut("PTEN", 0.06 * is_idh_mut + 0.31 * is_idh_wt)
    _set_mut("NF1", 0.06 * is_idh_mut + 0.18 * is_idh_wt)
    _set_mut("PIK3CA", 0.10 * is_codel + 0.07 * is_astro + 0.14 * is_idh_wt)

    # --- 2. COPY NUMBER VARIATION (CNV log-ratio, continuous, realistic noise) ---
    cnv_cols = signal_genes + [f"NOISE_CNV_{i:03d}" for i in range(n_noise_cnv)]
    cnv_mat = rng.normal(0.0, 0.78, size=(n_samples, len(cnv_cols)))
    cnv_idx = {g: i for i, g in enumerate(cnv_cols)}

    # 1p/19q codeletion signatures (CIC, FUBP1, ZBTB20, DNALI1).
    for g in ("CIC", "FUBP1", "DNALI1", "ZBTB20"):
        if g in cnv_idx:
            cnv_mat[:, cnv_idx[g]] -= 0.55 * codel_factor
    # GBM gains/losses (EGFR/CDK4/PDGFRA/MDM2 amp; PTEN/CDKN2A/CDKN2B/RB1 loss).
    for g, w in (
        ("EGFR", 0.58),
        ("CDK4", 0.38),
        ("PDGFRA", 0.35),
        ("MDM2", 0.32),
        ("MET", 0.30),
        ("PTEN", -0.52),
        ("CDKN2A", -0.58),
        ("CDKN2B", -0.50),
        ("RB1", -0.32),
    ):
        if g in cnv_idx:
            cnv_mat[:, cnv_idx[g]] += w * (is_idh_wt - 0.35 * is_idh_mut)
    cnv_mat += 0.38 * sample_batch_shift[:, None] + platform_shift * 0.20

    # --- 3. DNA METHYLATION (M-values; CIMP hypermethylation + MGMT promoter!) ---
    meth_cols = signal_genes + [f"NOISE_METH_{i:03d}" for i in range(n_noise_meth)]
    meth_mat = rng.normal(0.0, 1.10, size=(n_samples, len(meth_cols)))
    meth_idx = {g: i for i, g in enumerate(meth_cols)}

    # Global G-CIMP pattern driven by IDH mutation (classic glioma biology!).
    for g in ("IDH1", "IDH2", "MGMT", "TET2", "DNMT3A", "SLC2A1", "SOX2", "OLIG2", "GFAP"):
        if g in meth_idx:
            meth_mat[:, meth_idx[g]] += 0.62 * cimp_factor
    for g in ("EGFR", "CHI3L1", "CD44", "VIM", "NES", "VEGFA", "STAT3", "HIF1A"):
        if g in meth_idx:
            meth_mat[:, meth_idx[g]] -= 0.56 * cimp_factor
    # MGMT promoter methylation independently slightly lowers hazard (chemosensitivity proxy).
    if "MGMT" in meth_idx:
        meth_mat[:, meth_idx["MGMT"]] += -0.48 * aggressiveness
    meth_mat += 0.60 * sample_batch_shift[:, None] + rng.normal(platform_shift * 0.25, 0.15, meth_mat.shape)

    # --- 4. RNA-SEQ EXPRESSION (log2 normalized expression, coupled to CNV/Meth/Mut!) ---
    rna_cols = signal_genes + [f"NOISE_RNA_{i:03d}" for i in range(n_noise_rna)]
    rna_mat = rng.normal(0.0, 1.15, size=(n_samples, len(rna_cols)))
    rna_idx = {g: i for i, g in enumerate(rna_cols)}

    # Add realistic correlated noise modules so collinearity mirrors real RNA-seq.
    for block_start in range(len(signal_genes), len(rna_cols) - 10, 10):
        latent_noise = rng.normal(0.0, 0.55, size=(n_samples, 1))
        rna_mat[:, block_start : block_start + 10] += latent_noise

    # Cross-omic coupling: expression reflects aggressiveness, CNV, and epigenetic silencing!
    for g in ("EGFR", "CDK4", "PDGFRA", "MDM2", "CHI3L1", "CD44", "VEGFA", "VIM", "NES", "MET", "MYC"):
        if g in rna_idx:
            rna_mat[:, rna_idx[g]] += 0.62 * aggressiveness
            if g in cnv_idx:
                rna_mat[:, rna_idx[g]] += 0.30 * cnv_mat[:, cnv_idx[g]]
            if g in meth_idx:
                rna_mat[:, rna_idx[g]] -= 0.18 * meth_mat[:, meth_idx[g]]

    for g in ("OLIG2", "SOX2", "MAP2", "IDH1", "CIC", "FUBP1", "PTEN", "CDKN2A", "ATRX"):
        if g in rna_idx:
            rna_mat[:, rna_idx[g]] += 0.50 * is_idh_mut - 0.45 * is_idh_wt
            if g in cnv_idx:
                rna_mat[:, rna_idx[g]] += 0.25 * cnv_mat[:, cnv_idx[g]]

    if "CIC" in rna_idx:
        rna_mat[:, rna_idx["CIC"]] -= 0.55 * is_codel
    if "FUBP1" in rna_idx:
        rna_mat[:, rna_idx["FUBP1"]] -= 0.48 * is_codel
    if "TP53" in rna_idx:
        rna_mat[:, rna_idx["TP53"]] += 0.42 * is_astro
    if "ATRX" in rna_idx:
        rna_mat[:, rna_idx["ATRX"]] -= 0.58 * is_astro

    rna_mat += sample_batch_shift[:, None] + platform_shift * 0.32

    # Inject small realistic random missingness (except mutations which stay binary).
    for mat in (rna_mat, meth_mat, cnv_mat):
        mask = rng.random(mat.shape) < missing_rate
        mat[mask] = np.nan

    clinical = pd.DataFrame(
        {
            "age": np.round(age, 1),
            "sex": sex,
            "tumor_grade": grade,
            "karnofsky_score": np.round(karnofsky, 1),
            "idh_status": is_idh_mut.astype(int),
            "subtype": subtype,
            "os_time": np.round(os_time, 1),
            "os_event": os_event,
            "batch": batches,
        },
        index=patient_ids,
    )

    modalities = {
        "rna": pd.DataFrame(rna_mat, index=patient_ids, columns=rna_cols),
        "methylation": pd.DataFrame(meth_mat, index=patient_ids, columns=meth_cols),
        "cnv": pd.DataFrame(cnv_mat, index=patient_ids, columns=cnv_cols),
        "mutation": pd.DataFrame(mut_mat, index=patient_ids, columns=mut_cols),
    }

    return harmonize_cohort(name=name, clinical=clinical, modalities=modalities)


def make_synthetic_pair(
    n_discovery: int = 520,
    n_external: int = 280,
    seed: int = 42,
    n_noise_rna: int = 260,
    n_noise_meth: int = 300,
    n_noise_cnv: int = 180,
    n_noise_mut: int = 120,
    batch_shift_strength: float = 0.45,
    censoring_rate: float = 0.38,
) -> tuple[GliomaCohort, GliomaCohort]:
    """Generate paired discovery (TCGA-like) and shifted external (CGGA-like) cohorts."""
    rng = np.random.default_rng(seed)
    discovery = _simulate_single_cohort(
        name="tcga_glioma",
        n_samples=n_discovery,
        rng=rng,
        n_noise_rna=n_noise_rna,
        n_noise_meth=n_noise_meth,
        n_noise_cnv=n_noise_cnv,
        n_noise_mut=n_noise_mut,
        batch_shift_strength=batch_shift_strength,
        censoring_rate=censoring_rate,
        platform_shift=0.0,
        n_batches=3,
    )
    external = _simulate_single_cohort(
        name="cgga_validation",
        n_samples=n_external,
        rng=rng,
        n_noise_rna=n_noise_rna,
        n_noise_meth=n_noise_meth,
        n_noise_cnv=n_noise_cnv,
        n_noise_mut=n_noise_mut,
        batch_shift_strength=batch_shift_strength * 1.15,
        censoring_rate=min(censoring_rate + 0.04, 0.55),
        platform_shift=0.55,
        n_batches=2,
    )
    return discovery, external
