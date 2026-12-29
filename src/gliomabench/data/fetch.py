"""Public cBioPortal REST downloader for real TCGA-LGG glioma 4-omic data.

Supports patient + sample clinical attributes, RNA-seq (CONTINUOUS), gene-level
HM450 DNA methylation (CONTINUOUS), GISTIC discrete copy number
(`/discrete-copy-number/fetch`), and extended somatic mutations (`/mutations/fetch`).
Automatically removes IDH1/IDH2 from mutation predictors when `idh_status` is
derived from the mutation matrix to prevent circular target leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from gliomabench.data.cohort import GliomaCohort, harmonize_cohort
from gliomabench.data.drivers import GLIOMA_DRIVERS


def _get_json(url: str, params: dict[str, Any] | None = None, timeout: int = 45) -> Any:
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _post_json(
    url: str,
    payload: Any,
    params: dict[str, Any] | None = None,
    timeout: int = 60,
) -> Any:
    resp = requests.post(url, params=params, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _fetch_clinical(base_url: str, study_id: str) -> pd.DataFrame:
    """Fetch and merge BOTH PATIENT and SAMPLE clinical attributes by patientId."""
    patient_rows = _get_json(
        f"{base_url}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "PATIENT", "projection": "SUMMARY"},
    )
    pivoted: dict[str, dict[str, Any]] = {}
    for r in patient_rows:
        pid = r["patientId"]
        pivoted.setdefault(pid, {})[r["clinicalAttributeId"]] = r.get("value")

    # Many TCGA glioma attributes (e.g. IDH_STATUS, GRADE, MGMT) live on SAMPLE level.
    sample_rows = _get_json(
        f"{base_url}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "SAMPLE", "projection": "SUMMARY"},
    )
    for r in sample_rows:
        pid = r["patientId"]
        attr = r["clinicalAttributeId"]
        pivoted.setdefault(pid, {}).setdefault(attr, r.get("value"))

    return pd.DataFrame.from_dict(pivoted, orient="index")


def _fetch_molecular_profile_matrix(
    base_url: str,
    profile: dict[str, Any],
    sample_list_id: str,
    entrez_gene_ids: list[int],
    gene_map: dict[int, str],
) -> pd.DataFrame:
    profile_id = str(profile["molecularProfileId"])
    alt_type = str(profile.get("molecularAlterationType", "")).upper()
    datatype = str(profile.get("datatype", "")).upper()

    if "MUTATION" in alt_type:
        url = f"{base_url}/molecular-profiles/{profile_id}/mutations/fetch"
        records = _post_json(
            url,
            {"sampleListId": sample_list_id, "entrezGeneIds": entrez_gene_ids},
        )
        rows: dict[str, dict[str, float]] = {}
        for r in records:
            pid = r["patientId"]
            gene = gene_map.get(r["entrezGeneId"], str(r["entrezGeneId"]))
            rows.setdefault(pid, {})[gene] = 1.0
        df = pd.DataFrame.from_dict(rows, orient="index")
        try:
            sl_info = _get_json(f"{base_url}/sample-lists/{sample_list_id}")
            profiled_pids = sorted({str(s)[:12] for s in sl_info.get("sampleIds", [])})
            df = df.reindex(profiled_pids)
        except Exception:
            pass
        for gene in gene_map.values():
            if gene not in df.columns:
                df[gene] = 0.0
        return df.fillna(0.0)[sorted(df.columns)]

    if alt_type == "COPY_NUMBER_ALTERATION" and datatype == "DISCRETE":
        url = f"{base_url}/molecular-profiles/{profile_id}/discrete-copy-number/fetch"
        records = _post_json(
            url,
            {"sampleListId": sample_list_id, "entrezGeneIds": entrez_gene_ids},
        )
        rows = {}
        for r in records:
            pid = r["patientId"]
            gene = gene_map.get(r["entrezGeneId"], str(r["entrezGeneId"]))
            val = r.get("value") if "value" in r else r.get("alteration")
            if val is not None:
                rows.setdefault(pid, {})[gene] = float(val)
        df = pd.DataFrame.from_dict(rows, orient="index")
        # cBioPortal discrete GISTIC omits diploid (0) calls; fill profiled samples with 0.0.
        try:
            sl_info = _get_json(f"{base_url}/sample-lists/{sample_list_id}")
            profiled_pids = sorted({str(s)[:12] for s in sl_info.get("sampleIds", [])})
            df = df.reindex(profiled_pids)
        except Exception:
            pass
        for gene in gene_map.values():
            if gene not in df.columns:
                df[gene] = 0.0
        return df.fillna(0.0)[sorted(df.columns)]

    url = f"{base_url}/molecular-profiles/{profile_id}/molecular-data/fetch"
    records = _post_json(
        url,
        {"sampleListId": sample_list_id, "entrezGeneIds": entrez_gene_ids},
    )
    rows = {}
    for r in records:
        pid = r["patientId"]
        gene = gene_map.get(r["entrezGeneId"], str(r["entrezGeneId"]))
        val = r.get("value") if "value" in r else r.get("alteration")
        if val is not None:
            rows.setdefault(pid, {})[gene] = float(val)
    return pd.DataFrame.from_dict(rows, orient="index")


def _resolve_entrez_ids(base_url: str, symbols: list[str]) -> dict[int, str]:
    resp = _post_json(
        f"{base_url}/genes/fetch",
        symbols,
        params={"geneIdType": "HUGO_GENE_SYMBOL"},
    )
    gene_map = {int(g["entrezGeneId"]): str(g["hugoGeneSymbol"]) for g in resp}
    if not gene_map:
        raise ValueError(f"cBioPortal resolved zero Entrez IDs for symbols: {symbols[:5]}")
    return gene_map


def _pick_profile(
    profiles: list[dict[str, Any]],
    alt_type: str,
    prefer_substrings: tuple[str, ...] = (),
    allowed_datatypes: tuple[str, ...] = ("CONTINUOUS", "DISCRETE", "LOG2-VALUE", "MAF"),
) -> dict[str, Any] | None:
    candidates = [
        p
        for p in profiles
        if str(p.get("molecularAlterationType", "")).upper() == alt_type
        and str(p.get("datatype", "")).upper() in allowed_datatypes
    ]
    if not candidates:
        return None
    for substr in prefer_substrings:
        for p in candidates:
            if substr in str(p["molecularProfileId"]).lower():
                return p
    return candidates[0]


def fetch_cbioportal_glioma(
    study_id: str = "lgg_tcga",
    base_url: str = "https://www.cbioportal.org/api",
    genes: list[str] | None = None,
    save_dir: str | Path | None = None,
    exclude_patient_ids: set[str] | None = None,
) -> GliomaCohort:
    """Download harmonized multi-omics glioma cohort from cBioPortal REST API."""
    target_genes = genes or GLIOMA_DRIVERS
    gene_map = _resolve_entrez_ids(base_url, target_genes)
    entrez_ids = sorted(gene_map.keys())
    profiles = _get_json(f"{base_url}/studies/{study_id}/molecular-profiles")
    sample_list_id = f"{study_id}_all"
    clinical_raw = _fetch_clinical(base_url, study_id)

    clin = pd.DataFrame(index=clinical_raw.index)
    if "AGE" in clinical_raw.columns:
        clin["age"] = pd.to_numeric(clinical_raw["AGE"], errors="coerce")
    elif "DIAGNOSIS_AGE" in clinical_raw.columns:
        clin["age"] = pd.to_numeric(clinical_raw["DIAGNOSIS_AGE"], errors="coerce")
    else:
        clin["age"] = np.nan

    if "SEX" in clinical_raw.columns:
        clin["sex"] = clinical_raw["SEX"].astype(str).str.upper().map({"MALE": 1.0, "FEMALE": 0.0}).fillna(0.5)
    elif "GENDER" in clinical_raw.columns:
        clin["sex"] = clinical_raw["GENDER"].astype(str).str.upper().map({"MALE": 1.0, "FEMALE": 0.0}).fillna(0.5)
    else:
        clin["sex"] = 0.5

    if "OS_MONTHS" in clinical_raw.columns:
        clin["os_time"] = pd.to_numeric(clinical_raw["OS_MONTHS"], errors="coerce") * 30.4375
    if "OS_STATUS" in clinical_raw.columns:
        clin["os_event"] = (
            clinical_raw["OS_STATUS"]
            .astype(str)
            .str.upper()
            .apply(lambda s: 1 if "DECEASED" in s or s.startswith("1") else 0)
        )

    modalities: dict[str, pd.DataFrame] = {}
    rna_prof = _pick_profile(profiles, "MRNA_EXPRESSION", ("rna_seq_v2_mrna", "rna_seq", "mrna"), ("CONTINUOUS",))
    meth_prof = _pick_profile(profiles, "METHYLATION", ("hm450", "hm27"), ("CONTINUOUS",))
    cnv_prof = _pick_profile(profiles, "COPY_NUMBER_ALTERATION", ("gistic", "log2cna"), ("DISCRETE", "LOG2-VALUE"))
    mut_prof = _pick_profile(profiles, "MUTATION_EXTENDED", ("mutation",), ("MAF",))

    # Use modality-specific sample lists when present so unprofiled samples are never
    # falsely imputed as wild-type (0) mutation or diploid (0) copy number.
    avail_lists = {
        str(sl["sampleListId"])
        for sl in _get_json(f"{base_url}/studies/{study_id}/sample-lists")
    }
    cnv_list = f"{study_id}_cna" if f"{study_id}_cna" in avail_lists else sample_list_id
    mut_list = f"{study_id}_sequenced" if f"{study_id}_sequenced" in avail_lists else sample_list_id

    for mod_name, prof, sl_id in (
        ("rna", rna_prof, sample_list_id),
        ("methylation", meth_prof, sample_list_id),
        ("cnv", cnv_prof, cnv_list),
        ("mutation", mut_prof, mut_list),
    ):
        if prof is not None:
            mat = _fetch_molecular_profile_matrix(base_url, prof, sl_id, entrez_ids, gene_map)
            if not mat.empty:
                modalities[mod_name] = mat

    # Ensure RNA expression values are log2-stabilized if raw RSEM counts are returned.
    if "rna" in modalities:
        vals = modalities["rna"].to_numpy(dtype=float)
        if np.nanmax(vals) > 50.0:
            modalities["rna"] = np.log2(np.clip(modalities["rna"], 0.0, None) + 1.0)

    # Derive IDH1 mutation endpoint from mutation profile when clinical column is absent,
    # and DROP IDH1/IDH2 from mutation predictors to prevent circular target leakage!
    derived_from_mutation = False
    if "IDH_STATUS" in clinical_raw.columns:
        clin["idh_status"] = (
            clinical_raw["IDH_STATUS"]
            .astype(str)
            .str.upper()
            .apply(lambda s: 1 if "MUT" in s else 0)
        )
    elif "mutation" in modalities and "IDH1" in modalities["mutation"].columns:
        clin["idh_status"] = modalities["mutation"]["IDH1"].reindex(clin.index).fillna(0).astype(int)
        drop_cols = [c for c in ("IDH1", "IDH2") if c in modalities["mutation"].columns]
        modalities["mutation"] = modalities["mutation"].drop(columns=drop_cols)
        derived_from_mutation = True
    else:
        raise ValueError(f"Could not determine IDH status for study '{study_id}'.")

    clin["subtype"] = np.where(clin["idh_status"] == 1, "IDH_mut", "IDH_wt")
    if "TSS_CODE" in clinical_raw.columns:
        clin["batch"] = clinical_raw["TSS_CODE"].fillna("TCGA")
    else:
        # Derive real hospital Tissue Source Site (TSS) code from TCGA-XX-YYYY barcode.
        clin["batch"] = [
            str(pid).split("-")[1] if str(pid).startswith("TCGA-") and len(str(pid).split("-")) >= 3 else "TCGA"
            for pid in clin.index
        ]

    if exclude_patient_ids:
        clin = clin[~clin.index.isin(exclude_patient_ids)]

    cohort = harmonize_cohort(name=study_id, clinical=clin, modalities=modalities)
    cohort.metadata["derived_idh_from_mutation"] = derived_from_mutation
    cohort.metadata["modalities_fetched"] = sorted(modalities.keys())
    if save_dir is not None:
        cohort.save(save_dir)
    return cohort
