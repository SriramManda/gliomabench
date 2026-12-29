"""Public cBioPortal REST downloader for real TCGA-LGG/GBM glioma multi-omics."""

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


def _post_json(url: str, payload: dict[str, Any], timeout: int = 60) -> Any:
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _fetch_clinical(base_url: str, study_id: str) -> pd.DataFrame:
    rows = _get_json(
        f"{base_url}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "PATIENT", "projection": "SUMMARY"},
    )
    pivoted: dict[str, dict[str, Any]] = {}
    for r in rows:
        pid = r["patientId"]
        pivoted.setdefault(pid, {})[r["clinicalAttributeId"]] = r.get("value")
    return pd.DataFrame.from_dict(pivoted, orient="index")


def _fetch_molecular_profile_matrix(
    base_url: str,
    profile_id: str,
    sample_list_id: str,
    entrez_gene_ids: list[int],
    gene_map: dict[int, str],
    binary_mutation: bool = False,
) -> pd.DataFrame:
    if binary_mutation:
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
        df = pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)
        for gene in gene_map.values():
            if gene not in df.columns:
                df[gene] = 0.0
        return df[sorted(df.columns)]

    url = f"{base_url}/molecular-profiles/{profile_id}/molecular-data/fetch"
    records = _post_json(
        url,
        {"sampleListId": sample_list_id, "entrezGeneIds": entrez_gene_ids},
    )
    rows = {}
    for r in records:
        pid = r["patientId"]
        gene = gene_map.get(r["entrezGeneId"], str(r["entrezGeneId"]))
        rows.setdefault(pid, {})[gene] = float(r["value"])
    return pd.DataFrame.from_dict(rows, orient="index")


def _resolve_entrez_ids(base_url: str, symbols: list[str]) -> dict[int, str]:
    resp = _post_json(f"{base_url}/genes/fetch", symbols)
    return {int(g["entrezGeneId"]): str(g["hugoGeneSymbol"]) for g in resp}


def fetch_cbioportal_glioma(
    study_id: str = "lgggbm_tcga_pub",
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
    profile_ids = {p["molecularProfileId"]: p for p in profiles}

    def _pick(substrs: tuple[str, ...]) -> str | None:
        for pid in profile_ids:
            low = pid.lower()
            if all(s in low for s in substrs):
                return pid
        return None

    sample_list_id = f"{study_id}_all"
    clinical_raw = _fetch_clinical(base_url, study_id)

    # Map common TCGA clinical attributes to standardized columns.
    clin = pd.DataFrame(index=clinical_raw.index)
    if "AGE" in clinical_raw.columns:
        clin["age"] = pd.to_numeric(clinical_raw["AGE"], errors="coerce")
    elif "DIAGNOSIS_AGE" in clinical_raw.columns:
        clin["age"] = pd.to_numeric(clinical_raw["DIAGNOSIS_AGE"], errors="coerce")
    else:
        clin["age"] = np.nan

    if "SEX" in clinical_raw.columns:
        clin["sex"] = clinical_raw["SEX"].str.upper().map({"MALE": 1.0, "FEMALE": 0.0}).fillna(0.5)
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
    rna_pid = _pick(("rna_seq", "mrna")) or _pick(("mrna",))
    meth_pid = _pick(("methylation", "hm450")) or _pick(("methylation",))
    cnv_pid = _pick(("gistic",)) or _pick(("cna",))
    mut_pid = _pick(("mutation",))

    if rna_pid:
        modalities["rna"] = _fetch_molecular_profile_matrix(
            base_url, rna_pid, sample_list_id, entrez_ids, gene_map
        )
    if meth_pid:
        modalities["methylation"] = _fetch_molecular_profile_matrix(
            base_url, meth_pid, sample_list_id, entrez_ids, gene_map
        )
    if cnv_pid:
        modalities["cnv"] = _fetch_molecular_profile_matrix(
            base_url, cnv_pid, sample_list_id, entrez_ids, gene_map
        )
    if mut_pid:
        modalities["mutation"] = _fetch_molecular_profile_matrix(
            base_url, mut_pid, sample_list_id, entrez_ids, gene_map, binary_mutation=True
        )

    # Derive IDH1 mutation endpoint from mutation profile when clinical column is absent,
    # and DROP IDH1/IDH2 from the mutation predictor matrix to prevent circular target leakage!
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
    clin["batch"] = clinical_raw.get("TSS_CODE", pd.Series("TCGA", index=clin.index)).fillna("TCGA")

    if exclude_patient_ids:
        clin = clin[~clin.index.isin(exclude_patient_ids)]

    cohort = harmonize_cohort(name=study_id, clinical=clin, modalities=modalities)
    cohort.metadata["derived_idh_from_mutation"] = derived_from_mutation
    if save_dir is not None:
        cohort.save(save_dir)
    return cohort
