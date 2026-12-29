"""Curated WHO 2021 glioma driver genes and biological pathway modules."""

from __future__ import annotations

# Canonical WHO 2021 CNS glioma molecular drivers and diagnostic markers.
GLIOMA_DRIVERS: list[str] = [
    "IDH1",
    "IDH2",
    "TP53",
    "ATRX",
    "CIC",
    "FUBP1",
    "NOTCH1",
    "EGFR",
    "PTEN",
    "CDKN2A",
    "CDKN2B",
    "CDK4",
    "PDGFRA",
    "MGMT",
    "TERT",
    "PIK3CA",
    "NF1",
    "MDM2",
    "RB1",
    "MYC",
    "BRAF",
    "SOX2",
    "OLIG2",
    "CHI3L1",
    "MET",
    "CD44",
    "GFAP",
    "VEGFA",
    "VIM",
    "NES",
]

# Functional glioma pathways for hypergeometric over-representation enrichment.
GLIOMA_PATHWAYS: dict[str, list[str]] = {
    "IDH_Oncometabolite_CIMP": [
        "IDH1",
        "IDH2",
        "TET2",
        "MGMT",
        "DNMT3A",
        "SLC2A1",
        "OLIG2",
        "SOX2",
    ],
    "Oligodendroglioma_1p19q": [
        "CIC",
        "FUBP1",
        "NOTCH1",
        "TERT",
        "OLIG2",
        "MAP2",
        "ZBTB20",
        "DNALI1",
    ],
    "RTK_RAS_PI3K_Signaling": [
        "EGFR",
        "PDGFRA",
        "PTEN",
        "PIK3CA",
        "NF1",
        "MET",
        "BRAF",
        "AKT1",
        "MYC",
    ],
    "p53_Cell_Cycle_RB": [
        "TP53",
        "CDKN2A",
        "CDKN2B",
        "CDK4",
        "MDM2",
        "RB1",
        "CCND1",
        "E2F1",
    ],
    "Chromatin_Telomere_Maintenance": [
        "ATRX",
        "TERT",
        "DAXX",
        "H3F3A",
        "SETD2",
        "SMARCB1",
    ],
    "Mesenchymal_Angiogenesis_Hypoxia": [
        "CHI3L1",
        "CD44",
        "VEGFA",
        "VIM",
        "NES",
        "GFAP",
        "HIF1A",
        "STAT3",
    ],
}


def strip_omic_prefix(feature_name: str) -> str:
    """Return the bare gene symbol from a modality-prefixed feature name."""
    if "__" in feature_name:
        return feature_name.split("__", 1)[1]
    return feature_name


def known_driver_set() -> set[str]:
    """Return uppercase set of canonical glioma driver gene symbols."""
    return {g.upper() for g in GLIOMA_DRIVERS}
