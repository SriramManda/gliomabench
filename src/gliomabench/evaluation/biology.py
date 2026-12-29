"""Hypergeometric pathway enrichment against curated glioma biology modules."""

from __future__ import annotations

import pandas as pd
from scipy import stats

from gliomabench.data.drivers import GLIOMA_PATHWAYS, strip_omic_prefix
from gliomabench.evaluation.stat_tests import bh_fdr


def pathway_enrichment(
    selected_features: list[str],
    universe_features: list[str],
) -> pd.DataFrame:
    """Test over-representation of curated glioma pathways in selected biomarkers."""
    selected = {strip_omic_prefix(f).upper() for f in selected_features}
    universe = {strip_omic_prefix(f).upper() for f in universe_features} | selected
    M = len(universe)
    N = len(selected)

    rows = []
    for pathway, genes in GLIOMA_PATHWAYS.items():
        p_set = {g.upper() for g in genes} & universe
        n = len(p_set)
        overlap = sorted(selected & p_set)
        k = len(overlap)
        if n == 0 or M == 0:
            continue
        p_val = float(stats.hypergeom.sf(k - 1, M, n, N)) if k > 0 else 1.0
        rows.append(
            {
                "pathway": pathway,
                "overlap_count": k,
                "pathway_size": n,
                "expected": round(N * n / max(M, 1), 2),
                "p_value": p_val,
                "genes": ", ".join(overlap),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_q"] = bh_fdr(out["p_value"].to_numpy())
        out = out.sort_values(["fdr_q", "p_value"]).reset_index(drop=True)
    return out
