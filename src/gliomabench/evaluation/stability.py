"""Biomarker stability (Jaccard, Kuncheva), driver recall, and consensus ranking."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from gliomabench.data.drivers import known_driver_set, strip_omic_prefix


def jaccard_stability(feature_sets: list[set[str]]) -> float:
    """Average pairwise Jaccard similarity across CV-fold biomarker sets."""
    if len(feature_sets) < 2:
        return 1.0
    vals = []
    for a, b in itertools.combinations(feature_sets, 2):
        union = len(a | b)
        vals.append(len(a & b) / union if union > 0 else 1.0)
    return float(np.mean(vals))


def kuncheva_stability(feature_sets: list[set[str]], total_features: int) -> float:
    """Chance-corrected Kuncheva stability index in [-1, 1] for equal-size top-k sets."""
    if len(feature_sets) < 2:
        return 1.0
    k = len(feature_sets[0])
    n = int(total_features)
    if k == 0 or k >= n:
        return 0.0
    denom = k - (k * k) / n
    if abs(denom) < 1e-12:
        return 0.0
    vals = []
    for a, b in itertools.combinations(feature_sets, 2):
        inter = len(a & b)
        vals.append((inter - (k * k) / n) / denom)
    return float(np.mean(vals))


def driver_gene_recall(features: list[str] | set[str]) -> float:
    """Fraction of canonical WHO glioma driver genes captured by a selected panel."""
    drivers = known_driver_set()
    genes = {strip_omic_prefix(f).upper() for f in features}
    return float(len(genes & drivers) / max(len(drivers), 1))


def driver_precision(features: list[str] | set[str]) -> float:
    """Fraction of selected unique genes that are canonical WHO glioma drivers."""
    drivers = known_driver_set()
    genes = {strip_omic_prefix(f).upper() for f in features}
    if not genes:
        return 0.0
    return float(len(genes & drivers) / len(genes))


def consensus_biomarkers(
    fold_weights: dict[str, list[dict[str, float]]],
    top_k: int = 25,
) -> pd.DataFrame:
    """Aggregate normalized biomarker ranks across all multi-omic models and CV folds."""
    stats_map: dict[str, dict[str, float]] = {}
    total_runs = 0

    for model_name, runs in fold_weights.items():
        if model_name.startswith("clinical"):
            continue
        for weights in runs:
            if not weights:
                continue
            total_runs += 1
            ordered = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
            max_w = ordered[0][1] if ordered[0][1] > 0 else 1.0
            top_set = {f for f, _ in ordered[:top_k]}
            for rank, (feat, val) in enumerate(ordered, start=1):
                entry = stats_map.setdefault(
                    feat, {"norm_sum": 0.0, "sel_count": 0.0, "rank_sum": 0.0, "seen": 0.0}
                )
                entry["norm_sum"] += float(val / max_w)
                entry["rank_sum"] += float(rank)
                entry["seen"] += 1.0
                if feat in top_set:
                    entry["sel_count"] += 1.0

    drivers = known_driver_set()
    rows = []
    for feat, st in stats_map.items():
        mod, gene = feat.split("__", 1) if "__" in feat else ("unknown", feat)
        rows.append(
            {
                "feature": feat,
                "modality": mod,
                "gene": gene,
                "is_known_driver": gene.upper() in drivers,
                "selection_freq": float(st["sel_count"] / max(total_runs, 1)),
                "mean_norm_weight": float(st["norm_sum"] / max(st["seen"], 1.0)),
                "mean_rank": float(st["rank_sum"] / max(st["seen"], 1.0)),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            ["selection_freq", "mean_norm_weight"], ascending=[False, False]
        ).reset_index(drop=True)
    return df
