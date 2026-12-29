"""Unit tests for biostatistical tests, survival metrics, stability, and enrichment."""

from __future__ import annotations

import numpy as np

from gliomabench.evaluation.biology import pathway_enrichment
from gliomabench.evaluation.metrics import harrell_c_index, integrated_brier_score
from gliomabench.evaluation.stability import (
    driver_gene_recall,
    jaccard_stability,
    kuncheva_stability,
)
from gliomabench.evaluation.stat_tests import bh_fdr, decision_curve_analysis, delong_roc_test


def test_delong_identical_and_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    strong = y + rng.normal(0, 0.35, size=200)
    weak = rng.normal(0, 1.0, size=200)

    same = delong_roc_test(y, strong, strong)
    assert np.isclose(same["diff"], 0.0)
    assert np.isclose(same["p_value"], 1.0)

    diff = delong_roc_test(y, strong, weak)
    assert diff["diff"] > 0.25
    assert diff["p_value"] < 1e-4


def test_bh_fdr_bounds_and_order():
    p = np.array([0.001, 0.01, 0.04, 0.2, 0.8])
    q = bh_fdr(p)
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(q >= p - 1e-12)
    assert np.all(np.diff(q) >= -1e-12)


def test_harrell_c_index_exact_cases():
    time = np.array([10.0, 20.0, 30.0, 40.0])
    event = np.array([1, 1, 1, 1])
    perfect_risk = np.array([4.0, 3.0, 2.0, 1.0])
    inverse_risk = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(harrell_c_index(time, event, perfect_risk), 1.0)
    assert np.isclose(harrell_c_index(time, event, inverse_risk), 0.0)


def test_integrated_brier_score_valid_range():
    rng = np.random.default_rng(5)
    time = rng.exponential(500.0, size=100) + 10.0
    event = rng.integers(0, 2, size=100)
    risk = -0.001 * time + rng.normal(0, 0.3, size=100)
    ibs = integrated_brier_score(time, event, risk)
    assert 0.0 <= ibs <= 0.5


def test_stability_and_driver_recall():
    sets = [{"rna__IDH1", "rna__TP53", "rna__A"}, {"rna__IDH1", "rna__TP53", "rna__B"}]
    assert np.isclose(jaccard_stability(sets), 0.5)
    assert 0.0 < kuncheva_stability(sets, total_features=100) < 1.0
    assert driver_gene_recall(["rna__IDH1", "meth__MGMT", "rna__NOISE_001"]) > 0.0


def test_dca_and_pathway_enrichment():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    dca = decision_curve_analysis(y, p, thresholds=[0.3, 0.5])
    assert len(dca) == 2
    assert (dca["net_benefit_model"] > dca["net_benefit_none"]).all()

    enr = pathway_enrichment(
        ["rna__EGFR", "rna__PTEN", "rna__PDGFRA", "rna__PIK3CA"],
        [f"rna__NOISE_{i}" for i in range(100)] + ["rna__EGFR", "rna__PTEN", "rna__PDGFRA", "rna__PIK3CA"],
    )
    assert not enr.empty
    assert enr.iloc[0]["pathway"] == "RTK_RAS_PI3K_Signaling"
    assert enr.iloc[0]["fdr_q"] < 0.05
