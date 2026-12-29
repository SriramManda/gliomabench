"""Formal biostatistical tests: DeLong, paired bootstrap CIs, BH-FDR, DCA, screening."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from gliomabench.models.survival import _fit_ridge_cox


def bh_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Apply Benjamini-Hochberg False Discovery Rate correction."""
    p = np.asarray(p_values, dtype=float)
    if len(p) == 0:
        return np.array([], dtype=float)
    safe_p = np.clip(np.nan_to_num(p, nan=1.0), 0.0, 1.0)
    _, q, _, _ = multipletests(safe_p, method="fdr_bh")
    return np.asarray(q, dtype=float)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = midranks
    return out


def _fast_delong(preds_sorted: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong covariance estimator for paired ROC-AUCs."""
    m = label_1_count
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(preds_sorted[r])

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def delong_roc_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, float]:
    """Two-sided paired DeLong test comparing ROC-AUC of model A vs model B."""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    order = np.argsort(-y)
    m = int(np.sum(y == 1))
    preds_sorted = np.vstack([a[order], b[order]])
    aucs, cov = _fast_delong(preds_sorted, m)
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff, "z": 0.0, "p_value": 1.0}
    z = diff / float(np.sqrt(var_diff))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff, "z": float(z), "p_value": p}


def paired_bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray | None = None,
    n_resamples: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bootstrap 95% CI for a metric or paired difference (A - B).

    Degenerate resamples (e.g., single-class draws) are skipped instead of
    replaced with the point estimate to avoid artificially narrowing CIs.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y = np.asarray(y_true)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float) if pred_b is not None else None

    point = float(metric_fn(y, a)) if b is None else float(metric_fn(y, a) - metric_fn(y, b))
    valid_samples: list[float] = []
    max_attempts = int(n_resamples * 1.25) + 10
    for _ in range(max_attempts):
        if len(valid_samples) >= n_resamples:
            break
        idx = rng.integers(0, n, size=n)
        try:
            val = (
                float(metric_fn(y[idx], a[idx]))
                if b is None
                else float(metric_fn(y[idx], a[idx]) - metric_fn(y[idx], b[idx]))
            )
            if np.isfinite(val):
                valid_samples.append(val)
        except ValueError:
            continue

    if len(valid_samples) < 10:
        return {"estimate": point, "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    samples = np.asarray(valid_samples, dtype=float)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    if b is not None:
        # Two-sided bootstrap p-value testing H0: diff == 0.
        p_pos = float(np.mean(samples >= 0.0))
        p_neg = float(np.mean(samples <= 0.0))
        p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    else:
        p_val = float("nan")

    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi), "p_value": p_val}


def decision_curve_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute clinical Decision Curve Analysis net benefit vs Treat-All / Treat-None."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    n = len(y)
    prev = float(np.mean(y))
    ths = thresholds or [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    rows = []
    for pt in ths:
        odds = pt / (1.0 - pt)
        pred_pos = p >= pt
        tp = float(np.sum((pred_pos) & (y == 1)))
        fp = float(np.sum((pred_pos) & (y == 0)))
        nb_model = tp / n - (fp / n) * odds
        nb_all = prev - (1.0 - prev) * odds
        rows.append(
            {
                "threshold": float(pt),
                "net_benefit_model": float(nb_model),
                "net_benefit_all": float(nb_all),
                "net_benefit_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def univariate_classification_screen(
    modalities: dict[str, pd.DataFrame],
    y: np.ndarray,
) -> pd.DataFrame:
    """Run Welch t-test biomarker screen across all omics features with BH-FDR."""
    y_arr = np.asarray(y, dtype=int)
    rows = []
    for mod, df in modalities.items():
        arr = df.to_numpy(dtype=float)
        cols = list(df.columns)
        for j, feat in enumerate(cols):
            x = arr[:, j]
            g1 = x[(y_arr == 1) & np.isfinite(x)]
            g0 = x[(y_arr == 0) & np.isfinite(x)]
            if len(g1) < 5 or len(g0) < 5 or (np.std(g1) + np.std(g0) < 1e-12):
                continue
            stat, p = stats.ttest_ind(g1, g0, equal_var=False)
            pooled = np.sqrt(0.5 * (np.var(g1, ddof=1) + np.var(g0, ddof=1)) + 1e-12)
            effect = float((np.mean(g1) - np.mean(g0)) / pooled)
            rows.append(
                {
                    "feature": feat,
                    "modality": mod,
                    "gene": feat.split("__", 1)[1] if "__" in feat else feat,
                    "cohens_d": effect,
                    "t_stat": float(stat),
                    "p_value": float(p),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_q"] = bh_fdr(out["p_value"].to_numpy())
        out = out.sort_values(["fdr_q", "p_value"]).reset_index(drop=True)
    return out


def univariate_survival_screen(
    modalities: dict[str, pd.DataFrame],
    time: np.ndarray,
    event: np.ndarray,
) -> pd.DataFrame:
    """Run fast univariate Cox PH screen across omics features with BH-FDR."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    rows = []
    for mod, df in modalities.items():
        arr = df.to_numpy(dtype=float)
        cols = list(df.columns)
        for j, feat in enumerate(cols):
            x = arr[:, j].copy()
            valid = np.isfinite(x)
            if valid.sum() < 20 or np.std(x[valid]) < 1e-8:
                continue
            x_v = (x[valid] - np.mean(x[valid])) / (np.std(x[valid]) + 1e-12)
            t_v, e_v = t[valid], e[valid]
            if e_v.sum() < 5:
                continue
            beta = float(_fit_ridge_cox(x_v[:, None], t_v, e_v, l2_penalty=0.5)[0])
            # Approximate Wald z-score via partial-likelihood Fisher information.
            order = np.argsort(-t_v, kind="mergesort")
            xs, es = x_v[order], e_v[order].astype(float)
            exp_eta = np.exp(np.clip(xs * beta, -20.0, 20.0))
            s0 = np.cumsum(exp_eta) + 1e-15
            s1 = np.cumsum(xs * exp_eta)
            s2 = np.cumsum((xs**2) * exp_eta)
            info = float(np.sum(es * (s2 / s0 - (s1 / s0) ** 2))) + 1e-12
            se = float(1.0 / np.sqrt(max(info, 1e-8)))
            z = beta / se
            p = float(2.0 * stats.norm.sf(abs(z)))
            rows.append(
                {
                    "feature": feat,
                    "modality": mod,
                    "gene": feat.split("__", 1)[1] if "__" in feat else feat,
                    "log_hr": beta,
                    "hr": float(np.exp(np.clip(beta, -5.0, 5.0))),
                    "z_stat": float(z),
                    "p_value": p,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_q"] = bh_fdr(out["p_value"].to_numpy())
        out = out.sort_values(["fdr_q", "p_value"]).reset_index(drop=True)
    return out
