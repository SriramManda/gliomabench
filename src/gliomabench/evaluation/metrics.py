"""Classification and right-censored survival evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)


def calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Estimate logistic recalibration slope and intercept (ideal: slope=1, intercept=0)."""
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-5, 1.0 - 1e-5)
    logit_p = np.log(p / (1.0 - p)).reshape(-1, 1)
    y = np.asarray(y_true, dtype=int)
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logit_p, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute comprehensive discrimination and calibration metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    pred = (p >= threshold).astype(int)
    slope, intercept = calibration_slope_intercept(y, p)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "cal_slope": slope,
        "cal_intercept": intercept,
    }


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Compute exact Harrell's concordance index (higher risk = shorter expected survival)."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk, dtype=float)
    n = len(t)
    concordant = 0.0
    permissible = 0.0

    for i in range(n):
        if e[i] != 1:
            continue
        # Compare subject i against subjects j with strictly later follow-up time.
        later = t > t[i]
        if not np.any(later):
            continue
        diff = r[i] - r[later]
        permissible += float(np.sum(later))
        concordant += float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))

    return float(concordant / permissible) if permissible > 0 else 0.5


def _estimate_censoring_km(time: np.ndarray, event: np.ndarray) -> KaplanMeierFitter:
    """Fit Kaplan-Meier estimator on the censoring distribution G(t) = P(C > t)."""
    km = KaplanMeierFitter()
    km.fit(durations=np.asarray(time, dtype=float), event_observed=(1 - np.asarray(event, dtype=int)))
    return km


def _breslow_survival_probs(
    train_time: np.ndarray,
    train_event: np.ndarray,
    train_risk: np.ndarray,
    eval_risk: np.ndarray,
    horizons: list[float],
) -> np.ndarray:
    """Convert Cox-like linear predictor risk scores to S(t|x) via Breslow baseline hazard."""
    t_tr = np.asarray(train_time, dtype=float)
    e_tr = np.asarray(train_event, dtype=float)
    r_tr = np.clip(np.asarray(train_risk, dtype=float), -20.0, 20.0)
    r_ev = np.clip(np.asarray(eval_risk, dtype=float), -20.0, 20.0)

    event_times = np.unique(t_tr[e_tr == 1])
    cum_haz = []
    running = 0.0
    for et in event_times:
        d = float(np.sum((t_tr == et) & (e_tr == 1)))
        risk_set = float(np.sum(np.exp(r_tr[t_tr >= et])))
        running += d / max(risk_set, 1e-12)
        cum_haz.append(running)
    cum_haz_arr = np.asarray(cum_haz, dtype=float)

    surv_mat = np.ones((len(r_ev), len(horizons)), dtype=float)
    for j, h in enumerate(horizons):
        idx = np.searchsorted(event_times, h, side="right") - 1
        h0 = cum_haz_arr[idx] if idx >= 0 else 0.0
        surv_mat[:, j] = np.exp(-h0 * np.exp(r_ev))
    return np.clip(surv_mat, 1e-6, 1.0 - 1e-6)


def integrated_brier_score(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    horizons: list[float] | None = None,
    ref_time: np.ndarray | None = None,
    ref_event: np.ndarray | None = None,
    ref_risk: np.ndarray | None = None,
) -> float:
    """Compute IPCW Integrated Brier Score across valid time horizons."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk, dtype=float)
    if horizons is None:
        horizons = list(np.quantile(t[e == 1], np.linspace(0.15, 0.85, 8)))

    valid_h = [float(h) for h in horizons if float(np.min(t)) < float(h) < float(np.max(t))]
    if not valid_h:
        return 0.25

    t_ref = t if ref_time is None else np.asarray(ref_time, dtype=float)
    e_ref = e if ref_event is None else np.asarray(ref_event, dtype=int)
    r_ref = r if ref_risk is None else np.asarray(ref_risk, dtype=float)

    surv_probs = _breslow_survival_probs(t_ref, e_ref, r_ref, r, valid_h)
    km_c = _estimate_censoring_km(t_ref, e_ref)

    briers: list[float] = []
    for j, h in enumerate(valid_h):
        g_h = float(max(km_c.predict(h), 1e-3))
        g_t = np.maximum(np.asarray(km_c.predict(t), dtype=float), 1e-3)
        died_before = (t <= h) & (e == 1)
        alive_after = t > h
        term1 = np.where(died_before, (0.0 - surv_probs[:, j]) ** 2 / g_t, 0.0)
        term2 = np.where(alive_after, (1.0 - surv_probs[:, j]) ** 2 / g_h, 0.0)
        briers.append(float(np.mean(term1 + term2)))
    return float(np.mean(briers))


def time_dependent_auc(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    horizon: float,
    ref_time: np.ndarray | None = None,
    ref_event: np.ndarray | None = None,
) -> float:
    """Estimate IPCW-weighted cumulative/dynamic AUC at a fixed clinical horizon.

    Weights cases (T <= h, event=1) by 1 / G(T_i) where G is the censoring
    Kaplan-Meier estimator fit strictly on the reference (training) cohort.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk, dtype=float)
    cases = (t <= horizon) & (e == 1)
    controls = t > horizon
    if cases.sum() < 2 or controls.sum() < 2:
        return float("nan")

    t_ref = t if ref_time is None else np.asarray(ref_time, dtype=float)
    e_ref = e if ref_event is None else np.asarray(ref_event, dtype=int)
    km_c = _estimate_censoring_km(t_ref, e_ref)

    case_weights = 1.0 / np.maximum(np.asarray(km_c.predict(t[cases]), dtype=float), 1e-3)
    ctrl_weights = np.ones(int(controls.sum()), dtype=float)
    y_bin = np.concatenate([np.ones(int(cases.sum())), np.zeros(int(controls.sum()))])
    scores = np.concatenate([r[cases], r[controls]])
    weights = np.concatenate([case_weights, ctrl_weights])
    return float(roc_auc_score(y_bin, scores, sample_weight=weights))


def logrank_risk_split(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> dict[str, float]:
    """Stratify patients at median risk into high/low groups and compute log-rank test."""
    cutoff = float(np.median(risk))
    high = risk >= cutoff
    low = ~high
    if high.sum() < 2 or low.sum() < 2:
        return {"logrank_stat": 0.0, "logrank_p": 1.0}
    res = logrank_test(time[high], time[low], event_observed_A=event[high], event_observed_B=event[low])
    return {"logrank_stat": float(res.test_statistic), "logrank_p": float(res.p_value)}


def survival_metrics(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    horizons: list[int] | None = None,
    ref_time: np.ndarray | None = None,
    ref_event: np.ndarray | None = None,
    ref_risk: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute survival discrimination, IPCW calibration, and stratification metrics.

    When evaluating an external validation cohort, pass ref_time/ref_event/ref_risk
    from the discovery cohort so baseline hazard and censoring KM never leak.
    """
    hz = horizons or [365, 1095, 1825]
    c_idx = harrell_c_index(time, event, risk)
    ibs = integrated_brier_score(
        time,
        event,
        risk,
        horizons=[float(h) for h in hz],
        ref_time=ref_time,
        ref_event=ref_event,
        ref_risk=ref_risk,
    )
    lr = logrank_risk_split(time, event, risk)
    out: dict[str, Any] = {
        "c_index": c_idx,
        "ibs": ibs,
        "logrank_stat": lr["logrank_stat"],
        "logrank_p": lr["logrank_p"],
    }
    for h in hz:
        yr = round(h / 365.0)
        out[f"auc_{yr}y"] = time_dependent_auc(
            time, event, risk, float(h), ref_time=ref_time, ref_event=ref_event
        )
    return out
