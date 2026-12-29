"""Classification and right-censored survival evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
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


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute binned Expected Calibration Error (ECE; lower is better calibrated)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y[mask]) - np.mean(p[mask])))
    return float(ece)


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
        "ece": expected_calibration_error(y, p),
        "cal_slope": slope,
        "cal_intercept": intercept,
    }


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Compute exact Harrell's concordance index (matches lifelines, handles all ties).

    Higher predicted risk corresponds to shorter expected survival time.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk, dtype=float)
    if e.sum() == 0 or len(t) < 2:
        return 0.5
    try:
        return float(concordance_index(t, -r, e))
    except ZeroDivisionError:
        return 0.5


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
        g_h = float(max(km_c.predict(h), 0.05))
        g_t = np.maximum(np.asarray(km_c.predict(t), dtype=float), 0.05)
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

    case_weights = 1.0 / np.maximum(np.asarray(km_c.predict(t[cases]), dtype=float), 0.05)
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


def check_proportional_hazards(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
) -> dict[str, float | bool]:
    """Run Schoenfeld-residual test on a continuous risk score (p >= 0.05 supports PH)."""
    df = pd.DataFrame(
        {
            "time": np.asarray(time, dtype=float),
            "event": np.asarray(event, dtype=int),
            "risk": np.asarray(risk, dtype=float),
        }
    )
    if df["event"].sum() < 10 or df["risk"].std() < 1e-8:
        return {"test_statistic": 0.0, "p_value": 1.0, "ph_supported": True}
    try:
        from lifelines.statistics import proportional_hazard_test

        cph = CoxPHFitter(penalizer=0.01)
        cph.fit(df, duration_col="time", event_col="event")
        res = proportional_hazard_test(cph, df, time_transform="rank")
        p_val = float(res.summary.loc["risk", "p"])
        stat = float(res.summary.loc["risk", "test_statistic"])
        return {"test_statistic": stat, "p_value": p_val, "ph_supported": bool(p_val >= 0.05)}
    except Exception:
        return {"test_statistic": float("nan"), "p_value": float("nan"), "ph_supported": False}


def subgroup_performance_audit(
    clinical: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    time: np.ndarray | None = None,
    event: np.ndarray | None = None,
    risk: np.ndarray | None = None,
) -> pd.DataFrame:
    """Audit model fairness across sex and median-split age strata (FDA/HAI style)."""
    groups: dict[str, np.ndarray] = {}
    if "sex" in clinical.columns:
        sex = pd.to_numeric(clinical["sex"], errors="coerce").to_numpy()
        groups["sex_female"] = sex == 0.0
        groups["sex_male"] = sex == 1.0
    if "age" in clinical.columns:
        age = pd.to_numeric(clinical["age"], errors="coerce").to_numpy()
        med = float(np.nanmedian(age))
        groups[f"age_lt_{med:.0f}"] = age < med
        groups[f"age_ge_{med:.0f}"] = age >= med

    rows = []
    for label, mask in groups.items():
        n_g = int(np.sum(mask))
        if n_g < 15:
            continue
        yt, yp = np.asarray(y_true)[mask], np.asarray(y_prob)[mask]
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else float("nan")
        c_idx = float("nan")
        if time is not None and event is not None and risk is not None:
            c_idx = harrell_c_index(np.asarray(time)[mask], np.asarray(event)[mask], np.asarray(risk)[mask])
        rows.append({"subgroup": label, "n_patients": n_g, "idh_roc_auc": auc, "os_c_index": c_idx})
    return pd.DataFrame(rows)
