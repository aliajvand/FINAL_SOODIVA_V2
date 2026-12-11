"""Unified evaluation metrics for forecasting, conformal intervals, classification, uplift, and cash margin."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_wape(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Weighted Absolute Percentage Error (zero-safe)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum(np.abs(yt)))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(np.abs(yt - yp)) / denom)


def compute_bias(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Signed normalized forecast bias (positive = over-forecast)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum(np.abs(yt)))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(yp - yt) / denom)


def compute_smape(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Symmetric Mean Absolute Percentage Error (zero-safe, in [0, 2])."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    denom = np.abs(yt) + np.abs(yp) + 1e-9
    return float(np.mean(2.0 * np.abs(yt - yp) / denom))


def compute_pinball_loss(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    quantile: float,
) -> float:
    """Asymmetric quantile (pinball) loss for quantile level q in (0, 1)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    q = float(np.clip(quantile, 1e-4, 1.0 - 1e-4))
    err = yt - yp
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def compute_cqr_coverage(
    y_true: np.ndarray | list[float],
    p10: np.ndarray | list[float],
    p90: np.ndarray | list[float],
    p50: np.ndarray | list[float] | None = None,
) -> dict[str, float]:
    """Compute conformal coverage %, relative P10-P90 band width %, non-crossing violations, and pinball losses."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(p10, dtype=np.float64)
    hi = np.asarray(p90, dtype=np.float64)
    if yt.size == 0:
        return {
            "coverage_pct": 0.0,
            "mean_band_width_pct": 0.0,
            "median_band_width_pct": 0.0,
            "non_crossing_violations": 0,
            "pinball_p10": 0.0,
            "pinball_p90": 0.0,
        }

    coverage_pct = float(np.mean((yt >= lo) & (yt <= hi)) * 100.0)
    if p50 is not None:
        mid = np.asarray(p50, dtype=np.float64)
        violations = int(np.sum((lo > mid + 1e-9) | (mid > hi + 1e-9) | (lo > hi + 1e-9)))
        scale_ref = np.maximum(np.abs(mid), 1e-6)
    else:
        violations = int(np.sum(lo > hi + 1e-9))
        scale_ref = np.maximum(np.abs(0.5 * (lo + hi)), 1e-6)

    rel_width_pct = ((hi - lo) / scale_ref) * 100.0
    return {
        "coverage_pct": round(coverage_pct, 2),
        "mean_band_width_pct": round(float(np.mean(rel_width_pct)), 2),
        "median_band_width_pct": round(float(np.median(rel_width_pct)), 2),
        "non_crossing_violations": violations,
        "pinball_p10": round(compute_pinball_loss(yt, lo, 0.10), 4),
        "pinball_p90": round(compute_pinball_loss(yt, hi, 0.90), 4),
    }


def compute_auc_pr(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
) -> dict[str, float]:
    """Compute ROC-AUC and PR-AUC safely when single-class edge cases occur."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.size == 0 or len(np.unique(yt)) < 2:
        base_rate = float(np.mean(yt)) if yt.size > 0 else 0.0
        return {"roc_auc": 0.5, "pr_auc": round(base_rate, 4)}
    return {
        "roc_auc": round(float(roc_auc_score(yt, ys)), 4),
        "pr_auc": round(float(average_precision_score(yt, ys)), 4),
    }


def compute_uplift_qini(
    cate: np.ndarray | list[float],
    treatment: np.ndarray | list[int],
    outcome: np.ndarray | list[float],
    top_frac: float = 0.30,
) -> dict[str, float]:
    """Compute top-k uplift, ATE, Qini AUC, and AUUC over CATE-ranked observations."""
    tau = np.asarray(cate, dtype=np.float64)
    t = np.asarray(treatment, dtype=np.int32)
    y = np.asarray(outcome, dtype=np.float64)
    n = len(tau)
    if n == 0:
        return {"top_k_uplift": 0.0, "ate": 0.0, "qini_auc": 0.0, "auuc": 0.0}

    order = np.argsort(-tau, kind="mergesort")
    t_s = t[order]
    y_s = y[order]

    k = max(1, min(n, int(round(n * float(top_frac)))))
    m1_k = float(y_s[:k][t_s[:k] == 1].mean()) if np.any(t_s[:k] == 1) else 0.0
    m0_k = float(y_s[:k][t_s[:k] == 0].mean()) if np.any(t_s[:k] == 0) else 0.0
    top_k_uplift = m1_k - m0_k

    m1_all = float(y_s[t_s == 1].mean()) if np.any(t_s == 1) else 0.0
    m0_all = float(y_s[t_s == 0].mean()) if np.any(t_s == 0) else 0.0
    ate = m1_all - m0_all

    # Cumulative Qini curve across 20 quantile bins
    n_bins = min(20, n)
    edges = np.linspace(0, n, n_bins + 1, dtype=int)
    qini_vals = [0.0]
    auuc_vals = [0.0]
    cum_nt = 0.0
    cum_nc = 0.0
    cum_yt = 0.0
    cum_yc = 0.0
    for b in range(n_bins):
        s_i, e_i = int(edges[b]), int(edges[b + 1])
        tb = t_s[s_i:e_i]
        yb = y_s[s_i:e_i]
        cum_nt += float(np.sum(tb == 1))
        cum_nc += float(np.sum(tb == 0))
        cum_yt += float(np.sum(yb[tb == 1]))
        cum_yc += float(np.sum(yb[tb == 0]))
        if cum_nt > 0 and cum_nc > 0:
            q_val = cum_yt - cum_yc * (cum_nt / cum_nc)
            u_val = (cum_yt / cum_nt - cum_yc / cum_nc) * ((e_i) / n)
        else:
            q_val = 0.0
            u_val = 0.0
        qini_vals.append(q_val)
        auuc_vals.append(u_val)

    x_grid = np.linspace(0.0, 1.0, len(qini_vals))
    rand_qini = x_grid * qini_vals[-1]
    qini_auc = float(np.trapezoid(np.asarray(qini_vals) - rand_qini, x_grid)) / max(1.0, float(n))
    auuc = float(np.trapezoid(np.asarray(auuc_vals), x_grid))
    return {
        "top_k_uplift": round(top_k_uplift, 5),
        "ate": round(ate, 5),
        "qini_auc": round(qini_auc, 6),
        "auuc": round(auuc, 5),
    }


def compute_cash_margin_metrics(
    revenue: np.ndarray | list[float] | float,
    cogs: np.ndarray | list[float] | float,
    baseline_margin: float | None = None,
    cash_share_pct: np.ndarray | list[float] | float | None = None,
    check_maturity_days: np.ndarray | list[float] | float | None = None,
    monthly_discount_rate: float = 0.03,
) -> dict[str, float]:
    """Compute gross margin, margin %, net lift %, and check-maturity NPV-adjusted cash margin."""
    rev = np.asarray(revenue, dtype=np.float64)
    cost = np.asarray(cogs, dtype=np.float64)
    tot_rev = float(np.sum(rev))
    tot_cogs = float(np.sum(cost))
    gross_margin = tot_rev - tot_cogs
    margin_pct = (gross_margin / (abs(tot_rev) + 1e-9)) * 100.0

    if cash_share_pct is not None and check_maturity_days is not None:
        cs = np.clip(np.asarray(cash_share_pct, dtype=np.float64) / 100.0, 0.0, 1.0)
        mat = np.maximum(0.0, np.asarray(check_maturity_days, dtype=np.float64))
        disc = np.power(1.0 + max(0.0, float(monthly_discount_rate)), -(mat / 30.0))
        realized_rev = rev * (cs + (1.0 - cs) * disc)
        cash_npv_margin = float(np.sum(realized_rev - cost))
    else:
        cash_npv_margin = gross_margin

    lift_pct = (
        ((gross_margin - float(baseline_margin)) / (abs(float(baseline_margin)) + 1e-9)) * 100.0
        if baseline_margin is not None
        else 0.0
    )
    return {
        "total_revenue": round(tot_rev, 2),
        "total_cogs": round(tot_cogs, 2),
        "gross_margin": round(gross_margin, 2),
        "margin_pct": round(margin_pct, 2),
        "net_margin_lift_pct": round(lift_pct, 2),
        "cash_npv_margin": round(cash_npv_margin, 2),
    }
