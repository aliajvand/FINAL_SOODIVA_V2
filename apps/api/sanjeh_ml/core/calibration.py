"""Reusable Conformalized Quantile Regression (CQR) and Bias-Corrected ACI calibration utilities."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def horizon_width_scale(horizon_days: int) -> tuple[float, float]:
    """Return (base_scale, step_growth_kappa) strictly increasing with horizon_days."""
    h = max(1, int(horizon_days))
    base_scale = 1.0 + 0.14 * math.log1p(h / 7.0)
    kappa = 0.24 * math.log1p(h / 7.0)
    return base_scale, kappa


def enforce_non_crossing_quantiles(
    q10: np.ndarray | list[float],
    p50: np.ndarray | list[float],
    q90: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort quantile triplets row-wise and clip lower bound >= 0 to guarantee zero crossings."""
    stacked = np.sort(
        np.vstack(
            [
                np.clip(np.asarray(q10, dtype=np.float64), 0.0, None),
                np.clip(np.asarray(p50, dtype=np.float64), 0.0, None),
                np.clip(np.asarray(q90, dtype=np.float64), 0.0, None),
            ]
        ),
        axis=0,
    )
    return stacked[0], stacked[1], stacked[2]


def calibrate_cqr_bc_aci(
    y_cal: np.ndarray,
    q10_cal: np.ndarray,
    p50_cal: np.ndarray,
    q90_cal: np.ndarray,
    horizon_days: int = 7,
    lead_days_cal: np.ndarray | None = None,
    alpha_target: float = 0.20,
    gamma: float = 0.04,
    bias_ema_lambda: float = 0.15,
) -> dict[str, Any]:
    """Horizon-adaptive normalized CQR + delayed-feedback Bias-Corrected ACI (BC-ACI)."""
    yt = np.asarray(y_cal, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return {
            "q_cqr": 0.10,
            "final_alpha": float(alpha_target),
            "bias_ema_final": 0.0,
            "cal_coverage_pct": 80.0,
            "mean_rel_band_width_pct": 24.0,
            "cqr_scores": np.array([0.10], dtype=np.float64),
        }

    q10_s, p50_s, q90_s = enforce_non_crossing_quantiles(q10_cal, p50_cal, q90_cal)

    # Delayed-feedback online EMA bias estimation (only observes residuals realized >= delay steps earlier)
    delay = max(1, min(int(horizon_days), max(1, n // 5)))
    ema_bias = 0.0
    p50_bc = np.copy(p50_s)
    q10_bc = np.copy(q10_s)
    q90_bc = np.copy(q90_s)
    for i in range(n):
        if i >= delay:
            res_past = float(yt[i - delay] - p50_s[i - delay])
            cap = 0.35 * max(1.0, float(p50_s[i - delay]))
            ema_bias = (1.0 - bias_ema_lambda) * ema_bias + bias_ema_lambda * float(np.clip(res_past, -cap, cap))
        shift = 0.50 * ema_bias
        p50_bc[i] = max(0.0, p50_s[i] + shift)
        q10_bc[i] = max(0.0, min(p50_bc[i], q10_s[i] + shift))
        q90_bc[i] = max(p50_bc[i], q90_s[i] + shift)

    base_scale, kappa = horizon_width_scale(horizon_days)
    if lead_days_cal is not None and len(lead_days_cal) == n:
        step_env = np.sqrt(1.0 + kappa * np.clip(np.asarray(lead_days_cal, dtype=np.float64) / max(1.0, float(horizon_days)), 0.0, 1.0))
    else:
        step_env = np.ones(n, dtype=np.float64)

    lo_pre = np.maximum(0.0, p50_bc - (p50_bc - q10_bc) * base_scale * step_env)
    hi_pre = p50_bc + (q90_bc - p50_bc) * base_scale * step_env
    scale_cal = np.maximum(hi_pre - lo_pre, np.maximum(0.10 * p50_bc, 1.0))

    cqr_scores = np.maximum((lo_pre - yt) / scale_cal, (yt - hi_pre) / scale_cal)
    q_level = min(0.99, math.ceil((n + 1) * (1.0 - alpha_target)) / max(1, n))
    q_cqr = max(-0.08, float(np.quantile(cqr_scores, q_level)))

    # Delayed-feedback ACI adaptation over calibration window
    alpha_t = float(alpha_target)
    lo_cal = np.zeros(n, dtype=np.float64)
    hi_cal = np.zeros(n, dtype=np.float64)
    errs: list[float] = []
    for i in range(n):
        if i >= delay:
            err_past = errs[i - delay]
            alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_past), 0.04, 0.38))
        q_lvl_t = float(np.clip(1.0 - alpha_t, 0.05, 0.96))
        q_adj_t = max(-0.08, float(np.quantile(cqr_scores, q_lvl_t)))
        lo_i = max(0.0, min(p50_bc[i], lo_pre[i] - q_adj_t * scale_cal[i]))
        hi_i = max(p50_bc[i], hi_pre[i] + q_adj_t * scale_cal[i])
        lo_cal[i] = lo_i
        hi_cal[i] = hi_i
        errs.append(1.0 if (yt[i] < lo_i or yt[i] > hi_i) else 0.0)

    cov_pct = float(np.mean((yt >= lo_cal) & (yt <= hi_cal)) * 100.0)
    rel_w = float(np.mean(((hi_cal - lo_cal) / np.maximum(p50_bc, 1e-6)) * 100.0))
    return {
        "q_cqr": round(q_cqr, 4),
        "final_alpha": round(alpha_t, 4),
        "bias_ema_final": round(ema_bias, 3),
        "cal_coverage_pct": round(cov_pct, 2),
        "mean_rel_band_width_pct": round(rel_w, 2),
        "cqr_scores": cqr_scores,
    }


def apply_delayed_aci_intervals(
    y_test: np.ndarray,
    q10_test: np.ndarray,
    p50_test: np.ndarray,
    q90_test: np.ndarray,
    cqr_scores: np.ndarray,
    test_dates: list[Any] | np.ndarray,
    horizon_days: int = 7,
    alpha_target: float = 0.20,
    gamma: float = 0.04,
) -> dict[str, Any]:
    """Apply H-day delayed-feedback ACI conformal intervals strictly using errors realized >= H days earlier."""
    yt = np.asarray(y_test, dtype=np.float64)
    q10_s, p50_s, q90_s = enforce_non_crossing_quantiles(q10_test, p50_test, q90_test)
    scores = np.asarray(cqr_scores, dtype=np.float64)
    if scores.size == 0:
        scores = np.array([0.0], dtype=np.float64)

    scale_te = np.maximum(10.0, q90_s - q10_s)
    p10_out = np.zeros_like(p50_s)
    p90_out = np.zeros_like(p50_s)

    dates_list = list(test_dates)
    date_to_idx: dict[Any, list[int]] = {}
    for i, d in enumerate(dates_list):
        date_to_idx.setdefault(d, []).append(i)

    u_dates = sorted(date_to_idx.keys())
    alpha_t = float(alpha_target)
    pending: list[tuple[Any, float]] = []

    for d in u_dates:
        while pending:
            d0 = pending[0][0]
            elapsed = (d - d0).days if hasattr(d, "toordinal") else int(d - d0)
            if elapsed >= int(horizon_days):
                _, err_past = pending.pop(0)
                alpha_t = float(np.clip(alpha_t + float(gamma) * (alpha_target - err_past), 0.02, 0.45))
            else:
                break

        idxs = date_to_idx[d]
        q_lvl = float(np.clip(1.0 - alpha_t, 0.02, 0.98))
        q_adj = float(np.quantile(scores, q_lvl))
        lo_d = np.clip(q10_s[idxs] - q_adj * scale_te[idxs], 0.0, p50_s[idxs])
        hi_d = np.maximum(p50_s[idxs], q90_s[idxs] + q_adj * scale_te[idxs])
        p10_out[idxs] = lo_d
        p90_out[idxs] = hi_d
        err_d = float(np.mean((yt[idxs] < lo_d) | (yt[idxs] > hi_d)))
        pending.append((d, err_d))

    emp_cov = float(np.mean((yt >= p10_out) & (yt <= p90_out)) * 100.0) if yt.size else 0.0
    violations = int(np.sum((p10_out > p50_s + 1e-9) | (p50_s > p90_out + 1e-9)))
    return {
        "p10": p10_out,
        "p90": p90_out,
        "final_alpha": round(alpha_t, 4),
        "empirical_coverage_pct": round(emp_cov, 2),
        "non_crossing_violations": violations,
    }
