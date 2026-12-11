"""Newsvendor Profit-Optimal Asymmetric Quantile Engine (Critical Ratio q* + CQR Interpolation)."""
from __future__ import annotations

from typing import Any

import numpy as np

from apps.api.sanjeh_ml.core.calibration import enforce_non_crossing_quantiles

CATEGORY_SPOILAGE_RATES: dict[str, float] = {
    "لبنیات": 0.18,
    "خشکبار": 0.04,
    "نوشیدنی": 0.03,
    "روغن": 0.015,
    "شوینده": 0.01,
    "سلولزی": 0.01,
}


def compute_newsvendor_critical_ratio(
    unit_price: float,
    unit_cost_cogs: float,
    *,
    holding_cost_rate: float = 0.025,
    spoilage_rate: float = 0.02,
    financing_monthly_rate: float = 0.03,
    horizon_days: int = 30,
    salvage_ratio: float = 0.0,
    underage_cost_override: float | None = None,
    overage_cost_override: float | None = None,
    q_min: float = 0.10,
    q_max: float = 0.90,
) -> dict[str, float]:
    """Compute bounded Newsvendor Critical Ratio q* = c_u / (c_u + c_o) in [q_min, q_max]."""
    price = max(1e-6, float(unit_price))
    cost = max(1e-6, float(unit_cost_cogs))
    h_months = max(1.0, float(horizon_days)) / 30.0
    salvage = float(np.clip(salvage_ratio, 0.0, 0.95))

    c_u = float(underage_cost_override) if underage_cost_override is not None else max(1e-6, price - cost)
    if overage_cost_override is not None:
        c_o = max(1e-6, float(overage_cost_override))
    else:
        carry_rate = max(0.0, float(holding_cost_rate)) + max(0.0, float(financing_monthly_rate))
        effective_spoil = max(0.0, float(spoilage_rate)) * (1.0 - salvage)
        c_o = max(1e-6, cost * (carry_rate * h_months + effective_spoil))

    q_raw = c_u / (c_u + c_o)
    q_star = float(np.clip(q_raw, float(q_min), float(q_max)))
    return {
        "c_u": round(c_u, 4),
        "c_o": round(c_o, 4),
        "q_raw": round(q_raw, 4),
        "q_star": round(q_star, 4),
        "margin_pct": round(((price - cost) / price) * 100.0, 2),
    }


def interpolate_cqr_quantile_demand(
    p10: np.ndarray | float,
    p50: np.ndarray | float,
    p90: np.ndarray | float,
    q_star: float,
    *,
    extra_quantiles: dict[float, np.ndarray | float] | None = None,
) -> np.ndarray | float:
    """Piecewise-linear monotone interpolation at q_star across CQR quantiles at zero extra training cost."""
    is_scalar = np.ndim(p50) == 0 and np.ndim(p10) == 0 and np.ndim(p90) == 0
    lo_arr = np.atleast_1d(np.asarray(p10, dtype=np.float64))
    mid_arr = np.atleast_1d(np.asarray(p50, dtype=np.float64))
    hi_arr = np.atleast_1d(np.asarray(p90, dtype=np.float64))
    lo_s, mid_s, hi_s = enforce_non_crossing_quantiles(lo_arr, mid_arr, hi_arr)

    q_points: list[tuple[float, np.ndarray]] = [(0.10, lo_s), (0.50, mid_s), (0.90, hi_s)]
    if extra_quantiles:
        for q_lvl, q_val in extra_quantiles.items():
            qv = np.clip(np.atleast_1d(np.asarray(q_val, dtype=np.float64)), 0.0, None)
            if 0.0 < float(q_lvl) < 1.0 and float(q_lvl) not in (0.10, 0.50, 0.90):
                q_points.append((float(q_lvl), qv))
    q_points.sort(key=lambda item: item[0])

    # Enforce monotone non-decreasing across all extra quantile knots
    q_lvls = [item[0] for item in q_points]
    q_mat = np.maximum.accumulate(np.vstack([item[1] for item in q_points]), axis=0)
    q_t = float(np.clip(q_star, q_lvls[0], q_lvls[-1]))

    idx_hi = 1
    while idx_hi < len(q_lvls) - 1 and q_t > q_lvls[idx_hi]:
        idx_hi += 1
    idx_lo = idx_hi - 1
    span = max(1e-9, q_lvls[idx_hi] - q_lvls[idx_lo])
    w = (q_t - q_lvls[idx_lo]) / span
    res = (1.0 - w) * q_mat[idx_lo] + w * q_mat[idx_hi]
    res = np.clip(res, 0.0, None)
    return float(res[0]) if is_scalar else res


def evaluate_newsvendor_realized_profit(
    y_true: np.ndarray | list[float],
    order_qty: np.ndarray | list[float],
    c_u: float | np.ndarray,
    c_o: float | np.ndarray,
) -> dict[str, float]:
    """Compute realized asymmetric Newsvendor profit = sum(c_u * min(y, Q) - c_o * max(0, Q - y))."""
    yt = np.maximum(0.0, np.asarray(y_true, dtype=np.float64))
    qty = np.maximum(0.0, np.asarray(order_qty, dtype=np.float64))
    cu = np.asarray(c_u, dtype=np.float64)
    co = np.asarray(c_o, dtype=np.float64)

    sold = np.minimum(yt, qty)
    stockout = np.maximum(0.0, yt - qty)
    overstock = np.maximum(0.0, qty - yt)

    profit_vec = cu * sold - co * overstock
    underage_loss = float(np.sum(cu * stockout))
    overage_cost = float(np.sum(co * overstock))
    total_dem = float(np.sum(yt))
    fill_rate = (float(np.sum(sold)) / total_dem * 100.0) if total_dem > 1e-9 else 100.0

    return {
        "realized_profit": round(float(np.sum(profit_vec)), 2),
        "total_underage_loss": round(underage_loss, 2),
        "total_overage_cost": round(overage_cost, 2),
        "total_newsvendor_cost": round(underage_loss + overage_cost, 2),
        "fill_rate_pct": round(fill_rate, 2),
        "stockout_units": round(float(np.sum(stockout)), 2),
        "overstock_units": round(float(np.sum(overstock)), 2),
    }


def _infer_spoilage_rate(category: str | None) -> float:
    txt = str(category or "")
    for key, rate in CATEGORY_SPOILAGE_RATES.items():
        if key in txt:
            return rate
    return 0.02


def build_sku_newsvendor_plan(
    sku_profile: dict[str, Any],
    *,
    horizon_days: int = 30,
    holding_cost_rate: float = 0.025,
    spoilage_rate: float | None = None,
    financing_monthly_rate: float = 0.03,
) -> dict[str, Any]:
    """Compute SKU-level Newsvendor q* and profit-optimal daily demand from M5 CQR quantiles."""
    price = float(sku_profile.get("base_list_price", 100_000.0))
    cogs = float(sku_profile.get("unit_cost_cogs", price * 0.72))
    eff_spoil = float(spoilage_rate) if spoilage_rate is not None else _infer_spoilage_rate(sku_profile.get("category"))

    crit = compute_newsvendor_critical_ratio(
        unit_price=price,
        unit_cost_cogs=cogs,
        holding_cost_rate=holding_cost_rate,
        spoilage_rate=eff_spoil,
        financing_monthly_rate=financing_monthly_rate,
        horizon_days=horizon_days,
    )
    q_star = crit["q_star"]

    fc = sku_profile.get("forecast_30d") or []
    if fc:
        p10_arr = np.array([float(r["p10"]) for r in fc], dtype=np.float64)
        p50_arr = np.array([float(r["p50"]) for r in fc], dtype=np.float64)
        p90_arr = np.array([float(r["p90"]) for r in fc], dtype=np.float64)
        nv_daily_arr = interpolate_cqr_quantile_demand(p10_arr, p50_arr, p90_arr, q_star)
        nv_daily = float(np.mean(nv_daily_arr))
        p50_daily = float(np.mean(p50_arr))
    else:
        p50_daily = float(sku_profile.get("baseline_daily_p50", 100.0))
        p10_val = p50_daily * 0.80
        p90_val = p50_daily * 1.25
        nv_daily = float(interpolate_cqr_quantile_demand(p10_val, p50_daily, p90_val, q_star))

    uplift_vs_p50_pct = ((nv_daily - p50_daily) / max(1e-6, p50_daily)) * 100.0
    return {
        "sku_id": sku_profile.get("sku_id"),
        "q_star": q_star,
        "q_raw": crit["q_raw"],
        "c_u": crit["c_u"],
        "c_o": crit["c_o"],
        "spoilage_rate": round(eff_spoil, 4),
        "baseline_daily_p50": round(p50_daily, 2),
        "newsvendor_daily_qty": round(nv_daily, 2),
        "delta_vs_p50_pct": round(uplift_vs_p50_pct, 2),
    }
