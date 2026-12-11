"""Cold-Start Attribute Twin Matching Engine (Cosine/kNN Twins + Empirical Bayes Shrinkage)."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import polars as pl

from apps.api.sanjeh_ml.core.calibration import enforce_non_crossing_quantiles

_PACK_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")


def _extract_pack_scalar(label: str | None) -> float:
    if not label:
        return 1.0
    trans = str(label).translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    m = _PACK_NUM_RE.search(trans)
    if not m:
        return 1.0
    val = float(m.group(1))
    if "گرم" in trans or "سی" in trans:
        return max(0.05, val / 1000.0)
    return max(0.05, val)


def _price_tier_ordinal(price: float) -> float:
    if price < 80_000.0:
        return 0.0
    if price < 200_000.0:
        return 1.0
    return 2.0


def match_attribute_twins(
    target_sku: dict[str, Any],
    catalog: list[dict[str, Any]] | pl.DataFrame,
    *,
    top_k: int = 5,
    min_history_days: int = 30,
) -> list[dict[str, Any]]:
    """Find top-K established Twin SKUs via standardized Cosine Similarity over attributes & M1 cluster."""
    rows = catalog.to_dicts() if isinstance(catalog, pl.DataFrame) else list(catalog)
    established = [
        r
        for r in rows
        if str(r.get("sku_id")) != str(target_sku.get("sku_id", ""))
        and int(r.get("history_days", 365)) >= int(min_history_days)
        and float(r.get("baseline_daily_p50", 0.0)) > 0.0
    ]
    if not established:
        established = [r for r in rows if float(r.get("baseline_daily_p50", 0.0)) > 0.0]
    if not established:
        return []

    categories = sorted({str(r.get("category", "GENERAL")) for r in established} | {str(target_sku.get("category", "GENERAL"))})
    brands = sorted({str(r.get("brand", r.get("brand_tier", "STD"))) for r in established} | {str(target_sku.get("brand", target_sku.get("brand_tier", "STD")))})
    cat_idx = {c: i for i, c in enumerate(categories)}
    brd_idx = {b: i for i, b in enumerate(brands)}

    def _raw_vec(item: dict[str, Any]) -> np.ndarray:
        c_vec = np.zeros(len(categories), dtype=np.float64)
        c_vec[cat_idx[str(item.get("category", "GENERAL"))]] = 2.5

        b_vec = np.zeros(len(brands), dtype=np.float64)
        b_key = str(item.get("brand", item.get("brand_tier", "STD")))
        b_vec[brd_idx[b_key]] = 1.0

        price = max(100.0, float(item.get("base_list_price", item.get("unit_price", 100_000.0))))
        pack_sz = _extract_pack_scalar(str(item.get("pack_size_usage", item.get("pack_size_label", ""))))
        cluster_val = float(item.get("m1_cluster_id", item.get("store_cluster", 0)))
        num_vec = np.array(
            [
                np.log1p(price),
                _price_tier_ordinal(price),
                np.log1p(pack_sz),
                cluster_val,
            ],
            dtype=np.float64,
        )
        return np.concatenate([c_vec, b_vec, num_vec])

    mat = np.vstack([_raw_vec(r) for r in established])
    t_vec = _raw_vec(target_sku)

    # Standardize numeric tail columns strictly across established catalog
    num_start = len(categories) + len(brands)
    mu = np.mean(mat[:, num_start:], axis=0)
    sd = np.maximum(np.std(mat[:, num_start:], axis=0), 1e-6)
    mat_std = mat.copy()
    mat_std[:, num_start:] = (mat_std[:, num_start:] - mu) / sd
    t_std = t_vec.copy()
    t_std[num_start:] = (t_std[num_start:] - mu) / sd

    t_norm = max(1e-9, float(np.linalg.norm(t_std)))
    m_norms = np.maximum(1e-9, np.linalg.norm(mat_std, axis=1))
    sims = (mat_std @ t_std) / (m_norms * t_norm)
    # Shift cosine similarity into [0.0, 1.0] affinity for positive weighting
    affinities = np.clip((sims + 1.0) * 0.5, 1e-4, 1.0)

    k = max(1, min(len(established), int(top_k)))
    top_indices = np.argsort(-affinities)[:k]
    raw_weights = affinities[top_indices]
    norm_weights = raw_weights / max(1e-9, float(np.sum(raw_weights)))

    twins: list[dict[str, Any]] = []
    for rank, (idx, w) in enumerate(zip(top_indices.tolist(), norm_weights.tolist()), 1):
        cand = established[idx]
        fc30 = cand.get("forecast_30d") or []
        base_d = float(cand.get("baseline_daily_p50", 100.0))
        if len(fc30) >= 30:
            curve = [float(pt.get("p50", base_d)) for pt in fc30[:30]]
        else:
            curve = [base_d * (1.0 + 0.08 * np.sin(2.0 * np.pi * d / 7.0)) for d in range(30)]
        twins.append(
            {
                "rank": rank,
                "sku_id": str(cand.get("sku_id", f"TWIN-{rank}")),
                "sku_name": str(cand.get("sku_name", cand.get("sku_name_fa", f"محصول همتا {rank}"))),
                "category": str(cand.get("category", "")),
                "brand": str(cand.get("brand", cand.get("brand_tier", "استاندارد"))),
                "base_list_price": float(cand.get("base_list_price", cand.get("unit_price", 0.0))),
                "cosine_similarity": round(float(sims[idx]), 4),
                "weight": round(float(w), 4),
                "baseline_daily_p50": round(base_d, 2),
                "velocity_curve_30d": [round(v, 2) for v in curve],
            }
        )
    return twins


def empirical_bayes_cold_start_blend(
    live_sales: list[float] | np.ndarray,
    twin_curve_30d: list[float] | np.ndarray,
    *,
    prior_strength_k: float = 14.0,
) -> dict[str, Any]:
    """Blend emerging live sales (0..30d) with Twin velocity prior via Empirical Bayes Shrinkage."""
    twin = np.maximum(0.0, np.nan_to_num(np.asarray(twin_curve_30d, dtype=np.float64), nan=0.0))
    if twin.size == 0:
        twin = np.full(30, 50.0, dtype=np.float64)
    if twin.size < 30:
        twin = np.resize(twin, 30)
    else:
        twin = twin[:30]

    live = np.maximum(0.0, np.nan_to_num(np.asarray(live_sales, dtype=np.float64), nan=0.0))
    n_live = int(live.size)
    k = max(1e-6, float(prior_strength_k))

    live_mean = float(np.mean(live)) if n_live > 0 else 0.0
    w_live = n_live / (n_live + k)
    w_twin = k / (n_live + k)

    # Preserve day-of-week seasonality shape from twin curve while shrinking daily level toward live mean
    twin_mean = max(1e-6, float(np.mean(twin)))
    seasonal_shape = twin / twin_mean
    blended_level = w_live * live_mean + w_twin * twin_mean
    blended_curve = np.maximum(0.0, blended_level * seasonal_shape)

    # Uncertainty narrows smoothly as n_live grows from day 0 -> day 30
    half_ratio = 0.34 * math.sqrt(k / (n_live + k)) + 0.10
    p10_raw = np.maximum(0.0, blended_curve * (1.0 - half_ratio))
    p90_raw = blended_curve * (1.0 + half_ratio)
    p10, p50, p90 = enforce_non_crossing_quantiles(p10_raw, blended_curve, p90_raw)

    return {
        "n_live_days": n_live,
        "prior_strength_k": round(k, 2),
        "live_weight": round(float(w_live), 4),
        "twin_weight": round(float(w_twin), 4),
        "live_mean_daily": round(live_mean, 2),
        "twin_mean_daily": round(twin_mean, 2),
        "blended_mean_daily": round(float(np.mean(p50)), 2),
        "p10_curve_30d": [round(float(v), 2) for v in p10],
        "p50_curve_30d": [round(float(v), 2) for v in p50],
        "p90_curve_30d": [round(float(v), 2) for v in p90],
    }


def forecast_cold_start_sku(
    target_sku: dict[str, Any],
    m5_artifact: dict[str, Any],
    *,
    live_sales: list[float] | None = None,
    top_k: int = 5,
    prior_strength_k: float = 14.0,
    horizon_days: int = 30,
) -> dict[str, Any]:
    """Generate a full cold-start 30d forecast preview using M5 catalog Twins & Empirical Bayes Shrinkage."""
    sku_profiles = list((m5_artifact.get("sku_profiles") or {}).values())
    twins = match_attribute_twins(target_sku, sku_profiles, top_k=top_k)

    if twins:
        weighted_curve = np.zeros(30, dtype=np.float64)
        for tw in twins:
            weighted_curve += float(tw["weight"]) * np.asarray(tw["velocity_curve_30d"][:30], dtype=np.float64)
    else:
        weighted_curve = np.full(30, 100.0, dtype=np.float64)

    blend = empirical_bayes_cold_start_blend(
        live_sales or [],
        weighted_curve,
        prior_strength_k=prior_strength_k,
    )

    h = max(1, min(30, int(horizon_days)))
    daily_points = [
        {
            "day_index": idx + 1,
            "p10": blend["p10_curve_30d"][idx],
            "p50": blend["p50_curve_30d"][idx],
            "p90": blend["p90_curve_30d"][idx],
            "twin_prior": round(float(weighted_curve[idx]), 2),
        }
        for idx in range(h)
    ]

    return {
        "target_sku": {
            "sku_id": target_sku.get("sku_id", "SKU-NEW-COLD"),
            "sku_name_fa": target_sku.get("sku_name_fa", target_sku.get("sku_name", "کالای جدید (شروع سرد)")),
            "category": target_sku.get("category", "روغن و خواربار"),
            "unit_price": float(target_sku.get("base_list_price", target_sku.get("unit_price", 120_000.0))),
            "store_cluster": int(target_sku.get("m1_cluster_id", target_sku.get("store_cluster", 0))),
        },
        "twins": twins,
        "shrinkage": {
            "n_live_days": blend["n_live_days"],
            "prior_strength_k": blend["prior_strength_k"],
            "live_weight": blend["live_weight"],
            "twin_weight": blend["twin_weight"],
            "live_mean_daily": blend["live_mean_daily"],
            "twin_mean_daily": blend["twin_mean_daily"],
            "blended_mean_daily": blend["blended_mean_daily"],
        },
        "projected_30d_total_p50": round(float(sum(pt["p50"] for pt in daily_points)), 1),
        "daily_curve": daily_points,
        "zero_nan_verified": True,
    }
