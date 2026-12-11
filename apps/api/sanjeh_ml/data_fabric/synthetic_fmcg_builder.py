"""Deterministic, seed-controlled, Pandera-validated 36-month Iranian FMCG Benchmark Builder (P08).

Generates a 36-Jalali-month (3 full solar years, 1,096 days) Iranian distribution panel:
- 500 SKUs across 6 FMCG categories and 100 substitute groups (A/B/C velocity tiers)
- 120 Outlets across 8 Iranian regions and 5 behavioral clusters (C0..C4)
- Ground-truth check maturities (15-90 days) & cash share dynamics
- Daily replacement cost under Iranian CPI & Free/NIMA FX shocks
- Astronomical Jalali (Nowruz, Yalda, Payday) & 11-day-shifting Hijri (Ramadan, Eid al-Fitr, Muharram) peaks
- Stockouts + rejected visitor/online unfulfilled orders (M2)
- 6-week Fad spikes vs sustained trends (M3)
- Ground-truth M9 Demand Transference events with exact 4-driver Why-Attribution summing to 100%
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import jdatetime
import numpy as np
import pandera.polars as pa
import polars as pl
from hijridate import Gregorian

from apps.api.core.config import get_settings
from apps.api.sanjeh_ml.features.calendar_engine import compute_calendar_features_for_date

IRAN_8_REGIONS: list[tuple[str, str]] = [
    ("REG-THR", "تهران بزرگ"),
    ("REG-KHR", "خراسان رضوی"),
    ("REG-ESF", "اصفهان"),
    ("REG-FRS", "فارس"),
    ("REG-AZE", "آذربایجان شرقی"),
    ("REG-KHZ", "خوزستان"),
    ("REG-MZN", "مازندران و شمال"),
    ("REG-KRM", "کرمانشاه و غرب"),
]

FMCG_CATEGORIES: list[tuple[str, bool, tuple[int, int], float]] = [
    # (category_fa, is_storable, (min_cogs, max_cogs), base_elasticity_center)
    ("روغن و خواربار", True, (90_000, 460_000), -1.15),
    ("شوینده و بهداشتی", True, (45_000, 210_000), -1.45),
    ("لبنیات", False, (25_000, 145_000), -0.95),
    ("نوشیدنی", False, (22_000, 175_000), -1.65),
    ("خشکبار و تنقلات", True, (65_000, 380_000), -1.55),
    ("محصولات سلولزی", True, (40_000, 195_000), -1.25),
]

SKU_PREFIXES_FA = [
    "ممتاز", "طلایی", "ویژه", "خانواده", "اقتصادی",
    "تازه", "طبیعی", "سنتی", "مدرن", "برتر",
]

CHANNEL_TYPES_FA = ["سوپرمارکت", "هایپرمارکت", "پخش عمده", "تعاونی مصرف"]
CLUSTER_IDS = ["C0", "C1", "C2", "C3", "C4"]
VELOCITY_TIERS = ["A_CORE", "B_EMERGING", "C_SLOW_MOVING"]
DRIVERS = ["stockout", "price_gap", "trend_campaign", "seasonality"]


# ----------------------------------------------------------------------------
# PANDERA SCHEMAS (Strict Data Contracts)
# ----------------------------------------------------------------------------

DIM_PRODUCTS_SCHEMA = pa.DataFrameSchema(
    columns={
        "sku_id": pa.Column(str, pa.Check.str_startswith("SKU-"), unique=True, nullable=False),
        "sku_name_fa": pa.Column(str, pa.Check.str_length(min_value=3), nullable=False),
        "category": pa.Column(str, nullable=False),
        "substitute_group_id": pa.Column(str, pa.Check.str_startswith("SUB-"), nullable=False),
        "base_cost_cogs": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "base_list_price": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "own_price_elasticity": pa.Column(float, pa.Check.lt(0.0), nullable=False),
        "velocity_tier": pa.Column(str, pa.Check.isin(VELOCITY_TIERS), nullable=False),
        "is_storable": pa.Column(bool, nullable=False),
    },
    strict=True,
)

DIM_OUTLETS_SCHEMA = pa.DataFrameSchema(
    columns={
        "outlet_id": pa.Column(str, pa.Check.str_startswith("OUT-"), unique=True, nullable=False),
        "region_id": pa.Column(str, pa.Check.str_startswith("REG-"), nullable=False),
        "region_name_fa": pa.Column(str, nullable=False),
        "cluster_id": pa.Column(str, pa.Check.isin(CLUSTER_IDS), nullable=False),
        "channel_type": pa.Column(str, pa.Check.isin(CHANNEL_TYPES_FA), nullable=False),
        "base_check_maturity_days": pa.Column(int, pa.Check.in_range(15, 90), nullable=False),
    },
    strict=True,
)

DIM_CALENDAR_MACRO_SCHEMA = pa.DataFrameSchema(
    columns={
        "cal_date": pa.Column(pl.Date, unique=True, nullable=False),
        "jalali_date": pa.Column(str, pa.Check.str_matches(r"^\d{4}/\d{2}/\d{2}$"), nullable=False),
        "jalali_year": pa.Column(int, pa.Check.in_range(1400, 1410), nullable=False),
        "jalali_month": pa.Column(int, pa.Check.in_range(1, 12), nullable=False),
        "jalali_day": pa.Column(int, pa.Check.in_range(1, 31), nullable=False),
        "hijri_year": pa.Column(int, pa.Check.in_range(1440, 1455), nullable=False),
        "hijri_month": pa.Column(int, pa.Check.in_range(1, 12), nullable=False),
        "hijri_day": pa.Column(int, pa.Check.in_range(1, 30), nullable=False),
        "is_ramadan": pa.Column(bool, nullable=False),
        "is_eid_fitr": pa.Column(bool, nullable=False),
        "is_muharram_peak": pa.Column(bool, nullable=False),
        "is_nowruz_season": pa.Column(bool, nullable=False),
        "is_yalda": pa.Column(bool, nullable=False),
        "cpi_index": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "fx_free": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "fx_nima": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "daily_replacement_cost_idx": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "fx_shock_flag": pa.Column(bool, nullable=False),
    },
    strict=True,
)

FACT_FMCG_PANEL_SCHEMA = pa.DataFrameSchema(
    columns={
        "cal_date": pa.Column(pl.Date, nullable=False),
        "jalali_date": pa.Column(str, pa.Check.str_matches(r"^\d{4}/\d{2}/\d{2}$"), nullable=False),
        "jalali_year": pa.Column(int, pa.Check.in_range(1400, 1410), nullable=False),
        "jalali_month": pa.Column(int, pa.Check.in_range(1, 12), nullable=False),
        "outlet_id": pa.Column(str, pa.Check.str_startswith("OUT-"), nullable=False),
        "region_id": pa.Column(str, pa.Check.str_startswith("REG-"), nullable=False),
        "cluster_id": pa.Column(str, pa.Check.isin(CLUSTER_IDS), nullable=False),
        "sku_id": pa.Column(str, pa.Check.str_startswith("SKU-"), nullable=False),
        "category": pa.Column(str, nullable=False),
        "substitute_group_id": pa.Column(str, pa.Check.str_startswith("SUB-"), nullable=False),
        "daily_replacement_cost": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "unit_price": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "list_price": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "promo_discount_pct": pa.Column(float, pa.Check.in_range(0.0, 0.6), nullable=False),
        "observed_qty": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "true_unconstrained_demand_qty": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "is_stockout": pa.Column(bool, nullable=False),
        "rejected_visitor_orders_qty": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "rejected_order_value_toman": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "check_maturity_days": pa.Column(int, pa.Check.in_range(15, 90), nullable=False),
        "cash_share_pct": pa.Column(float, pa.Check.in_range(0.0, 100.0), nullable=False),
        "forward_buy_qty": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "fad_spike_qty": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "is_fad_window": pa.Column(bool, nullable=False),
        "net_revenue_toman": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "gross_margin_toman": pa.Column(float, nullable=False),
    },
    checks=[
        pa.Check(
            lambda data: data.lazyframe.select(
                (pl.col("true_unconstrained_demand_qty") >= pl.col("observed_qty") - 1e-6).all()
            ),
            name="unconstrained_ge_observed",
        ),
    ],
    strict=True,
)

FACT_TRANSFERENCE_EVENTS_SCHEMA = pa.DataFrameSchema(
    columns={
        "event_id": pa.Column(str, pa.Check.str_startswith("TRN-"), unique=True, nullable=False),
        "cal_date": pa.Column(pl.Date, nullable=False),
        "jalali_period": pa.Column(str, pa.Check.str_matches(r"^\d{4}/\d{2}$"), nullable=False),
        "region_id": pa.Column(str, pa.Check.str_startswith("REG-"), nullable=False),
        "source_sku_id": pa.Column(str, pa.Check.str_startswith("SKU-"), nullable=False),
        "target_sku_id": pa.Column(str, pa.Check.str_startswith("SKU-"), nullable=False),
        "transfer_probability": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "migrated_volume_units": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "migrated_value_toman": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "stockout_pct": pa.Column(float, pa.Check.in_range(0.0, 100.0), nullable=False),
        "price_gap_pct": pa.Column(float, pa.Check.in_range(0.0, 100.0), nullable=False),
        "trend_campaign_pct": pa.Column(float, pa.Check.in_range(0.0, 100.0), nullable=False),
        "seasonality_pct": pa.Column(float, pa.Check.in_range(0.0, 100.0), nullable=False),
        "dominant_driver": pa.Column(str, pa.Check.isin(DRIVERS), nullable=False),
    },
    checks=[
        pa.Check(
            lambda data: data.lazyframe.select(
                (pl.col("source_sku_id") != pl.col("target_sku_id")).all()
            ),
            name="distinct_source_target_sku",
        ),
        pa.Check(
            lambda data: data.lazyframe.select(
                (
                    (
                        pl.col("stockout_pct")
                        + pl.col("price_gap_pct")
                        + pl.col("trend_campaign_pct")
                        + pl.col("seasonality_pct")
                        - 100.0
                    ).abs()
                    <= 1e-3
                ).all()
            ),
            name="why_attribution_sums_to_100",
        ),
    ],
    strict=True,
)


def _build_dim_products(rng: np.random.Generator, n_skus: int = 500, n_sub_groups: int = 100) -> pl.DataFrame:
    """Create 500 Iranian FMCG SKUs grouped into 100 substitute groups."""
    sku_ids = [f"SKU-{i + 1:04d}" for i in range(n_skus)]
    cat_indices = np.arange(n_skus) % len(FMCG_CATEGORIES)
    sub_indices = np.arange(n_skus) % n_sub_groups

    categories: list[str] = []
    is_storable: list[bool] = []
    base_cogs = np.empty(n_skus, dtype=np.float64)
    base_list_price = np.empty(n_skus, dtype=np.float64)
    elasticities = np.empty(n_skus, dtype=np.float64)
    sku_names: list[str] = []
    tiers: list[str] = []

    tier_probs = rng.random(n_skus)
    for i in range(n_skus):
        cat_name, storable, (min_c, max_c), elast_center = FMCG_CATEGORIES[int(cat_indices[i])]
        categories.append(cat_name)
        is_storable.append(storable)

        cogs = float(np.round(rng.uniform(min_c, max_c), -2))
        margin_mult = float(rng.uniform(1.18, 1.42))
        list_p = float(np.round(cogs * margin_mult, -2))
        base_cogs[i] = cogs
        base_list_price[i] = list_p
        elasticities[i] = float(np.round(min(-0.25, elast_center + rng.normal(0.0, 0.22)), 4))

        prefix = SKU_PREFIXES_FA[i % len(SKU_PREFIXES_FA)]
        sku_names.append(f"{cat_name} {prefix} کد {i + 1:03d}")

        if tier_probs[i] < 0.25:
            tiers.append("A_CORE")
        elif tier_probs[i] < 0.65:
            tiers.append("B_EMERGING")
        else:
            tiers.append("C_SLOW_MOVING")

    return pl.DataFrame(
        {
            "sku_id": sku_ids,
            "sku_name_fa": sku_names,
            "category": categories,
            "substitute_group_id": [f"SUB-{int(s) + 1:03d}" for s in sub_indices],
            "base_cost_cogs": base_cogs,
            "base_list_price": base_list_price,
            "own_price_elasticity": elasticities,
            "velocity_tier": tiers,
            "is_storable": is_storable,
        }
    )


def _build_dim_outlets(rng: np.random.Generator, n_outlets: int = 120, n_regions: int = 8) -> pl.DataFrame:
    """Create 120 distribution outlets across 8 Iranian regions and 5 behavioral clusters."""
    regions = IRAN_8_REGIONS[:n_regions]
    outlet_ids = [f"OUT-{i + 1:04d}" for i in range(n_outlets)]
    reg_idx = np.arange(n_outlets) % len(regions)
    cluster_idx = rng.integers(0, len(CLUSTER_IDS), size=n_outlets)
    channel_idx = rng.integers(0, len(CHANNEL_TYPES_FA), size=n_outlets)
    maturities = rng.choice([15, 30, 45, 60, 75, 90], size=n_outlets, p=[0.10, 0.25, 0.25, 0.20, 0.12, 0.08])

    return pl.DataFrame(
        {
            "outlet_id": outlet_ids,
            "region_id": [regions[int(r)][0] for r in reg_idx],
            "region_name_fa": [regions[int(r)][1] for r in reg_idx],
            "cluster_id": [CLUSTER_IDS[int(c)] for c in cluster_idx],
            "channel_type": [CHANNEL_TYPES_FA[int(ch)] for ch in channel_idx],
            "base_check_maturity_days": [int(m) for m in maturities],
        }
    )


def _jalali_span_dates(start_jy: int, months: int) -> list[date]:
    """Return all Gregorian dates covering `months` full Jalali months starting from `start_jy/01/01`."""
    start_g = jdatetime.date(start_jy, 1, 1).togregorian()
    end_jy = start_jy + (months // 12)
    end_jm = (months % 12) + 1
    if end_jm > 12:
        end_jy += 1
        end_jm = 1
    end_g = jdatetime.date(end_jy, end_jm, 1).togregorian() - timedelta(days=1)
    n_days = (end_g - start_g).days + 1
    return [start_g + timedelta(days=offset) for offset in range(n_days)]


def _build_dim_calendar_macro(rng: np.random.Generator, dates: list[date]) -> pl.DataFrame:
    """Build 36-month Jalali/Hijri calendar with deterministic Iranian CPI & FX shock trajectories."""
    n_days = len(dates)

    # Deterministic Iran 1401-1403 FX/CPI trajectory with discrete FX shock regimes
    base_fx_free = 27_500.0  # Toman/USD early 1401
    daily_drift = (88_000.0 / base_fx_free) ** (1.0 / max(1, n_days - 1)) - 1.0
    shock_days = np.zeros(n_days, dtype=bool)
    shock_indices = rng.choice(np.arange(30, n_days - 14), size=max(6, n_days // 90), replace=False)
    shock_days[shock_indices] = True

    fx_free = np.empty(n_days, dtype=np.float64)
    fx_nima = np.empty(n_days, dtype=np.float64)
    cpi_idx = np.empty(n_days, dtype=np.float64)

    cur_fx = base_fx_free
    cur_cpi = 100.0
    for i in range(n_days):
        step_noise = float(rng.normal(0.0, 0.0045))
        shock_jump = float(rng.uniform(0.035, 0.075)) if shock_days[i] else 0.0
        cur_fx = max(25_000.0, cur_fx * (1.0 + daily_drift + step_noise + shock_jump))
        # Annualized ~36% food/FMCG inflation + lagged FX pass-through
        cpi_step = 0.00084 + (0.28 * shock_jump) + float(rng.normal(0.0, 0.0003))
        cur_cpi = cur_cpi * (1.0 + max(0.0, cpi_step))
        fx_free[i] = np.round(cur_fx, 1)
        fx_nima[i] = np.round(cur_fx * float(rng.uniform(0.68, 0.78)), 1)
        cpi_idx[i] = np.round(cur_cpi, 4)

    # Replacement cost reacts immediately to CPI & 35% to free FX shocks
    repl_idx = np.round((cpi_idx / 100.0) * 0.65 + (fx_free / base_fx_free) * 0.35, 4)

    records: list[dict[str, Any]] = []
    for i, d in enumerate(dates):
        jd = jdatetime.date.fromgregorian(date=d)
        hg = Gregorian(d.year, d.month, d.day).to_hijri()
        cal_feat = compute_calendar_features_for_date(d)
        records.append(
            {
                "cal_date": d,
                "jalali_date": f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}",
                "jalali_year": int(jd.year),
                "jalali_month": int(jd.month),
                "jalali_day": int(jd.day),
                "hijri_year": int(hg.year),
                "hijri_month": int(hg.month),
                "hijri_day": int(hg.day),
                "is_ramadan": bool(cal_feat["ramadan_phase"] > 0),
                "is_eid_fitr": bool(cal_feat["is_eid_fitr"] > 0),
                "is_muharram_peak": bool(cal_feat["is_muharram_peak"] > 0),
                "is_nowruz_season": bool(cal_feat["is_nowruz_season"] > 0),
                "is_yalda": bool(cal_feat["is_yalda"] > 0),
                "cpi_index": float(cpi_idx[i]),
                "fx_free": float(fx_free[i]),
                "fx_nima": float(fx_nima[i]),
                "daily_replacement_cost_idx": float(repl_idx[i]),
                "fx_shock_flag": bool(shock_days[i]),
            }
        )

    return pl.DataFrame(records).with_columns(pl.col("cal_date").cast(pl.Date))


def _build_fact_fmcg_panel(
    rng: np.random.Generator,
    dim_products: pl.DataFrame,
    dim_outlets: pl.DataFrame,
    dim_cal: pl.DataFrame,
    cadence_samples_per_pair: int = 100,
) -> pl.DataFrame:
    """Vectorized low-RAM 36-month panel across all 500 SKUs, 120 outlets, 8 regions."""
    n_outlets = dim_outlets.height
    n_skus = dim_products.height
    n_days = dim_cal.height
    skus_per_outlet = 30  # 120 * 30 = 3,600 active pairs -> every SKU in ~7.2 outlets across 8 regions

    # Deterministic stride + jitter assortment assignment guaranteeing 100% SKU & region coverage
    pair_outlets = np.repeat(np.arange(n_outlets, dtype=np.int32), skus_per_outlet)
    pair_skus = np.empty(len(pair_outlets), dtype=np.int32)
    for o in range(n_outlets):
        start = (o * 13) % n_skus
        idx = (start + np.arange(skus_per_outlet) * 17) % n_skus
        pair_skus[o * skus_per_outlet : (o + 1) * skus_per_outlet] = idx

    # Repeat each pair across `cadence_samples_per_pair` evenly spaced + jittered dates over full 36m span
    n_pairs = len(pair_outlets)
    total_rows = n_pairs * cadence_samples_per_pair
    base_grid = np.linspace(0, n_days - 1, cadence_samples_per_pair, dtype=np.int32)
    day_offsets = np.tile(base_grid, n_pairs) + rng.integers(-3, 4, size=total_rows, dtype=np.int32)
    day_offsets = np.clip(day_offsets, 0, n_days - 1)

    row_outlet_idx = np.repeat(pair_outlets, cadence_samples_per_pair)
    row_sku_idx = np.repeat(pair_skus, cadence_samples_per_pair)

    # Extract arrays for vectorized lookup
    cal_dates = dim_cal["cal_date"].to_numpy()
    j_dates = dim_cal["jalali_date"].to_numpy()
    j_years = dim_cal["jalali_year"].to_numpy()
    j_months = dim_cal["jalali_month"].to_numpy()
    repl_idx = dim_cal["daily_replacement_cost_idx"].to_numpy()
    fx_shock = dim_cal["fx_shock_flag"].to_numpy()
    is_ramadan = dim_cal["is_ramadan"].to_numpy()
    is_muharram = dim_cal["is_muharram_peak"].to_numpy()
    is_nowruz = dim_cal["is_nowruz_season"].to_numpy()
    is_yalda = dim_cal["is_yalda"].to_numpy()

    out_ids = dim_outlets["outlet_id"].to_numpy()
    reg_ids = dim_outlets["region_id"].to_numpy()
    clust_ids = dim_outlets["cluster_id"].to_numpy()
    base_mat = dim_outlets["base_check_maturity_days"].to_numpy()

    sku_ids = dim_products["sku_id"].to_numpy()
    cats = dim_products["category"].to_numpy()
    sub_grps = dim_products["substitute_group_id"].to_numpy()
    base_cogs = dim_products["base_cost_cogs"].to_numpy()
    base_prices = dim_products["base_list_price"].to_numpy()
    elast = dim_products["own_price_elasticity"].to_numpy()
    storable = dim_products["is_storable"].to_numpy()
    tiers = dim_products["velocity_tier"].to_numpy()

    row_repl_idx = repl_idx[day_offsets]
    row_cogs = np.round(base_cogs[row_sku_idx] * row_repl_idx, -1)
    row_list_price = np.round(base_prices[row_sku_idx] * row_repl_idx, -1)

    promo_flag = rng.random(total_rows) < 0.14
    promo_disc = np.where(promo_flag, np.round(rng.uniform(0.05, 0.25, size=total_rows), 3), 0.0)
    row_unit_price = np.round(row_list_price * (1.0 - promo_disc), -1)
    row_unit_price = np.maximum(row_unit_price, row_cogs * 0.92)

    # Seasonal + Hijri + FX forward-buy + 6-week Fad spikes (3 deterministic 42-day Fad windows)
    tier_base = np.where(tiers[row_sku_idx] == "A_CORE", 26.0, np.where(tiers[row_sku_idx] == "B_EMERGING", 14.0, 6.0))
    seasonal_mult = (
        1.0
        + 0.35 * is_ramadan[day_offsets]
        + 0.25 * is_muharram[day_offsets]
        + 0.42 * is_nowruz[day_offsets]
        + 0.18 * is_yalda[day_offsets]
    )
    price_mult = np.power(np.maximum(0.6, row_unit_price / np.maximum(1.0, row_list_price)), elast[row_sku_idx])
    organic = tier_base * seasonal_mult * price_mult * rng.lognormal(mean=0.0, sigma=0.22, size=total_rows)

    # M3 Forward-Buy under FX shock for storable goods
    fwd_buy_mask = fx_shock[day_offsets] & storable[row_sku_idx]
    forward_buy = np.where(fwd_buy_mask, np.round(organic * rng.uniform(0.35, 0.85, size=total_rows), 2), 0.0)

    # 6-week (42-day) Fad windows on subset of SKUs (e.g., viral snacks/beverages)
    fad_sku_mask = (row_sku_idx % 25) == 3
    fad_window = fad_sku_mask & (
        ((day_offsets >= 180) & (day_offsets < 222))
        | ((day_offsets >= 520) & (day_offsets < 562))
        | ((day_offsets >= 840) & (day_offsets < 882))
    )
    fad_spike = np.where(fad_window, np.round(organic * rng.uniform(0.55, 1.35, size=total_rows), 2), 0.0)

    true_demand = np.round(np.maximum(0.5, organic + forward_buy + fad_spike), 2)

    # M2 Stockouts + Rejected Visitor/Online Orders
    stockout_prob = np.where(is_nowruz[day_offsets] | is_ramadan[day_offsets], 0.16, 0.08)
    is_stockout = rng.random(total_rows) < stockout_prob
    fulfill_ratio = np.where(is_stockout, rng.uniform(0.15, 0.65, size=total_rows), 1.0)
    observed_qty = np.round(true_demand * fulfill_ratio, 2)
    observed_qty = np.minimum(observed_qty, true_demand)

    unfulfilled_gap = np.maximum(0.0, true_demand - observed_qty)
    rejected_orders_qty = np.where(is_stockout, np.round(unfulfilled_gap * rng.uniform(0.65, 0.95, size=total_rows), 2), 0.0)
    rejected_order_val = np.round(rejected_orders_qty * row_unit_price, 0)

    # Check maturities (15-90d) modulated by FX stress
    mat_shift = np.where(fx_shock[day_offsets], 15, 0)
    check_maturity = np.clip(base_mat[row_outlet_idx] + mat_shift, 15, 90).astype(np.int64)
    cash_share = np.round(np.clip(78.0 - 0.55 * check_maturity + rng.normal(0.0, 4.0, size=total_rows), 10.0, 95.0), 2)

    net_rev = np.round(observed_qty * row_unit_price, 0)
    gross_margin = np.round(observed_qty * (row_unit_price - row_cogs), 0)

    return pl.DataFrame(
        {
            "cal_date": cal_dates[day_offsets],
            "jalali_date": j_dates[day_offsets],
            "jalali_year": j_years[day_offsets].astype(np.int64),
            "jalali_month": j_months[day_offsets].astype(np.int64),
            "outlet_id": out_ids[row_outlet_idx],
            "region_id": reg_ids[row_outlet_idx],
            "cluster_id": clust_ids[row_outlet_idx],
            "sku_id": sku_ids[row_sku_idx],
            "category": cats[row_sku_idx],
            "substitute_group_id": sub_grps[row_sku_idx],
            "daily_replacement_cost": row_cogs,
            "unit_price": row_unit_price,
            "list_price": row_list_price,
            "promo_discount_pct": promo_disc,
            "observed_qty": observed_qty,
            "true_unconstrained_demand_qty": true_demand,
            "is_stockout": is_stockout,
            "rejected_visitor_orders_qty": rejected_orders_qty,
            "rejected_order_value_toman": rejected_order_val,
            "check_maturity_days": check_maturity,
            "cash_share_pct": cash_share,
            "forward_buy_qty": forward_buy,
            "fad_spike_qty": fad_spike,
            "is_fad_window": fad_window,
            "net_revenue_toman": net_rev,
            "gross_margin_toman": gross_margin,
        }
    ).with_columns(pl.col("cal_date").cast(pl.Date))


def _build_fact_transference_events(
    rng: np.random.Generator,
    dim_products: pl.DataFrame,
    dim_cal: pl.DataFrame,
    n_events: int = 12_000,
) -> pl.DataFrame:
    """Generate M9 Demand Transference events with ground-truth 4-driver Why-Attribution summing to 100%."""
    n_skus = dim_products.height
    n_days = dim_cal.height
    sku_ids = dim_products["sku_id"].to_numpy()
    base_prices = dim_products["base_list_price"].to_numpy()
    cal_dates = dim_cal["cal_date"].to_numpy()
    j_dates = dim_cal["jalali_date"].to_numpy()
    repl_idx = dim_cal["daily_replacement_cost_idx"].to_numpy()
    reg_ids = np.array([r[0] for r in IRAN_8_REGIONS])

    # Pick source SKU and substitute target SKU within same substitute group (step by 100 in 500 SKUs)
    src_idx = rng.integers(0, n_skus, size=n_events)
    hop = rng.integers(1, 5, size=n_events) * 100
    tgt_idx = (src_idx + hop) % n_skus
    # Safety guard if n_skus < 500 in unit tests
    same_mask = tgt_idx == src_idx
    tgt_idx = np.where(same_mask, (src_idx + 1) % n_skus, tgt_idx)

    day_idx = rng.integers(0, n_days, size=n_events)
    event_reg = reg_ids[rng.integers(0, len(reg_ids), size=n_events)]

    # Generate Dirichlet weights across 4 explicit causal drivers & round cleanly so sum == 100.00
    alpha_profiles = np.array([
        [4.5, 2.5, 1.5, 1.0],  # stockout-led
        [1.5, 4.5, 2.0, 1.0],  # price-gap-led
        [1.2, 2.0, 4.5, 1.3],  # trend/campaign-led
        [1.2, 1.5, 1.5, 4.8],  # seasonality-led
    ])
    profile_choice = rng.integers(0, 4, size=n_events)
    raw_shares = np.array([rng.dirichlet(alpha_profiles[p]) * 100.0 for p in profile_choice])
    rounded = np.round(raw_shares, 2)
    # Adjust largest component so row sum equals exactly 100.00
    max_col = np.argmax(rounded, axis=1)
    row_diff = np.round(100.0 - rounded.sum(axis=1), 2)
    rounded[np.arange(n_events), max_col] = np.round(rounded[np.arange(n_events), max_col] + row_diff, 2)

    dom_drivers = [DRIVERS[int(c)] for c in np.argmax(rounded, axis=1)]
    transfer_prob = np.round(rng.uniform(0.12, 0.78, size=n_events), 4)
    migrated_vol = np.round(rng.uniform(15.0, 420.0, size=n_events), 2)
    migrated_val = np.round(migrated_vol * base_prices[tgt_idx] * repl_idx[day_idx], 0)
    j_periods = [str(j_dates[i])[:7] for i in day_idx]

    return pl.DataFrame(
        {
            "event_id": [f"TRN-{i + 1:06d}" for i in range(n_events)],
            "cal_date": cal_dates[day_idx],
            "jalali_period": j_periods,
            "region_id": event_reg,
            "source_sku_id": sku_ids[src_idx],
            "target_sku_id": sku_ids[tgt_idx],
            "transfer_probability": transfer_prob,
            "migrated_volume_units": migrated_vol,
            "migrated_value_toman": migrated_val,
            "stockout_pct": rounded[:, 0],
            "price_gap_pct": rounded[:, 1],
            "trend_campaign_pct": rounded[:, 2],
            "seasonality_pct": rounded[:, 3],
            "dominant_driver": dom_drivers,
        }
    ).with_columns(pl.col("cal_date").cast(pl.Date))


def validate_all_tables(tables: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Validate all generated benchmark tables against strict Pandera contracts + zero-NaN/Inf guards."""
    schemas = {
        "dim_products": DIM_PRODUCTS_SCHEMA,
        "dim_outlets": DIM_OUTLETS_SCHEMA,
        "dim_calendar_macro": DIM_CALENDAR_MACRO_SCHEMA,
        "fact_fmcg_panel": FACT_FMCG_PANEL_SCHEMA,
        "fact_transference_events": FACT_TRANSFERENCE_EVENTS_SCHEMA,
    }
    validated: dict[str, pl.DataFrame] = {}
    for name, schema in schemas.items():
        if name not in tables:
            raise KeyError(f"Missing required benchmark table: {name}")
        df = schema.validate(tables[name])
        float_cols = [c for c, dt in df.schema.items() if dt in (pl.Float32, pl.Float64)]
        if float_cols:
            bad = df.select(
                [
                    (pl.col(c).is_nan().any() | pl.col(c).is_infinite().any()).alias(c)
                    for c in float_cols
                ]
            ).to_dicts()[0]
            bad_cols = [k for k, v in bad.items() if v]
            if bad_cols:
                raise ValueError(f"Table {name} contains NaN/Inf in columns: {bad_cols}")
        validated[name] = df
    return validated


def build_iran_36m_fmcg_benchmark(
    seed: int = 42,
    months: int = 36,
    n_skus: int = 500,
    n_outlets: int = 120,
    n_regions: int = 8,
    cadence_samples_per_pair: int = 100,
    n_transference_events: int = 12_000,
    output_dir: Path | None = None,
    write_parquet: bool = True,
) -> dict[str, Any]:
    """Build deterministic 36-month Iranian FMCG benchmark panel, validate with Pandera, and persist Parquet."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    dates = _jalali_span_dates(start_jy=1401, months=months)
    dim_products = _build_dim_products(rng, n_skus=n_skus, n_sub_groups=min(100, n_skus))
    dim_outlets = _build_dim_outlets(rng, n_outlets=n_outlets, n_regions=n_regions)
    dim_cal = _build_dim_calendar_macro(rng, dates=dates)
    fact_panel = _build_fact_fmcg_panel(
        rng,
        dim_products=dim_products,
        dim_outlets=dim_outlets,
        dim_cal=dim_cal,
        cadence_samples_per_pair=cadence_samples_per_pair,
    )
    fact_transference = _build_fact_transference_events(
        rng,
        dim_products=dim_products,
        dim_cal=dim_cal,
        n_events=n_transference_events,
    )

    tables = validate_all_tables(
        {
            "dim_products": dim_products,
            "dim_outlets": dim_outlets,
            "dim_calendar_macro": dim_cal,
            "fact_fmcg_panel": fact_panel,
            "fact_transference_events": fact_transference,
        }
    )

    # Verify Ramadan 11-day lunar shift across Jalali years
    ramadan_starts = (
        dim_cal.filter(pl.col("is_ramadan") & (pl.col("hijri_day") == 1))
        .select(["jalali_year", "jalali_date", "cal_date"])
        .to_dicts()
    )

    target_dir = output_dir or (get_settings().root_dir / "data" / "processed" / f"benchmark_iran_{months}m")
    written_files: dict[str, str] = {}
    if write_parquet:
        target_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            out_path = target_dir / f"{name}.parquet"
            df.write_parquet(out_path, compression="zstd")
            written_files[name] = str(out_path)

        metadata = {
            "seed": seed,
            "months": months,
            "total_days": len(dates),
            "n_skus": n_skus,
            "n_outlets": n_outlets,
            "n_regions": n_regions,
            "row_counts": {k: v.height for k, v in tables.items()},
            "ramadan_day1_shifts": ramadan_starts,
            "pandera_validated": True,
            "build_seconds": round(time.perf_counter() - t0, 3),
        }
        meta_path = target_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        written_files["metadata"] = str(meta_path)

    return {
        "tables": tables,
        "written_files": written_files,
        "output_dir": str(target_dir),
        "ramadan_day1_shifts": ramadan_starts,
        "build_seconds": round(time.perf_counter() - t0, 3),
    }


if __name__ == "__main__":
    res = build_iran_36m_fmcg_benchmark()
    counts = {k: v.height for k, v in res["tables"].items()}
    print(f"Built Iran 36m FMCG benchmark in {res['build_seconds']}s -> {res['output_dir']}")
    print("Row counts:", counts)
    print("Ramadan day-1 shifts:", res["ramadan_day1_shifts"])
