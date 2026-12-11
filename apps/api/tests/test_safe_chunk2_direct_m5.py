"""Fast synthetic panel tests for Chunk 2: Pooled Direct M5 Engine."""

from __future__ import annotations

import sys
import time
from datetime import date, timedelta
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import polars as pl

from sanjeh_ml.models.m5_safe_direct import (
    SafeDirectForecaster,
    build_pooled_direct_dataset,
    build_safe_causal_features,
    evaluate_safe_m5,
)


def _make_synthetic_panel(n_days: int = 120, n_skus: int = 6, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = date(2026, 1, 1)
    categories = ["fast_moving", "standard", "seasonal"]
    rows: list[dict] = []

    for s in range(n_skus):
        sku = f"SKU_{s:02d}"
        cat = categories[s % len(categories)]
        base = 20.0 + 5.0 * s
        for d in range(n_days):
            cur = start + timedelta(days=d)
            promo = float(rng.choice([0.0, 0.2], p=[0.8, 0.2]))
            price_ratio = float(1.0 - 0.1 * promo + rng.normal(0.0, 0.02))
            macro_oil = float(70.0 + 0.05 * d + rng.normal(0.0, 0.5))
            units = float(
                max(
                    0.0,
                    base
                    + 3.0 * np.sin(2.0 * np.pi * d / 7.0)
                    + 8.0 * promo
                    + rng.normal(0.0, 1.5),
                )
            )
            is_stockout = bool(d % 29 == 0 and s == 0)
            rows.append(
                {
                    "sku_id": sku,
                    "category_group": cat,
                    "date": cur,
                    "available_at": cur,
                    "units": units,
                    "promo_rate": promo,
                    "price_ratio": price_ratio,
                    "macro_oil": macro_oil,
                    "is_stockout": is_stockout,
                    "quality_weight": 1.0,
                    "salience_ex_ante": promo,
                }
            )
    return pl.DataFrame(rows)


def test_end_to_end_fit_predict_speed_and_non_crossing() -> None:
    df = _make_synthetic_panel(n_days=120, n_skus=6)
    cutoff = date(2026, 1, 1) + timedelta(days=89)

    t0 = time.perf_counter()
    featured = build_safe_causal_features(df, origin_date=cutoff)
    train_df = build_pooled_direct_dataset(featured, cutoff_date=cutoff, horizons=(1, 7, 14, 30))
    model = SafeDirectForecaster(horizons=(1, 7, 14, 30), mode="fast").fit(train_df)

    origin_slice = featured.filter(pl.col("date") == cutoff)
    preds = model.predict_frame(origin_slice, horizons=(1, 7, 14, 30, 180))
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0
    p10 = preds["raw_p10"].to_numpy()
    p50 = preds["raw_p50"].to_numpy()
    p90 = preds["raw_p90"].to_numpy()
    assert np.all(p10 <= p50)
    assert np.all(p50 <= p90)
    assert np.all(p10 >= 0.0)

    statuses_180 = preds.filter(pl.col("horizon_days") == 180)["validation_status"].to_list()
    assert statuses_180 and all(s == "unvalidated_by_30d_vault" for s in statuses_180)


def test_target_maturity_guard() -> None:
    df = _make_synthetic_panel(n_days=120, n_skus=6)
    cutoff = date(2026, 1, 1) + timedelta(days=89)

    featured = build_safe_causal_features(df, origin_date=cutoff)
    train_df = build_pooled_direct_dataset(featured, cutoff_date=cutoff, horizons=(1, 7, 14, 30))

    assert train_df.height > 0
    assert train_df["target_end"].max() <= cutoff
    assert train_df["label_available_at"].max() <= cutoff


def test_future_perturbation_invariance_on_static_blind_vault() -> None:
    df = _make_synthetic_panel(n_days=120, n_skus=6)
    cutoff = date(2026, 1, 1) + timedelta(days=89)

    base_res = evaluate_safe_m5(df, cutoff_date=cutoff, horizons=(1, 7, 14, 30), mode="strict")
    base_preds = (
        base_res["static_blind_vault"]["predictions"]
        .sort(["sku_id", "horizon_days"])
        .select(["raw_p10", "raw_p50", "raw_p90"])
        .to_numpy()
    )

    rng = np.random.default_rng(999)
    n_rows = df.height
    rand_vals = rng.uniform(500.0, 999.0, size=n_rows)

    mutated_df = df.with_columns(
        [
            pl.when(pl.col("date") > cutoff)
            .then(pl.Series(rand_vals))
            .otherwise(pl.col("units"))
            .alias("units"),
            pl.when(pl.col("date") > cutoff)
            .then(-pl.col("promo_rate"))
            .otherwise(pl.col("promo_rate"))
            .alias("promo_rate"),
            pl.when(pl.col("date") > cutoff)
            .then(pl.lit(float("nan")))
            .otherwise(pl.col("price_ratio"))
            .alias("price_ratio"),
        ]
    )

    mutated_res = evaluate_safe_m5(
        mutated_df, cutoff_date=cutoff, horizons=(1, 7, 14, 30), mode="strict"
    )
    mutated_preds = (
        mutated_res["static_blind_vault"]["predictions"]
        .sort(["sku_id", "horizon_days"])
        .select(["raw_p10", "raw_p50", "raw_p90"])
        .to_numpy()
    )

    max_abs_diff = float(np.max(np.abs(base_preds - mutated_preds)))
    assert max_abs_diff == 0.0


def test_prequential_replay_and_static_isolation() -> None:
    df = _make_synthetic_panel(n_days=120, n_skus=6)
    cutoff = date(2026, 1, 1) + timedelta(days=89)

    res = evaluate_safe_m5(df, cutoff_date=cutoff, horizons=(1, 7, 14, 30), mode="fast")
    static_m = res["static_blind_vault"]["metrics"]
    replay = res["prequential_replay"]

    assert "all_days" in static_m and "non_stockout_days" in static_m
    assert static_m["all_days"]["n"] > 0
    assert replay["n_predictions"] > 0
    assert replay["n_revealed"] == replay["n_predictions"]
    assert "all_days" in replay["metrics"] and "non_stockout_days" in replay["metrics"]


def test_strict_determinism_bitwise_identical() -> None:
    df = _make_synthetic_panel(n_days=120, n_skus=6)
    cutoff = date(2026, 1, 1) + timedelta(days=89)

    r1 = evaluate_safe_m5(df, cutoff_date=cutoff, horizons=(1, 7, 14, 30), mode="strict")
    r2 = evaluate_safe_m5(df, cutoff_date=cutoff, horizons=(1, 7, 14, 30), mode="strict")

    p1 = (
        r1["static_blind_vault"]["predictions"]
        .sort(["sku_id", "horizon_days"])
        .select(["raw_p10", "raw_p50", "raw_p90"])
        .to_numpy()
    )
    p2 = (
        r2["static_blind_vault"]["predictions"]
        .sort(["sku_id", "horizon_days"])
        .select(["raw_p10", "raw_p50", "raw_p90"])
        .to_numpy()
    )

    assert float(np.max(np.abs(p1 - p2))) == 0.0
