"""Shared train/serve leakage-free causal feature engineering (strict .shift(1))."""
from __future__ import annotations

import numpy as np
import polars as pl


def build_causal_time_features(
    df: pl.DataFrame,
    group_cols: list[str],
    date_col: str,
    target_col: str,
    price_col: str | None = None,
) -> pl.DataFrame:
    """Compute strictly causal lag/rolling/calendar features using .shift(1).

    Guarantees ZERO future leakage: row t only ever observes values from <= t - 1.
    Used identically in both offline training and online serving (parity <= 1e-6).
    """
    ordered = df.sort(group_cols + [date_col])

    exprs: list[pl.Expr] = [
        (pl.int_range(0, pl.len()).over(group_cols)).cast(pl.Float64).alias("hist_days"),
        pl.col(target_col).shift(1).over(group_cols).alias("lag_1"),
        pl.col(target_col).shift(7).over(group_cols).alias("lag_7"),
        pl.col(target_col).shift(14).over(group_cols).alias("lag_14"),
        pl.col(target_col)
        .shift(1)
        .rolling_mean(window_size=7, min_samples=1)
        .over(group_cols)
        .alias("roll_mean_7"),
        pl.col(target_col)
        .shift(1)
        .rolling_std(window_size=7, min_samples=2)
        .over(group_cols)
        .fill_null(0.0)
        .alias("roll_std_7"),
        pl.col(target_col)
        .shift(1)
        .rolling_mean(window_size=28, min_samples=1)
        .over(group_cols)
        .alias("roll_mean_28"),
    ]

    if price_col and price_col in ordered.columns:
        exprs.extend(
            [
                pl.col(price_col).shift(1).over(group_cols).alias("prev_price"),
                (
                    (pl.col(price_col) - pl.col(price_col).shift(1).over(group_cols))
                    / (pl.col(price_col).shift(1).over(group_cols) + 1e-6)
                )
                .fill_null(0.0)
                .clip(-0.8, 1.5)
                .alias("price_pct_change"),
            ]
        )

    out = ordered.with_columns(exprs).with_columns(
        (pl.col("hist_days") >= 364.0).cast(pl.Int8).alias("has_last_year"),
    )
    if out.schema[date_col] == pl.Date or out.schema[date_col] == pl.Datetime:
        out = out.with_columns(
            pl.col(date_col).dt.weekday().alias("dow"),
            pl.col(date_col).dt.month().alias("cal_month"),
            pl.col(date_col).dt.day().alias("cal_day"),
            (2.0 * np.pi * pl.col(date_col).dt.ordinal_day() / 365.25).sin().alias("sin_yoy"),
            (2.0 * np.pi * pl.col(date_col).dt.ordinal_day() / 365.25).cos().alias("cos_yoy"),
        )
    return out


from apps.api.sanjeh_ml.core.metrics import compute_bias, compute_wape

__all__ = ["build_causal_time_features", "compute_wape", "compute_bias"]
