"""Memory-efficient Polars LazyFrame streaming, numeric/categorical downcasting, and strictly causal target encoding."""
from __future__ import annotations

from typing import Any, Sequence, overload

import numpy as np
import polars as pl


def collect_lazy_streaming(lf: pl.LazyFrame) -> pl.DataFrame:
    """Collect a Polars LazyFrame using streaming execution with a safe standard-engine fallback."""
    try:
        return lf.collect(engine="streaming")
    except Exception:
        return lf.collect()


def _select_int_dtype(min_v: int, max_v: int, unsigned: bool) -> pl.DataType:
    if unsigned:
        if max_v <= 255:
            return pl.UInt8
        if max_v <= 65_535:
            return pl.UInt16
        if max_v <= 4_294_967_295:
            return pl.UInt32
        return pl.UInt64
    if -128 <= min_v and max_v <= 127:
        return pl.Int8
    if -32_768 <= min_v and max_v <= 32_767:
        return pl.Int16
    if -2_147_483_648 <= min_v and max_v <= 2_147_483_647:
        return pl.Int32
    return pl.Int64


def downcast_polars_frame(
    df: pl.DataFrame,
    *,
    downcast_floats: bool = True,
    downcast_ints: bool = True,
    downcast_strings_to_categorical: bool = True,
    max_categorical_ratio: float = 0.25,
    max_categorical_unique: int = 10_000,
    exclude_cols: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Downcast Polars Float64->Float32, Int64->Int32/Int16/Int8, and low-cardinality strings->Categorical."""
    before_bytes = int(df.estimated_size("b"))
    excluded = set(exclude_cols or ())
    if df.height == 0:
        return df, {
            "before_bytes": before_bytes,
            "after_bytes": before_bytes,
            "before_mb": round(before_bytes / (1024.0 * 1024.0), 4),
            "after_mb": round(before_bytes / (1024.0 * 1024.0), 4),
            "reduction_pct": 0.0,
            "max_relative_float_drift": 0.0,
            "columns_downcasted": [],
        }

    exprs: list[pl.Expr] = []
    float_downcast_cols: list[str] = []
    cols_downcasted: list[dict[str, str]] = []

    signed_int_types = (pl.Int64, pl.Int32, pl.Int16)
    unsigned_int_types = (pl.UInt64, pl.UInt32, pl.UInt16)

    for col_name, dtype in df.schema.items():
        if col_name in excluded:
            continue

        if downcast_floats and dtype == pl.Float64:
            series = df[col_name]
            finite_vals = series.drop_nulls().filter(series.drop_nulls().is_finite())
            if finite_vals.len() > 0:
                max_abs = float(finite_vals.abs().max())
            else:
                max_abs = 0.0
            if max_abs < 1e30:
                exprs.append(pl.col(col_name).cast(pl.Float32))
                float_downcast_cols.append(col_name)
                cols_downcasted.append({"column": col_name, "from": str(dtype), "to": "Float32"})
            continue

        if downcast_ints and dtype in signed_int_types:
            series = df[col_name].drop_nulls()
            if series.len() == 0:
                target_dt = pl.Int8
            else:
                target_dt = _select_int_dtype(int(series.min()), int(series.max()), unsigned=False)
            if target_dt != dtype:
                exprs.append(pl.col(col_name).cast(target_dt))
                cols_downcasted.append({"column": col_name, "from": str(dtype), "to": str(target_dt)})
            continue

        if downcast_ints and dtype in unsigned_int_types:
            series = df[col_name].drop_nulls()
            if series.len() == 0:
                target_dt = pl.UInt8
            else:
                target_dt = _select_int_dtype(0, int(series.max()), unsigned=True)
            if target_dt != dtype:
                exprs.append(pl.col(col_name).cast(target_dt))
                cols_downcasted.append({"column": col_name, "from": str(dtype), "to": str(target_dt)})
            continue

        if downcast_strings_to_categorical and dtype in (pl.String, pl.Utf8):
            n_uniq = int(df[col_name].n_unique())
            if n_uniq <= int(max_categorical_unique) and (n_uniq / max(1, df.height)) <= float(max_categorical_ratio):
                exprs.append(pl.col(col_name).cast(pl.Categorical))
                cols_downcasted.append({"column": col_name, "from": str(dtype), "to": "Categorical"})

    out = df.with_columns(exprs) if exprs else df
    after_bytes = int(out.estimated_size("b"))
    reduction_pct = (1.0 - (after_bytes / max(1, before_bytes))) * 100.0

    max_rel_drift = 0.0
    for c in float_downcast_cols:
        orig_arr = df[c].to_numpy().astype(np.float64)
        new_arr = out[c].cast(pl.Float64).to_numpy().astype(np.float64)
        valid = np.isfinite(orig_arr) & np.isfinite(new_arr)
        if np.any(valid):
            denom = np.maximum(1.0, np.abs(orig_arr[valid]))
            drift = float(np.max(np.abs(orig_arr[valid] - new_arr[valid]) / denom))
            if drift > max_rel_drift:
                max_rel_drift = drift

    stats = {
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "before_mb": round(before_bytes / (1024.0 * 1024.0), 4),
        "after_mb": round(after_bytes / (1024.0 * 1024.0), 4),
        "reduction_pct": round(reduction_pct, 2),
        "max_relative_float_drift": float(max_rel_drift),
        "columns_downcasted": cols_downcasted,
    }
    return out, stats


@overload
def causal_expanding_target_encode(
    df: pl.DataFrame,
    *,
    group_col: str,
    date_col: str,
    target_col: str,
    output_col: str | None = None,
    smoothing_m: float = 10.0,
    fallback_prior: float = 0.0,
) -> pl.DataFrame: ...


@overload
def causal_expanding_target_encode(
    df: pl.LazyFrame,
    *,
    group_col: str,
    date_col: str,
    target_col: str,
    output_col: str | None = None,
    smoothing_m: float = 10.0,
    fallback_prior: float = 0.0,
) -> pl.LazyFrame: ...


def causal_expanding_target_encode(
    df: pl.DataFrame | pl.LazyFrame,
    *,
    group_col: str,
    date_col: str,
    target_col: str,
    output_col: str | None = None,
    smoothing_m: float = 10.0,
    fallback_prior: float = 0.0,
) -> pl.DataFrame | pl.LazyFrame:
    """Strictly causal expanding-window Bayesian target encoding using .shift(1) prior days only.

    Aggregates daily sums/counts first so same-day observations across rows never leak into
    each other, then shifts strictly by 1 calendar observation before cumulative summation.
    """
    is_eager = isinstance(df, pl.DataFrame)
    lf = df.lazy() if is_eager else df
    out_name = output_col or f"{group_col}_causal_te"
    m = max(1e-6, float(smoothing_m))
    prior_fb = float(fallback_prior)

    global_daily = (
        lf.group_by(date_col)
        .agg(
            pl.col(target_col).cast(pl.Float64).fill_nan(0.0).fill_null(0.0).sum().alias("_g_sum"),
            pl.len().cast(pl.Float64).alias("_g_cnt"),
        )
        .sort(date_col)
        .with_columns(
            pl.col("_g_sum").shift(1).cum_sum().fill_null(0.0).alias("_prior_g_sum"),
            pl.col("_g_cnt").shift(1).cum_sum().fill_null(0.0).alias("_prior_g_cnt"),
        )
        .with_columns(
            pl.when(pl.col("_prior_g_cnt") > 0.0)
            .then(pl.col("_prior_g_sum") / pl.col("_prior_g_cnt"))
            .otherwise(pl.lit(prior_fb))
            .alias("_global_prior")
        )
        .select([date_col, "_global_prior"])
    )

    grp_daily = (
        lf.group_by([group_col, date_col])
        .agg(
            pl.col(target_col).cast(pl.Float64).fill_nan(0.0).fill_null(0.0).sum().alias("_grp_sum"),
            pl.len().cast(pl.Float64).alias("_grp_cnt"),
        )
        .sort([group_col, date_col])
        .with_columns(
            pl.col("_grp_sum").shift(1).cum_sum().over(group_col).fill_null(0.0).alias("_prior_sum"),
            pl.col("_grp_cnt").shift(1).cum_sum().over(group_col).fill_null(0.0).alias("_prior_cnt"),
        )
        .join(global_daily, on=date_col, how="left")
        .with_columns(
            ((pl.col("_prior_sum") + m * pl.col("_global_prior").fill_null(prior_fb)) / (pl.col("_prior_cnt") + m))
            .fill_nan(prior_fb)
            .fill_null(prior_fb)
            .alias(out_name)
        )
        .select([group_col, date_col, out_name])
    )

    res = lf.join(grp_daily, on=[group_col, date_col], how="left").with_columns(
        pl.col(out_name).fill_nan(prior_fb).fill_null(prior_fb).alias(out_name)
    )
    if is_eager:
        return collect_lazy_streaming(res)
    return res
