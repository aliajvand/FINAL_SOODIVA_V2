"""Centralized strict temporal splitters, embargo enforcement, and .shift(1) leakage validators."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable

import numpy as np
import polars as pl


@dataclass
class TemporalSplit:
    """Strictly chronological non-overlapping split masks with horizon and embargo gaps."""

    train_mask: np.ndarray
    val_mask: np.ndarray
    cal_mask: np.ndarray
    test_mask: np.ndarray
    cutoff_val: Any
    cutoff_cal: Any
    cutoff_test: Any
    embargo_days: int = 0
    horizon_days: int = 1


def _shift_cutoff(cutoff_val: Any, gap: int) -> Any:
    """Return cutoff_val shifted backward by gap units (days for dates, units for numbers)."""
    if gap <= 0:
        return cutoff_val
    if hasattr(cutoff_val, "toordinal"):
        return cutoff_val - timedelta(days=int(gap))
    return cutoff_val - gap


def enforce_embargo_mask(
    dates_or_days: list[Any] | np.ndarray | pl.Series,
    cutoff_val: Any,
    horizon_days: int = 1,
    embargo_days: int = 0,
) -> np.ndarray:
    """Return boolean mask enforcing D + horizon_days + embargo_days <= cutoff_val."""
    arr = np.asarray(dates_or_days)
    gap = max(0, int(horizon_days)) + max(0, int(embargo_days))
    limit = _shift_cutoff(cutoff_val, gap)
    return arr <= limit


def strict_chronological_split(
    dates_or_days: list[Any] | np.ndarray | pl.Series,
    train_frac: float = 0.60,
    val_frac: float = 0.15,
    cal_frac: float = 0.10,
    horizon_days: int = 1,
    embargo_days: int = 0,
) -> TemporalSplit:
    """Build non-overlapping chronological masks enforcing embargo/horizon gap before validation."""
    arr = np.asarray(dates_or_days)
    uniq = sorted({v for v in arr.tolist() if v is not None})
    if len(uniq) < 4:
        raise ValueError(f"Need at least 4 unique timestamps for chronological split, got {len(uniq)}")

    n = len(uniq)
    gap = max(0, int(horizon_days)) + max(0, int(embargo_days))

    idx_val = min(n - 3, max(1, int(round(n * train_frac))))
    idx_cal = min(n - 2, max(idx_val + 1, int(round(n * (train_frac + val_frac)))))
    idx_test = min(n - 1, max(idx_cal + 1, int(round(n * (train_frac + val_frac + cal_frac)))))

    cutoff_val = uniq[idx_val]
    cutoff_cal = uniq[idx_cal]
    cutoff_test = uniq[idx_test]

    train_limit = _shift_cutoff(cutoff_val, gap)
    train_mask = arr <= train_limit
    if not np.any(train_mask):
        train_mask = arr < cutoff_val

    val_mask = (arr >= cutoff_val) & (arr < cutoff_cal)
    cal_mask = (arr >= cutoff_cal) & (arr < cutoff_test)
    test_mask = arr >= cutoff_test

    return TemporalSplit(
        train_mask=train_mask,
        val_mask=val_mask,
        cal_mask=cal_mask,
        test_mask=test_mask,
        cutoff_val=cutoff_val,
        cutoff_cal=cutoff_cal,
        cutoff_test=cutoff_test,
        embargo_days=int(embargo_days),
        horizon_days=int(horizon_days),
    )


def assert_causal_ordering(
    df: pl.DataFrame,
    date_col: str,
    group_cols: list[str] | None = None,
) -> bool:
    """Verify dates are monotonically non-decreasing globally or within each group."""
    if df.height <= 1:
        return True
    if date_col not in df.columns:
        raise KeyError(f"Missing date column: {date_col}")

    if not group_cols:
        diffs = df.select((pl.col(date_col) < pl.col(date_col).shift(1)).fill_null(False).alias("_bad"))
        ok = not bool(diffs["_bad"].any())
        if not ok:
            raise ValueError(f"Non-monotonic chronological ordering detected in '{date_col}'")
        return True

    diffs = df.select(
        (pl.col(date_col) < pl.col(date_col).shift(1).over(group_cols)).fill_null(False).alias("_bad")
    )
    ok = not bool(diffs["_bad"].any())
    if not ok:
        raise ValueError(f"Non-monotonic chronological ordering detected in '{date_col}' over {group_cols}")
    return True


def verify_shift1_no_future_leakage(
    df: pl.DataFrame,
    transform_fn: Callable[[pl.DataFrame], pl.DataFrame],
    date_col: str,
    target_col: str,
    cutoff_val: Any,
    group_cols: list[str] | None = None,
    feature_cols: list[str] | None = None,
    tol: float = 1e-12,
    seed: int = 2026,
) -> dict[str, Any]:
    """Perturb all target values strictly > cutoff_val and verify pre-cutoff features remain invariant."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(10.0, 1e6, size=df.height)
    perturbed = (
        df.with_columns(pl.Series("_leak_noise", noise))
        .with_columns(
            pl.when(pl.col(date_col) > cutoff_val)
            .then(pl.col("_leak_noise"))
            .otherwise(pl.col(target_col))
            .alias(target_col)
        )
        .drop("_leak_noise")
    )

    sort_cols = (list(group_cols) if group_cols else []) + [date_col]
    out_orig = transform_fn(df).filter(pl.col(date_col) <= cutoff_val).sort(sort_cols)
    out_pert = transform_fn(perturbed).filter(pl.col(date_col) <= cutoff_val).sort(sort_cols)

    if out_orig.height != out_pert.height or out_orig.height == 0:
        return {
            "passed": False,
            "max_abs_diff": float("inf"),
            "checked_columns": 0,
            "violating_columns": ["_row_count_mismatch"],
            "cutoff": str(cutoff_val),
        }

    cols_to_check = (
        [c for c in feature_cols if c in out_orig.columns and c != target_col]
        if feature_cols is not None
        else [c for c in out_orig.columns if c != target_col and out_orig.schema[c].is_numeric()]
    )

    max_diff = 0.0
    violating: list[str] = []
    for c in cols_to_check:
        a = np.nan_to_num(out_orig[c].cast(pl.Float64).to_numpy(), nan=0.0)
        b = np.nan_to_num(out_pert[c].cast(pl.Float64).to_numpy(), nan=0.0)
        scale = max(1.0, float(np.max(np.abs(a))))
        diff = float(np.max(np.abs(a - b)))
        max_diff = max(max_diff, diff)
        if diff > tol * scale:
            violating.append(c)

    return {
        "passed": len(violating) == 0,
        "max_abs_diff": float(max_diff),
        "checked_columns": len(cols_to_check),
        "violating_columns": violating,
        "cutoff": str(cutoff_val),
    }
