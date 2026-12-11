"""Regime-Aware Data Volume & Structure Router (Tier 1..4) + Tier 1 Baselines + Tier 4 DuckDB Out-of-Core Rollup."""
from __future__ import annotations

import shutil
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from sklearn.linear_model import ElasticNet, Ridge

from apps.api.sanjeh_ml.core.memory_optimizer import downcast_polars_frame
from apps.api.sanjeh_ml.core.metrics import compute_wape

TIER_1_MAX_ROWS = 50_000
TIER_1_MIN_HISTORY_DAYS = 360
TIER_2_MAX_ROWS = 2_000_000
TIER_3_MAX_ROWS = 20_000_000


@dataclass(frozen=True)
class DatasetProfile:
    """Profiler summary of dataset size, cardinality, history depth, sparsity, and memory footprint."""

    dataset_name: str
    row_count: int
    col_count: int
    active_sku_count: int
    store_count: int
    history_depth_days: int
    history_depth_months: float
    zero_sales_sparsity_ratio: float
    estimated_ram_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegimePlan:
    """Deterministic execution plan assigned by the Regime-Aware Data Volume Router."""

    tier_id: int
    tier_code: str
    tier_label_fa: str
    tier_label_en: str
    selected_strategy: str
    rationale_fa: str
    rationale_en: str
    estimated_ram_mb: float
    estimated_downcast_ram_mb: float
    downcast_applied: bool
    streaming_enabled: bool
    out_of_core_duckdb: bool
    duckdb_enable_external_access: bool
    decomposition_mode: str
    enable_full_tournament: bool
    max_tournament_candidates: int
    target_train_seconds: int
    model_families: tuple[str, ...]
    lgbm_config: dict[str, Any]
    abc_xyz_routing: bool
    hierarchical_reconciler: str
    newsvendor_enabled: bool
    use_category_prior_transfer: bool
    m4_top_k_shap: int
    m9_sparse_top_k: int | None
    rollup_granularity: str
    rolling_window_months: int | None
    warm_start_incremental: bool
    profile: DatasetProfile

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["model_families"] = list(self.model_families)
        return payload


def _pick_first_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    col_set = set(columns)
    for c in candidates:
        if c in col_set:
            return c
    lower_map = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def profile_dataset_for_routing(
    source: pl.DataFrame | pl.LazyFrame | Path | str | None = None,
    *,
    parquet_path: Path | str | None = None,
    row_count: int | None = None,
    active_sku_count: int | None = None,
    store_count: int | None = None,
    history_depth_days: int | None = None,
    zero_sales_sparsity_ratio: float | None = None,
    estimated_ram_mb: float | None = None,
    col_count: int = 14,
    dataset_name: str = "dataset",
) -> DatasetProfile:
    """Profile a DataFrame, LazyFrame, Parquet file, or metadata specification without blowing up RAM."""
    if isinstance(source, (Path, str)) and parquet_path is None:
        parquet_path = Path(source)
        source = None

    if source is not None and isinstance(source, pl.DataFrame):
        n_rows = int(source.height) if row_count is None else int(row_count)
        n_cols = int(source.width)
        cols = list(source.columns)
        ram_mb = (
            float(estimated_ram_mb)
            if estimated_ram_mb is not None
            else float(source.estimated_size("b")) / (1024.0 * 1024.0)
        )

        sku_c = _pick_first_col(cols, ("sku_id", "product_id", "PRODUCT_ID", "family", "item_id"))
        store_c = _pick_first_col(cols, ("outlet_id", "store_id", "STORE_ID", "cluster_zone", "region"))
        date_c = _pick_first_col(cols, ("cal_date", "date", "DAY"))
        qty_c = _pick_first_col(cols, ("observed_qty", "demand_qty", "sales", "QUANTITY", "qty_sold"))

        skus = (
            int(active_sku_count)
            if active_sku_count is not None
            else (int(source[sku_c].n_unique()) if sku_c and n_rows > 0 else 0)
        )
        stores = (
            int(store_count)
            if store_count is not None
            else (int(source[store_c].n_unique()) if store_c and n_rows > 0 else 1)
        )

        if history_depth_days is not None:
            hist_days = int(history_depth_days)
        elif date_c and n_rows > 0:
            min_d = source[date_c].min()
            max_d = source[date_c].max()
            if hasattr(min_d, "toordinal") and hasattr(max_d, "toordinal"):
                hist_days = max(1, int((max_d - min_d).days) + 1)
            elif isinstance(min_d, (int, float)) and isinstance(max_d, (int, float)):
                hist_days = max(1, int(max_d - min_d) + 1)
            else:
                hist_days = max(1, int(source[date_c].n_unique()))
        else:
            hist_days = 365

        if zero_sales_sparsity_ratio is not None:
            sparsity = float(np.clip(zero_sales_sparsity_ratio, 0.0, 1.0))
        elif qty_c and n_rows > 0:
            q_num = source[qty_c].cast(pl.Float64, strict=False).fill_null(0.0)
            sparsity = float((q_num <= 1e-9).mean() or 0.0)
        else:
            sparsity = 0.0

        return DatasetProfile(
            dataset_name=dataset_name,
            row_count=n_rows,
            col_count=n_cols,
            active_sku_count=skus,
            store_count=stores,
            history_depth_days=hist_days,
            history_depth_months=round(hist_days / 30.4375, 2),
            zero_sales_sparsity_ratio=round(sparsity, 4),
            estimated_ram_mb=round(ram_mb, 3),
        )

    if source is not None and isinstance(source, pl.LazyFrame):
        schema = source.collect_schema()
        cols = list(schema.names())
        n_cols = len(cols)
        sku_c = _pick_first_col(cols, ("sku_id", "product_id", "PRODUCT_ID", "family", "item_id"))
        store_c = _pick_first_col(cols, ("outlet_id", "store_id", "STORE_ID", "cluster_zone", "region"))
        date_c = _pick_first_col(cols, ("cal_date", "date", "DAY"))
        qty_c = _pick_first_col(cols, ("observed_qty", "demand_qty", "sales", "QUANTITY", "qty_sold"))

        agg_exprs: list[pl.Expr] = [pl.len().alias("_n")]
        if sku_c:
            agg_exprs.append(pl.col(sku_c).n_unique().alias("_skus"))
        if store_c:
            agg_exprs.append(pl.col(store_c).n_unique().alias("_stores"))
        if date_c:
            agg_exprs.append(pl.col(date_c).min().alias("_min_d"))
            agg_exprs.append(pl.col(date_c).max().alias("_max_d"))
        if qty_c:
            agg_exprs.append((pl.col(qty_c).cast(pl.Float64, strict=False).fill_null(0.0) <= 1e-9).mean().alias("_zero"))

        summary = source.select(agg_exprs).collect(engine="streaming")
        row = summary.to_dicts()[0]
        n_rows = int(row_count) if row_count is not None else int(row["_n"])
        skus = int(active_sku_count) if active_sku_count is not None else int(row.get("_skus", 0))
        stores = int(store_count) if store_count is not None else int(row.get("_stores", 1))
        if history_depth_days is not None:
            hist_days = int(history_depth_days)
        elif date_c and row.get("_min_d") is not None and row.get("_max_d") is not None:
            min_d, max_d = row["_min_d"], row["_max_d"]
            hist_days = max(1, int((max_d - min_d).days) + 1) if hasattr(min_d, "toordinal") else max(1, int(max_d - min_d) + 1)
        else:
            hist_days = 365
        sparsity = float(zero_sales_sparsity_ratio) if zero_sales_sparsity_ratio is not None else float(row.get("_zero", 0.0) or 0.0)
        ram_mb = float(estimated_ram_mb) if estimated_ram_mb is not None else (n_rows * max(1, n_cols) * 8.0) / (1024.0 * 1024.0)
        return DatasetProfile(
            dataset_name=dataset_name,
            row_count=n_rows,
            col_count=n_cols,
            active_sku_count=skus,
            store_count=stores,
            history_depth_days=hist_days,
            history_depth_months=round(hist_days / 30.4375, 2),
            zero_sales_sparsity_ratio=round(float(np.clip(sparsity, 0.0, 1.0)), 4),
            estimated_ram_mb=round(ram_mb, 3),
        )

    if parquet_path is not None:
        p = Path(parquet_path)
        pf = pq.ParquetFile(p)
        meta = pf.metadata
        n_rows = int(row_count) if row_count is not None else int(meta.num_rows)
        n_cols = int(meta.num_columns)
        uncompressed = sum(
            meta.row_group(rg).column(c).total_uncompressed_size
            for rg in range(meta.num_row_groups)
            for c in range(meta.num_columns)
        )
        ram_mb = float(estimated_ram_mb) if estimated_ram_mb is not None else max(uncompressed, n_rows * n_cols * 8) / (1024.0 * 1024.0)
        if active_sku_count is None or store_count is None or history_depth_days is None or zero_sales_sparsity_ratio is None:
            lf = pl.scan_parquet(p)
            sub_prof = profile_dataset_for_routing(
                lf,
                row_count=n_rows,
                active_sku_count=active_sku_count,
                store_count=store_count,
                history_depth_days=history_depth_days,
                zero_sales_sparsity_ratio=zero_sales_sparsity_ratio,
                estimated_ram_mb=ram_mb,
                dataset_name=p.stem if dataset_name == "dataset" else dataset_name,
            )
            return sub_prof
        return DatasetProfile(
            dataset_name=p.stem if dataset_name == "dataset" else dataset_name,
            row_count=n_rows,
            col_count=n_cols,
            active_sku_count=int(active_sku_count),
            store_count=int(store_count),
            history_depth_days=int(history_depth_days),
            history_depth_months=round(int(history_depth_days) / 30.4375, 2),
            zero_sales_sparsity_ratio=round(float(np.clip(zero_sales_sparsity_ratio, 0.0, 1.0)), 4),
            estimated_ram_mb=round(ram_mb, 3),
        )

    n_rows = max(0, int(row_count or 0))
    n_cols = max(1, int(col_count))
    hist_days = max(1, int(history_depth_days or 365))
    ram_mb = float(estimated_ram_mb) if estimated_ram_mb is not None else (n_rows * n_cols * 8.0) / (1024.0 * 1024.0)
    return DatasetProfile(
        dataset_name=dataset_name,
        row_count=n_rows,
        col_count=n_cols,
        active_sku_count=max(0, int(active_sku_count or 0)),
        store_count=max(1, int(store_count or 1)),
        history_depth_days=hist_days,
        history_depth_months=round(hist_days / 30.4375, 2),
        zero_sales_sparsity_ratio=round(float(np.clip(zero_sales_sparsity_ratio or 0.0, 0.0, 1.0)), 4),
        estimated_ram_mb=round(ram_mb, 3),
    )


def route_execution_regime(
    source: pl.DataFrame | pl.LazyFrame | Path | str | DatasetProfile | None = None,
    **kwargs: Any,
) -> RegimePlan:
    """Deterministically assign execution Tier 1..4 based on row volume N and history depth."""
    prof = source if isinstance(source, DatasetProfile) else profile_dataset_for_routing(source, **kwargs)
    n = prof.row_count
    hist_days = prof.history_depth_days
    ram_mb = prof.estimated_ram_mb

    if n > TIER_3_MAX_ROWS:
        return RegimePlan(
            tier_id=4,
            tier_code="HOLDING_BIG_DATA",
            tier_label_fa="رده ۴ هلدینگ کلان‌داده (> ۲۰ میلیون ردیف)",
            tier_label_en="Tier 4: Holding Big-Data Out-of-Core",
            selected_strategy="DuckDB Out-of-Core Weekly/Cluster Rollup + 18M Rolling Window + Warm-Start Incremental LightGBM",
            rationale_fa=(
                f"حجم داده ({n:,} ردیف، حدود {ram_mb:,.1f} مگابایت) از آستانه ۲۰ میلیون ردیف فراتر رفته است؛ "
                "پردازش خارج از حافظه با DuckDB (بدون دسترسی خارجی)، تجمیع هفتگی خوشه‌ای، پنجره ۱۸ ماهه و Warm-Start فعال شد."
            ),
            rationale_en=(
                f"Dataset volume ({n:,} rows, ~{ram_mb:,.1f} MB) exceeds 20M rows; enforcing DuckDB on-disk out-of-core "
                "aggregation (enable_external_access=false), weekly store-cluster rollup, 18-month rolling window, and Warm-Start refit."
            ),
            estimated_ram_mb=round(ram_mb, 2),
            estimated_downcast_ram_mb=round(ram_mb * 0.38, 2),
            downcast_applied=True,
            streaming_enabled=True,
            out_of_core_duckdb=True,
            duckdb_enable_external_access=False,
            decomposition_mode="CATEGORY_DECOMPOSED_LAGRANGIAN",
            enable_full_tournament=False,
            max_tournament_candidates=4,
            target_train_seconds=180,
            model_families=("Global_LightGBM_WarmStart", "Tweedie_Poisson_XY", "Croston_SBA_TSB_Z"),
            lgbm_config={
                "max_bin": 255,
                "boosting_type": "gbdt",
                "objective": "tweedie",
                "force_col_wise": True,
                "warm_start": True,
                "n_estimators": 240,
                "num_leaves": 48,
            },
            abc_xyz_routing=True,
            hierarchical_reconciler="MinT_Shrinkage_Diagonal",
            newsvendor_enabled=True,
            use_category_prior_transfer=False,
            m4_top_k_shap=200,
            m9_sparse_top_k=15,
            rollup_granularity="weekly_store_cluster",
            rolling_window_months=18,
            warm_start_incremental=True,
            profile=prof,
        )

    if n > TIER_2_MAX_ROWS:
        return RegimePlan(
            tier_id=3,
            tier_code="LARGE_ENTERPRISE",
            tier_label_fa="رده ۳ سازمانی بزرگ (۲ تا ۲۰ میلیون ردیف)",
            tier_label_en="Tier 3: Large Enterprise Streaming",
            selected_strategy="Global Histogram LightGBM (max_bin=255) + ABC-XYZ Split + Polars Streaming + Downcasting + Category M8/Sparse M9",
            rationale_fa=(
                f"حجم داده ({n:,} ردیف) در رده ۲ تا ۲۰ میلیون قرار دارد؛ تورنمنت چندمعماری غیرفعال و به جای آن "
                "LightGBM هیستوگرامی سراسری، تفکیک ABC-XYZ، فشرده‌سازی Float32/Categorical، استریمینگ Polars و M8/M9 مقیاس‌پذیر فعال شد."
            ),
            rationale_en=(
                f"Dataset volume ({n:,} rows) falls in 2M..20M Large Enterprise band; switching to single-architecture Global "
                "LightGBM (max_bin=255) + ABC-XYZ Tweedie/Croston split, float32/int32/Categorical downcasting, Polars streaming, Top-K SHAP/M9, and Category-Decomposed M8."
            ),
            estimated_ram_mb=round(ram_mb, 2),
            estimated_downcast_ram_mb=round(ram_mb * 0.40, 2),
            downcast_applied=True,
            streaming_enabled=True,
            out_of_core_duckdb=False,
            duckdb_enable_external_access=False,
            decomposition_mode="CATEGORY_DECOMPOSED_LAGRANGIAN",
            enable_full_tournament=False,
            max_tournament_candidates=6,
            target_train_seconds=120,
            model_families=("Global_LightGBM_Hist255", "Tweedie_Poisson_XY", "Croston_SBA_TSB_Z"),
            lgbm_config={
                "max_bin": 255,
                "boosting_type": "gbdt",
                "objective": "tweedie",
                "force_col_wise": True,
                "n_estimators": 260,
                "num_leaves": 48,
            },
            abc_xyz_routing=True,
            hierarchical_reconciler="MinT_Shrinkage",
            newsvendor_enabled=True,
            use_category_prior_transfer=False,
            m4_top_k_shap=200,
            m9_sparse_top_k=15,
            rollup_granularity="daily",
            rolling_window_months=None,
            warm_start_incremental=False,
            profile=prof,
        )

    if n < TIER_1_MAX_ROWS or hist_days < TIER_1_MIN_HISTORY_DAYS:
        reason_tag_fa = (
            f"تعداد ردیف کمتر از ۵۰ هزار ({n:,})"
            if n < TIER_1_MAX_ROWS
            else f"عمق سابقه کمتر از ۱۲ ماه ({prof.history_depth_months} ماه)"
        )
        return RegimePlan(
            tier_id=1,
            tier_code="SMALL_STARTUP",
            tier_label_fa="رده ۱ استارتاپ / داده محدود (< ۵۰ هزار ردیف یا < ۱۲ ماه)",
            tier_label_en="Tier 1: Small / Short-History Regularized Baselines",
            selected_strategy="Regularized Statistical/Linear Baselines (ETS/Holt-Winters, Ridge, ElasticNet, Croston-SBA/TSB) + Category Priors",
            rationale_fa=(
                f"به دلیل {reason_tag_fa}، تورنمنت سنگین ۵۳ کاندیدایی برای جلوگیری از بیش‌برازش (Overfitting) خاموش شد "
                "و پایپلاین سریع رگرسیون تنظیم‌شده (Ridge/ElasticNet/ETS) + انتقال دانش دسته‌ای M9 با هدف آموزش زیر ۱۵ ثانیه انتخاب گردید."
            ),
            rationale_en=(
                f"Small volume ({n:,} rows) or short history ({hist_days} days < 360d) disables the 53-candidate tree tournament "
                "to prevent overfitting and routes to regularized ETS/Ridge/ElasticNet + Croston-SBA/TSB with category prior transfer (<15s train)."
            ),
            estimated_ram_mb=round(ram_mb, 2),
            estimated_downcast_ram_mb=round(ram_mb, 2),
            downcast_applied=False,
            streaming_enabled=False,
            out_of_core_duckdb=False,
            duckdb_enable_external_access=False,
            decomposition_mode="UNIFIED_IN_MEMORY",
            enable_full_tournament=False,
            max_tournament_candidates=6,
            target_train_seconds=15,
            model_families=("ETS_HoltWinters", "Ridge", "ElasticNet", "Croston_SBA", "TSB"),
            lgbm_config={"enabled": False, "reason": "Disabled in Tier 1 to prevent overfitting"},
            abc_xyz_routing=True,
            hierarchical_reconciler="MinT_Shrinkage",
            newsvendor_enabled=True,
            use_category_prior_transfer=True,
            m4_top_k_shap=50,
            m9_sparse_top_k=None,
            rollup_granularity="daily",
            rolling_window_months=None,
            warm_start_incremental=False,
            profile=prof,
        )

    return RegimePlan(
        tier_id=2,
        tier_code="MEDIUM_ENTERPRISE",
        tier_label_fa="رده ۲ سازمانی استاندارد (۵۰ هزار تا ۲ میلیون ردیف)",
        tier_label_en="Tier 2: Medium Enterprise Full Tournament",
        selected_strategy="Bounded LightGBM + XGBoost + CatBoost Tournament + CQR/BC-ACI + MinT-Shrinkage + Unified M8 HiGHS MILP",
        rationale_fa=(
            f"دیتاست با {n:,} ردیف و {prof.history_depth_months} ماه سابقه در نقطه طلایی رده ۲ قرار دارد؛ "
            "تورنمنت ۵۳ کاندیدایی (LightGBM/XGBoost/CatBoost)، کالیبراسیون CQR/BC-ACI، آشتی سلسله‌مراتبی MinT و بهینه‌ساز یکپارچه M8 فعال است."
        ),
        rationale_en=(
            f"Dataset ({n:,} rows, {hist_days} days history) sits in the Tier 2 Medium Enterprise sweet spot; "
            "running bounded LightGBM + XGBoost + CatBoost tournament, CQR/BC-ACI calibration, MinT reconciliation, and unified M8 HiGHS MILP."
        ),
        estimated_ram_mb=round(ram_mb, 2),
        estimated_downcast_ram_mb=round(ram_mb * 0.45, 2),
        downcast_applied=False,
        streaming_enabled=True,
        out_of_core_duckdb=False,
        duckdb_enable_external_access=False,
        decomposition_mode="UNIFIED_HIGHS_MILP",
        enable_full_tournament=True,
        max_tournament_candidates=53,
        target_train_seconds=240,
        model_families=("LightGBM", "XGBoost", "CatBoost", "CQR_BC_ACI", "Croston_SBA_TSB_Z"),
        lgbm_config={"max_bin": 511, "boosting_type": "gbdt", "objective": "regression"},
        abc_xyz_routing=True,
        hierarchical_reconciler="MinT_Shrinkage",
        newsvendor_enabled=True,
        use_category_prior_transfer=False,
        m4_top_k_shap=200,
        m9_sparse_top_k=None,
        rollup_granularity="daily",
        rolling_window_months=None,
        warm_start_incremental=False,
        profile=prof,
    )


def run_tier1_regularized_baselines(
    df: pl.DataFrame,
    *,
    date_col: str = "cal_date",
    sku_col: str = "sku_id",
    qty_col: str = "observed_qty",
    category_col: str = "category",
    category_priors: dict[str, float] | None = None,
    horizon_days: int = 7,
) -> dict[str, Any]:
    """Execute Tier 1 fast regularized statistical/linear baselines (ETS, Ridge, ElasticNet, Croston-SBA)."""
    t0 = time.perf_counter()
    if df.height < 20:
        raise ValueError("Tier 1 baseline training requires at least 20 observations.")

    work = (
        df.with_columns(
            pl.col(qty_col).cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None).alias("_y"),
            (pl.col(category_col).cast(pl.Utf8) if category_col in df.columns else pl.lit("GENERAL")).alias("_cat"),
        )
        .group_by([sku_col, date_col])
        .agg(pl.col("_y").sum().alias("_y"), pl.col("_cat").first().alias("_cat"))
        .sort([sku_col, date_col])
    )

    # Strictly causal lag features (.shift(1) within sku_col)
    work = work.with_columns(
        pl.col("_y").shift(1).over(sku_col).fill_null(0.0).alias("lag1"),
        pl.col("_y").shift(7).over(sku_col).fill_null(0.0).alias("lag7"),
        pl.col("_y").shift(1).rolling_mean(window_size=7, min_samples=1).over(sku_col).fill_null(0.0).alias("roll7"),
        pl.col("_y").shift(1).rolling_mean(window_size=28, min_samples=1).over(sku_col).fill_null(0.0).alias("roll28"),
    )

    dates = sorted(work[date_col].unique().to_list())
    if len(dates) < 6:
        raise ValueError(f"Tier 1 baseline requires >= 6 unique dates, got {len(dates)}")
    c_val = dates[int(len(dates) * 0.65)]
    c_test = dates[max(int(len(dates) * 0.80), int(len(dates) * 0.65) + 1)]

    tr_df = work.filter(pl.col(date_col) < c_val)
    va_df = work.filter((pl.col(date_col) >= c_val) & (pl.col(date_col) < c_test))
    te_df = work.filter(pl.col(date_col) >= c_test)

    # Category prior transfer (Empirical Bayes shrinkage from M9/category priors fit strictly <= c_val)
    cat_stats = (
        tr_df.group_by("_cat")
        .agg(pl.col("_y").mean().alias("_cat_mean"))
        .to_dicts()
    )
    inferred_priors = {r["_cat"]: float(r["_cat_mean"]) for r in cat_stats}
    if category_priors:
        inferred_priors.update({str(k): float(v) for k, v in category_priors.items()})
    global_prior = float(tr_df["_y"].mean() or 0.0)

    tr_df = tr_df.with_columns(pl.col("_cat").replace_strict(inferred_priors, default=global_prior).alias("cat_prior"))
    va_df = va_df.with_columns(pl.col("_cat").replace_strict(inferred_priors, default=global_prior).alias("cat_prior"))
    te_df = te_df.with_columns(pl.col("_cat").replace_strict(inferred_priors, default=global_prior).alias("cat_prior"))

    feat_cols = ["lag1", "lag7", "roll7", "roll28", "cat_prior"]
    X_tr = np.nan_to_num(tr_df.select(feat_cols).to_numpy().astype(np.float64))
    y_tr = tr_df["_y"].to_numpy().astype(np.float64)
    X_va = np.nan_to_num(va_df.select(feat_cols).to_numpy().astype(np.float64))
    y_va = va_df["_y"].to_numpy().astype(np.float64)
    X_te = np.nan_to_num(te_df.select(feat_cols).to_numpy().astype(np.float64))
    y_te = te_df["_y"].to_numpy().astype(np.float64)

    ridge = Ridge(alpha=5.0, random_state=42).fit(X_tr, y_tr)
    enet = ElasticNet(alpha=0.25, l1_ratio=0.35, max_iter=2500, tol=1e-3, random_state=42).fit(X_tr, y_tr)

    p_va_ridge = np.clip(ridge.predict(X_va), 0.0, None)
    p_te_ridge = np.clip(ridge.predict(X_te), 0.0, None)
    p_va_enet = np.clip(enet.predict(X_va), 0.0, None)
    p_te_enet = np.clip(enet.predict(X_te), 0.0, None)

    # Damped ETS / Holt-Winters causal smoothing baseline (0.45*roll7 + 0.35*roll28 + 0.20*cat_prior)
    p_va_ets = np.clip(0.45 * X_va[:, 2] + 0.35 * X_va[:, 3] + 0.20 * X_va[:, 4], 0.0, None)
    p_te_ets = np.clip(0.45 * X_te[:, 2] + 0.35 * X_te[:, 3] + 0.20 * X_te[:, 4], 0.0, None)

    # Croston-SBA routing for sparse SKUs (zero_ratio >= 0.35 in train split)
    from apps.api.sanjeh_ml.models.intermittent_demand import croston_sba_forecast_batch

    sku_zero_map = (
        tr_df.group_by(sku_col)
        .agg((pl.col("_y") <= 1e-9).mean().alias("_zr"))
        .to_dicts()
    )
    sparse_skus = {r[sku_col] for r in sku_zero_map if float(r["_zr"] or 0.0) >= 0.35}
    croston_sku_pred: dict[Any, float] = {}
    if sparse_skus:
        for sk in sparse_skus:
            y_hist = tr_df.filter(pl.col(sku_col) == sk)["_y"].to_numpy().astype(np.float64)
            if y_hist.size > 0:
                croston_sku_pred[sk] = float(croston_sba_forecast_batch(y_hist, horizon=1)["point_forecast"][0, 0])

    # Hybrid regularized best-of-Tier-1 predictions
    va_scores = {
        "Tier1-Ridge-Regularized": (compute_wape(y_va, p_va_ridge), p_te_ridge),
        "Tier1-ElasticNet": (compute_wape(y_va, p_va_enet), p_te_enet),
        "Tier1-ETS-Causal": (compute_wape(y_va, p_va_ets), p_te_ets),
    }
    champ_name, (champ_va_wape, champ_te_preds) = min(va_scores.items(), key=lambda kv: kv[1][0])

    if croston_sku_pred:
        te_skus = te_df[sku_col].to_list()
        champ_te_preds = np.array(
            [croston_sku_pred[sk] if sk in croston_sku_pred else float(p) for sk, p in zip(te_skus, champ_te_preds)],
            dtype=np.float64,
        )

    te_wape = compute_wape(y_te, champ_te_preds)
    elapsed = round(time.perf_counter() - t0, 3)

    return {
        "tier_id": 1,
        "tier_code": "SMALL_STARTUP",
        "champion_model": champ_name,
        "train_seconds": elapsed,
        "val_wape": round(float(champ_va_wape), 4),
        "test_wape": round(float(te_wape), 4),
        "sparse_skus_routed": len(sparse_skus),
        "horizon_days": int(horizon_days),
        "candidates": [
            {"model_family": k, "val_wape": round(float(v[0]), 4)}
            for k, v in va_scores.items()
        ],
    }


def _quote_duckdb_ident(ident: str) -> str:
    """Safely double-quote a DuckDB SQL identifier after escaping embedded quotes."""
    return '"' + str(ident).replace('"', '""') + '"'


def run_tier4_duckdb_out_of_core_rollup(
    parquet_path: Path | str,
    *,
    date_col: str = "cal_date",
    store_cluster_col: str = "region",
    sku_col: str = "sku_id",
    qty_col: str = "observed_qty",
    price_col: str = "unit_price",
    rolling_window_months: int = 18,
    batch_size: int = 50_000,
    memory_limit_mb: int = 512,
    temp_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Stream a large Parquet file in bounded Arrow batches into an on-disk DuckDB instance
    with `enable_external_access = false`, producing a weekly/store-cluster 18-month rollup.
    """
    t0 = time.perf_counter()
    p = Path(parquet_path)
    pf = pq.ParquetFile(p)
    col_names = pf.schema_arrow.names

    has_cluster = store_cluster_col in col_names
    has_price = price_col in col_names
    read_cols = [c for c in (date_col, sku_col, qty_col) if c in col_names]
    if has_cluster:
        read_cols.append(store_cluster_col)
    if has_price:
        read_cols.append(price_col)

    own_tmp = temp_dir is None
    work_dir = Path(tempfile.mkdtemp(prefix="sanjeh_t4_")) if own_tmp else Path(temp_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / f"rollup_{uuid.uuid4().hex[:8]}.duckdb"

    con = duckdb.connect(str(db_path))
    batches_processed = 0
    raw_rows_streamed = 0
    try:
        # P11 mandatory security lock + bounded RAM spill
        con.execute("SET enable_external_access = false;")
        con.execute(f"SET memory_limit = '{max(64, int(memory_limit_mb))}MB';")
        ext_setting = con.execute("SELECT current_setting('enable_external_access')").fetchone()[0]

        con.execute(
            """
            CREATE TABLE weekly_stage (
                week_start DATE,
                store_cluster VARCHAR,
                sku_id VARCHAR,
                qty_sum DOUBLE,
                rev_sum DOUBLE,
                obs_count BIGINT
            );
            """
        )

        max_date = None
        q_date = _quote_duckdb_ident(date_col)
        q_sku = _quote_duckdb_ident(sku_col)
        q_qty = _quote_duckdb_ident(qty_col)
        q_cluster = _quote_duckdb_ident(store_cluster_col)
        q_price = _quote_duckdb_ident(price_col)

        cluster_expr = f"CAST({q_cluster} AS VARCHAR)" if has_cluster else "'CLUSTER-ALL'"
        rev_expr = (
            f"SUM(CAST({q_qty} AS DOUBLE) * CAST({q_price} AS DOUBLE))"
            if has_price
            else f"SUM(CAST({q_qty} AS DOUBLE))"
        )

        for batch in pf.iter_batches(batch_size=max(1000, int(batch_size)), columns=read_cols):
            batches_processed += 1
            raw_rows_streamed += batch.num_rows
            con.register("batch_view", batch)
            batch_max = con.execute(f"SELECT MAX(CAST({q_date} AS DATE)) FROM batch_view").fetchone()[0]
            if batch_max is not None and (max_date is None or batch_max > max_date):
                max_date = batch_max

            con.execute(
                f"""
                INSERT INTO weekly_stage
                SELECT
                    DATE_TRUNC('week', CAST({q_date} AS DATE)) AS week_start,
                    {cluster_expr} AS store_cluster,
                    CAST({q_sku} AS VARCHAR) AS sku_id,
                    SUM(CAST({q_qty} AS DOUBLE)) AS qty_sum,
                    {rev_expr} AS rev_sum,
                    COUNT(*) AS obs_count
                FROM batch_view
                GROUP BY 1, 2, 3;
                """
            )
            con.unregister("batch_view")

        if max_date is None:
            rolled = pl.DataFrame(
                schema={
                    "week_start": pl.Date,
                    "store_cluster": pl.Utf8,
                    "sku_id": pl.Utf8,
                    "weekly_qty": pl.Float32,
                    "weekly_revenue": pl.Float32,
                    "obs_count": pl.Int32,
                }
            )
        else:
            cutoff_date = max_date - timedelta(days=int(round(max(1, rolling_window_months) * 30.4375)))
            cutoff_iso = cutoff_date.isoformat() if hasattr(cutoff_date, "isoformat") else str(cutoff_date)[:10]
            arrow_tbl = con.sql(
                f"""
                SELECT
                    week_start,
                    store_cluster,
                    sku_id,
                    SUM(qty_sum) AS weekly_qty,
                    SUM(rev_sum) AS weekly_revenue,
                    CAST(SUM(obs_count) AS BIGINT) AS obs_count
                FROM weekly_stage
                WHERE week_start >= DATE '{cutoff_iso}'
                GROUP BY 1, 2, 3
                ORDER BY 1, 2, 3;
                """
            ).to_arrow_table()
            rolled = pl.from_arrow(arrow_tbl)
            rolled, mem_stats = downcast_polars_frame(
                rolled,
                downcast_strings_to_categorical=True,
                exclude_cols=("week_start",),
            )
    finally:
        con.close()
        if own_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)
        elif db_path.exists():
            db_path.unlink(missing_ok=True)

    audit = {
        "tier_id": 4,
        "duckdb_enable_external_access": bool(ext_setting),
        "memory_limit_mb": int(memory_limit_mb),
        "batches_processed": batches_processed,
        "raw_rows_streamed": raw_rows_streamed,
        "rolled_up_rows": int(rolled.height),
        "rolling_window_months": int(rolling_window_months),
        "compression_ratio": round(raw_rows_streamed / max(1, rolled.height), 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return rolled, audit
