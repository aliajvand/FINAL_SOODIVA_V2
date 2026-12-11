"""SANJEH P15-A Critic Verification Suite: Regime Router, Streaming Memory, Causal Target Enc, ABC-XYZ, MinT, Newsvendor & Top-K SHAP."""
from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.agents.data_engineering_agent import (
    ENGINEERED_CAUSAL_NUMERIC_COLS,
    DataEngineeringAgent,
)
from apps.api.agents.erp_cleaning_agent import (
    ERPCleaningAgent,
    generate_sample_messy_erp_csv,
)
from apps.api.core.config import get_settings
from apps.api.sanjeh_ml.core.hierarchical_reconciler import (
    build_summing_matrix,
    middle_out_reconcile,
    mint_shrink_reconcile,
    verify_hierarchy_coherence,
)
from apps.api.sanjeh_ml.core.memory_optimizer import (
    causal_expanding_target_encode,
    collect_lazy_streaming,
    downcast_polars_frame,
)
from apps.api.sanjeh_ml.core.metrics import compute_bias, compute_wape
from apps.api.sanjeh_ml.core.newsvendor import (
    compute_newsvendor_critical_ratio,
    evaluate_newsvendor_realized_profit,
    interpolate_cqr_quantile_demand,
)
from apps.api.sanjeh_ml.core.regime_router import (
    route_execution_regime,
    run_tier1_regularized_baselines,
    run_tier4_duckdb_out_of_core_rollup,
)
from apps.api.sanjeh_ml.core.temporal_guards import verify_shift1_no_future_leakage
from apps.api.sanjeh_ml.models.intermittent_demand import (
    classify_abc_xyz_strict_causal,
    croston_sba_forecast_batch,
    route_and_forecast_abc_xyz,
    tsb_forecast_batch,
    zero_inflated_quantile_intervals,
)
from apps.api.sanjeh_ml.models.m4_silent_churn import compute_topk_churn_shap
from apps.api.sanjeh_ml.models.m8_price_allocation_opt import solve_price_allocation_milp


# ----------------------------------------------------------------------------
# 1. All 4 Data-Volume Tiers + Tier 1 Baseline (<15s) + Tier 4 DuckDB Out-of-Core
# ----------------------------------------------------------------------------
def test_p15a_regime_router_all_four_tiers_and_duckdb_rollup(tmp_path: Path) -> None:
    # Tier 1A: Small row count (12k)
    p1 = route_execution_regime(
        row_count=12_000,
        active_sku_count=45,
        store_count=8,
        history_depth_days=420,
        zero_sales_sparsity_ratio=0.18,
        dataset_name="small_startup_12k",
    )
    assert p1.tier_id == 1 and p1.tier_code == "SMALL_STARTUP"
    assert p1.enable_full_tournament is False
    assert p1.use_category_prior_transfer is True
    assert p1.target_train_seconds <= 15
    assert "Ridge" in p1.model_families and "ETS_HoltWinters" in p1.model_families

    # Tier 1B: Medium row count (120k) but short history (<12 months = 200 days) -> Tier 1
    p1_short = route_execution_regime(
        row_count=120_000,
        active_sku_count=200,
        store_count=40,
        history_depth_days=200,
        dataset_name="short_hist_200d",
    )
    assert p1_short.tier_id == 1 and p1_short.tier_code == "SMALL_STARTUP"

    # Tier 1 real regularized baseline execution (< 15s on 12k rows)
    rng = np.random.default_rng(42)
    n_days = 400
    n_skus = 30
    start = date(2024, 1, 1)
    dates_l = []
    skus_l = []
    cats_l = []
    qtys_l = []
    cats = ["لبنیات", "نوشیدنی", "روغن"]
    for s_i in range(n_skus):
        cat = cats[s_i % len(cats)]
        is_sparse = s_i >= 24
        base = 25.0 + s_i * 2.0
        for d_i in range(n_days):
            dates_l.append(start + timedelta(days=d_i))
            skus_l.append(f"SKU-{s_i:03d}")
            cats_l.append(cat)
            if is_sparse:
                qtys_l.append(float(rng.uniform(4.0, 14.0)) if rng.random() < 0.25 else 0.0)
            else:
                qtys_l.append(float(max(1.0, base + 4.0 * np.sin(2.0 * np.pi * d_i / 7.0) + rng.normal(0.0, 2.0))))
    df_t1 = pl.DataFrame({"cal_date": dates_l, "sku_id": skus_l, "category": cats_l, "observed_qty": qtys_l})
    assert df_t1.height == 12_000
    t1_out = run_tier1_regularized_baselines(df_t1, category_priors={"لبنیات": 40.0, "نوشیدنی": 50.0, "روغن": 60.0})
    assert t1_out["train_seconds"] < 15.0
    assert t1_out["sparse_skus_routed"] >= 5
    assert t1_out["test_wape"] < 0.35

    # Tier 2: 360k rows -> Medium Enterprise + verify manifest_builder rationale
    p2 = route_execution_regime(
        row_count=360_000,
        active_sku_count=500,
        store_count=120,
        history_depth_days=1096,
        zero_sales_sparsity_ratio=0.04,
        dataset_name="benchmark_iran_36m",
    )
    assert p2.tier_id == 2 and p2.tier_code == "MEDIUM_ENTERPRISE"
    assert p2.enable_full_tournament is True
    assert p2.decomposition_mode == "UNIFIED_HIGHS_MILP"
    manifest = json.loads((get_settings().artifacts_dir / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["regime_routing"]["tier_id"] == 2
    assert manifest["regime_routing"]["tier_label_fa"]

    # Tier 3: 5M metadata -> Large Enterprise
    p3 = route_execution_regime(
        row_count=5_000_000,
        active_sku_count=4_500,
        store_count=350,
        history_depth_days=1096,
        zero_sales_sparsity_ratio=0.22,
        dataset_name="large_ent_5m",
    )
    assert p3.tier_id == 3 and p3.tier_code == "LARGE_ENTERPRISE"
    assert p3.enable_full_tournament is False
    assert p3.downcast_applied is True
    assert p3.streaming_enabled is True
    assert p3.lgbm_config["max_bin"] == 255
    assert p3.m9_sparse_top_k == 15
    assert p3.m4_top_k_shap == 200
    assert p3.decomposition_mode == "CATEGORY_DECOMPOSED_LAGRANGIAN"

    # Tier 4: 25M metadata -> Holding Big Data + Real DuckDB Out-of-Core Streaming Rollup
    p4 = route_execution_regime(
        row_count=25_000_000,
        active_sku_count=15_000,
        store_count=1_200,
        history_depth_days=1460,
        zero_sales_sparsity_ratio=0.31,
        dataset_name="holding_25m",
    )
    assert p4.tier_id == 4 and p4.tier_code == "HOLDING_BIG_DATA"
    assert p4.out_of_core_duckdb is True
    assert p4.duckdb_enable_external_access is False
    assert p4.rolling_window_months == 18
    assert p4.warm_start_incremental is True
    assert p4.rollup_granularity == "weekly_store_cluster"

    # Real multi-batch DuckDB out-of-core streaming rollup on 24 months -> strictly retains last 18m
    n_t4 = 12_000
    t4_dates = [date(2023, 1, 1) + timedelta(days=(i % 730)) for i in range(n_t4)]
    t4_df = pl.DataFrame(
        {
            "cal_date": t4_dates,
            "region": [f"REG-{i % 4}" for i in range(n_t4)],
            "sku_id": [f"SKU-{i % 20}" for i in range(n_t4)],
            "observed_qty": rng.uniform(5.0, 50.0, size=n_t4),
            "unit_price": rng.uniform(50_000.0, 200_000.0, size=n_t4),
        }
    )
    pq_t4 = tmp_path / "holding_stream.parquet"
    t4_df.write_parquet(pq_t4)
    rolled_df, t4_audit = run_tier4_duckdb_out_of_core_rollup(
        pq_t4,
        rolling_window_months=18,
        batch_size=3_000,
        memory_limit_mb=256,
        temp_dir=tmp_path,
    )
    assert t4_audit["duckdb_enable_external_access"] is False
    assert t4_audit["batches_processed"] == 4
    assert t4_audit["raw_rows_streamed"] == n_t4
    assert 0 < rolled_df.height < n_t4
    max_w = rolled_df["week_start"].max()
    min_w = rolled_df["week_start"].min()
    assert (max_w - min_w).days <= int(round(18 * 30.4375)) + 7


# ----------------------------------------------------------------------------
# 2. Downcasting (>= 40% RAM Reduction) + Causal Expanding Target Encoding
# ----------------------------------------------------------------------------
def test_p15a_downcasting_ram_reduction_and_causal_target_encoding(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_rows = 40_000
    n_days = 200
    start = date(2024, 1, 1)
    df_raw = pl.DataFrame(
        {
            "cal_date": [start + timedelta(days=i % n_days) for i in range(n_rows)],
            "sku_id": [f"SKU-{i % 50:03d}" for i in range(n_rows)],
            "outlet_id": [f"OUT-{i % 40:03d}" for i in range(n_rows)],
            "region": [f"REG-{i % 8}" for i in range(n_rows)],
            "category": [f"CAT-{i % 6}" for i in range(n_rows)],
            "observed_qty": rng.uniform(1.0, 200.0, size=n_rows),
            "unit_price": rng.uniform(10_000.0, 500_000.0, size=n_rows),
            "f_aux_1": rng.normal(100.0, 15.0, size=n_rows),
            "f_aux_2": rng.normal(50.0, 5.0, size=n_rows),
            "f_aux_3": rng.uniform(0.0, 1.0, size=n_rows),
            "flag_int": rng.integers(0, 100, size=n_rows, dtype=np.int64),
            "store_idx": rng.integers(0, 500, size=n_rows, dtype=np.int64),
        }
    )

    df_down, mem_stats = downcast_polars_frame(df_raw, exclude_cols=("cal_date",))
    assert mem_stats["reduction_pct"] >= 40.0
    assert mem_stats["max_relative_float_drift"] < 1e-4
    assert df_down.schema["observed_qty"] == pl.Float32
    assert df_down.schema["flag_int"] == pl.Int8
    assert df_down.schema["region"] == pl.Categorical

    # Streaming LazyFrame + Strictly Causal Expanding Target Encoding (zero future & zero same-day leakage)
    small_panel = df_raw.head(4_000)
    dates_s = sorted(small_panel["cal_date"].unique().to_list())
    cutoff = dates_s[int(len(dates_s) * 0.60)]

    def _causal_te_tf(frame: pl.DataFrame) -> pl.DataFrame:
        lf = causal_expanding_target_encode(
            frame.lazy(),
            group_col="sku_id",
            date_col="cal_date",
            target_col="observed_qty",
            output_col="sku_te",
            smoothing_m=10.0,
        )
        return collect_lazy_streaming(lf)

    leak_res = verify_shift1_no_future_leakage(
        small_panel,
        transform_fn=_causal_te_tf,
        date_col="cal_date",
        target_col="observed_qty",
        cutoff_val=cutoff,
        group_cols=["sku_id", "outlet_id"],
        feature_cols=["sku_te"],
    )
    assert leak_res["passed"] is True
    assert leak_res["max_abs_diff"] <= 1e-12

    # Also verify same-day invariance: perturbing a DIFFERENT row on cutoff day does not alter cutoff day's sku_te
    df_same_day = _causal_te_tf(small_panel).filter(pl.col("cal_date") == cutoff).sort(["sku_id", "outlet_id"])
    small_pert_same = small_panel.with_columns(
        pl.when(pl.col("cal_date") == cutoff)
        .then(pl.col("observed_qty") + 99_999.0)
        .otherwise(pl.col("observed_qty"))
        .alias("observed_qty")
    )
    df_same_day_pert = _causal_te_tf(small_pert_same).filter(pl.col("cal_date") == cutoff).sort(["sku_id", "outlet_id"])
    assert float(np.max(np.abs(df_same_day["sku_te"].to_numpy() - df_same_day_pert["sku_te"].to_numpy()))) <= 1e-12

    # End-to-end check on DataEngineeringAgent with regime_routing + memory_optimization
    _, fname, raw_bytes = generate_sample_messy_erp_csv("rahkaran_messy")
    cleaned_df, _, clean_rep = ERPCleaningAgent().run(
        raw_bytes=raw_bytes,
        filename=fname,
        erp_vendor="rahkaran",
        dataset_id="p15a_de_test",
        output_root=tmp_path,
    )
    assert cleaned_df is not None
    mart_df, eng_rep = DataEngineeringAgent().run(
        cleaned_df,
        dataset_id=clean_rep["dataset_id"],
        output_root=tmp_path,
    )
    assert eng_rep["anti_leakage_gate"]["passed"] is True
    assert eng_rep["anti_leakage_gate"]["checked_columns"] == len(ENGINEERED_CAUSAL_NUMERIC_COLS)
    assert "sku_causal_target_enc" in mart_df.columns
    assert "outlet_causal_target_enc" in mart_df.columns
    assert eng_rep["regime_routing"]["tier_id"] == 1
    assert eng_rep["memory_optimization"]["reduction_pct"] > 0.0


# ----------------------------------------------------------------------------
# 3. ABC-XYZ Classification + Croston-SBA / TSB Intermittent Demand Accuracy
# ----------------------------------------------------------------------------
def test_p15a_abc_xyz_and_croston_tsb_beat_baseline_on_sparse_z() -> None:
    rng = np.random.default_rng(77)
    n_days = 180
    start = date(2024, 1, 1)
    rows: list[dict[str, object]] = []

    # 6 Smooth/Erratic (X/Y) SKUs + 8 Intermittent/Lumpy (Z) SKUs
    for s_i in range(14):
        sku = f"SKU-{s_i:02d}"
        is_z = s_i >= 6
        price = 180_000.0 if s_i < 3 else (90_000.0 if s_i < 6 else 65_000.0)
        for d_i in range(n_days):
            d = start + timedelta(days=d_i)
            if not is_z:
                qty = float(max(5.0, (120.0 if s_i < 3 else 45.0) + 12.0 * np.sin(2.0 * np.pi * d_i / 7.0) + rng.normal(0.0, 4.0)))
            else:
                # Heterogeneous intermittent/lumpy SKUs (ADI >= 1.72, zero_ratio >= 0.42 -> strictly Z-class)
                # Last two SKUs also simulate demand obsolescence/drop where TSB excels
                p_arr = 0.58 if s_i < 12 else (0.58 if d_i < 110 else 0.18)
                sc = 4.0 + 4.0 * (s_i - 6)
                qty = float(rng.gamma(shape=1.6, scale=sc)) if rng.random() < p_arr else 0.0
            rows.append({"cal_date": d, "sku_id": sku, "observed_qty": qty, "unit_price": price})

    df = pl.DataFrame(rows)
    cutoff = start + timedelta(days=149)

    # Anti-leakage check: perturbing future (t > cutoff) must NOT change ABC-XYZ classification
    cls_a = classify_abc_xyz_strict_causal(df, cutoff_date=cutoff).sort("sku_id")
    df_fut_pert = df.with_columns(
        pl.when(pl.col("cal_date") > cutoff).then(pl.lit(9999.0)).otherwise(pl.col("observed_qty")).alias("observed_qty")
    )
    cls_b = classify_abc_xyz_strict_causal(df_fut_pert, cutoff_date=cutoff).sort("sku_id")
    assert cls_a["abc_xyz_class"].to_list() == cls_b["abc_xyz_class"].to_list()

    z_rows = cls_a.filter(pl.col("xyz_class") == "Z")
    assert z_rows.height >= 7

    # Vectorized Croston-SBA, TSB, and zero-inflated quantile non-crossing checks
    mat_z = rng.choice([0.0, 0.0, 0.0, 0.0, 18.0], size=(20, 120))
    sba = croston_sba_forecast_batch(mat_z, horizon=7, alpha=0.15)
    tsb = tsb_forecast_batch(mat_z, horizon=7, alpha_d=0.15, alpha_p=0.15)
    assert sba["point_forecast"].shape == (20, 7) and tsb["point_forecast"].shape == (20, 7)
    assert np.all(np.isfinite(sba["point_forecast"])) and np.all(np.isfinite(tsb["point_forecast"]))

    zi = zero_inflated_quantile_intervals(sba["demand_prob"], sba["demand_size"], np.full(20, 5.0))
    assert np.all(zi["p10"] <= zi["p50"] + 1e-9) and np.all(zi["p50"] <= zi["p90"] + 1e-9)

    # Route & evaluate out-of-sample on Z SKUs vs naive lag7, at-cutoff trailing 7d naive, and standard L2 tree
    routed = route_and_forecast_abc_xyz(df, cutoff_date=cutoff, horizon_days=21)
    assert routed["classification_summary"]["z_count"] >= 7
    assert routed["z_class_wape"] < routed["z_naive_wape"]

    # Compare routed Z WAPE & horizon WAPE against at-cutoff 7d naive and unconstrained L2 tree
    agg_z = (
        df.filter(pl.col("sku_id").is_in(z_rows["sku_id"].to_list()))
        .sort(["sku_id", "cal_date"])
        .with_columns(
            pl.col("observed_qty").shift(1).over("sku_id").fill_null(0.0).alias("lag1"),
            pl.col("observed_qty").shift(7).over("sku_id").fill_null(0.0).alias("lag7"),
        )
    )
    tr_z = agg_z.filter(pl.col("cal_date") <= cutoff)
    te_z = agg_z.filter((pl.col("cal_date") > cutoff) & (pl.col("cal_date") <= cutoff + timedelta(days=21)))
    # At-cutoff 7d trailing mean naive (strictly t <= cutoff)
    cutoff_7d_map = {
        r["sku_id"]: float(r["m7"])
        for r in tr_z.filter(pl.col("cal_date") > cutoff - timedelta(days=7))
        .group_by("sku_id")
        .agg(pl.col("observed_qty").mean().alias("m7"))
        .to_dicts()
    }
    cutoff_naive_preds = np.array([cutoff_7d_map.get(sk, 0.0) for sk in te_z["sku_id"].to_list()], dtype=np.float64)
    cutoff_naive_wape = compute_wape(te_z["observed_qty"].to_numpy(), cutoff_naive_preds)
    assert routed["z_class_wape"] < cutoff_naive_wape

    std_tree = lgb.LGBMRegressor(n_estimators=80, max_depth=6, random_state=42, verbose=-1).fit(
        tr_z.select(["lag1", "lag7"]).to_numpy(), tr_z["observed_qty"].to_numpy()
    )
    tree_z_preds = np.clip(std_tree.predict(te_z.select(["lag1", "lag7"]).to_numpy()), 0.0, None)
    tree_z_wape = compute_wape(te_z["observed_qty"].to_numpy(), tree_z_preds)
    tree_z_bias = compute_bias(te_z["observed_qty"].to_numpy(), tree_z_preds)
    assert routed["z_class_wape"] < tree_z_wape
    assert abs(routed["z_class_bias"]) < abs(tree_z_bias)
    assert abs(routed["z_class_bias"]) < 0.20


# ----------------------------------------------------------------------------
# 4. Hierarchical MinT-Shrinkage & Middle-Out Coherence (< 1e-6 in < 1s)
# ----------------------------------------------------------------------------
def test_p15a_hierarchical_mint_and_middle_out_coherence() -> None:
    rng = np.random.default_rng(2026)
    hier_rows = []
    for r_i in range(4):
        for c_i in range(3):
            for s_i in range(10):
                hier_rows.append({"region": f"REG-{r_i}", "category": f"CAT-{c_i}", "sku_id": f"SKU-{r_i}-{c_i}-{s_i}"})
    hier_df = pl.DataFrame(hier_rows)

    S, node_names, p_map = build_summing_matrix(hier_df, level_cols=("region", "category", "sku_id"))
    n_nodes, n_bottom = S.shape
    assert n_bottom == 120
    assert n_nodes == 1 + 4 + 12 + 120

    # Strictly historical residuals (t <= t_0) and horizon forecasts (7d..365d -> 365 steps)
    hist_actuals = rng.uniform(20.0, 120.0, size=(120, n_bottom))
    resid_hist = rng.normal(0.0, 6.0, size=(120, n_bottom))
    base_bottom = rng.uniform(25.0, 115.0, size=(365, n_bottom))
    # Inject incoherent top/mid noise at aggregate levels
    base_hier = base_bottom @ S.T + rng.normal(0.0, 15.0, size=(365, n_nodes))

    mint_res = mint_shrink_reconcile(base_hier, resid_hist, S, shrinkage_mode="ledoit_wolf", non_negative=True)
    assert mint_res["elapsed_ms"] < 1000.0
    assert np.all(mint_res["reconciled_bottom"] >= 0.0)
    coh_mint = verify_hierarchy_coherence(mint_res["reconciled_hier"], S, p_map, tol=1e-6)
    assert coh_mint["coherent"] is True
    assert coh_mint["max_abs_error"] < 1e-6

    # Middle-Out reconciliation at Region level (nodes 1..4)
    mid_to_bottom = {1 + r_i: list(range(r_i * 30, (r_i + 1) * 30)) for r_i in range(4)}
    mid_forecasts = base_hier[:, 1:5]
    mo_res = middle_out_reconcile(mid_forecasts, hist_actuals, S, mid_to_bottom, non_negative=True)
    assert mo_res["elapsed_ms"] < 1000.0
    coh_mo = verify_hierarchy_coherence(mo_res["reconciled_hier"], S, p_map, tol=1e-6)
    assert coh_mo["coherent"] is True
    assert coh_mo["max_abs_error"] < 1e-6


# ----------------------------------------------------------------------------
# 5. Newsvendor Profit-Optimal q* Beating Symmetric P50 & M8 MILP Integration
# ----------------------------------------------------------------------------
def test_p15a_newsvendor_q_star_beats_p50_and_wires_to_m8() -> None:
    rng = np.random.default_rng(99)
    n_days = 500

    # Regime A: High-margin durable SKU (c_u >> c_o -> q* > 0.80)
    crit_hi = compute_newsvendor_critical_ratio(
        unit_price=120_000.0,
        unit_cost_cogs=65_000.0,
        holding_cost_rate=0.02,
        spoilage_rate=0.01,
        financing_monthly_rate=0.025,
        horizon_days=30,
    )
    assert 0.80 <= crit_hi["q_star"] <= 0.90

    y_hi = np.maximum(10.0, rng.normal(100.0, 28.0, size=n_days))
    p10_hi = np.quantile(y_hi, 0.10)
    p50_hi = np.quantile(y_hi, 0.50)
    p90_hi = np.quantile(y_hi, 0.90)
    q_opt_hi = interpolate_cqr_quantile_demand(p10_hi, p50_hi, p90_hi, crit_hi["q_star"])
    assert q_opt_hi > p50_hi

    prof_nv_hi = evaluate_newsvendor_realized_profit(y_hi, np.full(n_days, q_opt_hi), crit_hi["c_u"], crit_hi["c_o"])
    prof_p50_hi = evaluate_newsvendor_realized_profit(y_hi, np.full(n_days, p50_hi), crit_hi["c_u"], crit_hi["c_o"])
    assert prof_nv_hi["realized_profit"] > prof_p50_hi["realized_profit"]

    # Regime B: High-spoilage perishable SKU (c_o > c_u -> q* < 0.40)
    crit_lo = compute_newsvendor_critical_ratio(
        unit_price=100_000.0,
        unit_cost_cogs=82_000.0,
        holding_cost_rate=0.04,
        spoilage_rate=0.35,
        financing_monthly_rate=0.04,
        horizon_days=30,
    )
    assert 0.10 <= crit_lo["q_star"] <= 0.45

    y_lo = np.maximum(5.0, rng.normal(80.0, 24.0, size=n_days))
    p10_lo = np.quantile(y_lo, 0.10)
    p50_lo = np.quantile(y_lo, 0.50)
    p90_lo = np.quantile(y_lo, 0.90)
    q_opt_lo = interpolate_cqr_quantile_demand(p10_lo, p50_lo, p90_lo, crit_lo["q_star"])
    assert q_opt_lo < p50_lo

    prof_nv_lo = evaluate_newsvendor_realized_profit(y_lo, np.full(n_days, q_opt_lo), crit_lo["c_u"], crit_lo["c_o"])
    prof_p50_lo = evaluate_newsvendor_realized_profit(y_lo, np.full(n_days, p50_lo), crit_lo["c_u"], crit_lo["c_o"])
    assert prof_nv_lo["realized_profit"] > prof_p50_lo["realized_profit"]

    # Wire into M8 MILP using live m5_artifact
    m5_art = json.loads((get_settings().artifacts_dir / "m5_artifact.json").read_text(encoding="utf-8"))
    m1_art = json.loads((get_settings().artifacts_dir / "m1_artifact.json").read_text(encoding="utf-8"))
    m8_nv = solve_price_allocation_milp(m5_art, m1_artifact=m1_art, use_newsvendor_quantile=True)
    assert m8_nv["status"] == "OPTIMAL"
    assert m8_nv["newsvendor_summary"]["enabled"] is True
    assert 0.10 <= m8_nv["newsvendor_summary"]["avg_q_star"] <= 0.90
    assert m8_nv["smart_bundles"]["cash_floor_violations"] == 0


# ----------------------------------------------------------------------------
# 6. M4 Top-K TreeSHAP Latency & Memory Safety
# ----------------------------------------------------------------------------
def test_p15a_m4_topk_treeshap_speedup_and_safety() -> None:
    rng = np.random.default_rng(314)
    n_rows = 5_000
    n_feats = 18
    X = rng.normal(0.0, 1.0, size=(n_rows, n_feats))
    logits = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.8 * X[:, 2] + rng.normal(0.0, 0.4, size=n_rows)
    y = (logits > 0.3).astype(np.int32)

    clf = lgb.LGBMClassifier(n_estimators=80, num_leaves=24, max_depth=5, random_state=42, n_jobs=-1, verbose=-1).fit(X, y)
    probs = clf.predict_proba(X)[:, 1]
    feat_names = [f"feat_{i}" for i in range(n_feats)]

    t_full0 = time.perf_counter()
    full_exp = shap.TreeExplainer(clf).shap_values(X)
    if isinstance(full_exp, list):
        full_exp = full_exp[1]
    t_full = time.perf_counter() - t_full0

    t_topk0 = time.perf_counter()
    topk_pack = compute_topk_churn_shap(clf, X, probs, feat_names, top_k_shap=200)
    t_topk = time.perf_counter() - t_topk0

    assert topk_pack["rows_explained"] == 200
    assert topk_pack["skipped_rows"] == 4_800
    assert topk_pack["shap_values"].shape == (200, n_feats)
    assert np.all(np.isfinite(topk_pack["shap_values"]))
    assert len(topk_pack["global_importance"]) == n_feats
    # Top-K SHAP must be meaningfully faster (>= 3x) than explaining all 5,000 rows
    assert t_topk < (t_full / 3.0)
