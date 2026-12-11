"""SANJEH P16-A Critic Verification Suite: Zero-Leakage Blind Vault Invariance, Adaptive Walk-Forward & True Cannibalization."""
from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.sanjeh_ml.core.determinism import (
    block_bootstrap_ci,
    canonicalize_json_for_determinism,
    compute_provenance_hashes,
    lgbm_deterministic_params,
)
from apps.api.sanjeh_ml.core.walk_forward_pipeline import (
    PERTURBATION_MODES,
    build_adaptive_cutoff_schedule,
    isolate_blind_holdout_vault,
    verify_future_perturbation_invariance,
)
from apps.api.sanjeh_ml.data_fabric.loaders import (
    load_dunnhumby_sample,
    load_favorita_hierarchical_panel,
    load_freshretail_sample,
    load_iran_macro_aligned,
    load_meridian_mmm,
)
from apps.api.sanjeh_ml.models.cannibalization_engine import (
    decompose_portfolio_intervention_margin,
    fit_cannibalization_matrix,
    fit_catalog_cannibalization_matrix,
)
from apps.api.sanjeh_ml.models.m1_segmentation import run_m1_pipeline
from apps.api.sanjeh_ml.models.m2_censored_demand import run_m2_pipeline
from apps.api.sanjeh_ml.models.m3_forward_buying import _build_m3_raw_panel, run_m3_pipeline
from apps.api.sanjeh_ml.models.m4_silent_churn import run_m4_pipeline
from apps.api.sanjeh_ml.models.m5_probabilistic_forecast import (
    TOP_12_FAMILIES,
    build_m5_causal_features,
    run_m5_pipeline,
    run_multi_horizon_rolling_backtest,
)
from apps.api.sanjeh_ml.models.m6_campaign_uplift import evaluate_campaign_cannibalization_impact
from apps.api.sanjeh_ml.models.m7_adstock_compounding import run_m7_pipeline
from apps.api.sanjeh_ml.models.m8_price_allocation_opt import (
    _evaluate_m8_blind_vault,
    solve_price_allocation_milp,
)
from apps.api.sanjeh_ml.models.m9_demand_transference import (
    load_benchmark_transference_inputs,
    run_m9_pipeline,
)

ARTIFACTS = get_settings().artifacts_dir


def _assert_finite_tree(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite value at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_tree(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_finite_tree(v, f"{path}[{idx}]")


def _extract_preds(res: dict[str, Any]) -> np.ndarray:
    bh = res.get("_blind_holdout") or {}
    rows = bh.get("actual_vs_predicted") or []
    return np.array([float(r.get("predicted", 0.0)) for r in rows], dtype=np.float64)


# ----------------------------------------------------------------------------
# 1. Adaptive Cut-Off Schedule Across Small (120d), Medium (365d), Large (1095d)
# ----------------------------------------------------------------------------
def test_p16a_adaptive_cutoff_schedule_across_spans() -> None:
    start = date(2023, 1, 1)

    for span_days, expected_regime, min_folds, max_folds, min_embargo in [
        (120, "SHORT_SPAN", 3, 4, 1),
        (365, "MEDIUM_SPAN", 5, 6, 3),
        (1095, "LONG_SPAN", 8, 10, 7),
    ]:
        dates = [start + timedelta(days=i) for i in range(span_days)]
        sched = build_adaptive_cutoff_schedule(dates)
        assert sched["regime"] == expected_regime
        assert min_folds <= sched["n_folds"] <= max_folds
        assert sched["embargo_units"] >= min_embargo

        folds = sched["_fold_objects"]
        prev_train_end = None
        prev_val_end = None
        for f in folds:
            # Strict chronological ordering, zero overlap & strict temporal embargo
            assert f.train_start == start
            assert f.train_end < f.val_start
            assert f.val_start <= f.val_end
            assert (f.val_start - f.train_end).days >= sched["embargo_units"]
            if prev_train_end is not None:
                assert f.train_end > prev_train_end
            if prev_val_end is not None:
                assert f.val_start > prev_val_end
            prev_train_end = f.train_end
            prev_val_end = f.val_end


# ----------------------------------------------------------------------------
# 2. Blind Vault Future-Perturbation Invariance (1000x Scramble -> 0.0 Diff)
# ----------------------------------------------------------------------------
def test_p16a_blind_vault_future_perturbation_invariance() -> None:
    # M1 & M4: Dunnhumby full-horizon transactions for top-180 households (spans 2y while staying fast)
    dunn_sub = load_dunnhumby_sample(2_600_000)
    top_hhs = dunn_sub["household_key"].unique().head(180).to_list()
    dunn_small = dunn_sub.filter(pl.col("household_key").is_in(top_hhs))
    v_m1 = isolate_blind_holdout_vault(dunn_small, date_col="WEEK_NO", group_cols=["household_key"], vault_days=4)
    v_dunn = isolate_blind_holdout_vault(dunn_small, date_col="DAY", group_cols=["household_key"], vault_days=30)

    inv_m1 = verify_future_perturbation_invariance(
        dunn_small,
        lambda df: _extract_preds(run_m1_pipeline(raw_override=df)),
        date_col="WEEK_NO",
        vault_cutoff=v_m1.vault_cutoff,
        target_cols=["SALES_VALUE", "QUANTITY", "RETAIL_DISC", "COUPON_DISC"],
        multiplier=1000.0,
    )
    assert inv_m1["passed"], f"M1 leaked future vault data: {inv_m1}"

    inv_m4 = verify_future_perturbation_invariance(
        dunn_small,
        lambda df: _extract_preds(run_m4_pipeline(top_k_shap=50, raw_override=df)),
        date_col="DAY",
        vault_cutoff=v_dunn.vault_cutoff,
        target_cols=["SALES_VALUE", "QUANTITY", "RETAIL_DISC", "COUPON_DISC"],
        multiplier=1000.0,
    )
    assert inv_m4["passed"], f"M4 leaked future vault data: {inv_m4}"

    # M2: FreshRetail (30d blind vault)
    fr_sub = load_freshretail_sample(60_000, include_hourly=True).with_columns(pl.col("dt").cast(pl.Date, strict=False).alias("_cal_date_tmp"))
    fr_skus = fr_sub["product_id"].unique().head(40).to_list()
    fr_small = fr_sub.filter(pl.col("product_id").is_in(fr_skus))
    v_m2 = isolate_blind_holdout_vault(fr_small, date_col="_cal_date_tmp", vault_days=30)
    inv_m2 = verify_future_perturbation_invariance(
        fr_small.drop("_cal_date_tmp"),
        lambda df: _extract_preds(run_m2_pipeline(raw_override=df)),
        date_col="dt",
        vault_cutoff=str(v_m2.vault_cutoff),
        target_cols=["sale_amount", "stock_hour6_22_cnt", "discount"],
        multiplier=1000.0,
    )
    # Note: fr_small["dt"] is Utf8 ISO dates so wrap comparison cleanly when dt is string
    assert inv_m2["passed"], f"M2 leaked future vault data: {inv_m2}"

    # M3 & M5: Favorita + Iran Macro panel (30d blind vault)
    fav_raw = load_favorita_hierarchical_panel()
    macro = load_iran_macro_aligned()
    m3_raw = _build_m3_raw_panel(fav_raw, macro)
    v_m3 = isolate_blind_holdout_vault(m3_raw, date_col="date", vault_days=30)
    inv_m3 = verify_future_perturbation_invariance(
        m3_raw,
        lambda df: _extract_preds(run_m3_pipeline(panel_raw_override=df)),
        date_col="date",
        vault_cutoff=v_m3.vault_cutoff,
        target_cols=["storable_sales", "perishable_sales", "promo"],
        multiplier=1000.0,
    )
    assert inv_m3["passed"], f"M3 leaked future vault data: {inv_m3}"

    avail_fams = set(fav_raw["family"].unique().to_list())
    fams = [f for f in TOP_12_FAMILIES if f in avail_fams]
    m5_small = (
        fav_raw.filter(pl.col("family").is_in(fams))
        .with_columns(((pl.col("cluster").cast(pl.Int32) - 1) % 5).alias("cluster_zone"))
        .group_by(["cluster_zone", "family", "date"])
        .agg(
            pl.col("sales").sum().alias("sales"),
            pl.col("promo_rate").mean().alias("promo_rate"),
            pl.col("macro_oil").mean().alias("macro_oil"),
            pl.col("is_holiday").max().alias("is_holiday"),
        )
        .sort(["cluster_zone", "family", "date"])
        .with_columns(
            (1.0 - 0.18 * pl.col("promo_rate").clip(0.0, 1.0)).alias("price_ratio"),
            (100.0 * (1.0 - 0.18 * pl.col("promo_rate").clip(0.0, 1.0))).alias("price_index"),
        )
    )
    v_m5 = isolate_blind_holdout_vault(m5_small, date_col="date", group_cols=["cluster_zone", "family"], vault_days=30)
    inv_m5 = verify_future_perturbation_invariance(
        m5_small,
        lambda df: _extract_preds(run_m5_pipeline(panel_override=df)),
        date_col="date",
        vault_cutoff=v_m5.vault_cutoff,
        target_cols=["sales", "promo_rate", "macro_oil", "price_ratio", "price_index"],
        multiplier=1000.0,
    )
    assert inv_m5["passed"], f"M5 leaked future vault data: {inv_m5}"

    # M7: Google Meridian MMM (4-week blind vault)
    mmm = load_meridian_mmm().with_columns(pl.col("time").cast(pl.Date, strict=False).alias("_time_d"))
    v_m7 = isolate_blind_holdout_vault(mmm, date_col="_time_d", group_cols=["geo"], vault_days=28)
    inv_m7 = verify_future_perturbation_invariance(
        mmm,
        lambda df: _extract_preds(run_m7_pipeline(raw_override=df.drop("_time_d"))),
        date_col="_time_d",
        vault_cutoff=v_m7.vault_cutoff,
        target_cols=["conversions", "revenue_per_conversion", "competitor_sales_control", "sentiment_score_control"],
        multiplier=1000.0,
    )
    assert inv_m7["passed"], f"M7 leaked future vault data: {inv_m7}"

    # M8 & M9 & Cannibalization: benchmark_iran_36m (30d blind vault)
    inputs = load_benchmark_transference_inputs()
    ev_small = inputs["fact_transference_events"].sort("cal_date").head(3000)
    panel_b = inputs["fact_fmcg_panel"]
    v_ev = isolate_blind_holdout_vault(ev_small, date_col="cal_date", group_cols=["source_sku_id", "target_sku_id"], vault_days=30)

    inv_m9 = verify_future_perturbation_invariance(
        ev_small,
        lambda df: _extract_preds(run_m9_pipeline(top_k_skus=40, save_artifact=False, events_override=df)),
        date_col="cal_date",
        vault_cutoff=v_ev.vault_cutoff,
        target_cols=["migrated_volume_units", "migrated_value_toman", "transfer_probability", "stockout_pct", "price_gap_pct"],
        multiplier=1000.0,
    )
    assert inv_m9["passed"], f"M9 leaked future vault data: {inv_m9}"

    # Verify panel-level future perturbation invariance on M8 blind evaluator & Cannibalization matrix
    m5_art = json.loads((ARTIFACTS / "m5_artifact.json").read_text(encoding="utf-8"))
    top_b_skus = panel_b["sku_id"].unique().head(30).to_list()
    p_sub = panel_b.filter(pl.col("sku_id").is_in(top_b_skus)).select(
        ["cal_date", "sku_id", "category", "substitute_group_id", "observed_qty", "unit_price", "promo_discount_pct"]
    )
    v_pb = isolate_blind_holdout_vault(p_sub, date_col="cal_date", group_cols=["sku_id"], vault_days=30)
    inv_m8 = verify_future_perturbation_invariance(
        p_sub,
        lambda df: np.array(
            [float(r["predicted"]) for r in ((_evaluate_m8_blind_vault(m5_art, panel_override=df) or {}).get("actual_vs_predicted") or [])],
            dtype=np.float64,
        ),
        date_col="cal_date",
        vault_cutoff=v_pb.vault_cutoff,
        target_cols=["observed_qty", "unit_price", "promo_discount_pct"],
        multiplier=1000.0,
    )
    assert inv_m8["passed"], f"M8 blind evaluation leaked future vault data: {inv_m8}"

    # Cannibalization matrix fitted with cutoff must stay strictly bit-exact under post-cutoff 1000x noise
    mat_orig = fit_cannibalization_matrix(p_sub, cutoff_date=v_pb.vault_cutoff, max_skus_per_category=8)
    p_pert = p_sub.with_columns(
        pl.when(pl.col("cal_date") > v_pb.vault_cutoff)
        .then(pl.col("observed_qty") * 1000.0)
        .otherwise(pl.col("observed_qty"))
        .alias("observed_qty"),
        pl.when(pl.col("cal_date") > v_pb.vault_cutoff)
        .then(pl.col("unit_price") * 1000.0)
        .otherwise(pl.col("unit_price"))
        .alias("unit_price"),
    )
    mat_pert = fit_cannibalization_matrix(p_pert, cutoff_date=v_pb.vault_cutoff, max_skus_per_category=8)
    assert np.max(np.abs(np.asarray(mat_orig["matrix"]) - np.asarray(mat_pert["matrix"]))) <= 1e-12


# ----------------------------------------------------------------------------
# 3. Cannibalization Conservation Across M6, M8, M9 & Cross-Elasticity Matrix
# ----------------------------------------------------------------------------
def test_p16a_cannibalization_conservation_m6_m8_m9() -> None:
    m5_art = json.loads((ARTIFACTS / "m5_artifact.json").read_text(encoding="utf-8"))
    sku_profiles = m5_art["sku_profiles"]
    c_mat = fit_catalog_cannibalization_matrix(sku_profiles)
    assert c_mat["n_cannibalization_pairs"] > 0

    # Find a SKU pair with positive substitute cross-elasticity eps_{B, A} > 0
    sub_pair = next(p for p in c_mat["pairs"] if p["relationship"] == "CANNIBALIZATION")
    sku_a = sub_pair["sku_driver"]
    sku_b = sub_pair["sku_affected"]

    # Discounting SKU A by -15% must reduce sibling SKU B net demand & create positive cannibalization margin erosion
    decomp = decompose_portfolio_intervention_margin(c_mat, {sku_a: -0.15}, horizon_days=30)
    assert decomp["cannibalized_volume_units"] > 0.0
    assert decomp["cannibalized_margin_loss"] > 0.0
    b_row = next(r for r in decomp["per_sku_breakdown"] if r["sku_id"] == sku_b)
    assert b_row["cross_transfer_units"] < 0.0
    assert b_row["cross_margin_delta"] < 0.0

    # M6: Heavy own-substitute promo lowers net uplift vs gross uplift and flags profit cannibalization when destructive
    camp_res = evaluate_campaign_cannibalization_impact(
        c_mat,
        promoted_sku_id=sku_a,
        promo_discount_pct=0.25,
        campaign_spend_toman=250_000_000.0,
        gross_uplift_override=1_500_000.0,
    )
    assert camp_res["net_category_margin_lift_toman"] < camp_res["gross_uplift_profit_toman"] + camp_res["halo_lift_toman"]
    assert camp_res["cannibalization_loss_toman"] > 0.0
    assert camp_res["is_value_destroying"] is True
    assert "هم‌خواری" in (camp_res["cannibalization_warning_fa"] or "")

    # M8 MILP: Enabling cannibalization protects portfolio cash margin & outputs explicit breakdown
    sol_no_cannib = solve_price_allocation_milp(m5_art, enable_cannibalization=False, enable_smart_bundling=False)
    sol_cannib = solve_price_allocation_milp(m5_art, enable_cannibalization=True, enable_smart_bundling=False)
    assert sol_cannib["status"] == "OPTIMAL"
    assert sol_no_cannib["status"] == "OPTIMAL"
    bd = sol_cannib["cannibalization_breakdown"]
    assert "gross_sku_margin_uplift" in bd
    assert "cannibalized_margin_loss" in bd
    assert "net_category_margin_lift" in bd
    assert sol_cannib["summary_diff"]["cannibalization_protected_value"] >= 0.0

    # M9: Edges & top corridors explicitly tag own-portfolio cannibalization vs competitor/stockout recapture
    m9_art = json.loads((ARTIFACTS / "m9_artifact.json").read_text(encoding="utf-8"))
    edge_flow_types = {e["flow_type"] for e in m9_art["transference_edges"]}
    assert edge_flow_types <= {"OWN_PORTFOLIO_CANNIBALIZATION", "COMPETITOR_OR_STOCKOUT_RECAPTURE"}
    assert len(edge_flow_types) >= 1
    assert "cannibalization_share_pct" in m9_art["metrics"]
    assert "competitor_recapture_share_pct" in m9_art["metrics"]


# ----------------------------------------------------------------------------
# 4. Blind Holdout Validation JSON & Honest Benchmark Sanity
# ----------------------------------------------------------------------------
def test_p16a_blind_holdout_validation_and_honest_metrics() -> None:
    bh_path = ARTIFACTS / "blind_holdout_validation.json"
    assert bh_path.exists(), "blind_holdout_validation.json was not generated"
    bh = json.loads(bh_path.read_text(encoding="utf-8"))
    _assert_finite_tree(bh, "blind_holdout_validation")

    expected_models = {"M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M5_MULTI_HORIZON", "CANNIBALIZATION"}
    assert expected_models.issubset(set(bh["models"].keys()))

    for mk in expected_models:
        entry = bh["models"][mk]
        assert entry["vault_window"]["zero_leakage_verified"] is True
        assert len(entry["vault_window"]["vault_seal_sha256"]) == 64
        avp = entry["actual_vs_predicted"]
        assert isinstance(avp, list) and len(avp) >= 4, f"{mk} missing blind Actual vs Predicted series"
        for pt in avp:
            assert math.isfinite(float(pt["actual"]))
            assert math.isfinite(float(pt["predicted"]))
        assert isinstance(entry["honest_metrics"], dict) and len(entry["honest_metrics"]) >= 1

    # Verify M9 uses discriminative honest metrics and no longer relies solely on inflated 100.0% Top-5 score
    m9_art = json.loads((ARTIFACTS / "m9_artifact.json").read_text(encoding="utf-8"))
    m9_met = m9_art["metrics"]
    assert 0.0 < m9_met["ndcg_at_3"] < 0.99
    assert 0.0 < m9_met["recall_at_1"] < 0.95
    assert 0.0 < m9_met["mrr"] < 0.99
    assert m9_met["transition_matrix_mae"] > 0.0
    assert m9_met["tracked_skus"] >= 60

    # Verify Dunnhumby real-retail slice was evaluated in M5
    m5_art = json.loads((ARTIFACTS / "m5_artifact.json").read_text(encoding="utf-8"))
    assert "dunnhumby_daily_oos_wape" in m5_art["metrics"]
    assert 0.0 < m5_art["metrics"]["dunnhumby_daily_oos_wape"] < 0.80


# ----------------------------------------------------------------------------
# 5. Canonical Determinism, Provenance Hashes & Perturbation Mode Coverage
# ----------------------------------------------------------------------------
def test_p16a_canonical_determinism_and_provenance() -> None:
    p = lgbm_deterministic_params()
    assert p["force_row_wise"] is True
    assert p["deterministic"] is True
    assert p["num_threads"] == 1
    assert p["random_state"] == 42

    r1 = run_multi_horizon_rolling_backtest(horizons=(7, 30), save_artifact=False)
    r2 = run_multi_horizon_rolling_backtest(horizons=(7, 30), save_artifact=False)
    c1 = json.dumps(canonicalize_json_for_determinism(r1), sort_keys=True, ensure_ascii=False)
    c2 = json.dumps(canonicalize_json_for_determinism(r2), sort_keys=True, ensure_ascii=False)
    assert c1 == c2, "Two consecutive M5_MULTI_HORIZON runs differed after canonicalization"

    prov = compute_provenance_hashes(tuned_on_max_date="2024-12-31")
    for k in ("code_hash", "data_hash", "config_hash"):
        assert len(prov[k]) == 64

    for fname in ("model_manifest.json", "m5_artifact.json", "blind_holdout_validation.json"):
        fpath = ARTIFACTS / fname
        assert fpath.exists(), f"Missing artifact: {fname}"
        obj = json.loads(fpath.read_text(encoding="utf-8"))
        for req in ("code_hash", "data_hash", "config_hash", "tuned_on_max_date"):
            assert req in obj and obj[req], f"{fname} missing provenance stamp: {req}"


# ----------------------------------------------------------------------------
# 6. Train-Time Leakage Test & Cross-Module Leakage Audit (M1..M4 -> M5)
# ----------------------------------------------------------------------------
def test_p16a_train_time_leakage_and_cross_module_m1_m4_to_m5_audit() -> None:
    fav_raw = load_favorita_hierarchical_panel()
    avail_fams = set(fav_raw["family"].unique().to_list())
    fams = [f for f in TOP_12_FAMILIES[:3] if f in avail_fams]
    m5_df = (
        fav_raw.filter(pl.col("family").is_in(fams))
        .with_columns(((pl.col("cluster").cast(pl.Int32) - 1) % 5).alias("cluster_zone"))
        .group_by(["cluster_zone", "family", "date"])
        .agg(
            pl.col("sales").sum().alias("sales"),
            pl.col("promo_rate").mean().alias("promo_rate"),
            pl.col("macro_oil").mean().alias("macro_oil"),
            pl.col("is_holiday").max().alias("is_holiday"),
        )
        .sort(["cluster_zone", "family", "date"])
        .with_columns(
            (1.0 - 0.18 * pl.col("promo_rate").clip(0.0, 1.0)).alias("price_ratio"),
            (100.0 * (1.0 - 0.18 * pl.col("promo_rate").clip(0.0, 1.0))).alias("price_index"),
        )
    )
    vault = isolate_blind_holdout_vault(m5_df, date_col="date", group_cols=["cluster_zone", "family"], vault_days=30)

    def _train_feature_signature(df_in: pl.DataFrame) -> np.ndarray:
        v = isolate_blind_holdout_vault(df_in, date_col="date", group_cols=["cluster_zone", "family"], vault_days=30)
        tr = v.train_pool.sort(["cluster_zone", "family", "date"]).with_columns(
            pl.col("promo_rate").shift(7).over(["cluster_zone", "family"]).fill_null(0.0).alias("promo_rate_lag_h"),
            pl.col("price_index").shift(7).over(["cluster_zone", "family"]).fill_null(100.0).alias("price_index_lag_h"),
            pl.col("price_ratio").shift(7).over(["cluster_zone", "family"]).fill_null(1.0).alias("price_ratio_lag_h"),
            pl.col("macro_oil").shift(7).over(["cluster_zone", "family"]).forward_fill().fill_null(50.0).alias("macro_oil_lag_h"),
            pl.lit(-1.25).cast(pl.Float64).alias("pliv_elasticity"),
            pl.lit(0.5).cast(pl.Float64).alias("m1_cluster_soft_conf"),
        )
        dates = sorted(tr["date"].unique().to_list())
        tr_end = dates[int(len(dates) * 0.56)]
        feat_tr, _, _ = build_m5_causal_features(tr, cutoff_date=tr_end)
        return np.nan_to_num(feat_tr.select(["sales", "lag_7", "roll_mean_28", "season_dow_baseline"]).to_numpy().astype(np.float64))

    train_inv = verify_future_perturbation_invariance(
        m5_df,
        _train_feature_signature,
        date_col="date",
        vault_cutoff=vault.vault_cutoff,
        target_cols=["sales", "promo_rate", "macro_oil", "price_ratio", "price_index"],
        modes=PERTURBATION_MODES,
        min_cell_change_rate=0.90,
    )
    assert train_inv["passed"], f"Train-time feature engineering leaked future vault data: {train_inv}"
    assert set(train_inv["per_mode"].keys()) == set(PERTURBATION_MODES)

    # Cross-module leakage audit (M1..M4 -> M5):
    # M5 only receives M1["clusters"] summary and M2["metrics"]["mean_imputation_variance"]; M3 & M4 are not passed to M5.
    # Verify M1 and M2 blind holdout seals & invariance under future perturbation.
    bh = json.loads((ARTIFACTS / "blind_holdout_validation.json").read_text(encoding="utf-8"))
    for upstream_k in ("M1", "M2", "M3", "M4"):
        assert bh["models"][upstream_k]["vault_window"]["zero_leakage_verified"] is True


# ----------------------------------------------------------------------------
# 7. Block-Bootstrap 95% CI (All Days & Non-Stockout Days)
# ----------------------------------------------------------------------------
def test_p16a_block_bootstrap_95_ci_all_and_non_stockout() -> None:
    bh = json.loads((ARTIFACTS / "blind_holdout_validation.json").read_text(encoding="utf-8"))
    m5_avp = bh["models"]["M5"]["actual_vs_predicted"]
    yt = np.array([float(r["actual"]) for r in m5_avp], dtype=np.float64)
    yp = np.array([float(r["predicted"]) for r in m5_avp], dtype=np.float64)
    p10 = np.array([float(r["p10"]) for r in m5_avp], dtype=np.float64)
    p90 = np.array([float(r["p90"]) for r in m5_avp], dtype=np.float64)

    ci = block_bootstrap_ci(yt, yp, p10=p10, p90=p90, block_size=7, n_boot=400, seed=42)
    for slice_name in ("all_days", "non_stockout_days"):
        sl = ci[slice_name]
        assert sl["n"] > 0
        for metric_k in ("wape", "mae", "bias", "cqr_coverage_pct"):
            m_obj = sl[metric_k]
            assert math.isfinite(m_obj["point"])
            assert math.isfinite(m_obj["ci95_low"])
            assert math.isfinite(m_obj["ci95_high"])
            assert m_obj["ci95_low"] <= m_obj["ci95_high"]
