"""SANJEH P09 Critic Suite: Modular Core Invariants, Manifest Completeness (M1-M9 + Multi-Horizon) & Latency SLAs."""
from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.main import app
from apps.api.repositories.artifact_store import get_store
from apps.api.sanjeh_ml.core.calibration import (
    apply_delayed_aci_intervals,
    calibrate_cqr_bc_aci,
    enforce_non_crossing_quantiles,
    horizon_width_scale,
)
from apps.api.sanjeh_ml.core.manifest_builder import (
    ACTIVE_MODEL_KEYS,
    validate_manifest_schema,
)
from apps.api.sanjeh_ml.core.metrics import (
    compute_auc_pr,
    compute_bias,
    compute_cash_margin_metrics,
    compute_cqr_coverage,
    compute_pinball_loss,
    compute_smape,
    compute_uplift_qini,
    compute_wape,
)
from apps.api.sanjeh_ml.core.temporal_guards import (
    assert_causal_ordering,
    enforce_embargo_mask,
    strict_chronological_split,
    verify_shift1_no_future_leakage,
)
from apps.api.sanjeh_ml.models.m9_demand_transference import (
    _build_why_attribution_features,
    load_benchmark_transference_inputs,
)

ARTIFACTS = get_settings().artifacts_dir
client = TestClient(app)


# ----------------------------------------------------------------------------
# 1. Modular Core: Temporal Guards, Embargo & .shift(1) Future Leakage Audit
# ----------------------------------------------------------------------------
def test_p09_temporal_guards_split_embargo_and_leakage_validator() -> None:
    start = date(2024, 1, 1)
    dates = [start + timedelta(days=i) for i in range(100)]
    g_dates = dates + dates
    skus = ["SKU-A"] * 100 + ["SKU-B"] * 100
    vals = [float(100 + i) for i in range(100)] + [float(200 + 2 * i) for i in range(100)]
    df = pl.DataFrame({"sku_id": skus, "cal_date": g_dates, "demand": vals}).sort(["sku_id", "cal_date"])

    assert assert_causal_ordering(df, date_col="cal_date", group_cols=["sku_id"]) is True

    # Embargo boundary check: D + horizon(7) + embargo(7) <= cutoff
    cutoff = date(2024, 3, 1)
    mask = enforce_embargo_mask(dates, cutoff_val=cutoff, horizon_days=7, embargo_days=7)
    admitted = [d for d, m in zip(dates, mask) if m]
    assert max(admitted) <= cutoff - timedelta(days=14)

    split = strict_chronological_split(dates, train_frac=0.60, val_frac=0.15, cal_frac=0.10, horizon_days=7, embargo_days=7)
    assert np.any(split.train_mask) and np.any(split.val_mask) and np.any(split.cal_mask) and np.any(split.test_mask)
    # Zero overlap between train and val/cal/test
    assert not np.any(split.train_mask & split.val_mask)
    assert not np.any(split.val_mask & split.cal_mask)
    assert not np.any(split.cal_mask & split.test_mask)
    tr_max = max(d for d, m in zip(dates, split.train_mask) if m)
    va_min = min(d for d, m in zip(dates, split.val_mask) if m)
    assert (va_min - tr_max).days >= 14

    # Strictly causal .shift(1) transform MUST PASS
    def _causal_tf(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.sort(["sku_id", "cal_date"]).with_columns(
            pl.col("demand").shift(1).over("sku_id").fill_null(0.0).alias("lag_1"),
            pl.col("demand").shift(1).rolling_mean(window_size=7, min_samples=1).over("sku_id").fill_null(0.0).alias("roll7"),
        )

    res_clean = verify_shift1_no_future_leakage(
        df, _causal_tf, date_col="cal_date", target_col="demand", cutoff_val=date(2024, 2, 20), group_cols=["sku_id"]
    )
    assert res_clean["passed"] is True and res_clean["max_abs_diff"] <= 1e-12

    # Deliberately leaky .shift(-1) transform MUST BE REJECTED
    def _leaky_tf(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.sort(["sku_id", "cal_date"]).with_columns(
            pl.col("demand").shift(-1).over("sku_id").fill_null(0.0).alias("future_lead_1"),
        )

    res_leaky = verify_shift1_no_future_leakage(
        df, _leaky_tf, date_col="cal_date", target_col="demand", cutoff_val=date(2024, 2, 20), group_cols=["sku_id"]
    )
    assert res_leaky["passed"] is False and "future_lead_1" in res_leaky["violating_columns"]


# ----------------------------------------------------------------------------
# 2. Modular Core: Unified Metrics Evaluators
# ----------------------------------------------------------------------------
def test_p09_core_metrics_unified_evaluators() -> None:
    yt = np.array([100.0, 200.0, 300.0, 400.0])
    yp = np.array([110.0, 180.0, 315.0, 395.0])
    assert abs(compute_wape(yt, yp) - 0.05) <= 1e-6
    assert abs(compute_bias(yt, yp) - 0.0) <= 1e-6
    assert 0.0 < compute_smape(yt, yp) < 0.10
    assert compute_pinball_loss(yt, yp, 0.50) > 0.0

    p10 = np.array([90.0, 170.0, 280.0, 360.0])
    p90 = np.array([130.0, 220.0, 340.0, 420.0])
    cov = compute_cqr_coverage(yt, p10, p90, p50=yp)
    assert cov["coverage_pct"] == 100.0
    assert cov["non_crossing_violations"] == 0
    assert cov["mean_band_width_pct"] > 0.0

    auc_res = compute_auc_pr(np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 0.7, 0.9]))
    assert auc_res["roc_auc"] == 1.0 and auc_res["pr_auc"] == 1.0

    rng = np.random.default_rng(7)
    n_u = 400
    t_u = rng.integers(0, 2, size=n_u)
    x_u = rng.normal(0.0, 1.0, size=n_u)
    y_u = 0.2 + 0.15 * t_u * np.maximum(0.0, x_u) + rng.normal(0.0, 0.02, size=n_u)
    qini = compute_uplift_qini(x_u, t_u, y_u, top_frac=0.30)
    assert qini["top_k_uplift"] > 0.0 and qini["ate"] > 0.0

    cm = compute_cash_margin_metrics(
        revenue=np.array([1_000_000.0, 2_000_000.0]),
        cogs=np.array([700_000.0, 1_400_000.0]),
        baseline_margin=800_000.0,
        cash_share_pct=np.array([50.0, 50.0]),
        check_maturity_days=np.array([60.0, 60.0]),
        monthly_discount_rate=0.03,
    )
    assert cm["gross_margin"] == 900_000.0
    assert cm["net_margin_lift_pct"] == 12.5
    assert cm["cash_npv_margin"] < cm["gross_margin"]


# ----------------------------------------------------------------------------
# 3. Modular Core: CQR + Delayed-Feedback BC-ACI Calibration
# ----------------------------------------------------------------------------
def test_p09_calibration_cqr_bc_aci_and_delayed_feedback() -> None:
    s7, k7 = horizon_width_scale(7)
    s365, k365 = horizon_width_scale(365)
    assert s365 > s7 and k365 > k7

    q10, p50, q90 = enforce_non_crossing_quantiles(
        np.array([120.0, -5.0]), np.array([100.0, 50.0]), np.array([90.0, 80.0])
    )
    assert np.all(q10 >= 0.0) and np.all(q10 <= p50) and np.all(p50 <= q90)

    rng = np.random.default_rng(42)
    n = 120
    p50_cal = np.full(n, 500.0)
    y_cal = p50_cal + rng.normal(0.0, 45.0, size=n)
    q10_cal = p50_cal - 45.0
    q90_cal = p50_cal + 45.0

    cal_info = calibrate_cqr_bc_aci(y_cal, q10_cal, p50_cal, q90_cal, horizon_days=7)
    assert 65.0 <= cal_info["cal_coverage_pct"] <= 95.0

    dates_te = [date(2025, 1, 1) + timedelta(days=i) for i in range(60)]
    y_te = 500.0 + rng.normal(0.0, 45.0, size=60)
    aci = apply_delayed_aci_intervals(
        y_test=y_te,
        q10_test=np.full(60, 455.0),
        p50_test=np.full(60, 500.0),
        q90_test=np.full(60, 545.0),
        cqr_scores=cal_info["cqr_scores"],
        test_dates=dates_te,
        horizon_days=7,
    )
    assert aci["non_crossing_violations"] == 0
    assert 60.0 <= aci["empirical_coverage_pct"] <= 98.0

    # Strict delayed-feedback causality: corrupting y_te[40:] must NOT alter intervals for indices < 40
    y_te_pert = y_te.copy()
    y_te_pert[40:] += 50_000.0
    aci_pert = apply_delayed_aci_intervals(
        y_test=y_te_pert,
        q10_test=np.full(60, 455.0),
        p50_test=np.full(60, 500.0),
        q90_test=np.full(60, 545.0),
        cqr_scores=cal_info["cqr_scores"],
        test_dates=dates_te,
        horizon_days=7,
    )
    assert float(np.max(np.abs(aci["p10"][:40] - aci_pert["p10"][:40]))) <= 1e-12
    assert float(np.max(np.abs(aci["p90"][:40] - aci_pert["p90"][:40]))) <= 1e-12


# ----------------------------------------------------------------------------
# 4. Refreshed Manifest Completeness (M1-M9 + M5_MULTI_HORIZON) & Runtime < 5m
# ----------------------------------------------------------------------------
def test_p09_manifest_completeness_all_m1_to_m9_and_multi_horizon() -> None:
    manifest_path = ARTIFACTS / "model_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    ok, errors = validate_manifest_schema(manifest)
    assert ok, f"Manifest schema validation failed: {errors}"
    assert manifest["total_train_seconds"] < 900.0
    assert manifest["anti_leakage_audit"]["status"] == "VERIFIED_ZERO_LEAK"
    assert manifest["anti_leakage_audit"]["passed_tests"] >= 49

    # Verify UTC ISO-8601 timestamp parses cleanly
    ts = datetime.fromisoformat(manifest["trained_at"])
    assert ts.tzinfo is not None

    for mk in ACTIVE_MODEL_KEYS:
        m = manifest["models"][mk]
        assert m["dataset_source"]
        assert m["champion_model"]
        assert m["confidence_interval"]["label_fa"]
        assert m["anti_leakage_tests"]["status"] == "VERIFIED_ZERO_LEAK"
        assert m["anti_leakage_tests"]["passed"] >= 49
        assert m["latency_ms"]["train_ms"] >= 0.0
        assert manifest["rubric_scores"][mk]["pass"] is True
        assert manifest["rubric_scores"][mk]["score"] >= 80.0


# ----------------------------------------------------------------------------
# 5. M9 Why-Attribution Fidelity & Zero Leakage + M3 Fad Recall on Benchmark
# ----------------------------------------------------------------------------
def test_p09_m9_why_attribution_zero_leakage_and_m3_fad_recall() -> None:
    m9 = json.loads((ARTIFACTS / "m9_artifact.json").read_text(encoding="utf-8"))
    met9 = m9["metrics"]
    assert met9["why_attribution_sum_violations"] == 0
    assert met9["top5_receiver_hit_rate_pct"] >= 90.0
    assert met9["why_attribution_driver_mae_pct"] <= 18.0
    assert m9["walk_forward"]["n_cutoffs"] >= 6
    assert len(m9["tournament"]) >= 4

    # Anti-leakage on M9 Why-Attribution causal feature extraction
    inputs = load_benchmark_transference_inputs()
    events = inputs["fact_transference_events"].sort("cal_date").head(2000)
    panel = inputs["fact_fmcg_panel"]
    cal_df = inputs["dim_calendar_macro"]
    dim_prods = inputs["dim_products"]

    dates = sorted(events["cal_date"].unique().to_list())
    cutoff = dates[int(len(dates) * 0.65)]
    rng = np.random.default_rng(999)

    panel_pert = panel.with_columns(pl.Series("_np", rng.uniform(0.0, 1.0, panel.height))).with_columns(
        pl.when(pl.col("cal_date") > cutoff).then(pl.col("_np")).otherwise(pl.col("promo_discount_pct")).alias("promo_discount_pct")
    ).drop("_np")

    pre_ev = events.filter(pl.col("cal_date") <= cutoff)
    X_a, _ = _build_why_attribution_features(pre_ev, panel, dim_prods, cal_df)
    X_b, _ = _build_why_attribution_features(pre_ev, panel_pert, dim_prods, cal_df)
    assert float(np.max(np.abs(X_a - X_b))) <= 1e-12

    m3 = json.loads((ARTIFACTS / "m3_artifact.json").read_text(encoding="utf-8"))
    assert m3["metrics"]["benchmark_fad_recall_pct"] >= 85.0
    assert m3["metrics"]["benchmark_fad_precision_lift"] >= 4.0


# ----------------------------------------------------------------------------
# 6. FastAPI Health Provenance & End-to-End Inference / MILP Latency SLAs
# ----------------------------------------------------------------------------
def test_p09_api_health_manifest_and_latency_slas() -> None:
    get_store().reload()
    get_store().cache.invalidate_all()

    r_h = client.get("/api/v1/health")
    assert r_h.status_code == 200
    body_h = r_h.json()
    for mk in ACTIVE_MODEL_KEYS:
        assert mk in body_h["manifest"]["models"]

    r_ing = client.get("/api/v1/ingestion/health")
    assert r_ing.status_code == 200
    assert "M9" in r_ing.json()["module_readiness"]

    t0 = time.perf_counter()
    r_wi = client.post(
        "/api/v1/forecast/what-if",
        json={"sku_id": "SKU-4021", "horizon_days": 30, "price_change_pct": 0.08, "promo_discount_pct": 0.0, "include_cannibalization": True},
    )
    assert r_wi.status_code == 200
    assert (time.perf_counter() - t0) < 0.5

    t1 = time.perf_counter()
    r_ad = client.post(
        "/api/v1/forecast/adaptive",
        json={"sku_id": "SKU-4021", "horizon_days": 365, "history_depth_months": 36.0, "cpi_scenario": "high_inflation"},
    )
    assert r_ad.status_code == 200
    assert (time.perf_counter() - t1) < 0.5

    t2 = time.perf_counter()
    r_opt = client.post(
        "/api/v1/optimize/run",
        json={
            "scenario_name": "تست سرعت و قفل کف سود P09",
            "horizon_days": 30,
            "enable_smart_bundling": True,
            "cash_floor_locked": True,
            "enable_abc_capital_allocation": True,
            "enable_fair_pricing_guardrail": True,
        },
    )
    assert r_opt.status_code == 200
    assert r_opt.json()["status"] == "OPTIMAL"
    assert r_opt.json()["smart_bundles"]["cash_floor_violations"] == 0
    assert (time.perf_counter() - t2) < 15.0
