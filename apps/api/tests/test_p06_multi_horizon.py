"""SANJEH P06 Critic Suite: Adaptive Multi-Horizon (7d..365d), Jalali/Hijri 11d Shift, CPI/FX, Rolling-Origin & Zero-Leakage Tests."""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.main import app
from apps.api.sanjeh_ml.models.m5_probabilistic_forecast import (
    _build_origin_step_features,
    _compute_origin_stats,
    apply_iran_macro_scenario,
    calibrate_horizon_cqr_bc_aci,
    compute_ramadan_annual_shift_diagnostics,
    evaluate_horizon_availability,
    evaluate_rolling_origin_single_horizon,
    fit_jalali_hijri_decomposition,
    load_benchmark_iran_36m_category_panel,
    predict_jalali_hijri_components,
    run_multi_horizon_rolling_backtest,
    simulate_adaptive_multi_horizon_forecast,
    validate_horizon_access,
)

ROOT = get_settings().root_dir
ARTIFACTS = get_settings().artifacts_dir
client = TestClient(app)


def _load_m5_artifact() -> dict:
    return json.loads((ARTIFACTS / "m5_artifact.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# 1. History-Depth Horizon Unlock/Lock Policy + FastAPI 422 Gate + <500ms SLA
# ----------------------------------------------------------------------------
def test_p06_horizon_unlock_lock_rules_and_api_422_gate() -> None:
    # 60 days -> ALL horizons locked
    av_60d = {x["horizon_days"]: x for x in evaluate_horizon_availability(history_depth_days=60)}
    assert all(not av_60d[h]["unlocked"] for h in (7, 14, 30, 90, 180, 365))

    # 90 days -> 7d, 14d unlocked; >=30d locked
    av_90d = {x["horizon_days"]: x for x in evaluate_horizon_availability(history_depth_days=90)}
    assert av_90d[7]["unlocked"] and av_90d[14]["unlocked"]
    assert all(not av_90d[h]["unlocked"] for h in (30, 90, 180, 365))

    # 12 months -> 7, 14, 30, 90 unlocked; 180, 365 locked
    av_12m = {x["horizon_days"]: x for x in evaluate_horizon_availability(history_depth_months=12.0)}
    assert all(av_12m[h]["unlocked"] for h in (7, 14, 30, 90))
    assert not av_12m[180]["unlocked"] and not av_12m[365]["unlocked"]

    # 18m & 24m -> 7..180 unlocked; 365 locked
    for m in (18.0, 24.0):
        av_m = {x["horizon_days"]: x for x in evaluate_horizon_availability(history_depth_months=m)}
        assert all(av_m[h]["unlocked"] for h in (7, 14, 30, 90, 180))
        assert not av_m[365]["unlocked"]

    # 36 months -> all unlocked including 365d
    av_36m = {x["horizon_days"]: x for x in evaluate_horizon_availability(history_depth_months=36.0)}
    assert all(av_36m[h]["unlocked"] for h in (7, 14, 30, 90, 180, 365))

    ok_24, reason_24, _ = validate_horizon_access(365, history_depth_months=24.0)
    assert not ok_24 and "۳۶" in (reason_24 or "")

    # API GET /forecast/horizons
    r_h = client.get("/api/v1/forecast/horizons?history_depth_months=24")
    assert r_h.status_code == 200
    h_map = {x["horizon_days"]: x for x in r_h.json()["horizons"]}
    assert h_map[180]["unlocked"] is True and h_map[365]["unlocked"] is False

    # API POST /forecast/adaptive & /forecast/what-if reject 365d on 24m with HTTP 422
    m5 = _load_m5_artifact()
    sku = next(iter(m5["sku_profiles"].keys()))
    r_422 = client.post(
        "/api/v1/forecast/adaptive",
        json={"sku_id": sku, "horizon_days": 365, "history_depth_months": 24.0},
    )
    assert r_422.status_code == 422
    assert "۳۶" in r_422.json()["detail"]["message_fa"]

    r_wi_422 = client.post(
        "/api/v1/forecast/what-if",
        json={"sku_id": sku, "horizon_days": 365, "history_depth_months": 24.0, "price_change_pct": 0.05},
    )
    assert r_wi_422.status_code == 422

    # Allowed 365d at 36m executes < 500ms with widening P10-P90 bands
    t0 = time.perf_counter()
    r_ok = client.post(
        "/api/v1/forecast/adaptive",
        json={"sku_id": sku, "horizon_days": 365, "history_depth_months": 36.0, "cpi_scenario": "high_inflation"},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r_ok.status_code == 200
    assert elapsed_ms < 500.0
    body = r_ok.json()
    assert len(body["series"]) == 365
    assert body["uncertainty_transparency"]["widening_verified"] is True
    assert body["series"][-1]["band_width_pct"] > body["series"][0]["band_width_pct"]


# ----------------------------------------------------------------------------
# 2. Multi-Year Jalali Solar vs. 11-Day Lunar Hijri Shift Separation
# ----------------------------------------------------------------------------
def test_p06_jalali_solar_vs_hijri_11_day_shift_separation() -> None:
    shifts = compute_ramadan_annual_shift_diagnostics(start_year_jalali=1401, n_years=4)
    assert len(shifts) == 4
    annual_shifts = [s["annual_solar_shift_days"] for s in shifts if s["annual_solar_shift_days"] is not None]
    assert len(annual_shifts) == 3
    for sh in annual_shifts:
        assert -12 <= sh <= -10, f"Expected ~-11d annual lunar shift, got {sh}"

    cat_panel, _ = load_benchmark_iran_36m_category_panel()
    cutoff = date(2024, 9, 1)
    decomp = fit_jalali_hijri_decomposition(cat_panel, cutoff_date=cutoff)
    comp = predict_jalali_hijri_components(decomp, cat_panel.filter(pl.col("cal_date") > cutoff))
    assert float(np.std(comp["jalali_mult"])) > 0.01
    assert float(np.std(comp["hijri_mult"])) > 0.005
    assert np.all(comp["base_pred"] >= 0.0)


# ----------------------------------------------------------------------------
# 3. Iran CPI/FX Scenario Conditioning, Graceful Degradation & PLIV Monotonicity
# ----------------------------------------------------------------------------
def test_p06_iran_cpi_fx_scenarios_and_graceful_degradation() -> None:
    m5 = _load_m5_artifact()
    sku = next(iter(m5["sku_profiles"].keys()))

    res_base = simulate_adaptive_multi_horizon_forecast(
        m5, sku, horizon_days=180, history_depth_months=36.0, cpi_scenario="baseline"
    )
    res_high = simulate_adaptive_multi_horizon_forecast(
        m5, sku, horizon_days=180, history_depth_months=36.0, cpi_scenario="high_inflation"
    )
    res_fx = simulate_adaptive_multi_horizon_forecast(
        m5, sku, horizon_days=180, history_depth_months=36.0, cpi_scenario="fx_shock"
    )
    res_deg = simulate_adaptive_multi_horizon_forecast(
        m5, sku, horizon_days=180, history_depth_months=36.0, macro_available=False
    )

    assert res_deg["macro_scenario"]["degradation_mode"] == "CALENDAR_ONLY_GRACEFUL_FALLBACK"
    assert all(pt["macro_scenario_mult"] == 1.0 for pt in res_deg["series"])
    assert res_high["uncertainty_transparency"]["mean_band_width_pct"] > res_base["uncertainty_transparency"]["mean_band_width_pct"]
    assert res_fx["uncertainty_transparency"]["mean_band_width_pct"] > res_base["uncertainty_transparency"]["mean_band_width_pct"]

    # PLIV-DML downward price monotonicity preserved across multi-horizon
    res_up = simulate_adaptive_multi_horizon_forecast(m5, sku, price_change_pct=0.12, horizon_days=90, history_depth_months=18.0)
    res_dn = simulate_adaptive_multi_horizon_forecast(m5, sku, price_change_pct=-0.06, horizon_days=90, history_depth_months=18.0)
    assert res_up["projected_qty_p50"] < res_dn["projected_qty_p50"]


# ----------------------------------------------------------------------------
# 4. Rolling-Origin Multi-Horizon Backtest (7d, 30d, 90d, 180d, 365d)
# ----------------------------------------------------------------------------
def test_p06_rolling_origin_multi_horizon_backtest_7d_to_365d() -> None:
    res = run_multi_horizon_rolling_backtest(horizons=(7, 30, 90, 180, 365), save_artifact=True)
    assert res["leakage_audit_status"] == "VERIFIED_ZERO_LEAK"
    assert res["monotonic_band_widening_verified"] is True

    widths: list[float] = []
    for h in (7, 30, 90, 180, 365):
        hm = res["per_horizon"][str(h)]
        assert hm["n_origins"] >= 2
        assert hm["n_eval_rows"] >= 100
        assert 0.0 < hm["wape"] <= 0.25, f"Horizon {h}d WAPE out of range: {hm['wape']}"
        assert hm["non_crossing_violations"] == 0
        assert 65.0 <= hm["cqr_empirical_coverage_pct"] <= 95.0, f"Horizon {h}d CQR coverage out of range: {hm['cqr_empirical_coverage_pct']}"
        widths.append(hm["mean_band_width_pct"])

    assert widths == sorted(widths) and len(set(widths)) == 5, f"Expected strictly widening bands 7d..365d, got {widths}"


# ----------------------------------------------------------------------------
# 5. Strict Zero Future Leakage Test (Future Corruption > origin_date)
# ----------------------------------------------------------------------------
def test_p06_strict_zero_future_leakage_on_corrupted_future() -> None:
    cat_panel, _ = load_benchmark_iran_36m_category_panel()
    origin = date(2024, 3, 20)
    rng = np.random.default_rng(2026)

    corrupted = cat_panel.with_columns(
        pl.Series("_rnd_y", rng.uniform(50_000.0, 9_000_000.0, cat_panel.height)),
        pl.Series("_rnd_m", rng.uniform(1000.0, 500_000.0, cat_panel.height)),
    ).with_columns(
        pl.when(pl.col("cal_date") > origin).then(pl.col("_rnd_y")).otherwise(pl.col("demand_qty")).alias("demand_qty"),
        pl.when(pl.col("cal_date") > origin).then(pl.col("_rnd_m")).otherwise(pl.col("cpi_index")).alias("cpi_index"),
        pl.when(pl.col("cal_date") > origin).then(pl.col("_rnd_m")).otherwise(pl.col("fx_free")).alias("fx_free"),
    ).drop(["_rnd_y", "_rnd_m"])

    decomp_a = fit_jalali_hijri_decomposition(cat_panel, cutoff_date=origin)
    decomp_b = fit_jalali_hijri_decomposition(corrupted, cutoff_date=origin)
    for key in ("group_coefs", "coef_jalali", "coef_hijri", "coef_dow", "coef_macro"):
        assert float(np.max(np.abs(decomp_a[key] - decomp_b[key]))) <= 1e-12

    stats_a = _compute_origin_stats(cat_panel, origin)
    stats_b = _compute_origin_stats(corrupted, origin)
    for grp, sa in stats_a.items():
        for k, v in sa.items():
            assert abs(v - stats_b[grp][k]) <= 1e-12

    # Also verify pre-origin predictions & future feature matrices (with uncorrupted macro_override or calendar-only) are identical
    fut_dates = cat_panel.filter((pl.col("cal_date") > origin) & (pl.col("cal_date") <= origin + timedelta(days=90)))
    fut_corr = corrupted.filter((pl.col("cal_date") > origin) & (pl.col("cal_date") <= origin + timedelta(days=90)))
    Xf_a = _build_origin_step_features(fut_dates, stats_a, origin, 90, decomp_a["group_map"])
    Xf_b = _build_origin_step_features(fut_corr, stats_b, origin, 90, decomp_b["group_map"])
    assert float(np.max(np.abs(Xf_a - Xf_b))) <= 1e-12


# ----------------------------------------------------------------------------
# 6. Verified Math Extraction Draft Integrity Check (P07 Handoff)
# ----------------------------------------------------------------------------
def test_p06_math_extraction_draft_completeness_and_paths() -> None:
    draft_path = ROOT / "docs" / "math" / "_math_extraction_draft.md"
    assert draft_path.exists()
    text = draft_path.read_text(encoding="utf-8")
    assert "TODO" not in text and "TBD" not in text

    for idx in range(1, 12):
        assert f"## File {idx:02d}" in text, f"Missing File {idx:02d} section in _math_extraction_draft.md"

    # Every referenced Python source file path must actually exist on disk
    py_paths = set(re.findall(r"`(apps/api/[a-zA-Z0-9_/]+\.py)`", text))
    assert len(py_paths) >= 12
    for rel in py_paths:
        assert (ROOT / rel).exists(), f"Referenced source path does not exist: {rel}"
