"""SANJEH P15-B Critic Verification Suite: Drift Detector, Cold-Start Twins, 10k-SKU M8/M9 Scale, Shadow Gate & API."""
from __future__ import annotations

import copy
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.main import app
from apps.api.repositories.artifact_store import clear_caches
from apps.api.repositories.mlops_jobs_repo import MlopsJobsRepository
from apps.api.routers import v1 as v1_mod
from apps.api.sanjeh_ml.mlops import retrain_manager as mlops_mod
from apps.api.sanjeh_ml.mlops.drift_detector import (
    compute_psi,
    detect_drift_and_regime_shift,
    page_hinkley_test,
)
from apps.api.sanjeh_ml.mlops.retrain_manager import (
    TRACKED_ARTIFACT_FILES,
    RetrainManager,
    evaluate_champion_challenger_shadow_gate,
)
from apps.api.sanjeh_ml.models.cold_start_engine import (
    empirical_bayes_cold_start_blend,
    forecast_cold_start_sku,
    match_attribute_twins,
)
from apps.api.sanjeh_ml.models.m8_price_allocation_opt import solve_price_allocation_milp
from apps.api.sanjeh_ml.models.m9_demand_transference import (
    build_sparse_topk_transference_graph,
    cold_start_attribute_substitutes,
)

ROOT = get_settings().root_dir
client = TestClient(app)


# ----------------------------------------------------------------------------
# 1. Automated Drift & Regime-Shift Detector (PSI + Page-Hinkley)
# ----------------------------------------------------------------------------
def test_p15b_drift_detector_stationary_vs_inflation_fx_shift() -> None:
    rng = np.random.default_rng(1405)

    # Stationary market -> HEALTHY (no unnecessary weekly retrain)
    stationary_windows = {
        "price": (rng.normal(120_000.0, 10_000.0, size=500), rng.normal(121_000.0, 10_200.0, size=250)),
        "cpi_index": (rng.normal(1240.0, 40.0, size=500), rng.normal(1245.0, 42.0, size=250)),
        "stockout_rate": (rng.uniform(0.03, 0.12, size=500), rng.uniform(0.03, 0.125, size=250)),
        "check_maturity_days": (rng.normal(35.0, 7.0, size=500), rng.normal(35.3, 7.1, size=250)),
    }
    stationary_res = rng.normal(0.0, 12.0, size=120)
    out_healthy = detect_drift_and_regime_shift(stationary_windows, residuals=stationary_res)
    assert out_healthy["status"] == "HEALTHY"
    assert out_healthy["retrain_recommended"] is False
    assert out_healthy["max_psi"] < 0.10
    assert out_healthy["page_hinkley"]["triggered"] is False
    assert out_healthy["indicator_label_fa"] == "پایدار"

    # Injected Iranian FX/inflation shock -> CRITICAL_REGIME_SHIFT
    shocked_windows = {
        **stationary_windows,
        "price": (rng.normal(120_000.0, 10_000.0, size=500), rng.normal(195_000.0, 16_000.0, size=250)),
        "cpi_index": (rng.normal(1240.0, 40.0, size=500), rng.normal(1850.0, 80.0, size=250)),
    }
    shocked_res = np.concatenate([rng.normal(0.0, 10.0, size=40), rng.normal(65.0, 12.0, size=60)])
    ph = page_hinkley_test(shocked_res)
    assert ph["triggered"] is True
    assert ph["direction"] == "POSITIVE_SHIFT"
    assert compute_psi(shocked_windows["price"][0], shocked_windows["price"][1]) >= 0.25

    out_crit = detect_drift_and_regime_shift(shocked_windows, residuals=shocked_res)
    assert out_crit["status"] == "CRITICAL_REGIME_SHIFT"
    assert out_crit["retrain_recommended"] is True
    assert "تغییر رژیم" in out_crit["indicator_label_fa"]


# ----------------------------------------------------------------------------
# 2. Cold-Start Attribute Twin Matching + Empirical Bayes Shrinkage (Day 0..30)
# ----------------------------------------------------------------------------
def test_p15b_cold_start_twins_and_empirical_bayes_convergence() -> None:
    m5_art = json.loads((ROOT / "artifacts" / "m5_artifact.json").read_text(encoding="utf-8"))
    target_sku = {
        "sku_id": "SKU-NEW-999",
        "sku_name_fa": "روغن آفتابگردان پخت‌وپز ۱.۸ لیتری جدید",
        "category": "روغن و خواربار",
        "brand": "طبیعت",
        "pack_size_label": "خانواده ۱.۸ لیتری",
        "base_list_price": 155_000.0,
        "m1_cluster_id": 1,
    }

    twins = match_attribute_twins(target_sku, list(m5_art["sku_profiles"].values()), top_k=5)
    assert len(twins) == 5
    assert abs(sum(t["weight"] for t in twins) - 1.0) <= 1e-3
    assert twins[0]["category"] == "روغن و خواربار"

    # Empirical Bayes convergence from Day 0 (pure twin) -> Day 7 -> Day 30 (approaching live mean 320.0)
    twin_curve = twins[0]["velocity_curve_30d"]
    b0 = empirical_bayes_cold_start_blend([], twin_curve, prior_strength_k=14.0)
    b7 = empirical_bayes_cold_start_blend([320.0] * 7, twin_curve, prior_strength_k=14.0)
    b30 = empirical_bayes_cold_start_blend([320.0] * 30, twin_curve, prior_strength_k=14.0)

    assert b0["live_weight"] == 0.0 and b0["twin_weight"] == 1.0
    assert 0.30 <= b7["live_weight"] <= 0.35
    assert b30["live_weight"] > 0.65
    assert abs(b30["blended_mean_daily"] - 320.0) < abs(b0["blended_mean_daily"] - 320.0) + 1e-6

    preview = forecast_cold_start_sku(target_sku, m5_art, live_sales=[310.0, 325.0, 318.0, 330.0], horizon_days=30)
    assert preview["zero_nan_verified"] is True
    assert len(preview["daily_curve"]) == 30
    for pt in preview["daily_curve"]:
        assert np.isfinite(pt["p10"]) and np.isfinite(pt["p50"]) and np.isfinite(pt["p90"])
        assert 0.0 <= pt["p10"] <= pt["p50"] <= pt["p90"]

    # M9 attribute substitutes check
    dim_prods = pl.read_parquet(ROOT / "data" / "processed" / "benchmark_iran_36m" / "dim_products.parquet")
    subs = cold_start_attribute_substitutes(target_sku, dim_prods, top_k=5)
    assert len(subs) == 5


# ----------------------------------------------------------------------------
# 3. 10,000-SKU Stress Tests: M9 Sparse Top-K (100% Attribution) & M8 Lagrangian (<5s, 0 Violations)
# ----------------------------------------------------------------------------
def test_p15b_10000_sku_stress_m9_sparse_topk_and_m8_lagrangian() -> None:
    rng = np.random.default_rng(2027)
    n_skus = 10_000
    cats = [
        "روغن و خواربار",
        "شوینده و بهداشتی",
        "لبنیات",
        "نوشیدنی",
        "خشکبار و تنقلات",
        "محصولات سلولزی",
        "کنسرویجات",
        "چای و قهوه",
        "سس و چاشنی",
        "ماکارونی و غلات",
    ]
    sub_groups = [f"SUB-{i % 30:02d}" for i in range(n_skus)]
    prices = rng.uniform(55_000.0, 280_000.0, size=n_skus).round(-2)
    cogs = (prices * rng.uniform(0.60, 0.78, size=n_skus)).round(-2)
    daily_p50 = rng.uniform(8.0, 120.0, size=n_skus).round(1)
    elasts = rng.uniform(-1.8, -0.6, size=n_skus).round(3)

    dim_10k = pl.DataFrame(
        {
            "sku_id": [f"SKU10K-{i:05d}" for i in range(n_skus)],
            "sku_name_fa": [f"کالای بنچمارک {i}" for i in range(n_skus)],
            "category": [cats[i % len(cats)] for i in range(n_skus)],
            "substitute_group_id": sub_groups,
            "base_list_price": prices,
            "unit_cost_cogs": cogs,
            "own_price_elasticity": elasts,
            "velocity_tier": ["A_CORE" if i < 2500 else ("B_EMERGING" if i < 6500 else "C_SLOW_MOVING") for i in range(n_skus)],
        }
    )

    # A. M9 Within-Category Sparse Top-K (K=15) over 10,000 SKUs
    m9_graph = build_sparse_topk_transference_graph(dim_10k, top_k_per_sku=15)
    assert m9_graph["sku_count"] == n_skus
    assert m9_graph["edge_count"] == n_skus * 15
    assert m9_graph["diagonal_edges"] == 0
    assert m9_graph["why_attribution_sum_violations"] == 0
    assert m9_graph["elapsed_ms"] < 5000.0

    # B. M8 Category-Decomposed Lagrangian + Warm-Start over 10,000 SKUs (< 5s, 0 Cash-Floor violations)
    m5_10k = {
        "sku_profiles": {
            f"SKU10K-{i:05d}": {
                "sku_id": f"SKU10K-{i:05d}",
                "sku_name": f"کالای {i}",
                "category": cats[i % len(cats)],
                "base_list_price": float(prices[i]),
                "unit_cost_cogs": float(cogs[i]),
                "own_price_elasticity": float(elasts[i]),
                "baseline_daily_p50": float(daily_p50[i]),
                "velocity_tier": "A_CORE" if i < 2500 else ("B_EMERGING" if i < 6500 else "C_SLOW_MOVING"),
            }
            for i in range(n_skus)
        }
    }
    t0 = time.perf_counter()
    m8_res = solve_price_allocation_milp(
        m5_artifact=m5_10k,
        horizon_days=30,
        min_portfolio_margin_pct=0.20,
        cash_floor_locked=True,
        enable_abc_capital_allocation=True,
        enable_fair_pricing_guardrail=True,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 5.0
    assert m8_res["solve_time_ms"] < 5000
    assert m8_res["status"] == "OPTIMAL"
    assert m8_res["solver_mode"] == "CATEGORY_DECOMPOSED_LAGRANGIAN_WARM_START"
    assert m8_res["sku_count"] == n_skus
    assert m8_res["cash_floor_violations"] == 0
    assert m8_res["constraint_violations"] == 0
    assert m8_res["summary_diff"]["achieved_portfolio_margin_pct"] >= 20.0
    assert m8_res["abc_capital_allocation"]["all_tiers_within_bounds"] is True
    assert m8_res["fair_pricing_guardrail"]["compliant"] is True


# ----------------------------------------------------------------------------
# 4. Champion-Challenger Shadow Gate + Fast Refit Speedup
# ----------------------------------------------------------------------------
def test_p15b_champion_challenger_shadow_gate_and_fast_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_manifest = json.loads((ROOT / "artifacts" / "model_manifest.json").read_text(encoding="utf-8"))
    base_m5 = json.loads((ROOT / "artifacts" / "m5_artifact.json").read_text(encoding="utf-8"))
    base_m8 = json.loads((ROOT / "artifacts" / "m8_artifact.json").read_text(encoding="utf-8"))

    # Case A: Challenger has BETTER WAPE (0.0823 -> 0.0790) BUT degrades M8 net cash profit -> MUST BE REJECTED!
    challenger_cash_worse = copy.deepcopy(base_manifest)
    challenger_cash_worse["models"]["M5"]["metrics"]["wape"] = 0.0790
    challenger_cash_worse["models"]["M8"]["metrics"]["net_margin_lift_pct"] = (
        float(base_manifest["models"]["M8"]["metrics"]["net_margin_lift_pct"]) - 2.5
    )
    ok_cash, msg_cash, info_cash = evaluate_champion_challenger_shadow_gate(base_manifest, challenger_cash_worse)
    assert ok_cash is False
    assert info_cash["decision"] == "REJECT_CHALLENGER"
    assert info_cash["reason_code"] == "CASH_MARGIN_DEGRADED"
    assert "دروازه سایه" in msg_cash

    # Case B: Challenger degrades Newsvendor realized profit on holdout -> MUST BE REJECTED!
    cand_m5_worse_nv = copy.deepcopy(base_m5)
    for prof in cand_m5_worse_nv["sku_profiles"].values():
        prof["baseline_daily_p50"] = float(prof["baseline_daily_p50"]) * 0.25
        for pt in prof.get("forecast_30d", []):
            pt["p10"] = float(pt["p10"]) * 0.25
            pt["p50"] = float(pt["p50"]) * 0.25
            pt["p90"] = float(pt["p90"]) * 0.25
    holdout = {sid: [float(p["baseline_daily_p50"])] * 10 for sid, p in list(base_m5["sku_profiles"].items())[:4]}
    ok_nv, _, info_nv = evaluate_champion_challenger_shadow_gate(
        base_manifest,
        copy.deepcopy(base_manifest),
        prev_m5=base_m5,
        cand_m5=cand_m5_worse_nv,
        holdout_actuals=holdout,
    )
    assert ok_nv is False
    assert info_nv["reason_code"] == "NEWSVENDOR_PROFIT_DEGRADED"

    # Case C: Superior Challenger (equal/better WAPE & better/equal M8 margin) -> PROMOTED!
    challenger_good = copy.deepcopy(base_manifest)
    challenger_good["models"]["M5"]["metrics"]["wape"] = 0.0810
    challenger_good["models"]["M8"]["metrics"]["net_margin_lift_pct"] = (
        float(base_manifest["models"]["M8"]["metrics"]["net_margin_lift_pct"]) + 0.4
    )
    ok_good, _, info_good = evaluate_champion_challenger_shadow_gate(
        base_manifest,
        challenger_good,
        prev_m5=base_m5,
        cand_m5=base_m5,
        prev_m8=base_m8,
        cand_m8=base_m8,
        holdout_actuals=holdout,
    )
    assert ok_good is True
    assert info_good["decision"] == "PROMOTE_CHALLENGER"

    # Case D: End-to-end fast_refit inside RetrainManager (> 5x faster than full_tournament)
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True)
    for fname in TRACKED_ARTIFACT_FILES:
        src = ROOT / "artifacts" / fname
        if src.exists():
            shutil.copy2(src, art_dir / fname)

    settings = get_settings()
    monkeypatch.setattr(settings, "artifacts_dir", art_dir)
    jobs_repo = MlopsJobsRepository(store_path=art_dir / "mlops_retrain_jobs.json")
    mgr = RetrainManager(
        artifacts_dir=art_dir,
        jobs_repo=jobs_repo,
        cache_clear_fn=lambda: clear_caches(reload_artifacts=True),
    )
    monkeypatch.setattr(mlops_mod, "_RETRAIN_MANAGER", mgr)
    monkeypatch.setattr(v1_mod, "get_retrain_manager", lambda: mgr)
    clear_caches(reload_artifacts=True)

    try:
        app.state.rate_limiter.reset()
        r_refit = client.post("/api/v1/mlops/retrain", json={"mode": "fast_refit"})
        assert r_refit.status_code == 202
        job_id = r_refit.json()["job_id"]
        with client.stream("GET", f"/api/v1/mlops/retrain/{job_id}/stream") as sse_resp:
            assert sse_resp.status_code == 200
            sse_text = "".join(sse_resp.iter_text())
        assert "event: COMPLETED" in sse_text
        updated_man = json.loads((art_dir / "model_manifest.json").read_text(encoding="utf-8"))
        assert updated_man["retrain_mode"] == "fast_refit"
        assert updated_man["fast_refit_summary"]["speedup_vs_full_tournament"] >= 5.0
    finally:
        monkeypatch.undo()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 5. P15-B API Endpoints & P11 Security Headers + BoundedTTLCache Hits
# ----------------------------------------------------------------------------
def test_p15b_api_regime_drift_coldstart_endpoints() -> None:
    app.state.rate_limiter.reset()
    clear_caches(reload_artifacts=True)

    r_reg = client.get("/api/v1/mlops/regime-status")
    assert r_reg.status_code == 200
    assert r_reg.headers.get("x-content-type-options") == "nosniff"
    reg_body = r_reg.json()
    assert reg_body["tier_id"] == 2
    assert reg_body["tier_code"] == "MEDIUM_ENTERPRISE"
    assert reg_body["tier_label_fa"]

    r_drf = client.get("/api/v1/mlops/drift-status")
    assert r_drf.status_code == 200
    drf_body = r_drf.json()
    assert drf_body["status"] in ("HEALTHY", "WARNING_DRIFT", "CRITICAL_REGIME_SHIFT")
    assert "per_feature_psi" in drf_body
    assert "page_hinkley" in drf_body

    r_cs = client.post(
        "/api/v1/forecast/cold-start-preview",
        json={
            "sku_name_fa": "لبنیات جدید پرچرب",
            "category": "لبنیات",
            "brand": "کاله",
            "unit_price": 95_000.0,
            "live_sales_days": [210.0, 225.0, 215.0, 230.0, 220.0],
            "horizon_days": 30,
        },
    )
    assert r_cs.status_code == 200
    cs_body = r_cs.json()
    assert len(cs_body["twins"]) == 5
    assert len(cs_body["daily_curve"]) == 30
    assert cs_body["zero_nan_verified"] is True
