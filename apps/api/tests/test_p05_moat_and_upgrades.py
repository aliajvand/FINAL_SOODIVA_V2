"""SANJEH P05 Critic Suite: Unit, Integration, Security/RLS & Zero-Leakage Tests for M1/M2/M3/M8 Upgrades + M9/AB/Context/Trends."""
from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.main import app
from apps.api.repositories.decision_context_repo import DecisionContextRepository
from apps.api.sanjeh_ml.contracts.schemas import WhyAttributionDrivers
from apps.api.sanjeh_ml.data_fabric.external_trend_feed import (
    EgressGuardError,
    ExternalTrendFeedStore,
    compute_cold_start_fusion_multipliers,
    filter_signals_causal,
    sign_trend_payload,
    verify_feed_signature,
    verify_zero_erp_egress_payload,
)
from apps.api.sanjeh_ml.data_fabric.loaders import load_dunnhumby_sample
from apps.api.sanjeh_ml.models.ab_experiment_engine import (
    ABExperimentRepository,
    evaluate_regional_ab_experiment,
    match_regional_pairs,
)
from apps.api.sanjeh_ml.models.m1_segmentation import (
    compute_monthly_cluster_migration_matrix,
    compute_monthly_migration_from_assignments,
    fit_m1_preprocessing,
)
from apps.api.sanjeh_ml.models.m2_censored_demand import (
    ingest_unfulfilled_demand_signals,
    load_benchmark_unfulfilled_signals,
    reconstruct_demand_with_unfulfilled_signals,
)
from apps.api.sanjeh_ml.models.m3_forward_buying import (
    separate_fad_vs_sustained_trend,
    summarize_fad_vs_trend,
)
from apps.api.sanjeh_ml.models.m8_price_allocation_opt import (
    solve_price_allocation_milp,
    solve_smart_bundling_milp,
)
from apps.api.sanjeh_ml.models.m9_demand_transference import (
    compute_why_attribution_4driver,
    estimate_transition_matrix,
    load_benchmark_transference_inputs,
    run_m9_pipeline,
)

ROOT = get_settings().root_dir
ARTIFACTS = get_settings().artifacts_dir
client = TestClient(app)


def _load_artifact(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# 1. M1 Monthly Cluster Migration Matrix + Zero Future Leakage
# ----------------------------------------------------------------------------
def test_p05_m1_monthly_migration_matrix_and_zero_leakage() -> None:
    # Deterministic row-stochastic check on synthetic assignments
    res_syn = compute_monthly_migration_from_assignments(
        [
            ("M1", {1: 0, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4}),
            ("M2", {1: 0, 2: 1, 3: 1, 4: 1, 5: 3, 6: 4}),
            ("M3", {1: 0, 2: 1, 3: 2, 4: 1, 5: 2, 6: 4}),
        ],
        k_used=5,
    )
    assert res_syn["period_count"] == 2
    for per in res_syn["periods"]:
        probs = np.array(per["probability_matrix"], dtype=np.float64)
        counts = np.array(per["counts_matrix"], dtype=np.int64)
        for r_i in range(5):
            if counts[r_i].sum() > 0:
                assert abs(probs[r_i].sum() - 1.0) <= 1e-3

    # Real Dunnhumby zero-leakage test across monthly cutoffs <= cut_wk
    from sklearn.cluster import KMeans

    dunn = load_dunnhumby_sample(160_000)
    max_wk = int(dunn["WEEK_NO"].max())
    cut_wk = int(max_wk * 0.85)
    prep = fit_m1_preprocessing(dunn, max_week=int(max_wk * 0.45))
    km = KMeans(n_clusters=5, n_init=8, random_state=42).fit(prep["Z_prev_cos"])
    remap = {i: i for i in range(5)}
    ref_cents = np.array([prep["Z_prev_cos"][km.labels_ == c].mean(axis=0) for c in range(5)])

    rng = np.random.default_rng(2028)
    dunn_pert = dunn.with_columns(pl.Series("_n", rng.uniform(10.0, 1e6, dunn.height))).with_columns(
        pl.when(pl.col("WEEK_NO") > cut_wk).then(pl.col("_n")).otherwise(pl.col("SALES_VALUE")).alias("SALES_VALUE")
    ).drop("_n")

    mig_a = compute_monthly_cluster_migration_matrix(
        dunn, prep, km, remap, ref_cents, "UMAP-Cosine+KMeans-K5", k_used=5, start_week=int(max_wk * 0.35), end_week=cut_wk, period_weeks=4
    )
    mig_b = compute_monthly_cluster_migration_matrix(
        dunn_pert, prep, km, remap, ref_cents, "UMAP-Cosine+KMeans-K5", k_used=5, start_week=int(max_wk * 0.35), end_week=cut_wk, period_weeks=4
    )
    assert mig_a["period_count"] >= 2
    assert mig_a["aggregate_counts"] == mig_b["aggregate_counts"], "Future data leaked into M1 monthly migration matrix!"


# ----------------------------------------------------------------------------
# 2. M2 Unfulfilled Demand Signals (Rejected Visitor Orders + Abandoned Carts)
# ----------------------------------------------------------------------------
def test_p05_m2_unfulfilled_signals_benchmark_and_zero_leakage() -> None:
    panel = load_benchmark_unfulfilled_signals().head(60_000)
    dates = sorted(panel["cal_date"].unique().to_list())
    cutoff = dates[int(len(dates) * 0.70)]

    # Inject synthetic abandoned_cart_qty + credit_rejected_orders_qty to verify full ERP signal union
    panel_erp = panel.with_columns(
        pl.when(pl.col("is_stockout")).then(pl.col("rejected_visitor_orders_qty") * 0.25).otherwise(0.0).alias("abandoned_cart_qty"),
        pl.when(pl.col("is_stockout")).then(pl.col("rejected_visitor_orders_qty") * 0.10).otherwise(0.0).alias("credit_rejected_orders_qty"),
    )
    res = reconstruct_demand_with_unfulfilled_signals(panel_erp, cutoff_date=cutoff)
    assert res["physical_floor_violations"] == 0
    assert res["total_rejected_orders_qty"] > 0.0
    assert res["total_abandoned_cart_qty"] > 0.0
    assert res["total_credit_rejected_qty"] > 0.0
    assert res["wape_with_unfulfilled_signals"] <= res["wape_baseline_sales_only"]

    # Strict anti-leakage check: corrupting rows > cutoff must NOT change pre-cutoff features or capture ratio
    rng = np.random.default_rng(77)
    pert = panel_erp.with_columns(pl.Series("_nr", rng.uniform(0.0, 5000.0, panel_erp.height))).with_columns(
        pl.when(pl.col("cal_date") > cutoff).then(pl.col("_nr")).otherwise(pl.col("rejected_visitor_orders_qty")).alias("rejected_visitor_orders_qty")
    ).drop("_nr")

    f_a, s_a = ingest_unfulfilled_demand_signals(panel_erp, cutoff_date=cutoff)
    f_b, s_b = ingest_unfulfilled_demand_signals(pert, cutoff_date=cutoff)
    assert abs(s_a["calibrated_capture_ratio"] - s_b["calibrated_capture_ratio"]) <= 1e-12
    pre_a = f_a.filter(pl.col("cal_date") <= cutoff).sort(["outlet_id", "sku_id", "cal_date"])
    pre_b = f_b.filter(pl.col("cal_date") <= cutoff).sort(["outlet_id", "sku_id", "cal_date"])
    for c in ("lag1_unfulfilled_qty", "roll7_unfulfilled_qty", "roll7_rejection_rate", "signal_implied_demand"):
        diff = float(np.max(np.abs(pre_a[c].to_numpy() - pre_b[c].to_numpy())))
        assert diff <= 1e-12, f"Future unfulfilled signal leaked into {c}: diff={diff}"


# ----------------------------------------------------------------------------
# 3. M3 Fad (6-8w) vs. Sustained Trend Separator + Zero Future Leakage
# ----------------------------------------------------------------------------
def test_p05_m3_fad_vs_sustained_trend_separator_and_zero_leakage() -> None:
    start = date(2024, 1, 1)
    n_days = 240
    dates = [start + timedelta(days=i) for i in range(n_days)]

    # SKU-FAD: baseline ~100, 6-week (42d) viral spike at day 100..141 (~220), then returns to ~100
    y_fad = [100.0 + (i % 5) * 1.5 for i in range(n_days)]
    for i in range(100, 142):
        y_fad[i] = 230.0

    # SKU-SUST: baseline ~100, permanent structural shift to ~185 starting day 90..239 (150 days > 56d)
    y_sust = [100.0 + (i % 5) * 1.5 for i in range(n_days)]
    for i in range(90, n_days):
        y_sust[i] = 185.0

    df_syn = pl.DataFrame(
        {
            "sku_id": ["SKU-FAD"] * n_days + ["SKU-SUST"] * n_days,
            "cal_date": dates + dates,
            "observed_qty": y_fad + y_sust,
        }
    )
    sep = separate_fad_vs_sustained_trend(df_syn, date_col="cal_date", value_col="observed_qty", group_col="sku_id")
    fad_win = sep.filter((pl.col("sku_id") == "SKU-FAD") & (pl.col("cal_date") >= dates[105]) & (pl.col("cal_date") <= dates[135]))
    sust_late = sep.filter((pl.col("sku_id") == "SKU-SUST") & (pl.col("cal_date") >= dates[165]))
    assert fad_win["is_detected_fad"].mean() >= 0.80
    assert sust_late["is_detected_sustained_trend"].mean() >= 0.90

    # Strict anti-leakage: perturb all rows > cutoff and assert pre-cutoff classification is identical
    cutoff = dates[125]
    rng = np.random.default_rng(11)
    df_pert = df_syn.with_columns(pl.Series("_ny", rng.uniform(1.0, 5000.0, df_syn.height))).with_columns(
        pl.when(pl.col("cal_date") > cutoff).then(pl.col("_ny")).otherwise(pl.col("observed_qty")).alias("observed_qty")
    ).drop("_ny")
    sep_a = separate_fad_vs_sustained_trend(df_syn).filter(pl.col("cal_date") <= cutoff).sort(["sku_id", "cal_date"])
    sep_b = separate_fad_vs_sustained_trend(df_pert).filter(pl.col("cal_date") <= cutoff).sort(["sku_id", "cal_date"])
    assert sep_a["trend_regime"].to_list() == sep_b["trend_regime"].to_list()
    assert float(np.max(np.abs(sep_a["fad_component_qty"].to_numpy() - sep_b["fad_component_qty"].to_numpy()))) <= 1e-12

    # Benchmark Iran 36m validation (rare 0.44% SKU-specific Fad windows on M2-reconstructed demand)
    bench_panel = load_benchmark_unfulfilled_signals().head(90_000)
    sep_bench = separate_fad_vs_sustained_trend(bench_panel, value_col="true_unconstrained_demand_qty")
    summ = summarize_fad_vs_trend(sep_bench, group_col="sku_id", ground_truth_fad_col="is_fad_window")
    assert summ["detected_fad_skus"] >= 1
    assert summ["ground_truth_validation"]["fad_recall"] >= 0.85
    assert summ["ground_truth_validation"]["precision_lift_over_base"] >= 4.0


# ----------------------------------------------------------------------------
# 4. M8 Smart Bundling + 3-Tier A/B/C Capital + Fair Pricing Guardrail
# ----------------------------------------------------------------------------
def test_p05_m8_smart_bundling_abc_capital_and_fair_pricing() -> None:
    m5 = _load_artifact("m5_artifact.json")
    m1 = _load_artifact("m1_artifact.json")

    res = solve_price_allocation_milp(
        m5_artifact=m5,
        m1_artifact=m1,
        min_portfolio_margin_pct=0.18,
        enable_smart_bundling=True,
        cash_floor_locked=True,
        enable_abc_capital_allocation=True,
        enable_fair_pricing_guardrail=True,
        individual_price_overrides={
            "OUT-0012:SKU-4021": 450_000.0,  # Gouging attempt far above cluster/cost ceiling
        },
    )
    assert res["status"] == "OPTIMAL"
    assert res["solve_time_ms"] < 3000

    # (a) Margin-Safe Smart Bundling under Cash-Floor Lock
    bundles = res["smart_bundles"]
    assert bundles is not None
    assert bundles["cash_floor_locked"] is True
    assert bundles["cash_floor_violations"] == 0
    assert len(bundles["bundles"]) >= 1
    for b in bundles["bundles"]:
        assert b["preserved_margin_pct"] >= 18.0
        assert b["slow_sku_id"] != b["anchor_sku_id"]

    # (b) 3-Tier A/B/C Capital Allocation bounds (Core A 60-70%, Emerging B 20-30%, Test C 5-15%)
    abc = res["abc_capital_allocation"]
    assert abc is not None
    assert abc["all_tiers_within_bounds"] is True
    assert 60.0 - 0.05 <= abc["tiers"]["A_CORE"]["share_pct"] <= 70.0 + 0.05
    assert 20.0 - 0.05 <= abc["tiers"]["B_EMERGING"]["share_pct"] <= 30.0 + 0.05
    assert 5.0 - 0.05 <= abc["tiers"]["C_SLOW_MOVING"]["share_pct"] <= 15.0 + 0.05

    # (c) Fair & Transparent Dynamic Pricing Guardrail blocks arbitrary gouging
    fair = res["fair_pricing_guardrail"]
    assert fair["enabled"] is True
    assert fair["compliant"] is True
    assert fair["max_observed_cluster_spread_pct"] <= 6.01
    assert fair["blocked_gouging_count"] == 1
    assert fair["blocked_gouging_attempts"][0]["sku_id"] == "SKU-4021"

    # Direct Cash-Floor Lock verification when floor is impossible (92% margin)
    locked_out = solve_smart_bundling_milp(
        skus=list(m5["sku_profiles"].values()),
        cash_floor_margin_pct=0.92,
        cash_floor_locked=True,
    )
    assert locked_out["cash_floor_violations"] == 0
    assert len(locked_out["bundles"]) == 0

    # Contradictory A/B/C bounds must trigger INFEASIBLE + IIS conflict report
    bad_abc = solve_price_allocation_milp(
        m5_artifact=m5,
        m1_artifact=m1,
        enable_abc_capital_allocation=True,
        abc_tier_a_bounds=(0.80, 0.90),
        abc_tier_b_bounds=(0.25, 0.35),
        abc_tier_c_bounds=(0.10, 0.20),
    )
    assert bad_abc["status"] == "INFEASIBLE"
    assert len(bad_abc.get("infeasibility_report", {}).get("iis_conflicts", [])) >= 1


# ----------------------------------------------------------------------------
# 5. M9 Demand Transference & 4-Driver Why-Attribution + 4th Topology Mode
# ----------------------------------------------------------------------------
def test_p05_m9_demand_transference_and_zero_leakage() -> None:
    m9 = _load_artifact("m9_artifact.json")
    assert m9["metrics"]["transition_matrix_valid"] is True
    assert m9["metrics"]["diagonal_max"] == 0.0
    assert m9["metrics"]["why_attribution_sum_violations"] == 0
    assert 11_000 <= m9["metrics"]["events_validated"] <= 12_000
    assert len(m9["product_nodes"]) >= 12
    assert len(m9["transference_edges"]) >= 10
    assert len(m9["migration_timeline"]) >= 10

    # Verify SKU node attributes and 100.0% sum on every node & edge
    for pn in m9["product_nodes"]:
        assert pn["category"] and pn["brand"] and pn["price_tier"] in {"ECONOMY", "MAINSTREAM", "PREMIUM"} and pn["pack_size_usage"]
        w = WhyAttributionDrivers(**pn["why_attribution"])
        assert abs(w.stockout_pct + w.price_gap_pct + w.trend_campaign_pct + w.seasonality_pct - 100.0) <= 0.05

    # Anti-leakage: corrupting transference events > cutoff_date must not alter P(j|i) estimated <= cutoff_date
    inputs = load_benchmark_transference_inputs()
    events = inputs["fact_transference_events"]
    dates = sorted(events["cal_date"].unique().to_list())
    cutoff = dates[int(len(dates) * 0.65)]
    rng = np.random.default_rng(99)
    ev_pert = events.with_columns(pl.Series("_nv", rng.uniform(1.0, 99999.0, events.height))).with_columns(
        pl.when(pl.col("cal_date") > cutoff).then(pl.col("_nv")).otherwise(pl.col("migrated_volume_units")).alias("migrated_volume_units")
    ).drop("_nv")

    tm_a = estimate_transition_matrix(inputs["dim_products"], events, cutoff_date=cutoff, top_k_skus=20)
    tm_b = estimate_transition_matrix(inputs["dim_products"], ev_pert, cutoff_date=cutoff, top_k_skus=20)
    assert tm_a["sku_ids"] == tm_b["sku_ids"]
    assert float(np.max(np.abs(np.array(tm_a["matrix"]) - np.array(tm_b["matrix"])))) <= 1e-12

    # 4th Topology Mode API contract check
    r_topo = client.get("/api/v1/topology/graph?mode=demand_transference")
    assert r_topo.status_code == 200
    body = r_topo.json()
    assert body["mode"] == "demand_transference"
    assert len(body["product_nodes"]) >= 12
    assert len(body["transference_edges"]) >= 10
    assert len(body["migration_timeline"]) >= 10
    w_sum = body["why_attribution_summary"]
    assert abs(w_sum["stockout_pct"] + w_sum["price_gap_pct"] + w_sum["trend_campaign_pct"] + w_sum["seasonality_pct"] - 100.0) <= 0.05


# ----------------------------------------------------------------------------
# 6. Controlled Regional A/B Pilot Engine + Anti-Leakage Pre-Matching
# ----------------------------------------------------------------------------
def test_p05_ab_experiment_engine_and_zero_leakage(tmp_path: Path) -> None:
    panel = pl.read_parquet(
        ROOT / "data" / "processed" / "benchmark_iran_36m" / "fact_fmcg_panel.parquet",
        columns=["cal_date", "region_id", "gross_margin_toman", "net_revenue_toman", "cash_share_pct", "check_maturity_days"],
    )
    start_d = date(2024, 6, 1)
    end_d = date(2024, 7, 31)

    # Anti-leakage: corrupt post-start_date margin and ensure match_regional_pairs produces identical weights
    rng = np.random.default_rng(123)
    panel_pert = panel.with_columns(pl.Series("_nm", rng.uniform(1e5, 1e8, panel.height))).with_columns(
        pl.when(pl.col("cal_date") >= start_d).then(pl.col("_nm")).otherwise(pl.col("gross_margin_toman")).alias("gross_margin_toman")
    ).drop("_nm")

    m_a = match_regional_pairs(panel, treatment_regions=["REG-THR"], start_date=start_d)
    m_b = match_regional_pairs(panel_pert, treatment_regions=["REG-THR"], start_date=start_d)
    assert m_a["spillover_guard_ok"] is True
    assert m_a["synthetic_control_weights"] == m_b["synthetic_control_weights"]
    assert abs(m_a["propensity_match_score"] - m_b["propensity_match_score"]) <= 1e-12

    # Verify 60-day lift detection when a +5.0% cash-margin lift is applied in treatment region
    ev = evaluate_regional_ab_experiment(
        panel,
        treatment_regions=["REG-THR"],
        control_regions=m_a["control_regions"],
        start_date=start_d,
        end_date=end_d,
        synthetic_weights=m_a["synthetic_control_weights"],
        injected_treatment_lift_pct=5.0,
    )
    assert ev["ci_95_lower"] < ev["cash_margin_lift_pct"] < ev["ci_95_upper"]
    assert 0.0 <= ev["p_value"] <= 1.0
    assert len(ev["daily_series"]) >= 5

    repo = ABExperimentRepository(store_path=tmp_path / "ab.json")
    assert len(repo.list_experiments()) >= 2

    # API routes
    assert client.get("/api/v1/experiments").status_code == 200
    r_mp = client.post("/api/v1/experiments/match-pairs", json={"treatment_regions": ["REG-THR"], "start_date": "2024-06-01"})
    assert r_mp.status_code == 200 and r_mp.json()["spillover_guard_ok"] is True


# ----------------------------------------------------------------------------
# 7. Decision Context Repository (Tenant Isolation + 30/60d Feedback Loop)
# ----------------------------------------------------------------------------
def test_p05_decision_context_repo_crud_and_isolation(tmp_path: Path) -> None:
    org_a = "11111111-1111-4111-8111-111111111111"
    org_b = "22222222-2222-4222-8222-222222222222"
    repo = DecisionContextRepository(store_path=tmp_path / "decisions.json")

    created = repo.create_decision(
        {
            "org_id": org_a,
            "actor_role": "cfo",
            "source_module": "M8",
            "entity_type": "SKU",
            "entity_id": "SKU-4021",
            "decision_action": "MODIFIED",
            "why_tags": ["بهای جایگزینی ارز"],
            "rationale_fa": "تعدیل سقف قیمت بر اساس موجودی نقدی",
            "expected_margin_delta": 100_000_000.0,
        }
    )
    did = created["decision_id"]
    assert repo.get_decision(did, org_id=org_a) is not None
    assert repo.get_decision(did, org_id=org_b) is None

    with pytest.raises(PermissionError):
        repo.record_realized_outcome(did, org_id=org_b, actual_margin_30d=95_000_000.0)

    ev30 = repo.record_realized_outcome(did, org_id=org_a, actual_margin_30d=112_000_000.0)
    assert ev30["outcome_status"] == "EVALUATED_30D"
    ev60 = repo.record_realized_outcome(did, org_id=org_a, actual_margin_60d=124_000_000.0)
    assert ev60["outcome_status"] == "EVALUATED_60D"
    assert ev60["realized_vs_expected_delta"] == 24_000_000.0

    roi = repo.get_roi_summary(org_id=org_a)
    assert roi["total_decisions"] == 1 and roi["human_override_avg_alpha"] == 24_000_000.0

    # API routes
    assert client.get("/api/v1/decisions").status_code == 200
    assert client.get("/api/v1/decisions/roi-summary").status_code == 200


# ----------------------------------------------------------------------------
# 8. External One-Way Trend Feed (Zero ERP Egress, HMAC & Causal Cold-Start)
# ----------------------------------------------------------------------------
def test_p05_external_trend_feed_zero_egress_hmac_and_causal(tmp_path: Path) -> None:
    with pytest.raises(EgressGuardError):
        verify_zero_erp_egress_payload({"category_tag": "لبنیات", "nested": {"outlet_id": "OUT-0001"}})
    assert verify_zero_erp_egress_payload({"category_tag": "لبنیات", "since_iso": "2025-01-01T00:00:00Z"}) is True

    store = ExternalTrendFeedStore(store_path=tmp_path / "trends.json")
    payload = {
        "org_id": None,
        "signal_source": "SEARCH_VELOCITY",
        "category_tag": "لبنیات",
        "signal_title_fa": "رشد جست‌وجوی پنیر سفید کم‌نمک",
        "signal_strength": 88.0,
        "estimated_lifespan_wks": 18,
        "fad_classification": "SUSTAINED_TREND",
        "observed_at": "2025-02-01T12:00:00+00:00",
        "observed_jalali": "1403/11/13",
    }
    sig = sign_trend_payload(payload)
    assert verify_feed_signature(payload, sig) is True
    assert verify_feed_signature(payload, "0" * 64) is False

    ingested = store.ingest_signal({**payload, "signature_hmac": sig})
    assert ingested["category_tag"] == "لبنیات"

    # Anti-leakage: cutoff BEFORE observed_at excludes future signal
    pre_cut = filter_signals_causal(store.list_signals(), cutoff_dt="2025-01-31T23:59:59+00:00")
    assert all(s["feed_id"] != ingested["feed_id"] for s in pre_cut)
    fusion_pre = compute_cold_start_fusion_multipliers(
        store.list_signals(), category_tag="لبنیات", history_days=10, cutoff_dt="2025-01-31T23:59:59+00:00"
    )
    fusion_post = compute_cold_start_fusion_multipliers(
        store.list_signals(), category_tag="لبنیات", history_days=10, cutoff_dt="2025-02-02T00:00:00+00:00"
    )
    assert fusion_post["m5_cold_start_multiplier"] > fusion_pre["m5_cold_start_multiplier"]

    # API route check
    r_tr = client.get("/api/v1/trends/feeds")
    assert r_tr.status_code == 200 and r_tr.json()["zero_erp_egress"] is True


# ----------------------------------------------------------------------------
# 9. Supabase Migration 002 Security & Best-Practices Static Audit
# ----------------------------------------------------------------------------
def test_p05_supabase_migration_002_rls_security_audit() -> None:
    mig_path = ROOT / "supabase" / "migrations" / "002_sanjeh_v4_moat_tables.sql"
    assert mig_path.exists(), "Missing 002_sanjeh_v4_moat_tables.sql"
    sql = mig_path.read_text(encoding="utf-8")
    sql_nocomment = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))

    # 1. Must never use deprecated auth.role(), SECURITY DEFINER, or unsafe user_metadata
    assert "auth.role()" not in sql_nocomment
    assert "user_metadata" not in sql_nocomment
    assert "SECURITY DEFINER" not in sql_nocomment.upper()
    assert "app_metadata" in sql_nocomment

    # 2. All 4 required tables present with ENABLE + FORCE ROW LEVEL SECURITY
    for tbl in ("decision_context_logs", "ab_experiments", "external_trend_feeds", "mlops_retrain_jobs"):
        assert re.search(rf"CREATE TABLE IF NOT EXISTS public\.{tbl}", sql)
        assert re.search(rf"ALTER TABLE public\.{tbl}\s+ENABLE ROW LEVEL SECURITY;", sql)
        assert re.search(rf"ALTER TABLE public\.{tbl}\s+FORCE ROW LEVEL SECURITY;", sql)

    # 3. External trend feeds strictly read-only for tenants (no INSERT/DELETE policies)
    assert not re.search(r"ON public\.external_trend_feeds\s+FOR\s+(INSERT|DELETE)", sql_nocomment, re.IGNORECASE)

    # 4. InitPlan optimization & TO authenticated
    assert "(select auth.uid())" in sql
    assert "(select sanjeh_auth.current_org_id())" in sql
    assert "TO authenticated" in sql

    # 5. Security invoker view + FK index on scenario_id + GIN on why_tags
    assert "WITH (security_invoker = true)" in sql
    assert "idx_dcl_scenario" in sql
    assert "idx_dcl_why_tags_gin" in sql
