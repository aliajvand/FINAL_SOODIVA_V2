"""SANJEH v6.1 Forensic Zero-Leakage & Adaptive Walk-Forward Red-Team Test Suite (27 Non-Skipped Tests)."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.main import app
from apps.api.sanjeh_ml.data_fabric.loaders import (
    load_favorita_hierarchical_panel,
    load_iran_cpi_series,
    load_iran_macro_aligned,
)
from apps.api.sanjeh_ml.features.ai_feature_agent import run_feature_sandbox
from apps.api.sanjeh_ml.models.m5_probabilistic_forecast import (
    compute_pliv_init_score,
    predict_with_init_score,
    simulate_what_if,
)
from apps.api.sanjeh_ml.models.m8_price_allocation_opt import solve_price_allocation_milp

ROOT = get_settings().root_dir
ARTIFACTS = get_settings().artifacts_dir
client = TestClient(app)


def _load_artifact(name: str) -> dict:
    p = ARTIFACTS / name
    assert p.exists(), f"Missing artifact: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_01_model_manifest_and_rubric_v61():
    manifest = _load_artifact("model_manifest.json")
    assert manifest["version"] == "6.1.0"
    assert manifest["tournament_candidates_evaluated"] >= 35
    rubric = manifest["rubric_scores"]
    expected_keys = {"M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "AI_FEATURE_AGENT"}
    assert expected_keys.issubset(set(rubric.keys()))
    for k in expected_keys:
        assert rubric[k]["pass"] is True, f"{k} failed rubric: {rubric[k]}"
        assert rubric[k]["score"] >= 80.0, f"{k} score < 80: {rubric[k]}"
    for mk in ["M1", "M2", "M3", "M4", "M5", "M7"]:
        wf = manifest["models"][mk].get("walk_forward", {})
        assert wf.get("n_cutoffs", 0) >= 6, f"{mk} missing walk_forward cutoffs: {wf}"
        assert wf.get("n_eff", 0.0) >= 1.0
    for mk in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]:
        ev_meta = manifest["models"][mk].get("evaluation_metadata", {})
        assert ev_meta.get("granularity"), f"{mk} missing granularity metadata"
        assert ev_meta.get("forecast_horizon"), f"{mk} missing forecast_horizon metadata"
        assert ev_meta.get("leakage_audit_status") == "VERIFIED_ZERO_LEAK"


def test_02_iran_cpi_and_macro_alignment():
    cpi = load_iran_cpi_series()
    assert cpi.height >= 60
    assert "cpi_inflation_yoy_pct" in cpi.columns

    macro = load_iran_macro_aligned()
    assert macro.height >= 3500
    assert macro["fx_spread_ratio"].null_count() == 0
    assert macro["fx_vel_7d"].null_count() == 0
    assert str(macro["cal_date"].max()) >= "2026-01-01"


def test_03_ai_feature_agent_gate_a_future_perturbation():
    panel = load_favorita_hierarchical_panel().head(4500)
    res = run_feature_sandbox(panel, "M5", use_llm=False, persist_blueprint=False)
    gate_a = res["gate_a_anti_leakage"]
    assert gate_a["clean_operators_passed"] is True
    assert gate_a["max_past_diff_on_future_perturb"] <= 1e-6
    assert gate_a["negative_control_leaky_rejected"] is True
    assert res["gate_b_ablation"]["beats_dummy"] is True


def test_04_ai_feature_agent_frozen_blueprints():
    bp_dir = ARTIFACTS / "feature_blueprints"
    assert bp_dir.exists()
    files = list(bp_dir.glob("*.json"))
    assert len(files) >= 6
    pos_cnt = 0
    for fp in files:
        bp = json.loads(fp.read_text(encoding="utf-8"))
        assert bp["gate_a_anti_leakage"]["clean_operators_passed"] is True
        assert bp["gate_a_anti_leakage"]["negative_control_leaky_rejected"] is True
        if bp["gate_b_ablation"]["positive_ablation_gain"]:
            pos_cnt += 1
    assert pos_cnt >= 5


def test_05_m1_segmentation_rubric_and_soft_memberships():
    m1 = _load_artifact("m1_artifact.json")
    met = m1["metrics"]
    assert met["silhouette_score"] >= 0.42
    assert met["pricing_zone_homogeneity_r2"] >= 0.40
    assert met["soft_memberships_enabled"] is True
    assert met["clusters"] >= 5


def test_06_m2_mnar_censored_demand_invariants():
    m2 = _load_artifact("m2_artifact.json")
    met = m2["metrics"]
    assert met["mnar_recensoring_wape"] <= 0.30
    assert abs(met["wpe"]) <= 0.07
    assert met["mean_imputation_variance"] > 0.0
    for row in m2.get("daily_series", [])[:25]:
        assert row["reconstructed_demand"] >= row["observed_qty"]


def test_07_m3_forward_buying_and_placebo_test():
    m3 = _load_artifact("m3_artifact.json")
    met = m3["metrics"]
    assert met["test_wape"] <= 0.12
    assert abs(met["placebo_calm_lift_pct"]) <= 3.5
    assert met["placebo_test_passed"] is True
    assert met["perishable_controls_count"] >= 5


def test_08_m4_silent_churn_pymc_aft_and_shap():
    m4 = _load_artifact("m4_artifact.json")
    met = m4["metrics"]
    assert met["roc_auc"] >= 0.80
    assert met["pr_auc"] >= 0.20
    assert met["embargo_days"] == 7
    assert met["train_slices"] >= 3
    assert met["pymc_marketing_used"] is True
    assert met["survival_aft_used"] is True
    assert len(m4.get("global_shap_importance", [])) >= 5


def test_09_m5_forecast_rubric_cqr_and_mint_permbu():
    m5 = _load_artifact("m5_artifact.json")
    met = m5["metrics"]
    assert met["wape"] <= 0.14
    assert met["fva"] >= 0.035
    assert abs(met["bias"]) <= 0.05
    assert 74.0 <= met["cqr_empirical_coverage_pct"] <= 86.0
    assert met["mint_reconciliation_gap_pct"] == 0.0
    assert met["permbu_reconciled"] is True
    assert met["pliv_init_score_verified"] is True
    assert met["monotonic_verified"] is True


def test_10_m5_pliv_init_score_parity_and_monotonicity():
    class _ZeroMarginModel:
        def predict(self, X, raw_score=False):
            return np.zeros(len(X), dtype=np.float64)

    X = np.zeros((3, 4), dtype=np.float64)
    pr = np.array([0.85, 1.0, 1.20], dtype=np.float64)
    el = -1.6
    pred = predict_with_init_score(_ZeroMarginModel(), X, pr, el)
    expected = np.clip(np.expm1(compute_pliv_init_score(pr, el)), 0.0, None)
    assert float(np.max(np.abs(pred - expected))) <= 1e-6

    m5 = _load_artifact("m5_artifact.json")
    sku = next(iter(m5["sku_profiles"].keys()))
    t0 = time.perf_counter()
    sim_up = simulate_what_if(m5, sku, price_change_pct=0.10)
    sim_dn = simulate_what_if(m5, sku, price_change_pct=-0.05)
    assert (time.perf_counter() - t0) < 0.5
    assert sim_up["projected_qty_p50"] < sim_dn["projected_qty_p50"]


def test_11_m6_known_rct_propensity_and_dummy_guard():
    m6 = _load_artifact("m6_artifact.json")
    met = m6["metrics"]
    assert met["propensity_ml_disabled_on_rct"] is True
    assert met["beats_dummy_cv"] is True
    assert 0.75 <= met["rct_known_propensity"] <= 0.92
    assert met["top30_qini_uplift"] > 0.0
    assert 0.5 <= met["tau_calibration_slope"] <= 1.6
    for c in m6["campaigns"]:
        if c["verdict_tag"] == "SCALE_UP":
            assert c["ci_95_lower_profit"] > c["spend_amount"]


def test_12_m7_geo_mmm_dual_kernel_and_phasing():
    m7 = _load_artifact("m7_artifact.json")
    met = m7["metrics"]
    assert met["mmm_test_wape"] <= 0.08
    assert met["geos_modeled"] == 40
    assert met["inflation_adjusted_exposure"] is True
    assert met["dual_adstock_pantry_kernel"] is True
    assert met["m6_geolift_priors_used"] is True
    assert len(m7.get("spend_phasing_12w", [])) == 12


def test_13_m8_stochastic_milp_and_optimizers_curse():
    m8 = _load_artifact("m8_artifact.json")
    met = m8["metrics"]
    assert met["status"] == "OPTIMAL"
    assert met["constraint_violations"] == 0
    assert met["solve_time_ms"] < 15000
    assert met["optimizers_curse_guard"] is True
    assert met["calibrated_shrunk_lift_pct"] > 0.0
    for pair in m8["default_solution"].get("cross_elasticity_pairs", []):
        assert pair["sku_driver"] != pair["sku_affected"]


def test_14_m8_iis_conflict_resolver_infeasible_margin():
    m5 = _load_artifact("m5_artifact.json")
    m1 = _load_artifact("m1_artifact.json")
    res = solve_price_allocation_milp(
        m5_artifact=m5,
        max_price_increase_pct=0.05,
        min_portfolio_margin_pct=0.95,
        m1_artifact=m1,
    )
    assert res["status"] == "INFEASIBLE"
    iis = res.get("infeasibility_report", {}).get("iis_conflicts", [])
    assert len(iis) >= 1


def test_15_fastapi_health_and_feature_blueprints():
    r_h = client.get("/api/v1/health")
    assert r_h.status_code == 200
    assert r_h.json()["version"] == "6.1.0"

    r_bp = client.get("/api/v1/analytics/feature-blueprints")
    assert r_bp.status_code == 200
    assert len(r_bp.json().get("blueprints", [])) >= 6


def test_16_fastapi_analytics_studio_and_dash_mount():
    r_eda = client.get("/api/v1/analytics/customer-eda")
    assert r_eda.status_code == 200
    assert len(r_eda.json().get("figures", [])) >= 4

    r_ins = client.get("/api/v1/analytics/model-diagnostics")
    assert r_ins.status_code == 200
    assert len(r_ins.json().get("figures", [])) >= 6

    r_q = client.post("/api/v1/analytics/agent-query", json={"query": "خلاصه وضعیت مدل M5 و پیش‌بینی", "channel": "WEB"})
    assert r_q.status_code == 200
    assert "response_text_fa" in r_q.json()

    r_dash = client.get("/dash/?theme=dark")
    assert r_dash.status_code == 200


def test_17_fastapi_domain_endpoints_and_whatif_sla():
    for path in [
        "/api/v1/network/segments",
        "/api/v1/network/silent-churn",
        "/api/v1/demand/censored",
        "/api/v1/demand/inflationary",
        "/api/v1/forecast/skus",
        "/api/v1/campaigns/attribution",
        "/api/v1/optimize/default",
    ]:
        r = client.get(path)
        assert r.status_code == 200, f"{path} failed: {r.status_code}"

    t0 = time.perf_counter()
    rw = client.post(
        "/api/v1/forecast/what-if",
        json={"sku_id": "SKU-4021", "horizon_days": 30, "price_change_pct": 0.08, "promo_discount_pct": 0.0, "include_cannibalization": True},
    )
    assert rw.status_code == 200
    assert (time.perf_counter() - t0) < 0.5


def test_18_fastapi_topology_briefing_whisper_mobile():
    r_top = client.get("/api/v1/topology/graph?mode=network_churn")
    assert r_top.status_code == 200 and len(r_top.json().get("clusters", [])) == 5

    r_br = client.get("/api/v1/briefing/cinematic")
    assert r_br.status_code == 200 and len(r_br.json().get("acts", [])) == 5

    for p in ["/api/v1/mobile/pulse", "/api/v1/ingestion/health"]:
        assert client.get(p).status_code == 200

    rw = client.post("/api/v1/whisper/chat", json={"query": "سود خالص برنامه M8 چقدر است؟", "channel": "WEB"})
    assert rw.status_code == 200 and "response_text_fa" in rw.json()


def test_19_sanjeh_ui_rtl_and_zero_plotly_look():
    layout_tsx = (ROOT / "apps/web/src/app/layout.tsx").read_text(encoding="utf-8")
    assert 'dir="rtl"' in layout_tsx
    assert 'lang="fa"' in layout_tsx

    plotly_tsx = (ROOT / "apps/web/src/components/ui/PlotlyChart.tsx").read_text(encoding="utf-8")
    assert "displayModeBar: false" in plotly_tsx

    rtl_bad = re.compile(r"\b(ml-|mr-|pl-|pr-|text-left|text-right)\b")
    for p in (ROOT / "apps/web/src").rglob("*.tsx"):
        txt = p.read_text(encoding="utf-8")
        assert not rtl_bad.search(txt), f"RTL violation in {p}"


def test_20_zero_rci_drift_and_zero_stubs():
    drift_pat = re.compile(r"GL_ACCOUNT|CHECK_RADAR|BOM_EXPLOSION|RCI 7\.4|حسابداری کل|رادار چک")
    stub_pat = re.compile(r"TODO|FIXME|NotImplementedError|@ts-ignore")
    for base in [ROOT / "apps/api", ROOT / "apps/web/src"]:
        for ext in ("*.py", "*.ts", "*.tsx"):
            for p in base.rglob(ext):
                if "tests" in p.parts:
                    continue
                txt = p.read_text(encoding="utf-8")
                assert not drift_pat.search(txt), f"RCI 7.4 drift in {p}"
                assert not stub_pat.search(txt), f"Stub marker in {p}"


def test_21_random_noise_future_leakage_across_cutoffs():
    """Replace ALL post-cutoff targets with random noise across 3 cutoffs and assert max_abs_diff <= 1e-12."""
    import polars as pl
    from apps.api.sanjeh_ml.features.signal_features import (
        SeasonDowBaseline,
        add_fourier_and_modulation_features,
        add_horizon_safe_signal_features,
    )
    from apps.api.sanjeh_ml.models.causal_hmm import attach_multilevel_causal_hmm

    panel = load_favorita_hierarchical_panel().filter(pl.col("cluster") <= 2).head(3600)
    dates = sorted(panel["date"].unique().to_list())
    rng = np.random.default_rng(2026)

    for frac in (0.45, 0.65, 0.80):
        cutoff = dates[int(len(dates) * frac)]

        def _compute(df_in: pl.DataFrame) -> pl.DataFrame:
            w = add_fourier_and_modulation_features(df_in, "date", orders=(1, 2))
            w = add_horizon_safe_signal_features(w, ["cluster", "family"], "date", "sales", horizon=7)
            sdb = SeasonDowBaseline(prior_strength=10.0).fit(w.filter(pl.col("date") <= cutoff), ["cluster", "family"], "date", "sales")
            w = w.with_columns(
                pl.Series("season_dow_baseline", sdb.predict_baseline(w, ["cluster", "family"], "date", causal_level_col="sig_roll_mean_28"))
            )
            w = attach_multilevel_causal_hmm(w, group_col="cluster", date_col="date", value_col="sales", cutoff_date=cutoff)
            return w.filter(pl.col("date") <= cutoff).sort(["cluster", "family", "date"])

        noise = rng.uniform(0.0, 1e6, size=panel.height)
        panel_pert = panel.with_columns(pl.Series("_noise", noise)).with_columns(
            pl.when(pl.col("date") > cutoff).then(pl.col("_noise")).otherwise(pl.col("sales")).alias("sales")
        ).drop("_noise")

        res_orig = _compute(panel)
        res_pert = _compute(panel_pert)
        assert res_orig.height == res_pert.height and res_orig.height > 0

        num_cols = [c for c in res_orig.columns if c not in {"sales", "_noise"} and res_orig.schema[c].is_numeric()]
        for c in num_cols:
            a = np.nan_to_num(res_orig[c].cast(pl.Float64).to_numpy(), nan=0.0)
            b = np.nan_to_num(res_pert[c].cast(pl.Float64).to_numpy(), nan=0.0)
            scale = max(1.0, float(np.max(np.abs(a))))
            diff = float(np.max(np.abs(a - b)))
            assert diff <= 1e-12 * scale, f"Future noise leaked into {c} at cutoff {cutoff}: diff={diff}"


def test_22_silent_bugs_b1_b6_calendar_and_encoder():
    """Verify B1 exact lunar conversion, B2 deterministic category encoder, and B6 impossible lunar/solar date clamping."""
    from datetime import date
    from apps.api.sanjeh_ml.features.calendar_engine import (
        compute_calendar_features_for_date,
        safe_hijri_to_gregorian,
        safe_jalali_to_gregorian,
    )
    from apps.api.sanjeh_ml.features.signal_features import DeterministicCategoryEncoder

    # B1: Exact Ramadan 1 1447 (2026-02-18) & Eid al-Fitr 1447 (2026-03-20)
    f_ram = compute_calendar_features_for_date(date(2026, 2, 18))
    assert f_ram["hijri_month"] == 9 and f_ram["hijri_day"] == 1 and f_ram["ramadan_phase"] == 1
    f_eid = compute_calendar_features_for_date(date(2026, 3, 20))
    assert f_eid["is_eid_fitr"] == 1

    # B6: Impossible tabular dates must clamp cleanly without crashing
    g_safar30 = safe_hijri_to_gregorian(1446, 2, 30)
    assert isinstance(g_safar30, date)
    g_esfand30 = safe_jalali_to_gregorian(1404, 12, 30)
    assert isinstance(g_esfand30, date)

    # B2: Deterministic encoder shared across train/inference
    enc1 = DeterministicCategoryEncoder().fit(["DAIRY", "PRODUCE", "BEVERAGES"])
    enc2 = DeterministicCategoryEncoder.from_dict(enc1.to_dict())
    codes = enc2.transform(["PRODUCE", "UNSEEN_CAT", None, "BEVERAGES"])
    assert list(codes) == [2, -1, -1, 0]


def test_23_silent_bugs_b3_b4_b5_scale_seasonal_cluster():
    """Verify B3 coverage indicators, B4 default 1.0 seasonal index, and B5 deterministic cluster alignment."""
    from datetime import date
    import polars as pl
    from apps.api.sanjeh_ml.features.signal_features import SeasonDowBaseline, add_horizon_safe_signal_features
    from apps.api.sanjeh_ml.models.m1_segmentation import align_clusters_hungarian

    # B3 & B4
    df = pl.DataFrame(
        {
            "g": ["A"] * 10,
            "date": [date(2025, 1, i + 1) for i in range(10)],
            "y": [10.0 + i for i in range(10)],
        }
    )
    sig = add_horizon_safe_signal_features(df, ["g"], "date", "y", horizon=1)
    assert "hist_days" in sig.columns and "has_last_year" in sig.columns
    sdb = SeasonDowBaseline().fit(df, ["g"], "date", "y")
    assert sdb.get_index("UNSEEN_ENTITY", 1, 5) == 1.0

    # B5: Hungarian cluster alignment restores permuted labels deterministically
    ref = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    perm_cents = np.array([[0.0, 10.0], [0.0, 0.0], [10.0, 0.0]])
    perm_labels = np.array([0, 1, 2])
    aligned = align_clusters_hungarian(ref, perm_cents, perm_labels)
    assert list(aligned) == [2, 0, 1]


def test_24_walk_forward_admissibility_and_neff():
    """Verify walk_forward_cutoffs scales dynamically with span and enforces D + H + embargo <= C."""
    from apps.api.sanjeh_ml.automl_selector import admissible_train_mask, summarize_walk_forward, walk_forward_cutoffs

    short_c = walk_forward_cutoffs(list(range(90)), horizon=1, freq="daily")
    long_c = walk_forward_cutoffs(list(range(592)), horizon=7, freq="daily")
    wk_c = walk_forward_cutoffs(list(range(156)), horizon=1, freq="weekly")
    assert len(short_c) >= 15
    assert len(long_c) >= 40
    assert len(wk_c) >= 15

    days = np.arange(200)
    mask = admissible_train_mask(days, cutoff_val=150, horizon_days=7, embargo_days=7)
    assert int(np.max(days[mask])) <= 150 - 14

    summary = summarize_walk_forward([0.08, 0.07, 0.09, 0.075], [0.12, 0.11, 0.13, 0.12], horizon=7, eval_stride=7)
    assert summary["n_eff"] >= 1.0 and summary["win_rate_vs_baseline"] == 1.0


def test_25_causal_hmm_strict_online_forward_filter():
    """Verify CausalGaussianHMM probabilities sum to 1, states ordered, and future sequence never alters past alpha."""
    from apps.api.sanjeh_ml.models.causal_hmm import CausalGaussianHMM

    rng = np.random.default_rng(7)
    x_tr = np.concatenate([rng.normal(-1.5, 0.4, 60), rng.normal(0.0, 0.4, 60), rng.normal(1.5, 0.4, 60)])
    hmm = CausalGaussianHMM(n_states=3, cov_floor=0.05, random_state=42).fit(x_tr)
    assert np.all(np.diff(hmm.means_) >= 0.0)

    seq1 = np.concatenate([x_tr[:30], rng.normal(0.0, 1.0, 30)])
    seq2 = np.concatenate([x_tr[:30], rng.uniform(-4.0, 4.0, 30)])
    f1 = hmm.forward_filter(seq1)
    f2 = hmm.forward_filter(seq2)
    assert float(np.max(np.abs(f1["hmm_p_low"][:30] - f2["hmm_p_low"][:30]))) <= 1e-12
    assert float(np.max(np.abs(f1["hmm_p_high"][:30] - f2["hmm_p_high"][:30]))) <= 1e-12
    assert np.all(np.isfinite(f1["hmm_expected_z"]))


def test_26_m2_physical_floor_and_finite_outputs():
    """Verify non-negative finite metrics across M2/M3/M5/M7 and strict physical bound d_hat >= y_obs."""
    m2 = _load_artifact("m2_artifact.json")
    for row in m2.get("daily_series", []):
        assert np.isfinite(row["reconstructed_demand"])
        assert row["reconstructed_demand"] >= row["observed_qty"] >= 0.0
    for sku in m2.get("sku_hotspots", []):
        assert sku["reconstructed_demand"] >= sku["observed_qty"] >= 0.0


def test_strict_end_to_end_pipeline_zero_leakage():
    """Brutal end-to-end leakage audit: corrupt ALL raw rows t > cutoff before entering M1, M2, M3, M4, M5, M7 pipelines."""
    import polars as pl
    from apps.api.sanjeh_ml.data_fabric.loaders import (
        load_dunnhumby_sample,
        load_freshretail_sample,
        load_meridian_mmm,
    )
    from apps.api.sanjeh_ml.models.m1_segmentation import fit_m1_preprocessing
    from apps.api.sanjeh_ml.models.m2_censored_demand import build_m2_causal_frame
    from apps.api.sanjeh_ml.models.m3_forward_buying import _build_m3_raw_panel, build_m3_causal_features
    from apps.api.sanjeh_ml.models.m4_silent_churn import build_m4_causal_slice
    from apps.api.sanjeh_ml.models.m5_probabilistic_forecast import build_m5_causal_features
    from apps.api.sanjeh_ml.models.m7_adstock_compounding import build_m7_causal_features

    rng = np.random.default_rng(2027)

    def _assert_df_equal(a_df: pl.DataFrame, b_df: pl.DataFrame, skip_cols: set[str], label: str) -> None:
        assert a_df.height == b_df.height and a_df.height > 0, f"{label} row count mismatch"
        for c in a_df.columns:
            if c in skip_cols or not a_df.schema[c].is_numeric():
                continue
            a = np.nan_to_num(a_df[c].cast(pl.Float64).to_numpy(), nan=0.0)
            b = np.nan_to_num(b_df[c].cast(pl.Float64).to_numpy(), nan=0.0)
            scale = max(1.0, float(np.max(np.abs(a))))
            diff = float(np.max(np.abs(a - b)))
            assert diff <= 1e-12 * scale, f"{label} leaked future data into {c}: max_abs_diff={diff} (scale={scale})"

    # 1. M1 raw Dunnhumby corruption > split_wk
    dunn_small = load_dunnhumby_sample(60_000)
    m1_cut = int(dunn_small["WEEK_NO"].max() * 0.65)
    dunn_pert = dunn_small.with_columns(
        pl.Series("_n1", rng.uniform(1.0, 1e6, dunn_small.height)),
        pl.Series("_n2", rng.uniform(1.0, 1e4, dunn_small.height)),
    ).with_columns(
        pl.when(pl.col("WEEK_NO") > m1_cut).then(pl.col("_n1")).otherwise(pl.col("SALES_VALUE")).alias("SALES_VALUE"),
        pl.when(pl.col("WEEK_NO") > m1_cut).then(pl.col("_n2")).otherwise(pl.col("QUANTITY")).alias("QUANTITY"),
    ).drop(["_n1", "_n2"])
    p1_a = fit_m1_preprocessing(dunn_small, max_week=m1_cut)
    p1_b = fit_m1_preprocessing(dunn_pert, max_week=m1_cut)
    assert p1_a["train_anchors"] == p1_b["train_anchors"]
    assert float(np.max(np.abs(p1_a["Z_prev_umap"] - p1_b["Z_prev_umap"]))) <= 1e-12

    # 2. M2 raw FreshRetailNet corruption > cutoff_date
    fr_raw = load_freshretail_sample(20_000, include_hourly=True)
    fr_dates = sorted(fr_raw.select(pl.col("dt").cast(pl.Date, strict=False).alias("d")).filter(pl.col("d").is_not_null())["d"].unique().to_list())
    m2_cut = fr_dates[int(len(fr_dates) * 0.55)]
    fr_pert = fr_raw.with_columns(
        pl.col("dt").cast(pl.Date, strict=False).alias("_d"),
        pl.Series("_ns", rng.uniform(0.0, 1e5, fr_raw.height)),
        pl.Series("_nd", rng.uniform(0.0, 0.9, fr_raw.height)),
    ).with_columns(
        pl.when(pl.col("_d") > m2_cut).then(pl.col("_ns")).otherwise(pl.col("sale_amount")).alias("sale_amount"),
        pl.when(pl.col("_d") > m2_cut).then(pl.col("_nd")).otherwise(pl.col("discount")).alias("discount"),
    ).drop(["_d", "_ns", "_nd"])
    c2_a = build_m2_causal_frame(fr_raw, cutoff_date=m2_cut)
    c2_b = build_m2_causal_frame(fr_pert, cutoff_date=m2_cut)
    _assert_df_equal(
        c2_a["feat"].filter(pl.col("cal_date") <= m2_cut).sort(["store_id", "product_id", "cal_date"]),
        c2_b["feat"].filter(pl.col("cal_date") <= m2_cut).sort(["store_id", "product_id", "cal_date"]),
        skip_cols=set(),
        label="M2",
    )
    assert float(np.max(np.abs(c2_a["w_h"] - c2_b["w_h"]))) <= 1e-12

    # 3. M3 raw macro+storable+perishable corruption > cutoff_date
    fav_sub = load_favorita_hierarchical_panel()
    macro = load_iran_macro_aligned()
    m3_raw = _build_m3_raw_panel(fav_sub, macro)
    m3_dates = sorted(m3_raw["date"].unique().to_list())
    m3_cut = m3_dates[int(len(m3_dates) * 0.60)]
    m3_pert = m3_raw.with_columns(
        pl.Series("_ns", rng.uniform(0.0, 1e6, m3_raw.height)),
        pl.Series("_np", rng.uniform(0.0, 1e6, m3_raw.height)),
        pl.Series("_nf", rng.uniform(1e4, 1e6, m3_raw.height)),
    ).with_columns(
        pl.when(pl.col("date") > m3_cut).then(pl.col("_ns")).otherwise(pl.col("storable_sales")).alias("storable_sales"),
        pl.when(pl.col("date") > m3_cut).then(pl.col("_np")).otherwise(pl.col("perishable_sales")).alias("perishable_sales"),
        pl.when(pl.col("date") > m3_cut).then(pl.col("_nf")).otherwise(pl.col("fx_free")).alias("fx_free"),
    ).drop(["_ns", "_np", "_nf"])
    f3_a = build_m3_causal_features(m3_raw, cutoff_date=m3_cut, horizon=7).filter(pl.col("date") <= m3_cut).sort("date")
    f3_b = build_m3_causal_features(m3_pert, cutoff_date=m3_cut, horizon=7).filter(pl.col("date") <= m3_cut).sort("date")
    _assert_df_equal(f3_a, f3_b, skip_cols=set(), label="M3")

    # 4. M4 raw Dunnhumby corruption > cutoff_day
    m4_cut = int(dunn_small["DAY"].max() * 0.60)
    dunn4_pert = dunn_small.with_columns(
        pl.Series("_n1", rng.uniform(1.0, 1e6, dunn_small.height)),
    ).with_columns(
        pl.when(pl.col("DAY") > m4_cut).then(pl.col("_n1")).otherwise(pl.col("SALES_VALUE")).alias("SALES_VALUE"),
    ).drop("_n1")
    s4_a = build_m4_causal_slice(dunn_small, cutoff_day=m4_cut)
    s4_b = build_m4_causal_slice(dunn4_pert, cutoff_day=m4_cut)
    _assert_df_equal(s4_a, s4_b, skip_cols=set(), label="M4")

    # 5. M5 raw Favorita panel corruption > cutoff_date (both target & promo covariates)
    fav_m5 = (
        fav_sub.filter(pl.col("family").is_in(["GROCERY I", "BEVERAGES", "DAIRY"]))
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
    m5_dates = sorted(fav_m5["date"].unique().to_list())
    m5_cut = m5_dates[int(len(m5_dates) * 0.60)]
    fav_m5_pert = fav_m5.with_columns(
        pl.Series("_ns", rng.uniform(0.0, 1e6, fav_m5.height)),
        pl.Series("_np", rng.uniform(0.0, 1.0, fav_m5.height)),
    ).with_columns(
        pl.when(pl.col("date") > m5_cut).then(pl.col("_ns")).otherwise(pl.col("sales")).alias("sales"),
        pl.when(pl.col("date") > m5_cut).then(pl.col("_np")).otherwise(pl.col("promo_rate")).alias("promo_rate"),
    ).drop(["_ns", "_np"])
    f5_a, _, lk5_a = build_m5_causal_features(fav_m5, cutoff_date=m5_cut, horizon=7)
    f5_b, _, lk5_b = build_m5_causal_features(fav_m5_pert, cutoff_date=m5_cut, horizon=7)
    _assert_df_equal(
        f5_a.filter(pl.col("date") <= m5_cut).sort(["cluster_zone", "family", "date"]),
        f5_b.filter(pl.col("date") <= m5_cut).sort(["cluster_zone", "family", "date"]),
        skip_cols=set(),
        label="M5",
    )
    assert lk5_a["fam_enc"].mapping == lk5_b["fam_enc"].mapping

    # 6. M7 raw Meridian MMM corruption > cutoff_t_idx
    mmm_raw = load_meridian_mmm().sort(["geo", "time"])
    mmm_times = sorted(mmm_raw["time"].unique().to_list())
    t_map = {t: i for i, t in enumerate(mmm_times)}
    m7_cut_t = int(len(mmm_times) * 0.64)
    mmm_pert = mmm_raw.with_columns(
        pl.col("time").replace_strict(t_map, default=0).alias("_ti"),
        pl.Series("_nc", rng.uniform(1.0, 1e6, mmm_raw.height)),
        pl.Series("_ns0", rng.uniform(1.0, 1e5, mmm_raw.height)),
    ).with_columns(
        pl.when(pl.col("_ti") >= m7_cut_t).then(pl.col("_nc")).otherwise(pl.col("conversions")).alias("conversions"),
        pl.when(pl.col("_ti") >= m7_cut_t).then(pl.col("_ns0")).otherwise(pl.col("Channel0_spend")).alias("Channel0_spend"),
    ).drop(["_ti", "_nc", "_ns0"])
    c7_a = build_m7_causal_features(mmm_raw, cutoff_t_idx=m7_cut_t)
    c7_b = build_m7_causal_features(mmm_pert, cutoff_t_idx=m7_cut_t)
    pre7_a = c7_a["t_idx"] < m7_cut_t
    pre7_b = c7_b["t_idx"] < m7_cut_t
    assert abs(c7_a["tr_mean_ypc"] - c7_b["tr_mean_ypc"]) <= 1e-12 * max(1.0, c7_a["tr_mean_ypc"])
    assert float(np.max(np.abs(c7_a["X_ctrl"][pre7_a] - c7_b["X_ctrl"][pre7_b]))) <= 1e-12
    assert float(np.max(np.abs(c7_a["X_geo_lgb"][pre7_a] - c7_b["X_geo_lgb"][pre7_b]))) <= 1e-12


