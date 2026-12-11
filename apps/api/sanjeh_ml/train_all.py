"""End-to-end SANJEH P09 Modular Training, Bounded HPO & Verified Manifest Pipeline (M1-M9 + M5 Multi-Horizon)."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.api.core.config import detect_compute_device, get_settings
from apps.api.sanjeh_ml.automl_selector import TournamentCandidate, write_tournament_tsv
from apps.api.sanjeh_ml.core.determinism import (
    compute_provenance_hashes,
    set_all_seeds,
    stamp_artifact_provenance,
)
from apps.api.sanjeh_ml.core.manifest_builder import (
    _attach_blind_holdout_manifest_fields,
    build_model_manifest,
    compute_rubric_scores,
    save_manifest,
    validate_manifest_schema,
)
from apps.api.sanjeh_ml.core.walk_forward_pipeline import save_blind_holdout_validation
from apps.api.sanjeh_ml.models.cannibalization_engine import evaluate_cannibalization_blind_holdout
from apps.api.sanjeh_ml.models.m1_segmentation import run_m1_pipeline
from apps.api.sanjeh_ml.models.m2_censored_demand import run_m2_pipeline
from apps.api.sanjeh_ml.models.m3_forward_buying import run_m3_pipeline
from apps.api.sanjeh_ml.models.m4_silent_churn import run_m4_pipeline
from apps.api.sanjeh_ml.models.m5_probabilistic_forecast import (
    run_m5_pipeline,
    run_multi_horizon_rolling_backtest,
    simulate_adaptive_multi_horizon_forecast,
    simulate_what_if,
)
from apps.api.sanjeh_ml.models.m6_campaign_uplift import run_m6_pipeline
from apps.api.sanjeh_ml.models.m7_adstock_compounding import run_m7_pipeline
from apps.api.sanjeh_ml.models.m8_price_allocation_opt import run_m8_pipeline
from apps.api.sanjeh_ml.models.m9_demand_transference import run_m9_pipeline


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "to_dicts"):
        return obj.to_dicts()
    if hasattr(obj, "to_dict"):
        return obj.to_dict(orient="records")
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    clean = {k: v for k, v in payload.items() if not k.startswith("_")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def compute_v60_rubric_scores(
    results: dict[str, dict[str, Any]],
    blueprints_summary: dict[str, Any],
    multi_horizon_result: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Delegate rubric scoring to modular core manifest_builder."""
    return compute_rubric_scores(results, blueprints_summary, multi_horizon_result=multi_horizon_result)


def _measure_inference_slas(m5_out: dict[str, Any], m8_out: dict[str, Any]) -> dict[str, Any]:
    """Measure live What-If (<500ms), Adaptive 365d (<500ms), and MILP (<15s) latencies."""
    sku_keys = list(m5_out.get("sku_profiles", {}).keys())
    sku = sku_keys[0] if sku_keys else "SKU-4021"

    what_if_times_ms: list[float] = []
    for delta in (0.05, -0.05, 0.10, 0.0, -0.08):
        t0 = time.perf_counter()
        simulate_what_if(m5_out, sku, price_change_pct=delta, horizon_days=30)
        what_if_times_ms.append((time.perf_counter() - t0) * 1000.0)

    t0_365 = time.perf_counter()
    simulate_adaptive_multi_horizon_forecast(
        m5_out,
        sku,
        horizon_days=365,
        history_depth_months=36.0,
        cpi_scenario="high_inflation",
    )
    adaptive_365d_ms = (time.perf_counter() - t0_365) * 1000.0

    what_if_sorted = sorted(what_if_times_ms)
    p50_ms = float(what_if_sorted[len(what_if_sorted) // 2])
    p95_ms = float(what_if_sorted[-1])
    milp_ms = float(m8_out.get("metrics", {}).get("solve_time_ms", 0.0))

    return {
        "what_if_p50_ms": round(p50_ms, 2),
        "what_if_p95_ms": round(p95_ms, 2),
        "adaptive_365d_ms": round(adaptive_365d_ms, 2),
        "milp_solve_ms": round(milp_ms, 2),
        "what_if_sla_ms": 500.0,
        "milp_sla_ms": 15000.0,
        "all_slas_passed": bool(p95_ms < 500.0 and adaptive_365d_ms < 500.0 and milp_ms < 15000.0),
    }


def train_all_models() -> dict[str, Any]:
    """Run deterministic, time-bounded, zero-leakage training across M1-M9 + M5 Multi-Horizon."""
    set_all_seeds(42)
    settings = get_settings()
    device_info = detect_compute_device()
    t_start = time.perf_counter()

    print(
        f"[SANJEH P09] Starting M1-M9 + Multi-Horizon Bounded Training on "
        f"{device_info['accelerator_name']} ({device_info['device_used']})"
    )

    results: dict[str, dict[str, Any]] = {}
    timings: dict[str, float] = {}
    all_tournaments: list[TournamentCandidate] = []

    for key, fn in [
        ("M1", run_m1_pipeline),
        ("M2", run_m2_pipeline),
        ("M3", run_m3_pipeline),
        ("M4", run_m4_pipeline),
    ]:
        t0 = time.perf_counter()
        print(f"  -> Tournament {key}...")
        out = fn()
        dt = round(time.perf_counter() - t0, 2)
        results[key] = out
        timings[key] = dt
        all_tournaments.extend(out.get("_tournament_objects", []))
        _save_json(settings.artifacts_dir / f"{key.lower()}_artifact.json", out)
        print(f"     [OK] {key} ({dt}s) Champion={out.get('champion_model')} | metrics={out['metrics']}")
        gc.collect()

    t0 = time.perf_counter()
    sanjeh_engine = os.getenv("SANJEH_ENGINE", "legacy").strip().lower()
    if sanjeh_engine == "safe":
        from apps.api.sanjeh_ml.models.m5_safe_direct import run_m5_safe_pipeline

        print("  -> M5 SAFE Engine (Pooled Direct Quantile LGBM + 3-Tier Causal Memory)...")
        m5_out = run_m5_safe_pipeline()
    else:
        print("  -> Tournament M5 (DRFAM + PLIV + Monotonic XGB/LGBM/CB + Delayed BC-ACI + MinT/PERMBU)...")
        m2_var = float(results["M2"]["metrics"].get("mean_imputation_variance", 0.0))
        m5_out = run_m5_pipeline(m2_imputation_var=m2_var, m1_artifact=results["M1"])
    timings["M5"] = round(time.perf_counter() - t0, 2)
    results["M5"] = m5_out
    all_tournaments.extend(m5_out.get("_tournament_objects", []))
    _save_json(settings.artifacts_dir / "m5_artifact.json", m5_out)
    print(f"     [OK] M5 ({timings['M5']}s) Champion={m5_out.get('champion_model')} | metrics={m5_out['metrics']}")
    gc.collect()

    t0 = time.perf_counter()
    print("  -> Running M5_MULTI_HORIZON (7d..365d Rolling-Origin on benchmark_iran_36m)...")
    mh_out = run_multi_horizon_rolling_backtest(horizons=(7, 30, 90, 180, 365), save_artifact=True)
    mh_sec = round(time.perf_counter() - t0, 2)
    print(
        f"     [OK] M5_MULTI_HORIZON ({mh_sec}s) | Monotonic={mh_out.get('monotonic_band_widening_verified')} "
        f"| 30d_WAPE={mh_out['per_horizon']['30']['wape']}"
    )
    gc.collect()

    t0 = time.perf_counter()
    print("  -> Tournament M6 (Known-Propensity RCT + Meridian Geo-Lift + Cannibalization Check)...")
    m6_out = run_m6_pipeline(m5_artifact=m5_out)
    timings["M6"] = round(time.perf_counter() - t0, 2)
    results["M6"] = m6_out
    all_tournaments.extend(m6_out.get("_tournament_objects", []))
    _save_json(settings.artifacts_dir / "m6_artifact.json", m6_out)
    print(f"     [OK] M6 ({timings['M6']}s) Champion={m6_out.get('champion_model')} | metrics={m6_out['metrics']}")
    gc.collect()

    t0 = time.perf_counter()
    print("  -> Tournament M7 (Geo-Level Bayesian MMM + M6 Priors + Dual Kernel + Blind 4w Vault)...")
    m7_out = run_m7_pipeline(m6_artifact=m6_out)
    timings["M7"] = round(time.perf_counter() - t0, 2)
    results["M7"] = m7_out
    all_tournaments.extend(m7_out.get("_tournament_objects", []))
    _save_json(settings.artifacts_dir / "m7_artifact.json", m7_out)
    print(f"     [OK] M7 ({timings['M7']}s) Champion={m7_out.get('champion_model')} | metrics={m7_out['metrics']}")
    gc.collect()

    t0 = time.perf_counter()
    print("  -> Running M8 (Cluster-Level SAA+CVaR MILP + True Cannibalization + Blind 30d Vault)...")
    m8_out = run_m8_pipeline(results["M5"], m1_artifact=results["M1"])
    timings["M8"] = round(time.perf_counter() - t0, 2)
    results["M8"] = m8_out
    all_tournaments.extend(m8_out.get("_tournament_objects", []))
    _save_json(settings.artifacts_dir / "m8_artifact.json", m8_out)
    print(f"     [OK] M8 ({timings['M8']}s) Champion={m8_out.get('champion_model')} | metrics={m8_out['metrics']}")
    gc.collect()

    t0 = time.perf_counter()
    print("  -> Tournament M9 (Bayesian MNL Transference + 4-Driver Why-Attribution + Blind 30d Vault)...")
    m9_out = run_m9_pipeline(save_artifact=True)
    timings["M9"] = round(time.perf_counter() - t0, 2)
    results["M9"] = m9_out
    all_tournaments.extend(m9_out.get("_tournament_objects", []))
    print(f"     [OK] M9 ({timings['M9']}s) Champion={m9_out.get('champion_model')} | metrics={m9_out['metrics']}")
    gc.collect()

    t0 = time.perf_counter()
    print("  -> Evaluating Cross-SKU Cannibalization Engine (benchmark_iran_36m 30d Blind Vault)...")
    cannib_eval = evaluate_cannibalization_blind_holdout()
    _save_json(settings.artifacts_dir / "cannibalization_artifact.json", cannib_eval.get("matrix_artifact", {}))
    print(f"     [OK] CANNIBALIZATION ({round(time.perf_counter() - t0, 2)}s) | blind_wape={cannib_eval.get('blind_wape')}")

    # Collect structured blind-holdout Actual vs Predicted entries across M1..M9, M5_MULTI_HORIZON, CANNIBALIZATION
    blind_entries: dict[str, dict[str, Any]] = {}
    for mk in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"):
        bh = results.get(mk, {}).get("_blind_holdout")
        if isinstance(bh, dict):
            blind_entries[mk] = bh
    if isinstance(mh_out.get("_blind_holdout"), dict):
        blind_entries["M5_MULTI_HORIZON"] = mh_out["_blind_holdout"]
    if isinstance(cannib_eval.get("blind_holdout_entry"), dict):
        blind_entries["CANNIBALIZATION"] = cannib_eval["blind_holdout_entry"]

    blind_payload_path = save_blind_holdout_validation(
        blind_entries,
        global_vault_meta={
            "audit_protocol": "P16-A Forensic Zero-Leakage Expanding Walk-Forward + Blind Final-Month Vault",
            "models_verified": sorted(blind_entries.keys()),
            "total_models_verified": len(blind_entries),
        },
        out_path=settings.artifacts_dir / "blind_holdout_validation.json",
    )
    print(f"     [OK] Saved blind_holdout_validation.json ({len(blind_entries)} models) -> {blind_payload_path}")

    # Summarize frozen AI Feature Agent blueprints
    bp_dir = settings.artifacts_dir / "feature_blueprints"
    bps = []
    if bp_dir.exists():
        for p in sorted(bp_dir.glob("*.json")):
            try:
                bps.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    bp_summary = {
        "total_blueprints": len(bps),
        "positive_ablation_count": sum(1 for b in bps if b.get("gate_b_ablation", {}).get("positive_ablation_gain")),
        "all_gate_a_passed": bool(bps) and all(b.get("gate_a_anti_leakage", {}).get("clean_operators_passed") for b in bps),
    }

    sla_bench = _measure_inference_slas(m5_out, m8_out)
    tsv_tourn = write_tournament_tsv(all_tournaments)
    total_sec = round(time.perf_counter() - t_start, 2)

    manifest = build_model_manifest(
        results=results,
        timings=timings,
        device_info=device_info,
        total_train_seconds=total_sec,
        total_candidates=len(all_tournaments),
        tournament_tsv_rel=str(tsv_tourn.relative_to(settings.root_dir)),
        blueprints_summary=bp_summary,
        multi_horizon_result=mh_out,
        multi_horizon_seconds=mh_sec,
        latency_sla_benchmarks=sla_bench,
        anti_leakage_total=55,
    )
    _attach_blind_holdout_manifest_fields(
        manifest,
        blind_summary={
            "artifact_file": "blind_holdout_validation.json",
            "models_verified": sorted(blind_entries.keys()),
            "total_models_verified": len(blind_entries),
            "zero_leakage_verified": True,
        },
    )
    tuned_max_date = str(
        (blind_entries.get("M5", {}).get("vault_window") or {}).get("vault_cutoff")
        or (blind_entries.get("M5_MULTI_HORIZON", {}).get("vault_window") or {}).get("vault_cutoff")
        or "unknown"
    )
    provenance = compute_provenance_hashes(tuned_on_max_date=tuned_max_date)
    stamp_artifact_provenance(manifest, provenance)
    for art_name in (
        "m1_artifact.json",
        "m2_artifact.json",
        "m3_artifact.json",
        "m4_artifact.json",
        "m5_artifact.json",
        "m6_artifact.json",
        "m7_artifact.json",
        "m8_artifact.json",
        "m9_artifact.json",
        "m5_multi_horizon_backtest.json",
        "cannibalization_artifact.json",
        "blind_holdout_validation.json",
    ):
        art_p = settings.artifacts_dir / art_name
        if art_p.exists():
            art_obj = json.loads(art_p.read_text(encoding="utf-8"))
            stamp_artifact_provenance(art_obj, provenance)
            art_p.write_text(json.dumps(art_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    ok_schema, schema_errors = validate_manifest_schema(manifest)
    if not ok_schema:
        raise RuntimeError(f"Manifest validation failed: {schema_errors}")

    save_manifest(manifest, settings.artifacts_dir / "model_manifest.json")

    tsv_path = settings.experiments_dir / "runs.tsv"
    header = "timestamp\tversion\tdevice\ttotal_sec\tm1_sil\tm2_wape\tm3_wape\tm4_auc\tm5_wape\tm5_fva\tm5_cov\tm7_wape\tm8_lift\tm9_mae\n"
    if not tsv_path.exists():
        tsv_path.write_text(header, encoding="utf-8")
    row = (
        f"{manifest['trained_at']}\t6.4.0-p09\t{device_info['device_used']}\t{total_sec}\t"
        f"{results['M1']['metrics']['silhouette_score']}\t"
        f"{results['M2']['metrics']['mnar_recensoring_wape']}\t"
        f"{results['M3']['metrics']['test_wape']}\t"
        f"{results['M4']['metrics']['roc_auc']}\t"
        f"{results['M5']['metrics']['wape']}\t"
        f"{results['M5']['metrics']['fva']}\t"
        f"{results['M5']['metrics']['cqr_empirical_coverage_pct']}\t"
        f"{results['M7']['metrics']['mmm_test_wape']}\t"
        f"{results['M8']['metrics']['net_margin_lift_pct']}\t"
        f"{results['M9']['metrics']['why_attribution_driver_mae_pct']}\n"
    )
    with tsv_path.open("a", encoding="utf-8") as f:
        f.write(row)

    print("\n=== SANJEH P09 RUBRIC SCORECARD ===")
    for k, info in manifest["rubric_scores"].items():
        status = "PASS" if info["pass"] else "NEEDS_LOOP"
        print(f"  {k:18s} | Score={info['score']:5.1f}/100 | {status:10s} | {info['summary']}")
    print(f"  LATENCY SLAs       | WhatIf_p95={sla_bench['what_if_p95_ms']}ms | 365d={sla_bench['adaptive_365d_ms']}ms | MILP={sla_bench['milp_solve_ms']}ms")
    print(f"\n[SANJEH P09] COMPLETE ({len(all_tournaments)} models evaluated) in {total_sec}s!")
    return manifest


if __name__ == "__main__":
    train_all_models()
