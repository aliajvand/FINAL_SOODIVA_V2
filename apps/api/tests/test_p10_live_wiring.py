"""P10 Live End-to-End FastAPI Wiring Integration Tests."""
from __future__ import annotations

import json
import pathlib
import time

from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.repositories.decision_context_repo import get_decision_context_repo

client = TestClient(app)


def test_p10_manifest_and_provenance_contract():
    r = client.get("/api/v1/manifest")
    assert r.status_code == 200
    m = r.json()
    assert m["anti_leakage_audit"]["status"] == "VERIFIED_ZERO_LEAK"
    assert m["anti_leakage_audit"]["passed_tests"] >= 55
    assert m["anti_leakage_audit"]["total_tests"] >= 55
    for mod in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M5_MULTI_HORIZON"]:
        assert mod in m["models"]
    assert m["latency_sla_benchmarks"]["all_slas_passed"] is True


def test_p10_global_filter_transparency_and_live_filtering():
    base = client.get("/api/v1/data/filter-summary").json()
    assert base["total_row_count"] == 360000
    assert base["filtered_row_count"] < base["total_row_count"] or base["applied_filters"]["region_id"] == "ALL"

    r = client.get("/api/v1/demand/censored?region=TEHRAN&category=DAIRY")
    assert r.status_code == 200
    body = r.json()
    dt = body["data_transparency"]
    assert dt["total_row_count"] == 360000
    assert 0 < dt["filtered_row_count"] < dt["total_row_count"]
    assert "SANJEH Benchmark" in dt["active_dataset_name"]
    assert body["unfulfilled_demand_signals"]["by_category"]


def test_p10_topology_mode4_live_m9_and_why_sum_100():
    r = client.get("/api/v1/topology/graph?mode=demand_transference")
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "demand_transference"
    assert len(body["product_nodes"]) > 0
    assert len(body["transference_edges"]) > 0
    why = body["why_attribution_summary"]
    total = round(
        why["stockout_pct"] + why["price_gap_pct"] + why["trend_campaign_pct"] + why["seasonality_pct"],
        2,
    )
    assert abs(total - 100.0) <= 0.1


def test_p10_forecast_adaptive_horizons_and_what_if_sla():
    hz = client.get("/api/v1/forecast/horizons?history_depth_months=36")
    assert hz.status_code == 200
    assert any(h["horizon_days"] == 365 and h["unlocked"] is True for h in hz.json()["horizons"])

    locked = client.post(
        "/api/v1/forecast/adaptive",
        json={"sku_id": "SKU-4021", "horizon_days": 365, "history_depth_months": 24},
    )
    assert locked.status_code == 422

    for h in (7, 180, 365):
        t0 = time.perf_counter()
        res = client.post(
            "/api/v1/forecast/adaptive",
            json={"sku_id": "SKU-4021", "horizon_days": h, "history_depth_months": 36},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert res.status_code == 200
        data = res.json()
        assert len(data["series"]) == h
        assert elapsed_ms < 500.0

    t0 = time.perf_counter()
    wi = client.post(
        "/api/v1/forecast/what-if",
        json={"sku_id": "SKU-4021", "horizon_days": 30, "price_change_pct": 0.1, "history_depth_months": 36},
    )
    wi_ms = (time.perf_counter() - t0) * 1000
    assert wi.status_code == 200
    assert wi_ms < 500.0


def test_p10_workflows_experiments_and_decisions_persistence():
    wf = client.get("/api/v1/workflows/status")
    assert wf.status_code == 200
    wf_data = wf.json()
    assert len(wf_data["connectors"]) >= 3
    assert wf_data["security_posture"]["zero_erp_egress"] is True
    assert wf_data["security_posture"]["anti_leakage_total"] >= 55

    # Verify decisions Create + Read persistence round-trip and clean up
    repo = get_decision_context_repo()
    created = client.post(
        "/api/v1/decisions",
        json={
            "actor_role": "cfo",
            "source_module": "M8",
            "entity_type": "SKU",
            "entity_id": "SKU-P10-TEST",
            "entity_name_fa": "تست یکپارچه P10",
            "model_recommended_fa": "پیشنهاد P10",
            "human_decision_fa": "تایید تست P10",
            "decision_action": "APPROVED",
            "why_tags": ["حفظ کف سود نقدی"],
            "rationale_fa": "تست خودکار ثبات تصمیم P10 در مخزن",
            "expected_margin_delta": 50000000.0,
        },
    )
    assert created.status_code == 200
    dec_id = created.json()["decision_id"]

    listed = client.get("/api/v1/decisions").json()
    assert any(d["decision_id"] == dec_id for d in listed)
    repo.delete_decision(dec_id, created.json()["org_id"])

    # Verify experiments status PATCH round-trip (restore original status afterward)
    exps = client.get("/api/v1/experiments").json()
    assert len(exps) >= 1
    first_id = exps[0]["experiment_id"]
    orig_status = exps[0]["status"]
    patched = client.patch(f"/api/v1/experiments/{first_id}/status", json={"status": "PROMOTED"})
    assert patched.status_code == 200
    assert patched.json()["status"] == "PROMOTED"
    client.patch(f"/api/v1/experiments/{first_id}/status", json={"status": orig_status})


def test_p10_whisper_zero_llm_math_and_m9_intent():
    r = client.post(
        "/api/v1/whisper/chat",
        json={"query": "وضعیت انتقال تقاضا و مهاجرت حجم بازار در M9 چیست؟", "channel": "WEB"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["zero_llm_math_verified"] is True
    assert len(body["agent_trace"]) >= 2
    assert all("latency_ms" in st for st in body["agent_trace"])
    assert body["grounded_facts"]["module"] == "M9"
