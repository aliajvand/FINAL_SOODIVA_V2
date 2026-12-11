"""SANJEH P14 Iranian ERP Data-Cleaning Agent & Autonomous Data-Engineering Agent Test Suite."""
from __future__ import annotations

import io
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.agents import data_engineering_agent as de_mod
from apps.api.agents.data_engineering_agent import (
    ENGINEERED_CAUSAL_NUMERIC_COLS,
    DataEngineeringAgent,
    ErpPipelineRunStore,
    build_causal_feature_mart,
)
from apps.api.agents.erp_cleaning_agent import (
    CLEANED_ERP_PANEL_SCHEMA,
    ERPCleaningAgent,
    generate_sample_messy_erp_csv,
)
from apps.api.core.config import get_settings
from apps.api.main import app
from apps.api.repositories.artifact_store import clear_caches, get_store
from apps.api.repositories.mlops_jobs_repo import MlopsJobsRepository
from apps.api.routers import v1 as v1_mod
from apps.api.sanjeh_ml.core.temporal_guards import verify_shift1_no_future_leakage
from apps.api.sanjeh_ml.mlops import retrain_manager as mlops_mod
from apps.api.sanjeh_ml.mlops.retrain_manager import RetrainManager, TRACKED_ARTIFACT_FILES

ROOT = get_settings().root_dir
client = TestClient(app)


# ----------------------------------------------------------------------------
# 1. Iranian ERP Data-Cleaning Agent: Messy Anomalies, Pandera & Quarantine
# ----------------------------------------------------------------------------
def test_p14_erp_cleaning_agent_messy_iranian_anomalies(tmp_path: Path) -> None:
    vendor, fname, raw_bytes = generate_sample_messy_erp_csv("rahkaran_messy")
    assert vendor == "rahkaran"

    agent = ERPCleaningAgent()
    cleaned_df, returns_df, report = agent.run(
        raw_bytes=raw_bytes,
        filename=fname,
        erp_vendor="rahkaran",
        dataset_id="p14_rahkaran_test",
        output_root=tmp_path,
    )

    assert cleaned_df is not None
    assert returns_df is not None
    assert report["pandera_validated"] is True
    assert report["gate_status"] in ("READY", "DEGRADED")
    assert report["quality_score"] >= 75.0

    anomalies = report["anomalies_fixed"]
    assert anomalies["jalali_dates_parsed"] > 0
    assert anomalies["gregorian_dates_parsed"] > 0
    assert anomalies["persian_arabic_digits_fixed"] > 0
    assert anomalies["arabic_ye_kaf_fixed"] > 0
    assert anomalies["invisible_chars_stripped"] > 0
    assert anomalies["formula_injections_neutralized"] >= 2
    assert anomalies["rial_rows_converted"] > 0
    assert anomalies["duplicates_removed"] >= 2
    assert anomalies["returns_separated"] >= 2
    assert anomalies["stockout_rows_detected"] > 0
    assert anomalies["rejected_orders_detected"] > 0
    assert anomalies["quarantined_row_count"] == 3

    # Verify currency normalization from Rial -> Toman (/10)
    curr = report["currency_normalization"]
    assert curr["detected_currency"] == "RIAL"
    assert curr["normalized_currency"] == "TOMAN"
    assert float(cleaned_df["unit_price"].median()) < 500_000.0

    # Verify formula triggers were stripped cleanly from text fields
    for name_val in cleaned_df["sku_name_fa"].to_list():
        assert not str(name_val).startswith(("=", "+", "-", "@"))

    # Verify negative return rows never pollute gross demand
    assert (cleaned_df["observed_qty"] >= 0.0).all()
    assert returns_df.height >= 2

    # Verify quarantined rows carry exact 1-based line numbers and Persian reasons
    q_rows = report["quarantined_rows"]
    assert len(q_rows) == 3
    q_codes = {q["reason_code"] for q in q_rows}
    assert q_codes == {"INVALID_DATE", "INVALID_NUMERIC", "MISSING_KEY"}
    for q in q_rows:
        assert q["source_row_number"] >= 1
        assert len(q["reason_fa"]) >= 5

    # Verify Pandera schema and safe Parquet persistence inside tmp_path
    CLEANED_ERP_PANEL_SCHEMA.validate(cleaned_df, lazy=True)
    pq_path = Path(report["cleaned_parquet_path"])
    assert pq_path.exists()
    assert pq_path.resolve().is_relative_to(tmp_path.resolve())


# ----------------------------------------------------------------------------
# 2. Autonomous Data-Engineering Agent: M1-M9 Features & Anti-Leakage Gate
# ----------------------------------------------------------------------------
def test_p14_data_engineering_agent_causal_features_and_anti_leakage(tmp_path: Path) -> None:
    _, fname, raw_bytes = generate_sample_messy_erp_csv("rahkaran_messy")
    cleaned_df, _, clean_rep = ERPCleaningAgent().run(
        raw_bytes=raw_bytes,
        filename=fname,
        erp_vendor="rahkaran",
        dataset_id="p14_eng_test",
        output_root=tmp_path,
    )
    assert cleaned_df is not None and clean_rep["pandera_validated"]

    eng_agent = DataEngineeringAgent()
    mart_df, eng_rep = eng_agent.run(
        cleaned_df,
        dataset_id=clean_rep["dataset_id"],
        output_root=tmp_path,
    )

    assert eng_rep["ready_for_retrain"] is True
    assert eng_rep["row_count"] == cleaned_df.height
    assert eng_rep["history_depth_days"] >= 370
    assert eng_rep["history_depth_months"] >= 12.0

    # Horizons 7, 14, 30, 90 unlocked for ~12.5m; 365 locked (< 36m)
    unlocked = set(eng_rep["unlocked_horizons"])
    assert {7, 14, 30, 90}.issubset(unlocked)
    assert 365 not in unlocked
    h365 = next(h for h in eng_rep["horizon_eligibility"] if h["horizon_days"] == 365)
    assert h365["unlocked"] is False
    assert h365["lock_reason_fa"]

    # Check M1-M9 engineered columns present and finite
    for col in ENGINEERED_CAUSAL_NUMERIC_COLS:
        assert col in mart_df.columns
    for col in ("price_tier", "substitute_group_id", "velocity_tier_causal"):
        assert col in mart_df.columns

    # Automated anti-leakage gate passed with 0.0 deviation
    gate = eng_rep["anti_leakage_gate"]
    assert gate["passed"] is True
    assert gate["max_abs_diff"] == 0.0
    assert gate["checked_columns"] == len(ENGINEERED_CAUSAL_NUMERIC_COLS)

    # Confirm a deliberately leaky .shift(-1) feature IS caught & rejected
    uniq_dates = sorted(cleaned_df["cal_date"].unique().to_list())
    cutoff_val = uniq_dates[int(len(uniq_dates) * 0.65)]

    def _leaky_transform(d: pl.DataFrame) -> pl.DataFrame:
        out = build_causal_feature_mart(d)
        return out.with_columns(
            pl.col("observed_qty").shift(-1).over(["outlet_id", "sku_id"]).fill_null(0.0).alias("leaky_future_qty")
        )

    leaky_check = verify_shift1_no_future_leakage(
        cleaned_df,
        transform_fn=_leaky_transform,
        date_col="cal_date",
        target_col="observed_qty",
        cutoff_val=cutoff_val,
        group_cols=["outlet_id", "sku_id"],
        feature_cols=["lag1_qty", "leaky_future_qty"],
    )
    assert leaky_check["passed"] is False
    assert "leaky_future_qty" in leaky_check["violating_columns"]
    assert "lag1_qty" not in leaky_check["violating_columns"]


# ----------------------------------------------------------------------------
# 3. Blocked Gate Behavior on Incomplete or Mostly Corrupt ERP Files
# ----------------------------------------------------------------------------
def test_p14_blocked_gate_on_corrupt_or_incomplete_erp(tmp_path: Path) -> None:
    agent = ERPCleaningAgent()

    # Case A: Missing required columns
    missing_cols_csv = "ستون_نامرتبط,توضیحات\nA,B\nC,D\n".encode("utf-8-sig")
    df_a, _, rep_a = agent.run(
        raw_bytes=missing_cols_csv,
        filename="bad_schema.csv",
        dataset_id="p14_bad_schema",
        output_root=tmp_path,
    )
    assert df_a is None
    assert rep_a["gate_status"] == "BLOCKED"
    assert rep_a["quality_score"] < 60.0
    assert len(rep_a["warnings_fa"]) >= 1

    # Case B: Valid headers but < 20 valid rows due to corrupt dates/numbers
    rows = ["تاریخ فاکتور,کد کالا,کد مشتری,تعداد,قیمت واحد"]
    for i in range(15):
        rows.append(f"1403/13/45,SKU-{i},OUT-1,نامشخص,50000")
    rows.append("1403/08/15,SKU-1,OUT-1,10,50000")
    corrupt_csv = ("\n".join(rows)).encode("utf-8-sig")
    df_b, _, rep_b = agent.run(
        raw_bytes=corrupt_csv,
        filename="mostly_corrupt.csv",
        dataset_id="p14_mostly_corrupt",
        output_root=tmp_path,
    )
    assert df_b is None
    assert rep_b["gate_status"] == "BLOCKED"
    assert rep_b["quarantined_row_count"] == 15
    assert len(rep_b["quarantined_rows"]) == 15


# ----------------------------------------------------------------------------
# 4. P11 Security Hardening Preserved on /api/v1/agents/erp-pipeline
# ----------------------------------------------------------------------------
def test_p14_api_security_guards_preserved_on_erp_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.rate_limiter.reset()
    store = get_store()
    run_store = ErpPipelineRunStore(store_path=tmp_path / "erp_runs.json")
    monkeypatch.setattr(de_mod, "_RUN_STORE", run_store)
    monkeypatch.setattr(v1_mod, "get_erp_pipeline_run_store", lambda: run_store)

    try:
        valid_csv = b"cal_date,outlet_id,sku_id,qty,unit_price\n2024-01-01,OUT-1,SKU-1,10,50000\n"

        # Path traversal filename
        for bad_name in ("../../etc/passwd.csv", "..\\evil.csv", "bad\x00.csv"):
            r = client.post("/api/v1/agents/erp-pipeline", files={"file": (bad_name, valid_csv, "text/csv")})
            assert r.status_code == 400

        # Disallowed extension & fake binary magic
        r_exe = client.post("/api/v1/agents/erp-pipeline", files={"file": ("payload.exe", valid_csv, "text/plain")})
        assert r_exe.status_code == 400
        r_bin = client.post(
            "/api/v1/agents/erp-pipeline",
            files={"file": ("fake.csv", b"\x7fELF\x02\x01\x01\x00binary", "text/csv")},
        )
        assert r_bin.status_code == 400

        # XXE inside .xlsx zip
        xxe_buf = io.BytesIO()
        with zipfile.ZipFile(xxe_buf, "w") as zf:
            zf.writestr(
                "xl/workbook.xml",
                '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><workbook/>',
            )
        r_xxe = client.post(
            "/api/v1/agents/erp-pipeline",
            files={
                "file": (
                    "xxe.xlsx",
                    xxe_buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert r_xxe.status_code == 400

        # Oversized upload -> 413
        orig_limit = getattr(app.state, "max_upload_bytes", None)
        app.state.max_upload_bytes = 128
        try:
            r_big = client.post(
                "/api/v1/agents/erp-pipeline",
                files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 100, "text/csv")},
            )
            assert r_big.status_code == 413
        finally:
            if orig_limit is None and hasattr(app.state, "max_upload_bytes"):
                delattr(app.state, "max_upload_bytes")
            elif orig_limit is not None:
                app.state.max_upload_bytes = orig_limit

        # Invalid sample_fixture
        r_bad_fx = client.post("/api/v1/agents/erp-pipeline", data={"sample_fixture": "nonexistent_fixture"})
        assert r_bad_fx.status_code == 400

        # Valid sample_fixture with P11 security headers verified
        orig_run_fn = v1_mod.run_erp_data_agents_pipeline
        monkeypatch.setattr(
            v1_mod,
            "run_erp_data_agents_pipeline",
            lambda **kw: orig_run_fn(output_root=tmp_path / "cleaned", run_store=run_store, **kw),
        )
        r_ok = client.post(
            "/api/v1/agents/erp-pipeline",
            data={"sample_fixture": "sepidar_messy", "erp_vendor": "sepidar"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers.get("x-content-type-options") == "nosniff"
        assert r_ok.headers.get("x-frame-options") == "SAMEORIGIN"
        assert r_ok.headers.get("content-security-policy")
        assert r_ok.json()["ready_for_retrain"] is True
    finally:
        monkeypatch.undo()
        store.reset_custom_dataset()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 5. End-to-End API Upload -> Runs List -> Cache Refresh -> P13 SSE Retrain Handoff
# ----------------------------------------------------------------------------
def test_p14_end_to_end_pipeline_runs_and_p13_retrain_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.rate_limiter.reset()
    store = get_store()

    # Isolate artifacts & retrain manager in tmp_path
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True)
    real_art = ROOT / "artifacts"
    for fname in TRACKED_ARTIFACT_FILES:
        src = real_art / fname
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

    run_store = ErpPipelineRunStore(store_path=art_dir / "erp_pipeline_runs.json")
    monkeypatch.setattr(de_mod, "_RUN_STORE", run_store)
    monkeypatch.setattr(v1_mod, "get_erp_pipeline_run_store", lambda: run_store)

    orig_run_fn = v1_mod.run_erp_data_agents_pipeline
    monkeypatch.setattr(
        v1_mod,
        "run_erp_data_agents_pipeline",
        lambda **kw: orig_run_fn(output_root=tmp_path / "cleaned", run_store=run_store, **kw),
    )
    clear_caches(reload_artifacts=True)

    try:
        _, fname, raw_bytes = generate_sample_messy_erp_csv("varangar_messy")
        r_pipe = client.post(
            "/api/v1/agents/erp-pipeline",
            files={"file": (fname, raw_bytes, "text/csv")},
            data={"erp_vendor": "varangar"},
        )
        assert r_pipe.status_code == 200
        pipe_body = r_pipe.json()
        assert pipe_body["ready_for_retrain"] is True
        assert pipe_body["cache_invalidated"] is True
        dataset_id = pipe_body["dataset_id"]

        # Runs endpoint lists the newly completed run
        r_runs = client.get("/api/v1/agents/erp-pipeline/runs")
        assert r_runs.status_code == 200
        runs_body = r_runs.json()
        assert runs_body["total_runs"] >= 1
        assert runs_body["active_dataset_id"] == dataset_id
        assert runs_body["runs"][0]["dataset_id"] == dataset_id

        # /ingestion/health reflects newly cleaned dataset immediately
        r_health = client.get("/api/v1/ingestion/health")
        assert r_health.status_code == 200
        assert r_health.json()["dataset_name"] == dataset_id

        # Handoff cleaned dataset_id into P13 fast_verify retrain + SSE stream
        base_ver = json.loads((art_dir / "model_manifest.json").read_text(encoding="utf-8"))["version"]
        r_retrain = client.post(
            "/api/v1/mlops/retrain",
            json={"mode": "fast_verify", "dataset_id": dataset_id},
        )
        assert r_retrain.status_code == 202
        retrain_body = r_retrain.json()
        assert retrain_body["dataset_name"] == dataset_id
        job_id = retrain_body["job_id"]

        with client.stream("GET", f"/api/v1/mlops/retrain/{job_id}/stream") as sse_resp:
            assert sse_resp.status_code == 200
            sse_text = "".join(sse_resp.iter_text())
        assert "event: COMPLETED" in sse_text

        r_man = client.get("/api/v1/manifest")
        assert r_man.status_code == 200
        assert r_man.json()["version"] != base_ver

        # Rollback cleanly to the exact pre-retrain snapshot created by this job
        overview = client.get("/api/v1/mlops/jobs").json()
        job_row = next(j for j in overview["jobs"] if j["job_id"] == job_id)
        target_snap_id = job_row.get("snapshot_id")
        if not target_snap_id:
            snaps = overview["snapshots"]
            target_snap_id = next(s["version_id"] for s in snaps if not s.get("is_active"))
        r_rb = client.post("/api/v1/mlops/rollback", json={"version_id": target_snap_id})
        assert r_rb.status_code == 200
        assert r_rb.json()["active_manifest_version"] == base_ver
    finally:
        monkeypatch.undo()
        store.reset_custom_dataset()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()
