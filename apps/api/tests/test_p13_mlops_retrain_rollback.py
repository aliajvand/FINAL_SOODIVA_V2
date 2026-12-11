"""SANJEH P13 One-Click MLOps Retrain, Live SSE Progress & Atomic Rollback Test Suite."""
from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.main import app
from apps.api.repositories.artifact_store import clear_caches, get_store
from apps.api.repositories.mlops_jobs_repo import MlopsJobsRepository
from apps.api.routers import v1 as v1_mod
from apps.api.sanjeh_ml.mlops import retrain_manager as mlops_mod
from apps.api.sanjeh_ml.mlops.retrain_manager import (
    RetrainManager,
    TRACKED_ARTIFACT_FILES,
)

ROOT = get_settings().root_dir
client = TestClient(app)


def _setup_isolated_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    rubric_gate_fn: Any = None,
) -> tuple[RetrainManager, Path, list[int]]:
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True)
    real_art = ROOT / "artifacts"
    for fname in TRACKED_ARTIFACT_FILES:
        src = real_art / fname
        if src.exists():
            shutil.copy2(src, art_dir / fname)

    settings = get_settings()
    monkeypatch.setattr(settings, "artifacts_dir", art_dir)

    cache_calls: list[int] = []

    def _clear_and_track() -> dict[str, Any]:
        cache_calls.append(1)
        return clear_caches(reload_artifacts=True)

    jobs_repo = MlopsJobsRepository(store_path=art_dir / "mlops_retrain_jobs.json")
    mgr = RetrainManager(
        artifacts_dir=art_dir,
        jobs_repo=jobs_repo,
        cache_clear_fn=_clear_and_track,
        rubric_gate_fn=rubric_gate_fn,
    )
    monkeypatch.setattr(mlops_mod, "_RETRAIN_MANAGER", mgr)
    monkeypatch.setattr(v1_mod, "get_retrain_manager", lambda: mgr)
    clear_caches(reload_artifacts=True)
    return mgr, art_dir, cache_calls


def _wait_for_job_terminal(job_id: str, timeout_sec: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        r = client.get("/api/v1/mlops/jobs")
        assert r.status_code == 200
        jobs = r.json()["jobs"]
        found = next((j for j in jobs if j["job_id"] == job_id), None)
        if found and found.get("stage") in {"COMPLETED", "FAILED_ROLLED_BACK"}:
            return found
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout_sec}s")


# ----------------------------------------------------------------------------
# 1. Fast-Verify Retrain Lifecycle, Atomic Promotion & Cache Refresh
# ----------------------------------------------------------------------------
def test_p13_fast_verify_retrain_lifecycle_and_cache_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.rate_limiter.reset()
    _mgr, art_dir, cache_calls = _setup_isolated_manager(tmp_path, monkeypatch)
    try:
        orig_manifest = json.loads((art_dir / "model_manifest.json").read_text(encoding="utf-8"))
        orig_ver = orig_manifest["version"]

        r_start = client.post(
            "/api/v1/mlops/retrain",
            json={"mode": "fast_verify", "dataset_id": "benchmark_iran_36m"},
        )
        assert r_start.status_code == 202
        start_body = r_start.json()
        job_id = start_body["job_id"]
        assert start_body["prev_manifest_version"] == orig_ver
        assert start_body["stream_url"] == f"/api/v1/mlops/retrain/{job_id}/stream"

        done_job = _wait_for_job_terminal(job_id)
        assert done_job["status"] == "PROMOTED"
        assert done_job["stage"] == "COMPLETED"
        assert done_job["progress_pct"] == 100
        assert done_job["new_manifest_version"] != orig_ver
        assert done_job["snapshot_id"]
        assert len(cache_calls) >= 1

        # Verify /api/v1/manifest and /api/v1/mlops/jobs immediately reflect promoted version
        r_manifest = client.get("/api/v1/manifest")
        assert r_manifest.status_code == 200
        assert r_manifest.json()["version"] == done_job["new_manifest_version"]

        r_jobs = client.get("/api/v1/mlops/jobs")
        assert r_jobs.status_code == 200
        overview = r_jobs.json()
        assert overview["active_manifest_version"] == done_job["new_manifest_version"]
        assert len(overview["snapshots"]) >= 1
    finally:
        monkeypatch.undo()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 2. SSE Stream Unbuffered Delivery, Named Stages & P11 Security Headers
# ----------------------------------------------------------------------------
def test_p13_sse_stream_unbuffered_and_p11_security_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.rate_limiter.reset()
    _setup_isolated_manager(tmp_path, monkeypatch)
    try:
        r_start = client.post("/api/v1/mlops/retrain", json={"mode": "fast_verify"})
        assert r_start.status_code == 202
        job_id = r_start.json()["job_id"]

        with client.stream(
            "GET",
            f"/api/v1/mlops/retrain/{job_id}/stream",
            headers={"Accept-Encoding": "gzip"},
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            assert resp.headers.get("content-encoding") is None
            assert resp.headers.get("x-content-type-options") == "nosniff"
            assert resp.headers.get("x-frame-options") == "SAMEORIGIN"
            assert resp.headers.get("content-security-policy")
            body_text = "".join(resp.iter_text())

        for expected_stage in (
            "event: VALIDATING_DATA",
            "event: SNAPSHOTTING",
            "event: TRAINING_MODELS",
            "event: RUBRIC_GATE",
            "event: PROMOTING",
            "event: COMPLETED",
        ):
            assert expected_stage in body_text, f"Missing SSE stage {expected_stage}"

        # Path traversal & unknown job_id checks
        r_bad = client.get("/api/v1/mlops/retrain/bad..job/stream")
        assert r_bad.status_code == 400
        r_bad_slash = client.get("/api/v1/mlops/retrain/..%2Fetc%2Fpasswd/stream")
        assert r_bad_slash.status_code in (400, 404)
        r_missing = client.get("/api/v1/mlops/retrain/nonexistent-job-id/stream")
        assert r_missing.status_code == 404
    finally:
        monkeypatch.undo()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 3. Concurrency Lock Protection (409 Conflict)
# ----------------------------------------------------------------------------
def test_p13_concurrency_lock_returns_409_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.rate_limiter.reset()
    release_gate = threading.Event()
    entered_gate = threading.Event()

    def _blocking_gate(_prev: dict[str, Any], _cand: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        entered_gate.set()
        release_gate.wait(timeout=5.0)
        return True, "ok", {}

    _setup_isolated_manager(tmp_path, monkeypatch, rubric_gate_fn=_blocking_gate)
    try:
        r1 = client.post("/api/v1/mlops/retrain", json={"mode": "fast_verify"})
        assert r1.status_code == 202
        job_id = r1.json()["job_id"]
        assert entered_gate.wait(timeout=5.0)

        # Second concurrent retrain must be rejected with 409 Conflict
        r2 = client.post("/api/v1/mlops/retrain", json={"mode": "fast_verify"})
        assert r2.status_code == 409
        assert r2.json()["detail"]["code"] == "RETRAIN_ALREADY_RUNNING"

        # Rollback while retrain is active must also return 409 Conflict
        r_rb = client.post("/api/v1/mlops/rollback", json={"version_id": "v6.1.0_any"})
        assert r_rb.status_code == 409

        release_gate.set()
        _wait_for_job_terminal(job_id)
    finally:
        release_gate.set()
        monkeypatch.undo()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 4. Failed Rubric Gate Auto-Rollback Preserves Live Manifest Uncorrupted
# ----------------------------------------------------------------------------
def test_p13_failed_rubric_gate_auto_rollback_preserves_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.rate_limiter.reset()

    def _failing_gate(_prev: dict[str, Any], _cand: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        return False, "گیت شبیه‌سازی‌شده افت دقت M5 را شناسایی کرد.", {}

    _mgr, art_dir, _cache_calls = _setup_isolated_manager(
        tmp_path, monkeypatch, rubric_gate_fn=_failing_gate
    )
    try:
        before_raw = (art_dir / "model_manifest.json").read_text(encoding="utf-8")
        before_ver = json.loads(before_raw)["version"]

        r_start = client.post("/api/v1/mlops/retrain", json={"mode": "fast_verify"})
        assert r_start.status_code == 202
        job_id = r_start.json()["job_id"]

        with client.stream("GET", f"/api/v1/mlops/retrain/{job_id}/stream") as resp:
            assert resp.status_code == 200
            stream_txt = "".join(resp.iter_text())
        assert "event: FAILED_ROLLED_BACK" in stream_txt

        done_job = _wait_for_job_terminal(job_id)
        assert done_job["status"] == "ROLLED_BACK"
        assert done_job["stage"] == "FAILED_ROLLED_BACK"
        assert done_job["new_manifest_version"] is None
        assert "افت دقت M5" in (done_job.get("rollback_reason_fa") or "")

        # Live model_manifest.json bytes and /api/v1/manifest remain untouched
        after_raw = (art_dir / "model_manifest.json").read_text(encoding="utf-8")
        assert after_raw == before_raw
        assert client.get("/api/v1/manifest").json()["version"] == before_ver
    finally:
        monkeypatch.undo()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 5. Manual Atomic Rollback, Anti-Traversal Guard & Immediate Cache Refresh
# ----------------------------------------------------------------------------
def test_p13_manual_atomic_rollback_anti_traversal_and_cache_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.rate_limiter.reset()
    _mgr, art_dir, cache_calls = _setup_isolated_manager(tmp_path, monkeypatch)
    try:
        orig_ver = json.loads((art_dir / "model_manifest.json").read_text(encoding="utf-8"))["version"]

        # Run retrain to promote a newer version & create pre_retrain snapshot
        r_start = client.post("/api/v1/mlops/retrain", json={"mode": "fast_verify"})
        assert r_start.status_code == 202
        done_job = _wait_for_job_terminal(r_start.json()["job_id"])
        promoted_ver = done_job["new_manifest_version"]
        snap_id = done_job["snapshot_id"]
        assert promoted_ver != orig_ver
        assert get_store().manifest["version"] == promoted_ver

        # Path traversal & missing snapshot rejections
        for bad_id in ("../../etc/passwd", "../model_manifest.json", "bad\\id", "bad:id"):
            r_bad = client.post("/api/v1/mlops/rollback", json={"version_id": bad_id})
            assert r_bad.status_code == 400
        r_notfound = client.post("/api/v1/mlops/rollback", json={"version_id": "v9.9.9_missing"})
        assert r_notfound.status_code == 404

        calls_before_rb = len(cache_calls)
        r_rb = client.post(
            "/api/v1/mlops/rollback",
            json={"version_id": snap_id, "reason_fa": "بازگشت آزمایشی P13"},
        )
        assert r_rb.status_code == 200
        rb_body = r_rb.json()
        assert rb_body["status"] == "ROLLED_BACK"
        assert rb_body["active_manifest_version"] == orig_ver
        assert rb_body["cache_cleared"] is True
        assert len(cache_calls) > calls_before_rb

        # Immediate cache refresh verified on /api/v1/manifest and ArtifactStore
        assert get_store().manifest["version"] == orig_ver
        r_manifest = client.get("/api/v1/manifest")
        assert r_manifest.status_code == 200
        assert r_manifest.json()["version"] == orig_ver
    finally:
        monkeypatch.undo()
        clear_caches(reload_artifacts=True)
        app.state.rate_limiter.reset()
