"""MLOps Retrain & Rollback Jobs Repository (mirrors public.mlops_retrain_jobs with offline JSON persistence)."""
from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apps.api.core.config import get_settings

DEFAULT_ORG_ID = "00000000-0000-4000-8000-000000000001"
DEFAULT_USER_ID = "00000000-0000-4000-8000-000000000010"


class MlopsJobsRepository:
    """Thread-safe local JSON persistence for MLOps retrain & rollback jobs."""

    def __init__(self, store_path: Path | None = None, *, max_jobs: int = 100) -> None:
        self.store_path = store_path or (get_settings().artifacts_dir / "mlops_retrain_jobs.json")
        self.max_jobs = max(10, int(max_jobs))
        self._lock = threading.RLock()
        self._jobs: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.store_path.exists():
                self._jobs = []
                return
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self._jobs = raw[: self.max_jobs]
            except Exception:
                self._jobs = []

    def _persist(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_path.with_name(f".{self.store_path.name}.tmp.{uuid.uuid4().hex[:8]}")
        payload = json.dumps(self._jobs[: self.max_jobs], ensure_ascii=False, indent=2)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self.store_path)

    def create_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            record: dict[str, Any] = {
                "job_id": str(payload.get("job_id") or uuid.uuid4()),
                "org_id": str(payload.get("org_id") or DEFAULT_ORG_ID),
                "triggered_by_user_id": str(payload.get("triggered_by_user_id") or DEFAULT_USER_ID),
                "mode": str(payload.get("mode") or "fast_verify"),
                "dataset_id": payload.get("dataset_id"),
                "dataset_name": str(payload.get("dataset_name") or "SANJEH Benchmark — Iran 36m FMCG Panel (1401–1403)"),
                "dataset_row_count": int(payload.get("dataset_row_count") or 0),
                "history_depth_months": int(payload.get("history_depth_months") or 36),
                "prev_manifest_version": str(payload.get("prev_manifest_version") or "6.1.0"),
                "new_manifest_version": payload.get("new_manifest_version"),
                "snapshot_id": payload.get("snapshot_id"),
                "status": str(payload.get("status") or "QUEUED"),
                "stage": str(payload.get("stage") or "VALIDATING_DATA"),
                "progress_pct": int(payload.get("progress_pct") or 0),
                "pandera_score": payload.get("pandera_score"),
                "leakage_tests_passed": int(payload.get("leakage_tests_passed") or 0),
                "leakage_tests_total": int(payload.get("leakage_tests_total") or 55),
                "metrics_diff_json": copy.deepcopy(payload.get("metrics_diff_json") or {}),
                "rollback_reason_fa": payload.get("rollback_reason_fa"),
                "events": copy.deepcopy(payload.get("events") or []),
                "started_at": str(payload.get("started_at") or now),
                "finished_at": payload.get("finished_at"),
            }
            self._jobs.insert(0, record)
            if len(self._jobs) > self.max_jobs:
                self._jobs = self._jobs[: self.max_jobs]
            self._persist()
            return copy.deepcopy(record)

    def update_job(self, job_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            idx = next((i for i, row in enumerate(self._jobs) if row["job_id"] == job_id), None)
            if idx is None:
                raise KeyError(f"Retrain job not found: {job_id}")
            row = copy.deepcopy(self._jobs[idx])
            for k, v in updates.items():
                row[k] = copy.deepcopy(v)
            self._jobs[idx] = row
            self._persist()
            return copy.deepcopy(row)

    def append_event(self, job_id: str, event: dict[str, Any], *, job_updates: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            idx = next((i for i, row in enumerate(self._jobs) if row["job_id"] == job_id), None)
            if idx is None:
                raise KeyError(f"Retrain job not found: {job_id}")
            row = copy.deepcopy(self._jobs[idx])
            events = list(row.get("events") or [])
            seq = len(events) + 1
            ev = {
                "seq": seq,
                "job_id": job_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **copy.deepcopy(event),
            }
            events.append(ev)
            row["events"] = events
            if job_updates:
                for k, v in job_updates.items():
                    row[k] = copy.deepcopy(v)
            self._jobs[idx] = row
            self._persist()
            return ev

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = next((r for r in self._jobs if r["job_id"] == job_id), None)
            return copy.deepcopy(row) if row is not None else None

    def list_jobs(self, *, org_id: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._jobs
            if org_id is not None:
                rows = [r for r in rows if r.get("org_id") == org_id]
            out: list[dict[str, Any]] = []
            for r in rows[: max(1, int(limit))]:
                item = copy.deepcopy(r)
                item["event_count"] = len(item.get("events") or [])
                out.append(item)
            return out


_MLOPS_REPO: MlopsJobsRepository | None = None


def get_mlops_jobs_repo() -> MlopsJobsRepository:
    global _MLOPS_REPO
    if _MLOPS_REPO is None:
        _MLOPS_REPO = MlopsJobsRepository()
    return _MLOPS_REPO
