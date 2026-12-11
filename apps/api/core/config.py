"""Core configuration, GPU detection, and cache utilities for SANJEH v3.2."""
from __future__ import annotations

import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from apps.api.core.cache import BoundedTTLCache

ROOT_DIR = Path(__file__).resolve().parents[3]
load_dotenv(ROOT_DIR / ".env")


def _parse_cors_origins(raw: str | None) -> list[str]:
    defaults = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ]
    if not raw:
        return defaults
    cleaned = [o.strip().rstrip("/") for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return cleaned or defaults


class Settings(BaseModel):
    app_name: str = "SANJEH Decision Intelligence API"
    version: str = "6.1.0"
    env: str = os.getenv("SANJEH_ENV", "development")
    air_gapped: bool = os.getenv("SANJEH_AIRGAPPED", "true").strip().lower() not in {"0", "false", "no"}
    root_dir: Path = ROOT_DIR
    data_raw_dir: Path = ROOT_DIR / "data" / "raw"
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    experiments_dir: Path = ROOT_DIR / "experiments"
    cors_origins: list[str] = Field(default_factory=lambda: _parse_cors_origins(os.getenv("SANJEH_CORS_ORIGINS")))
    max_upload_bytes: int = max(1024, int(os.getenv("SANJEH_MAX_UPLOAD_MB", "25")) * 1024 * 1024)
    max_json_body_bytes: int = max(1024, int(os.getenv("SANJEH_MAX_JSON_MB", "2")) * 1024 * 1024)
    rate_limit_rpm: int = max(10, int(os.getenv("SANJEH_RATE_LIMIT_RPM", "300")))
    trend_hmac_secret: str = os.getenv("SANJEH_TREND_HMAC_SECRET", "")
    gemini_api_url: str = os.getenv("GEMINI_API_URL", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    database_url: str = os.getenv("DATABASE_URL", "")
    supabase_url: str = os.getenv("SUPABASE_URL", "")
    supabase_anon_key: str = os.getenv("SUPABASE_ANON_KEY", "")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    settings.experiments_dir.mkdir(parents=True, exist_ok=True)
    return settings


@lru_cache(maxsize=1)
def detect_compute_device() -> dict[str, Any]:
    """Auto-detect NVIDIA CUDA GPU once with zero eager torch import overhead."""
    cuda_available = False
    gpu_name = "CPU-MultiCore"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
            if cuda_available:
                gpu_name = torch_mod.cuda.get_device_name(0)
        except Exception:
            cuda_available = False

    if not cuda_available:
        try:
            import subprocess

            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if out:
                cuda_available = True
                gpu_name = out.splitlines()[0].strip()
        except Exception:
            pass

    return {
        "device_used": "cuda" if cuda_available else "cpu",
        "accelerator_name": gpu_name,
        "cpu_threads": os.cpu_count() or 4,
    }


class HybridCache:
    """Redis cache with bounded LRU/TTL in-memory fallback and pre-serialized raw byte snapshots."""

    def __init__(self, redis_url: str) -> None:
        self._memory = BoundedTTLCache(maxsize=1024, default_ttl_sec=3600.0)
        self._raw_memory = BoundedTTLCache(maxsize=512, default_ttl_sec=3600.0)
        self._redis = None
        try:
            import redis

            client = redis.from_url(redis_url, socket_connect_timeout=0.4, socket_timeout=0.4)
            client.ping()
            self._redis = client
        except Exception:
            self._redis = None

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "in_memory_lru"

    @staticmethod
    def _rkey(key: str) -> str:
        return key if key.startswith("sanjeh:") else f"sanjeh:{key}"

    def get_json(self, key: str) -> Any | None:
        if self._redis is not None:
            try:
                import json

                raw = self._redis.get(self._rkey(key))
                if raw:
                    return json.loads(raw)
            except Exception:
                pass
        found, val = self._memory.get_entry(key)
        return val if found else None

    def set_json(self, key: str, value: Any, ttl_sec: int = 3600) -> None:
        if self._redis is not None:
            try:
                import json

                self._redis.setex(self._rkey(key), ttl_sec, json.dumps(value, ensure_ascii=False))
            except Exception:
                pass
        self._memory.set(key, value, ttl_sec=float(ttl_sec))

    def get_raw(self, key: str) -> bytes | None:
        found, raw_mem = self._raw_memory.get_entry(key)
        if found:
            return raw_mem
        if self._redis is not None:
            try:
                raw = self._redis.get(self._rkey(f"raw:{key}"))
                if isinstance(raw, (bytes, bytearray)):
                    b = bytes(raw)
                    self._raw_memory.set(key, b, ttl_sec=300.0)
                    return b
                if isinstance(raw, str):
                    b = raw.encode("utf-8")
                    self._raw_memory.set(key, b, ttl_sec=300.0)
                    return b
            except Exception:
                pass
        return None

    def set_raw(self, key: str, raw: bytes, ttl_sec: int = 3600) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(self._rkey(f"raw:{key}"), ttl_sec, raw)
            except Exception:
                pass
        self._raw_memory.set(key, raw, ttl_sec=float(ttl_sec))

    def set_json_fast(self, key: str, value: Any, ttl_sec: int = 3600) -> bytes:
        import json

        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.set_raw(key, raw, ttl_sec=ttl_sec)
        self.set_json(key, value, ttl_sec=ttl_sec)
        return raw

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "json_cache": self._memory.stats(),
            "raw_cache": self._raw_memory.stats(),
        }

    def invalidate_all(self) -> None:
        self._memory.clear()
        self._raw_memory.clear()
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter("sanjeh:*", count=500))
                if keys:
                    self._redis.delete(*keys)
            except Exception:
                pass
