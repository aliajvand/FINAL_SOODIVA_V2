"""Repository for loading M1-M9 artifacts, uploaded customer data, and solved M8 scenarios."""
from __future__ import annotations

import json
import threading
from typing import Any

import polars as pl

from apps.api.core.cache import BoundedTTLCache, run_registered_cache_clear_hooks
from apps.api.core.config import HybridCache, get_settings

MODEL_KEYS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9")


class ArtifactStore:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.cache = HybridCache(self.settings.redis_url)
        self._lock = threading.RLock()
        self._artifact_cache = BoundedTTLCache(maxsize=64, default_ttl_sec=600.0)
        self._artifacts: dict[str, dict[str, Any]] = {}
        self._manifest: dict[str, Any] = {}
        self._custom_df: pl.DataFrame | None = None
        self._last_health_report: dict[str, Any] | None = None
        self._scenarios: dict[str, dict[str, Any]] = {}
        self.reload()

    def _read_json_file(self, path: Any) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def reload(self) -> None:
        with self._lock:
            adir = self.settings.artifacts_dir
            self._artifact_cache.clear()
            self._artifacts.clear()
            self._manifest = {}
            self._scenarios.clear()

            manifest_path = adir / "model_manifest.json"
            if manifest_path.exists():
                self._manifest = self._read_json_file(manifest_path)
                self._artifact_cache.set("manifest", self._manifest)

            for k in MODEL_KEYS:
                p = adir / f"{k.lower()}_artifact.json"
                if p.exists():
                    loaded = self._read_json_file(p)
                    self._artifacts[k] = loaded
                    self._artifact_cache.set(f"model:{k}", loaded)

            m8_default = self._artifacts.get("M8", {}).get("default_solution")
            if m8_default and "scenario_id" in m8_default:
                self._scenarios[m8_default["scenario_id"]] = m8_default

    @property
    def manifest(self) -> dict[str, Any]:
        with self._lock:
            found, cached = self._artifact_cache.get_entry("manifest")
            if found:
                self._manifest = cached
                return cached
            manifest_path = self.settings.artifacts_dir / "model_manifest.json"
            if manifest_path.exists():
                self._manifest = self._read_json_file(manifest_path)
                self._artifact_cache.set("manifest", self._manifest)
            return self._manifest

    @property
    def artifacts(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            if not self._artifacts:
                self.reload()
            return self._artifacts

    def get_model(self, key: str) -> dict[str, Any]:
        norm_key = str(key).upper()
        with self._lock:
            found, cached = self._artifact_cache.get_entry(f"model:{norm_key}")
            if found:
                self._artifacts[norm_key] = cached
                return cached
            p = self.settings.artifacts_dir / f"{norm_key.lower()}_artifact.json"
            if p.exists():
                loaded = self._read_json_file(p)
                self._artifacts[norm_key] = loaded
                self._artifact_cache.set(f"model:{norm_key}", loaded)
                return loaded
            return self._artifacts.get(norm_key, {})

    def get_multi_horizon_backtest(self) -> dict[str, Any] | None:
        with self._lock:
            found, cached = self._artifact_cache.get_entry("backtest:m5_multi_horizon")
            if found:
                return cached
            bt_path = self.settings.artifacts_dir / "m5_multi_horizon_backtest.json"
            if not bt_path.exists():
                return None
            data = self._read_json_file(bt_path)
            self._artifact_cache.set("backtest:m5_multi_horizon", data)
            return data

    def get_briefing_template(self) -> dict[str, Any]:
        with self._lock:
            found, cached = self._artifact_cache.get_entry("template:briefing_sample")
            if found:
                return cached
            sample_path = (
                self.settings.root_dir
                / "docs"
                / "prd_srs"
                / "06_Cinematic_Briefing_Manifest_Sample.json"
            )
            data = self._read_json_file(sample_path)
            self._artifact_cache.set("template:briefing_sample", data)
            return data

    def set_custom_dataset(self, df: pl.DataFrame, health_report: dict[str, Any]) -> None:
        with self._lock:
            self._custom_df = df
            self._last_health_report = health_report
            self.cache.invalidate_all()
            run_registered_cache_clear_hooks()

    def reset_custom_dataset(self) -> None:
        with self._lock:
            self._custom_df = None
            self._last_health_report = None
            self.cache.invalidate_all()
            run_registered_cache_clear_hooks()

    def clear_caches(self, *, reload_artifacts: bool = True) -> dict[str, Any]:
        """Invalidate all in-memory/Redis/filter caches and optionally reload artifacts from disk."""
        with self._lock:
            self._artifact_cache.clear()
            self._artifacts.clear()
            self._manifest = {}
            self.cache.invalidate_all()
            hooks = run_registered_cache_clear_hooks()
            if reload_artifacts:
                self.reload()
            return {
                "cleared_hooks": hooks,
                "reloaded": reload_artifacts,
                "loaded_models": sorted(self._artifacts.keys()),
                "manifest_version": str(self._manifest.get("version", "")),
            }

    @property
    def custom_df(self) -> pl.DataFrame | None:
        return self._custom_df

    @property
    def last_health_report(self) -> dict[str, Any] | None:
        return self._last_health_report

    def save_scenario(self, scenario: dict[str, Any]) -> None:
        if "scenario_id" in scenario:
            self._scenarios[scenario["scenario_id"]] = scenario

    def get_scenario(self, scenario_id: str) -> dict[str, Any] | None:
        return self._scenarios.get(scenario_id)

    def cache_stats(self) -> dict[str, Any]:
        return {
            "artifact_cache": self._artifact_cache.stats(),
            "hybrid_cache": self.cache.stats(),
        }


_STORE: ArtifactStore | None = None


def get_store() -> ArtifactStore:
    global _STORE
    if _STORE is None:
        _STORE = ArtifactStore()
    return _STORE


def clear_caches(*, reload_artifacts: bool = True) -> dict[str, Any]:
    """Global invalidation hook for P12 caching and P13 atomic retrain/rollback."""
    return get_store().clear_caches(reload_artifacts=reload_artifacts)
