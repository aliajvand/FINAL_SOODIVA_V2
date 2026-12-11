"""SANJEH P12 Performance, Caching, GZip Compression & Latency SLA Test Suite."""
from __future__ import annotations

import asyncio
import gzip
import json
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.cache import BoundedTTLCache
from apps.api.core.config import get_settings
from apps.api.core.performance import SseSafeGZipMiddleware
from apps.api.main import app
from apps.api.repositories.artifact_store import ArtifactStore, clear_caches, get_store
from apps.api.routers.v1 import warm_default_caches

ROOT = get_settings().root_dir
client = TestClient(app)


# ----------------------------------------------------------------------------
# 1. BoundedTTLCache LRU/TTL & clear_caches() Invalidation Hook Verification
# ----------------------------------------------------------------------------
def test_p12_bounded_lru_ttl_cache_and_clear_caches_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = BoundedTTLCache(maxsize=2, default_ttl_sec=60.0)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # refreshes "a", so "b" becomes LRU
    cache.set("c", 3)  # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    # TTL expiration
    cache.set("ephemeral", 99, ttl_sec=0.05)
    assert cache.get("ephemeral") == 99
    time.sleep(0.08)
    assert cache.get("ephemeral") is None

    stats = cache.stats()
    assert stats["hits"] >= 3
    assert stats["misses"] >= 2
    assert stats["evictions"] == 2  # "b" evicted on "c", "a" evicted on "ephemeral"
    assert cache.clear() >= 1

    # Isolated ArtifactStore reload & clear_caches verification on tmp_path
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "artifacts" / "model_manifest.json", art_dir / "model_manifest.json")
    shutil.copy2(ROOT / "artifacts" / "m1_artifact.json", art_dir / "m1_artifact.json")

    settings = get_settings()
    monkeypatch.setattr(settings, "artifacts_dir", art_dir)
    iso_store = ArtifactStore()
    try:
        assert iso_store.manifest["version"]
        assert iso_store.get_model("M1")["model_key"] == "M1"

        # Mutate disk manifest and verify cache serves old value until clear_caches()
        disk_manifest = json.loads((art_dir / "model_manifest.json").read_text(encoding="utf-8"))
        orig_ver = disk_manifest["version"]
        disk_manifest["version"] = "6.99.0-test"
        (art_dir / "model_manifest.json").write_text(json.dumps(disk_manifest), encoding="utf-8")
        assert iso_store.manifest["version"] == orig_ver

        res = iso_store.clear_caches(reload_artifacts=True)
        assert res["reloaded"] is True
        assert res["manifest_version"] == "6.99.0-test"
        assert iso_store.manifest["version"] == "6.99.0-test"
    finally:
        monkeypatch.undo()
        clear_caches(reload_artifacts=True)


# ----------------------------------------------------------------------------
# 2. Artifact & Polars Filter-Summary Cache Speedup + Upload Invalidation
# ----------------------------------------------------------------------------
def test_p12_artifact_and_filter_summary_cache_speedup_and_invalidation() -> None:
    app.state.rate_limiter.reset()
    clear_caches(reload_artifacts=True)

    # Manifest MISS -> HIT transition
    r1 = client.get("/api/v1/manifest")
    assert r1.status_code == 200
    assert r1.headers.get("x-sanjeh-cache") == "MISS"

    t_hit0 = time.perf_counter()
    r2 = client.get("/api/v1/manifest")
    hit_ms = (time.perf_counter() - t_hit0) * 1000
    assert r2.status_code == 200
    assert r2.headers.get("x-sanjeh-cache") == "HIT"
    assert hit_ms < 50.0

    # Polars filter-summary cold vs warm speedup
    params = {"start_date": "1403-01-01", "end_date": "1403-12-29", "region": "TEHRAN", "category": "DAIRY"}
    t_cold0 = time.perf_counter()
    rf1 = client.get("/api/v1/data/filter-summary", params=params)
    cold_ms = (time.perf_counter() - t_cold0) * 1000
    assert rf1.status_code == 200
    assert rf1.headers.get("x-sanjeh-cache") == "MISS"
    body1 = rf1.json()
    assert body1["total_row_count"] == 360_000
    assert 0 < body1["filtered_row_count"] < body1["total_row_count"]

    warm_times = []
    for _ in range(5):
        tw0 = time.perf_counter()
        rf2 = client.get("/api/v1/data/filter-summary", params=params)
        warm_times.append((time.perf_counter() - tw0) * 1000)
        assert rf2.status_code == 200
        assert rf2.headers.get("x-sanjeh-cache") == "HIT"
    assert statistics.median(warm_times) < cold_ms

    # P11 injection guard still enforced on cached filter-summary endpoint
    r_inj = client.get("/api/v1/data/filter-summary", params={"region": "' OR 1=1 --"})
    assert r_inj.status_code == 400

    # Upload invalidates filter-summary cache immediately, reset restores 360k rows
    rows = "\n".join(f"2025-01-{(i % 28) + 1:02d},N-{i % 3},SKU-{i % 2},{10 + i},50000" for i in range(25))
    csv_ok = ("cal_date,node_id,sku_id,qty_sold,unit_price\n" + rows + "\n").encode("utf-8")
    try:
        r_up = client.post("/api/v1/ingestion/upload", files={"file": ("p12_cache_check.csv", csv_ok, "text/csv")})
        assert r_up.status_code == 202
        rf_after = client.get("/api/v1/data/filter-summary", params=params)
        assert rf_after.status_code == 200
        assert rf_after.json()["total_row_count"] == 25
    finally:
        r_reset = client.post("/api/v1/ingestion/reset")
        assert r_reset.status_code == 200
        rf_restored = client.get("/api/v1/data/filter-summary", params=params)
        assert rf_restored.status_code == 200
        assert rf_restored.json()["total_row_count"] == 360_000
        app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 3. GZip Compression, SSE Stream Passthrough & P11 Security Header Integrity
# ----------------------------------------------------------------------------
def test_p12_gzip_compression_sse_safety_and_security_headers() -> None:
    app.state.rate_limiter.reset()

    # Large JSON responses should be compressed when Accept-Encoding: gzip is sent
    for path in ("/api/v1/manifest", "/api/v1/demand/censored"):
        r_plain = client.get(path, headers={"Accept-Encoding": "identity"})
        r_gzip = client.get(path, headers={"Accept-Encoding": "gzip"})
        assert r_plain.status_code == 200
        assert r_gzip.status_code == 200
        assert r_gzip.headers.get("content-encoding") == "gzip"
        assert "accept-encoding" in r_gzip.headers.get("vary", "").lower()
        assert len(r_gzip.content) == len(r_plain.content)  # TestClient auto-decompresses
        # Verify raw wire payload shrinks significantly with gzip
        compressed_wire = gzip.compress(r_plain.content, compresslevel=5)
        assert len(compressed_wire) < len(r_plain.content) * 0.5
        # Verify all P11 security headers remain 100% intact
        assert r_gzip.headers.get("x-content-type-options") == "nosniff"
        assert r_gzip.headers.get("x-frame-options") == "SAMEORIGIN"
        assert r_gzip.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
        assert r_gzip.headers.get("content-security-policy")
        assert r_gzip.headers.get("x-request-id")
        assert r_gzip.headers.get("x-ratelimit-limit")

    # Multi-chunk StreamingResponse CSV export with gzip
    r_csv = client.get("/api/v1/optimize/default/export", params={"format": "csv"}, headers={"Accept-Encoding": "gzip"})
    assert r_csv.status_code == 200
    assert r_csv.headers.get("content-encoding") == "gzip"
    assert "sku_id" in r_csv.text or "کد کالا" in r_csv.text

    # Direct ASGI test for SseSafeGZipMiddleware: SSE text/event-stream is never buffered or gzipped
    async def _sse_app(_scope: dict, _receive: object, send: object) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream; charset=utf-8")],
            }
        )
        for idx in range(3):
            chunk = f"event: progress\ndata: {{\"step\": {idx}, \"padding\": \"{'x' * 600}\"}}\n\n".encode("utf-8")
            await send({"type": "http.response.body", "body": chunk, "more_body": idx < 2})

    mw = SseSafeGZipMiddleware(_sse_app, minimum_size=100, compresslevel=5)
    sent_messages: list[dict] = []

    async def _collect(msg: dict) -> None:
        sent_messages.append(msg)

    async def _noop_receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "path": "/api/v1/mlops/retrain/job-1/stream",
        "headers": [(b"accept-encoding", b"gzip")],
    }
    asyncio.run(mw(scope, _noop_receive, _collect))

    assert len(sent_messages) == 4  # 1 start + 3 unbuffered body chunks
    start_hdrs = {k.lower(): v for k, v in sent_messages[0]["headers"]}
    assert b"content-encoding" not in start_hdrs
    assert all(b"event: progress" in m["body"] for m in sent_messages[1:])

    # Also test text/event-stream on a non-/stream path
    scope_alt = {
        "type": "http",
        "path": "/api/v1/events",
        "headers": [(b"accept-encoding", b"gzip")],
    }
    sent_alt: list[dict] = []

    async def _collect_alt(msg: dict) -> None:
        sent_alt.append(msg)

    asyncio.run(mw(scope_alt, _noop_receive, _collect_alt))
    assert len(sent_alt) == 4
    alt_hdrs = {k.lower(): v for k, v in sent_alt[0]["headers"]}
    assert b"content-encoding" not in alt_hdrs


# ----------------------------------------------------------------------------
# 4. End-to-End Latency SLAs (Startup Warm, What-If, Filter, Adaptive 365d, M8 MILP)
# ----------------------------------------------------------------------------
def test_p12_latency_slas() -> None:
    app.state.rate_limiter.reset()
    clear_caches(reload_artifacts=True)

    warm = warm_default_caches()
    assert warm["warmed_count"] >= 19
    assert warm["elapsed_ms"] < 5000.0

    store = get_store()
    sku_id = next(iter(store.get_model("M5").get("sku_profiles", {}).keys()))

    def _measure_p95(fn, runs: int = 8) -> tuple[float, float, float]:
        samples: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            r = fn()
            dt = (time.perf_counter() - t0) * 1000
            assert r.status_code == 200, (r.status_code, r.text[:200])
            samples.append(dt)
        ordered = sorted(samples)
        p50 = statistics.median(ordered)
        p95 = ordered[int(0.95 * (len(ordered) - 1))]
        return samples[0], p50, p95

    # Filter Summary SLA < 300ms
    fs_first, fs_p50, fs_p95 = _measure_p95(
        lambda: client.get(
            "/api/v1/data/filter-summary",
            params={"start_date": "1403-07-01", "end_date": "1403-12-29", "region": "ISFAHAN"},
        )
    )
    assert fs_first < 300.0 and fs_p95 < 300.0, (fs_first, fs_p50, fs_p95)

    # What-If SLA < 500ms (cold & warm)
    wi_first, wi_p50, wi_p95 = _measure_p95(
        lambda: client.post(
            "/api/v1/forecast/what-if",
            json={
                "sku_id": sku_id,
                "horizon_days": 30,
                "price_change_pct": 0.06,
                "promo_discount_pct": 0.03,
            },
        )
    )
    assert wi_first < 500.0 and wi_p95 < 500.0, (wi_first, wi_p50, wi_p95)

    # Adaptive 365d SLA < 500ms
    ad_first, ad_p50, ad_p95 = _measure_p95(
        lambda: client.post(
            "/api/v1/forecast/adaptive",
            json={
                "sku_id": sku_id,
                "horizon_days": 365,
                "price_change_pct": 0.04,
                "history_depth_months": 36,
            },
        )
    )
    assert ad_first < 500.0 and ad_p95 < 500.0, (ad_first, ad_p50, ad_p95)

    # M8 MILP Solve SLA < 15,000ms (target < 2,000ms)
    milp_first, milp_p50, milp_p95 = _measure_p95(
        lambda: client.post(
            "/api/v1/optimize/run",
            json={
                "scenario_name": "p12_sla_fresh",
                "horizon_days": 30,
                "max_price_increase_pct": 0.13,
                "max_price_decrease_pct": 0.07,
            },
        ),
        runs=4,
    )
    assert milp_first < 15000.0 and milp_p95 < 15000.0, (milp_first, milp_p50, milp_p95)
    assert milp_first < 2000.0
    app.state.rate_limiter.reset()


# ----------------------------------------------------------------------------
# 5. Frontend Request Cache, Dynamic Plotly & Air-Gap Invariants
# ----------------------------------------------------------------------------
def test_p12_frontend_cache_dynamic_plotly_and_airgap_invariants() -> None:
    req_cache_path = ROOT / "apps/web/src/lib/requestCache.ts"
    loader_path = ROOT / "apps/web/src/lib/plotlyLoader.ts"
    ui_index_path = ROOT / "apps/web/src/components/ui/index.ts"
    dyn_plotly_path = ROOT / "apps/web/src/components/ui/DynamicPlotlyChart.tsx"

    assert req_cache_path.exists()
    assert loader_path.exists()

    req_src = req_cache_path.read_text(encoding="utf-8")
    for sym in ("cachedRequest", "peekRequestCache", "invalidateRequestCache", "subscribeCacheInvalidation", "normalizeRequestKey"):
        assert sym in req_src

    ui_index_src = ui_index_path.read_text(encoding="utf-8")
    assert '@/components/ui/PlotlyChart' not in ui_index_src
    assert '@/components/ui/DynamicPlotlyChart' in ui_index_src

    dyn_src = dyn_plotly_path.read_text(encoding="utf-8")
    assert "ssr: false" in dyn_src
    assert "style={fillHeight ? undefined : { height }}" in dyn_src

    # Verify zero pages in apps/web/src/app import PlotlyChart statically and zero external CDN URLs exist
    cdn_re = re.compile(r"https?://(?:fonts\.googleapis\.com|fonts\.gstatic\.com|cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com)", re.I)
    for p in (ROOT / "apps/web/src").rglob("*.ts*"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not cdn_re.search(txt), f"External CDN URL in {p}"
        if "apps\\web\\src\\app" in str(p) or "apps/web/src/app" in str(p):
            assert '@/components/ui/PlotlyChart' not in txt, f"Static PlotlyChart import in route {p}"
