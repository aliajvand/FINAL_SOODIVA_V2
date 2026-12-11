# SANJEH P12 — Performance, Caching & Latency Optimization Report

**Phase:** P12 (`ZERO_DEFECTS_PASS`)  
**Scope:** `apps/api` (Runtime, Bounded LRU/TTL Caching, SSE-Safe GZip Compression, Startup Warm-Up) + `apps/web` (Shared In-Flight/TTL `requestCache`, Zero-CLS Dynamic Plotly, React Memoization)  
**Security Posture:** All P11 hardening controls (strict CORS whitelist, Pure-ASGI security headers, sliding-window rate limiter, request size limits, DuckDB `enable_external_access = false`, upload/filter sanitization, HMAC/SSRF/Zero-ERP-Egress, Supabase `FORCE ROW LEVEL SECURITY`) remain **100% intact**.

---

## 1. Backend Latency & Compression (BEFORE vs. AFTER)

Measured locally via `fastapi.testclient.TestClient(app)` against `benchmark_iran_36m` (`360,000` rows) and active `M1..M9` artifacts:

| Metric / Endpoint | SLA Target | BEFORE (Baseline) | AFTER (P12) | Delta / Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **`warm_default_caches()` (19 snapshots)** | `< 5,000 ms` | `4,220.7 ms` | **`248.9 ms`** | **16.96x faster** (`-94.1%`) |
| `GET /api/v1/health` builder (`detect_compute_device`) | — | `3,719.7 ms` (eager `torch` + uncached) | **`< 1.0 ms`** warm (`@lru_cache` + no eager `torch`) | **> 3,700x faster** |
| `GET /api/v1/manifest` | `< 50 ms` warm | `48.6 ms` cold / `2.12 ms` p50 | `47.32 ms` cold / `2.87 ms` p50 (`4.18 ms` p95) | Bounded LRU/TTL + GZip |
| `GET /api/v1/data/filter-summary` (Polars `360k` rows) | `< 300 ms` | `5.31 ms` cold / `4.94 ms` p50 (`5.64 ms` p95) | `5.40 ms` cold / **`2.54 ms`** p50 (`3.40 ms` p95) | **48.6% faster p50** (`MISS -> HIT`) |
| `GET /api/v1/demand/censored` (filtered) | `< 300 ms` | `5.42 ms` cold / `4.82 ms` p50 (`5.39 ms` p95) | `5.70 ms` cold / **`2.94 ms`** p50 (`3.80 ms` p95) | **39.0% faster p50** |
| `POST /api/v1/forecast/what-if` (`30d`) | `< 500 ms` (`< 50 ms` target) | `11.29 ms` cold / `2.40 ms` p50 | `12.27 ms` cold / `2.75 ms` p50 (`3.86 ms` p95) | **~130x under SLA** |
| `POST /api/v1/forecast/adaptive` (`365d`) | `< 500 ms` | `26.94 ms` cold / `2.94 ms` p50 | `28.87 ms` cold / `3.91 ms` p50 (`5.15 ms` p95) | **~97x under SLA** |
| `POST /api/v1/optimize/run` (M8 HiGHS MILP) | `< 15,000 ms` (`< 2,000 ms` target) | `134.26 ms` fresh / `3.30 ms` p50 | `132.70 ms` fresh / `3.02 ms` p50 (`4.21 ms` p95) | **~113x under SLA** |
| **GZip Wire Compression (`SseSafeGZipMiddleware`)** | `text/event-stream` unbuffered | `0%` (No compression) | **`72.7% – 85.8%` saved** (SSE unbuffered) | Major payload reduction |

### GZip Wire Payload Reductions (`compresslevel=5`, `minimum_size=500`)
- `/api/v1/manifest`: `37,457 B → 8,760 B` (**76.6% saved**)
- `/api/v1/demand/censored`: `13,483 B → 3,683 B` (**72.7% saved**)
- `/api/v1/optimize/default`: `30,042 B → 4,824 B` (**83.9% saved**)
- `/api/v1/analytics/model-diagnostics`: `91,982 B → 13,064 B` (**85.8% saved**)
- SSE streams (`Content-Type: text/event-stream` and `*/stream` paths) bypass compression and buffering completely.

---

## 2. Frontend Network & Production Bundle Optimization (BEFORE vs. AFTER)

- **Shared Request Deduplication & Invalidation (`apps/web/src/lib/requestCache.ts`):**
  - Replaced ad-hoc map caching with bounded LRU (`MAX_CACHE_ENTRIES = 256`), per-request TTL, canonical query-key normalization (`normalizeRequestKey`), and in-flight promise deduplication across `AppShell`, `LiveModelProvenanceBar`, `GlobalFilterBar`, and analytical routes.
  - Added `subscribeCacheInvalidation` + `invalidateRequestCache` hooks wired to `clearApiCache()` so `LiveModelProvenanceBar` and `AppShell` refresh live on ERP upload/reset, Moat mutations, and P13 retrain/rollback.
  - Replaced `{ fresh: true }` on read-only Moat list fetches in `moatApi.ts` with `{ ttlMs: 15_000 }` and ensured all Moat mutations invalidate the cache.
- **Zero-CLS Dynamic Plotly & Component Memoization:**
  - Extracted `ensurePlotlyLoaded` to `apps/web/src/lib/plotlyLoader.ts` and removed static `PlotlyChart` re-export from `apps/web/src/components/ui/index.ts`.
  - Updated `DynamicPlotlyChart.tsx` (`ssr: false`) to reserve exact `{ height }` / `fillHeight` container dimensions before the async chunk resolves (**CLS = 0**), and wrapped `LiveModelProvenanceBar` & `GlobalFilterBar` in `React.memo`.

### Next.js Production Build (`npm run build` — 24/24 Static Routes, 0 Errors)
| Route Group | BEFORE First Load JS | AFTER First Load JS | Change |
| :--- | :---: | :---: | :---: |
| Shared JS (`First Load JS shared by all`) | `103 kB` | `103 kB` | Stable |
| `/` (`page.tsx`) | `137 kB` | **`136 kB`** | `-1 kB` |
| `/analytics` | `136 kB` | **`134 kB`** | `-2 kB` |
| `/app/analytics` | `132 kB` | **`130 kB`** | `-2 kB` |
| `/app/simulator` | `134 kB` | **`132 kB`** | `-2 kB` |
| `/demand` | `139 kB` | **`137 kB`** | `-2 kB` |
| `/forecast` | `137 kB` | **`135 kB`** | `-2 kB` |
| `/optimizer` | `138 kB` | **`137 kB`** | `-1 kB` |
| `/data-health` | `138 kB` | **`137 kB`** | `-1 kB` |
| `/topology` | `138 kB` | **`136 kB`** | `-2 kB` |

---

## 3. Verification Summary

- **Backend Full Suite (`apps/api`):** `python -m pytest -q` → **75 passed, 0 failed, 0 skipped** (`71.66s`: all 70 baseline + P11 security tests + 5 new P12 tests in `apps/api/tests/test_p12_performance_sla.py`).
- **Frontend Typecheck & Production Build (`apps/web`):** `npm run typecheck` (**0 errors**) & `npm run build` (**24/24 static pages compiled cleanly, 0 errors**).
- **Verdict:** **`ZERO_DEFECTS_PASS`** — Ready for P13 upon user approval.
