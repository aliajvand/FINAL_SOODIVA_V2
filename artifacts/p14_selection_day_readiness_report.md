# SANJEH P14 — Final Selection-Day Enterprise Readiness Sign-Off Report (`P00–P14`)

**Verdict:** `ZERO_DEFECTS_PASS` — **ALL 15 PHASES (`P00–P14`) COMPLETE — SELECTION-DAY READY**  
**Workspace:** `D:\sanjeh\MVP`  
**Active Manifest Version:** `v6.1.0` (`release: 6.4.0-p09`)  
**Target Profile:** Air-Gapped Iranian Enterprise Holdings (`Zero-ERP-Egress`, `Zero-LLM-Math`, Multi-Tenant Supabase `FORCE ROW LEVEL SECURITY`)

---

## 1. End-to-End Platform Architecture (`P00–P14`)

| Layer | Implemented Modules & Capabilities | Key Files |
| :--- | :--- | :--- |
| **UX & Design System (`P01–P04`)** | Apple/Linear obsidian dark & light RTL design tokens (`tabular-nums`, `CLS = 0`), `AppShell`, `LiveModelProvenanceBar`, `GlobalFilterBar`, **24/24** static Next.js 15.5.29 pages (14 web routes + 6 mobile PWA `/app/*` routes + system routes) & themed Plotly Studio (`sanjeh_dark` / `sanjeh_light`). | `docs/ux/{01_wireframes,02_product_flows,03_design_system}.md`, `apps/web/src/styles/tokens.css`, `apps/web/src/components/ui/*`, `apps/web/src/app/**` |
| **Iranian Benchmark & Math Specs (`P07–P08`)** | Deterministic 36-month Iranian FMCG benchmark (`1401–1403`, `1,096` days, `500` SKUs × `120` outlets × `8` regions = `360,000` rows + `12,000` M9 transference events) + 11 bilingual LaTeX mathematical proof documents (`00_Math_Index_and_AntiLeakage_Proofs.md` + `M01..M10`). | `apps/api/sanjeh_ml/data_fabric/synthetic_fmcg_builder.py`, `data/processed/benchmark_iran_36m/*`, `docs/math/*.md` |
| **Modular ML Core & Moat Engines (`P05–P06, P09–P10`)** | Centralized `temporal_guards.py` (`strict_chronological_split`, `enforce_embargo_mask`, `assert_causal_ordering`, `verify_shift1_no_future_leakage`), `calibration.py` (CQR/BC-ACI), `metrics.py`, `manifest_builder.py`; 53-candidate Optuna tournament (`212.81s` training runtime) covering `M1–M9` + `M5_MULTI_HORIZON` (`7d..365d` with HTTP 422 history-depth locks); HiGHS MILP Smart Bundling + A/B/C + Fair Pricing; `M9` 4-driver Demand Transference (`sum == 100%`); Regional A/B Experiment Engine; Closed-Loop Decision Context Repo; One-Way HMAC External Trend Feed; Read-Only Whisper Agent. | `apps/api/sanjeh_ml/core/*`, `apps/api/sanjeh_ml/models/m1..m9*.py`, `apps/api/sanjeh_ml/models/ab_experiment_engine.py`, `apps/api/topology_engine/graph_builder.py`, `apps/api/agents/whisper_agent.py`, `apps/api/routers/v1.py` |
| **Enterprise Security Hardening (`P11`)** | Strict CORS whitelist (no `*`), pure-ASGI `SecurityHeadersMiddleware` (`CSP`, `nosniff`, `SAMEORIGIN`, `Referrer-Policy`, `X-Request-Id`), `RequestSizeLimitMiddleware` (`413`), `SlidingWindowRateLimitMiddleware` (`429`), DuckDB `enable_external_access = false`, Polars `literal=True`, upload magic-byte/XXE/zip-bomb/UTF-8 validation, CSV formula neutralization, `ENABLE` + `FORCE ROW LEVEL SECURITY` on all **23/23** Supabase tables, air-gapped Docker & `next.config.ts`. | `apps/api/core/security.py`, `apps/api/core/config.py`, `supabase/migrations/003_sanjeh_v4_security_hardening.sql`, `apps/web/next.config.ts`, `artifacts/p11_security_audit_report.md` |
| **Performance, Caching & Compression (`P12`)** | `BoundedTTLCache` + centralized `clear_caches()` registry, `warm_default_caches()` (`248.9ms`), pure-ASGI `SseSafeGZipMiddleware` (72.7%–85.8% JSON reduction while keeping `text/event-stream` unbuffered), frontend LRU/TTL `requestCache` with in-flight deduplication and live invalidation. | `apps/api/core/{cache,performance}.py`, `apps/api/repositories/artifact_store.py`, `apps/web/src/lib/{requestCache,plotlyLoader}.ts`, `artifacts/p12_performance_report.md` |
| **One-Click MLOps Retrain & Rollback (`P13`)** | Single-job concurrency lock (`409`), atomic artifact snapshots (`artifacts/snapshots/<version_id>/`), live unbuffered SSE 5-stage progress stream, rubric & anti-leakage gate (`55/55`), instant cache invalidation, and 2-step atomic rollback in `/data-health` & `AppShell`. | `apps/api/sanjeh_ml/mlops/retrain_manager.py`, `apps/api/repositories/mlops_jobs_repo.py`, `apps/web/src/app/{data-health,settings/workflows}/page.tsx` |
| **Iranian ERP Cleaning & Data-Engineering Agents (`P14`)** | **Agent 1 (`ERPCleaningAgent`):** Zero-LLM-Math Polars + `pandera.polars` pipeline for Rahkaran/Sepidar/Varangar/Mabna CSV/XLSX/Parquet: fuzzy Persian/English header mapping, Persian/Arabic digit & `ي/ك` normalization, ZWJ/RTL-override stripping, formula-injection neutralization, mixed Jalali/Gregorian date parsing, Rial↔Toman detection & conversion, deduplication, return separation, stockout/rejected-order extraction, and 1-based row quarantine with Persian diagnostics.<br>**Agent 2 (`DataEngineeringAgent`):** Causal `.shift(1)` feature mart (`M1–M9`), history-depth & adaptive `7d..365d` horizon unlock calculation, automated `verify_shift1_no_future_leakage` assertion gate (`max_abs_diff = 0.0`), safe Parquet persistence, run history (`GET /api/v1/agents/erp-pipeline/runs`), and 1-click handoff into P13 SSE Retrain. | `apps/api/agents/erp_cleaning_agent.py`, `apps/api/agents/data_engineering_agent.py`, `apps/api/routers/v1.py`, `apps/api/sanjeh_ml/contracts/schemas.py`, `apps/web/src/lib/moatApi.ts`, `apps/web/src/app/data-health/page.tsx` |

---

## 2. Verified Test Totals, Quality Gates & Latency SLAs

### Automated Verification Totals (Observed After Final Edit)
- **Backend Pytest Suite (`apps/api`, `python -m pytest -q`):** **85 passed, 0 failed, 0 skipped** in `85.57s` (`27` baseline anti-leakage + `7` P08 benchmark + `9` P05 moat + `6` P06 multi-horizon + `6` P09 core/manifest + `6` P10 live wiring + `9` P11 Strix security + `5` P12 performance SLAs + `5` P13 MLOps retrain/rollback + `5` P14 Iranian ERP data agents).
- **Frontend TypeScript (`apps/web`, `npm run typecheck`):** **0 errors**.
- **Frontend Production Build (`apps/web`, `npm run build`):** **24/24 static routes compiled cleanly, 0 errors**.
- **P14 Live Playwright E2E QA (`experiments/qa_p14_erp_upload_agents.py`):**
  - Uploaded realistic messy Rahkaran CSV on `/data-health` -> `POST /api/v1/agents/erp-pipeline` (`200 OK` with full P11 security headers).
  - Verified live Persian anomaly counters (`RIAL`, `VERIFIED_ZERO_LEAK`, `7d/14d/30d/90d` unlocked horizons, quarantined rows, runs list).
  - Triggered 1-click retrain from cleaned dataset (`POST /api/v1/mlops/retrain` `202` + unbuffered SSE promotion `v6.1.0 -> v6.1.1`) and atomic rollback (`v6.1.1 -> v6.1.0`) without page reload.
  - **0 console errors, 0 page errors, 0 HTTP `>=400` errors, 0 external network calls, 0 horizontal RTL overflow.**
- **Static Code Audit:** `0` `TODO`/`TBD`, `0` `transition-all`, `0` raw hex colors in modified P14 UI files.

### Verified Model & Inference SLAs (from P09 & P12 Benchmarks)
- **`warm_default_caches()` (19 snapshots):** `248.9 ms` (`< 5,000 ms` SLA)
- **`POST /api/v1/forecast/what-if` (30d):** `12.27 ms` cold / `2.75 ms` p50 / `3.86 ms` p95 (`< 500 ms` SLA)
- **`POST /api/v1/forecast/adaptive` (365d):** `28.87 ms` cold / `3.91 ms` p50 / `5.15 ms` p95 (`< 500 ms` SLA)
- **`POST /api/v1/optimize/run` (M8 HiGHS MILP):** `132.70 ms` fresh / `3.02 ms` p50 / `4.21 ms` p95 (`< 15,000 ms` SLA)
- **GZip Payload Reduction (`SseSafeGZipMiddleware`):** `72.7%–85.8%` saved across JSON responses; `text/event-stream` strictly unbuffered.

---

## 3. Selection-Day Live Demo Checklist

1. **Start Backend & Frontend Locally (Offline / Air-Gapped Ready):**
   - API: `cd D:\sanjeh\MVP && python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000`
   - Web: `cd D:\sanjeh\MVP\apps\web && npm run start -- -p 3000 -H 127.0.0.1`
2. **Executive Overview & Provenance (`/`):** Show `LiveModelProvenanceBar` (`v6.1.0`, `55/55` anti-leakage badge, tournament drawer) and Real vs. Nominal Growth Iceberg.
3. **Messy Iranian ERP Ingestion -> 2-Agent Cleaning -> 1-Click Retrain (`/data-health`):**
   - Click `همکاران سیستم (راهکاران به هم‌ریخته .csv)` (or upload a raw CSV/XLSX) -> watch **Agent 1 (ERP Cleaning)** + **Agent 2 (Anti-Leakage Engineering)** surface live Persian diagnostics (Jalali/Gregorian conversion, Rial→Toman `/10`, Arabic `ي/ك` & Persian digits, formula-injection neutralization, duplicate & return separation, row-level quarantine, unlocked horizons, and `VERIFIED_ZERO_LEAK`).
   - Click **`بازآموزش یک‌کلیکی روی دیتای پاک‌سازی‌شده`** -> watch live 5-stage SSE progress promote the version in `LiveModelProvenanceBar`, then demonstrate instant **Atomic Rollback**.
   - Click **`بازگشت به دیتای مرجع`** to restore the 36-month `360,000`-row benchmark panel for downstream pages.
4. **Censored Demand & Silent Churn (`/demand` & `/app/churn`):** Inspect M2 unfulfilled visitor orders, M3 `Fad` vs. sustained trend toggle, and M4 Persian TreeSHAP churn radar.
5. **Adaptive Forecast & MILP Optimizer (`/forecast` & `/optimizer`):** Demonstrate `7d..365d` adaptive horizon unlock/lock, `CQR/BC-ACI` fan widening, `<500ms` What-If simulation, and HiGHS MILP Smart Bundling + Cash Floor + A/B/C Capital + Fair Pricing Guardrail.
6. **Demand Transference Topology (`/topology`):** Switch to Mode 4 (`demand_transference`) and inspect `WhyAttributionBar` (`sum == 100%`) and product migration flows.
7. **Zero-LLM-Math Whisper Copilot (`/whisper`):** Ask a Persian analytical question and inspect the deterministic read-only tool call trace (`agent_trace`).
