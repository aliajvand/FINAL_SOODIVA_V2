# SANJEH P15-A — Regime-Aware Data-Volume Router, Memory Streaming & Accuracy Core Report

**Phase:** P15-A (`ZERO_DEFECTS_PASS`)  
**Workspace:** `D:\sanjeh\MVP`  
**Pytest Suite (`apps/api`, `python -m pytest -q`):** **91 passed, 0 failed, 0 skipped** in `81.14s` (`85` baseline + `6` P15-A tests in `apps/api/tests/test_p15a_regime_and_accuracy.py`)  
**Static Audit:** `0` `TODO`/`TBD`/`NotImplementedError`, `0` new pip installs, `0` external network calls, P11 `SET enable_external_access = false` & all P11/P12/P13 guards intact.

---

## 1. Delivered Modules & Architecture

| Capability | Module(s) | Key Invariants & Behavior |
| :--- | :--- | :--- |
| **Regime-Aware Data-Volume Router (Tiers 1–4)** | `apps/api/sanjeh_ml/core/regime_router.py`, `manifest_builder.py`, `artifacts/model_manifest.json` | Deterministic 4-tier profiler & strategy router exposing bilingual Persian/English rationale (`tier_id`, `tier_label_fa`, `selected_strategy`, `estimated_ram_mb`, `downcast_applied`, `decomposition_mode`). |
| **Memory Streaming, Downcasting & Causal Target Enc** | `apps/api/sanjeh_ml/core/memory_optimizer.py`, `apps/api/agents/data_engineering_agent.py` | Polars `LazyFrame` (`engine="streaming"`), `downcast_polars_frame()` (`Float64→Float32`, `Int64→Int8/16/32`, low-card `Utf8→Categorical`), and daily-aggregated `.shift(1)` `causal_expanding_target_encode` for `sku_id` & `outlet_id`. |
| **M4 Top-K `TreeSHAP`** | `apps/api/sanjeh_ml/models/m4_silent_churn.py` | `compute_topk_churn_shap(..., top_k_shap=200)` explains strictly the top-K highest-risk rows instead of the full scoring table. |
| **ABC-XYZ Intermittent Demand Engine** | `apps/api/sanjeh_ml/models/intermittent_demand.py`, `m5_probabilistic_forecast.py` | Strictly causal `t <= t_0` ABC (80/15/5 revenue) + Syntetos-Boylan XYZ routing (`X/Y → LightGBM Tweedie/Poisson`, `Z → vectorized Croston-SBA & TSB`) + non-crossing zero-inflated Gamma quantiles. |
| **Hierarchical Reconciliation (MinT & Middle-Out)** | `apps/api/sanjeh_ml/core/hierarchical_reconciler.py`, `m5_probabilistic_forecast.py` | Matrix `MinT-Shrinkage` (`LedoitWolf` / `diagonal`) & historical-proportion `Middle-Out` across `National → Region → Category → SKU` (`7d..365d`) with strict `t <= t_0` covariance estimation. |
| **Newsvendor Profit-Optimal Quantile** | `apps/api/sanjeh_ml/core/newsvendor.py`, `m5_probabilistic_forecast.py`, `m8_price_allocation_opt.py` | Per-SKU Critical Ratio $q^* = \text{clip}\left(\frac{c_u}{c_u + c_o}, 0.10, 0.90\right)$ interpolated from CQR `P10..P90` at zero training cost and optionally wired into M8 (`use_newsvendor_quantile=True`). |

---

## 2. Measured Benchmark Results

### A. 4-Tier Regime Routing & Out-of-Core Execution
- **Tier 1 (`SMALL_STARTUP`: `12,000` rows or `< 12m` history):** Disables 53-candidate tournament; `Tier1-Ridge-Regularized` + `ElasticNet` + `ETS` + `Croston-SBA` + category priors trained in **`0.053 s`** (`< 15 s` SLA) with **`0.0676` OOS WAPE** and `6` sparse SKUs routed.
- **Tier 2 (`MEDIUM_ENTERPRISE`: `360,000` rows, `benchmark_iran_36m`, `71.41 MB`):** Bounded `LightGBM + XGBoost + CatBoost` tournament + `CQR/BC-ACI` + `MinT-Shrinkage` + `UNIFIED_HIGHS_MILP` active in `artifacts/model_manifest.json`.
- **Tier 3 (`LARGE_ENTERPRISE`: `5,000,000` metadata):** Routes to single-architecture Global `LightGBM` (`max_bin=255`, `tweedie`), `ABC-XYZ` split, `downcast_applied=True`, `streaming_enabled=True`, `m4_top_k_shap=200`, `m9_sparse_top_k=15`, `CATEGORY_DECOMPOSED_LAGRANGIAN`.
- **Tier 4 (`HOLDING_BIG_DATA`: `25,000,000` metadata + real multi-batch DuckDB rollup):** `out_of_core_duckdb=True`, `duckdb_enable_external_access=False`, `rolling_window_months=18`, `warm_start_incremental=True`; multi-batch PyArrow streaming over `12,000` 24-month rows across `4` batches retained strictly the trailing 18 months with `enable_external_access=False`.

### B. Memory Downcasting, Anti-Leakage & M4 Top-K SHAP
- **`downcast_polars_frame()` (40,000 rows × 12 cols):** `2.1362 MB → 1.1063 MB` (**`48.21%` RAM reduction**), max relative float drift **`5.94e-8`** (`< 1e-4` limit).
- **`causal_expanding_target_encode` (`verify_shift1_no_future_leakage`):** **`passed=True`**, future perturbation `max_abs_diff = 4.26e-14` (`<= 1e-12`), same-day cross-row invariance verified (`<= 1e-12`), and `DataEngineeringAgent` checked all `42` causal numeric features (`passed=True`).
- **M4 Top-K `TreeSHAP` (`N = 5,000`, `top_k_shap = 200`):** Full-table SHAP `200.90 ms` → Top-200 SHAP **`58.37 ms`** (**`3.4x` speedup**, `4,800` rows skipped, `0` non-finite SHAP values).

### C. Accuracy Core: ABC-XYZ, MinT Coherence & Newsvendor Profit
- **ABC-XYZ Sparse Z-Class (`21d` OOS):** Routed `Croston-SBA / TSB` achieved **`WAPE = 1.1225`**, **`Bias = -0.1768`**, outperforming `lag7` naive (`WAPE = 1.4306`, `-21.5%` error) and unconstrained L2 LightGBM (`WAPE = 1.3519`, `Bias = +0.2812`, `-17.0%` error and lower `|bias|`).
- **Hierarchical `MinT-Shrinkage` (`120` bottom SKUs across `4` Regions × `3` Categories × `365` days):** Reconciled in **`13.42 ms`** (`< 1,000 ms` SLA) with max coherence error **`7.28e-12`** (`< 1e-6` limit) and `0` negative values.
- **Newsvendor $q^*$ vs. Symmetric `P50`:**
  - High-margin durable regime ($q^* = 0.90$): Realized profit `2,667,423,424.62` vs. `P50` `2,454,028,637.48` (**`+8.70%` profit lift**).
  - High-spoilage perishable regime ($q^* = 0.338$): Realized profit `484,327,001.25` vs. `P50` `460,845,157.72` (**`+5.10%` profit lift**).
  - **M8 MILP (`use_newsvendor_quantile=True`):** `OPTIMAL` in **`179 ms`**, `avg_q_star = 0.761`, **`0` Cash-Floor violations**.
