# SANJEH P16-A Profile: Module Timings & API Target Contracts (`G0`)

## 1. Root-Cause Diagnosis of Windows M5 Hang & Non-Determinism
- **`task-811.log` trace:** `run_m5_pipeline` completed `estimate_pliv_dml_elasticities` (`0.33s`), `build_m5_causal_features` (`1.96s`), `run_optuna_budget` (`39.65s`, 4 `LGBM.fit` trials taking `6.22s–13.16s`), and 3 subsequent `LGBM.fit` calls (`6.87s–13.61s`), then stalled inside `CB.fit` (`CatBoostRegressor(..., thread_count=-1).fit(...)` at `m5_probabilistic_forecast.py:618-620`) due to OpenMP/thread-pool contention with `n_jobs=-1` / `thread_count=-1` on Windows.
- **`bench_lgbm.py` (`task-823.log` / `task-824.log`):** Single-threaded `LGBM` (`n_jobs=1`) took `16.866s` (`OMP_NUM_THREADS=None`) and `17.200s` (`OMP_NUM_THREADS=1`), vs `n_jobs=4` (`2.065s` / `4.367s`) and `n_jobs=-1` (`4.564s` / `9.343s`).
- **Root cause of `83.75%` vs `81.56%` CQR coverage variance:** Two interacting bugs: (1) `estimate_pliv_dml_elasticities()` aggregated `sku_panel` with Polars `group_by(["PRODUCT_ID", "WEEK_NO"])` without `.sort(["PRODUCT_ID", "WEEK_NO"])` before `np.polyfit(w_idx, lp, 1)`, causing `SKU-5012` / `SKU-7011` PLIV elasticities and `init_score` to vary randomly across runs; (2) multi-threaded LightGBM (`n_jobs=-1`), CatBoost (`thread_count=-1`), and XGBoost (`n_jobs=-1`) without `force_row_wise=True, deterministic=True, num_threads=1` plus Optuna `timeout_sec=30.0` caused non-associative reductions and variable trial counts. Fixing both yields **100% bit-exact canonical JSON** across consecutive `run_m5_pipeline` runs (`WAPE=0.0806, Bias=-0.0399, Cov=81.58%`).

---

## 2. Module Timing Table (`M1..M9`, `M5_MULTI_HORIZON`)
Measured deterministic single-thread timings from `artifacts/model_manifest.json` (`total_train_seconds = 549.52s`, `53` tournament candidates):

| Module | Train Time (`s`) | Train Time (`ms`) | Inference p50 (`ms`) | Forecast Horizon / Target | Granular Metric | Value |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `M1` | 42.02 | 42,020.0 | — | 1 week rolling cutoff (post-split weeks, blind 4w vault) | `silhouette_score` | 0.4848 |
| `M2` | 28.77 | 28,770.0 | — | 1 day same-day censoring reconstruction (`H=1`, blind vault) | `mnar_recensoring_wape` | 0.1894 |
| `M3` | 18.55 | 18,550.0 | — | 30d blind recursive rollout + `H=7` causal walk-forward | `test_wape_h7` | 0.0903 |
| `M4` | 88.66 | 88,660.0 | — | 60 days after 7-day embargo (`D+7..D+67`) + 30d blind vault | `roc_auc` | 0.8342 |
| `M5` | 283.76 | 283,760.0 | 1.09 | 30d blind recursive rollout + `H=7` causal walk-forward | `wape` (blind) | 0.2524 |
| `M6` | 31.98 | 31,980.0 | — | Static RCT uplift + observational geo-week (`<= cutoff`, blind 4w) | `top30_qini_uplift` | 0.04836 |
| `M7` | 4.37 | 4,370.0 | — | 1 week ahead rolling (`H=1`, geo-lagged controls) + 4w blind vault | `geo_panel_wape` | 0.2479 |
| `M8` | 2.82 | 2,820.0 | 1,079.00 | 30 days Two-Stage SAA+CVaR MILP + 30d Blind Portfolio Validation | `calibrated_shrunk_lift_pct` | 29.87 |
| `M9` | 26.88 | 26,880.0 | — | Blind 30d migration ranking & causal 4-driver attribution | `ndcg_at_3` | 0.7687 |
| `M5_MULTI_HORIZON` | 13.38 | 13,380.0 | 26.96 | Adaptive `7d / 30d / 90d / 180d / 365d` Rolling-Origin | `wape_30d` | 0.1284 |

### M5 Blind 30d Block-Bootstrap 95% CI (`block_size=7, n_boot=400, seed=42`)
| Slice | `n` | WAPE (95% CI) | MAE (95% CI) | Bias (95% CI) | CQR Coverage % (95% CI) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `all_days` | 30 | `0.2419` (`[0.1113, 0.3514]`) | `191985.94` (`[87724.34, 274129.89]`) | `-0.2378` (`[-0.3514, -0.0991]`) | `36.67%` (`[13.33%, 63.33%]`) |
| `non_stockout_days` | 30 | `0.2419` (`[0.1163, 0.3451]`) | `191985.94` (`[93833.08, 271625.42]`) | `-0.2378` (`[-0.3446, -0.1052]`) | `36.67%` (`[13.33%, 60.00%]`) |

---

## 3. Exact Target Contract Across 24 Core API Routes (`apps/api/routers/v1.py`)

| # | Method & Path | Handler | Primary Target / Output Contract | Unit / Scale | Granularity & Anti-Leakage Guard |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `GET /api/v1/health` | `get_health` | `status`, `service`, `version`, `active_dataset` | Boolean / String | Liveness + active dataset metadata |
| 2 | `GET /api/v1/manifest` | `get_manifest` | `rubric_scores`, `models`, `anti_leakage_audit`, `provenance_hashes` | Score `0–100`, SHA-256 | Verified `model_manifest.json` snapshot |
| 3 | `GET /api/v1/data/filter-summary` | `get_data_filter_summary` | `filtered_row_count`, `active_dataset_name`, date/region/SKU bounds | Row count / Dates | Server-side Polars filter on `fact_fmcg_panel.parquet` |
| 4 | `GET /api/v1/ingestion/health` | `get_active_data_health` | `DataHealthReport` (`row_count`, `history_depth_months`, `issues`) | Counts / Months | Active dataset schema & health |
| 5 | `POST /api/v1/ingestion/upload` | `upload_customer_dataset` | `DataHealthReport` (`status=202`, `quarantined_rows`) | Counts | P11 magic-byte/MIME/formula-sanitized ingestion |
| 6 | `GET /api/v1/briefing/cinematic` | `get_cinematic_briefing` | Executive KPIs (`real_vs_nominal_growth`, `cash_at_risk`, `alerts`) | Toman / `%` | Filtered `DataTransparencyMeta` |
| 7 | `GET /api/v1/network/segments` | `get_network_segments` | M1 `clusters`, `migration_matrix`, `silhouette_score`, `ari` | Share `%` / Score | Rolling week cutoff (`<= t_cutoff`) |
| 8 | `GET /api/v1/demand/censored` | `get_demand_censored` | M2 `true_unconstrained_demand`, `lost_sales_units`, `rejected_orders` | Units / Toman | `H=1` causal peer recensoring |
| 9 | `GET /api/v1/demand/inflationary` | `get_demand_inflationary` | M3 `storable_sales`, `fad_vs_sustainable_flag`, `pantry_loading_index` | Units / `%` | `H=7` causal + placebo guard |
| 10 | `GET /api/v1/network/silent-churn` | `get_silent_churn` | M4 `churn_probability`, `top_k_shap_drivers`, `roc_auc` | Prob `[0,1]` | `D+7..D+67` after 7d embargo |
| 11 | `GET /api/v1/forecast/skus` | `get_forecast_skus` | M5 `sku_profiles` (excluding `forecast_30d`), `wape`, `cqr_coverage` | Units / `%` | Blind 30d vault isolated |
| 12 | `GET /api/v1/forecast/horizons` | `get_forecast_horizons` | `horizons` (`7d..365d` lock status), `macro_scenarios`, `backtest_summary` | Days / WAPE | Strict depth gates (`7d>=90d..365d>=36m`) |
| 13 | `POST /api/v1/forecast/adaptive` | `post_forecast_adaptive` | `p10`, `p50`, `p90` trajectory, `cpi_scenario`, `cannibalization_delta` | Units / Toman | `HTTP 422` depth lock; `<500ms` SLA |
| 14 | `POST /api/v1/forecast/what-if` | `post_forecast_what_if` | Counterfactual `p10/p50/p90` under price/promo/FX shocks | Units / Toman | PLIV elasticity + CQR/BC-ACI bands |
| 15 | `GET /api/v1/campaigns/attribution` | `get_campaigns_attribution` | M6 `net_category_margin_lift_toman`, `cannibalization_loss`, M7 `adstock` | Toman / `%` | Cross-elasticity `<= t_cutoff` |
| 16 | `GET /api/v1/optimize/default` | `get_optimize_default` | M8 `default_solution` (`allocations`, `cash_floor`, `bundle_uplift`) | Toman / Units | HiGHS MILP optimal solution |
| 17 | `POST /api/v1/optimize/run` | `post_optimize_run` | M8 `allocations`, `cannibalization_breakdown`, `fair_pricing_status` | Toman / `%` | Two-stage SAA+CVaR MILP (`<15s` SLA) |
| 18 | `GET /api/v1/topology/graph` | `get_topology_graph` | M9 `nodes`, `transference_edges` (`flow_type`, `why_attribution` `sum=100%`) | Units / `%` | Sparse Top-K causal transference |
| 19 | `POST /api/v1/whisper/chat` | `post_whisper_chat` | `answer_fa`, `tool_trace`, `verified_numbers` (`Zero-LLM-Math`) | Text + JSON | 9 allowlisted read-only tools |
| 20 | `GET /api/v1/experiments` | `get_ab_experiments` | Regional A/B pilot definitions, matched pairs, `p_value`, `uplift` | `%` / p-value | Geo-matched causal control |
| 21 | `GET /api/v1/decisions` | `get_decisions` | Decision Context Graph logs + 30d/60d realized ROI outcomes | Toman / `%` | `org_id` tenant-isolated |
| 22 | `GET /api/v1/trends/feeds` | `get_external_trend_feeds` | One-way external macro/trend signals (`Zero-ERP-Egress`) | Index / `%` | HMAC-SHA256 + SSRF guard |
| 23 | `POST /api/v1/mlops/retrain` | `post_start_mlops_retrain` | `job_id`, `status=202` (paired with SSE `/retrain/{job_id}/stream`) | Job ID | Single-flight lock (`409`) + atomic snapshot |
| 24 | `POST /api/v1/agents/erp-pipeline` | `post_run_erp_data_agents` | `ErpPipelineRunResponse` (`cleaned_rows`, `shift1_max_abs_diff`) | Counts / Diff | `Zero-LLM-Math` + `.shift(1)` leak gate |
