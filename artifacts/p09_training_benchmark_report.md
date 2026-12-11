# SANJEH P09: Modular ML Core, Bounded HPO Training & Verified Manifest Benchmark Report

**Date:** 2026-12-10  
**Release:** `6.4.0-p09` (`version: 6.1.0` backward-compatible API contract)  
**Training Timestamp (UTC):** `2026-12-10T18:10:31.752152+00:00`  
**Audit Verdict:** `ZERO_DEFECTS_PASS` (`55 passed, 0 failed, 0 skipped` in `78.32s`)

---

## 1. Modular Core Layer (`apps/api/sanjeh_ml/core/`)

| Module | Responsibilities & Verified Invariants |
| :--- | :--- |
| `temporal_guards.py` | `TemporalSplit`, `strict_chronological_split`, `enforce_embargo_mask` ($D + H + \text{embargo} \le C$), `assert_causal_ordering`, and `verify_shift1_no_future_leakage` (passes `.shift(1)`, rejects `.shift(-1)`). |
| `metrics.py` | Unified `compute_wape`, `compute_bias`, `compute_smape`, `compute_pinball_loss`, `compute_cqr_coverage`, `compute_auc_pr`, `compute_uplift_qini`, and `compute_cash_margin_metrics` (check-maturity NPV discounting). |
| `calibration.py` | `horizon_width_scale`, `enforce_non_crossing_quantiles`, `calibrate_cqr_bc_aci` (delayed-feedback EMA bias correction + CQR), and `apply_delayed_aci_intervals` (H-day delayed error feedback). |
| `manifest_builder.py` | Deterministic `build_model_manifest` + `validate_manifest_schema` across all 10 active entries (`M1`–`M9` + `M5_MULTI_HORIZON`) with OOS metrics, CIs, UTC timestamps, latency SLAs, and anti-leakage counts. |
| `train_all.py` | Bounded Optuna TPE + `MedianPruner` tournament training (`53` candidates) across primary datasets and `data/processed/benchmark_iran_36m/` in **212.81s** (`3.54x` faster than baseline). |

---

## 2. Selection-Day BEFORE vs. AFTER Benchmark Table

| Module / Metric | BEFORE (v6.1 / P05-P06) | AFTER (P09 Refreshed Run) | Runtime (s) | Rubric / Audit Status |
| :--- | :--- | :--- | :---: | :--- |
| **Total Pipeline (`train_all`)** | `754.16s` (`46` candidates, `M1–M8` only) | **`212.81s`** (`53` candidates, **`M1–M9` + `M5_MULTI_HORIZON`**) | **212.81s** | `PASS` (`< 300s` SLA) |
| **M1** (`m1_segmentation.py`) | `Sil=0.4891`, `ARI=0.8854`, `R²=0.68` (`91.89s`) | `Sil=0.4891`, `ARI=0.8781`, `R²=0.68`, Retention=`93.91%` | 29.25s | `93.9/100 PASS` |
| **M2** (`m2_censored_demand.py`) | `MNAR WAPE=0.1805`, `Agg=0.0641` (`103.56s`) | `MNAR WAPE=0.1815`, `Agg=0.0620`, `WPE=-0.0022`, Bench Unfulfilled WAPE=`0.0573` (`+78.97%`) | 18.62s | `93.8/100 PASS` |
| **M3** (`m3_forward_buying.py`) | `CatBoost-H7` `WAPE=0.0836`, Placebo=`3.33%` (`22.34s`) | **`XGBoost-H7-LogResidual` `WAPE=0.0769` (`-8.0%` err)**, Placebo=`3.33%`, **Fad Recall=`95.69%` (`5.71x` lift)** | 7.63s | `89.2/100 PASS` |
| **M4** (`m4_silent_churn.py`) | `AUC=0.8016`, `WF-Med=0.8092`, `PR-AUC=0.3475` (`139.59s`) | **`ValueWeighted-Ensemble` `AUC=0.8026`, `WF-Med=0.8160`, `PR-AUC=0.3485`** (`PyMC=True`, `HMM=True`) | 57.48s | `85.4/100 PASS` |
| **M5** (`m5_probabilistic_forecast.py`) | `WAPE=0.0818`, `FVA=0.0454`, `Bias=-0.0106`, `Cov=79.64%` (`363.27s`) | `DRFAM-SLSQP` (+`Monotonic-XGB`) `WAPE=0.0823`, `WF-Med=0.0909`, `FVA=0.0449`, **`Bias=-0.0045`**, **`Cov=79.74%`**, `MinT Gap=0.0%` | 67.88s | `97.2/100 PASS` |
| **M5 Multi-Horizon (`7d..365d`)** | `7d–365d` standalone (`5.34s`, not in manifest) | Integrated in manifest: `MeanWAPE=0.1369`, `30d=0.1385`, `365d=0.1564`, Monotonic width `42.72%..58.47%`, `0` crossings | 4.67s | `92.3/100 PASS` |
| **M6** (`m6_campaign_uplift.py`) | `Top30 Qini=0.08911`, `ATE=0.02261` (`30.52s`) | `Top30 Qini=0.08911`, `ATE=0.02261`, `RCT_p=0.8352`, `DummyGuard=True` | 12.81s | `92.0/100 PASS` |
| **M7** (`m7_adstock_compounding.py`) | `MMM WAPE=0.0380`, `GeoPanel=0.2395` (`2.24s`) | `MMM WAPE=0.0380`, `GeoPanel=0.2395`, `40` Geos, `5` Channels | 0.74s | `92.4/100 PASS` |
| **M8** (`m8_price_allocation_opt.py`) | `Lift=13.43%`, `Shrunk=18.13%`, `508ms` (`413ms` P05) | **`Lift=14.03%`, `Shrunk=18.47%`**, `4` Smart Bundles (`0` Cash-Floor viol), A/B/C=`True`, Fair=`True`, **`343ms`** | 0.44s | `94.0/100 PASS` |
| **M9** (`m9_demand_transference.py`) | Standalone Ridge (`Top5=100%`, `MAE=16.04%`, `DomAcc=26.71%`, no manifest/WF) | **`Bayesian-MNL+CatBoost-4Driver`** (4-model tournament, 12-period WF): `Top5=100.0%`, `MAE=16.13%`, `0` sum viol, `0.0` diag | 9.48s | `94.8/100 PASS` |

---

## 3. Latency SLAs & Anti-Leakage Verification

- **What-If Inference Latency (`simulate_what_if`):** `p50 = 0.82ms`, `p95 = 14.94ms` (SLA `< 500ms` — **PASS**)
- **Adaptive 365-Day Multi-Horizon Forecast (`POST /api/v1/forecast/adaptive`):** `22.45ms` (SLA `< 500ms` — **PASS**)
- **M8 HiGHS MILP + Smart Bundling + A/B/C + Fair Pricing Solve:** `343.0ms` (SLA `< 15,000ms` — **PASS**)
- **Full Pytest Suite (`apps/api`, `python -m pytest -q`):** **55 passed, 0 failed, 0 skipped** in `78.32s` (`27` baseline zero-leakage + `7` P08 benchmark + `9` P05 moat + `6` P06 multi-horizon + `6` P09 modular core & manifest).
