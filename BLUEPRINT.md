# SANJEH (سَنجه) v6.0 — Architecture Blueprint

## 1. Generalizable Temporal, Calendar & Signal-Processing Core (`apps/api/sanjeh_ml/`)
- **Adaptive Walk-Forward Engine (`automl_selector.py`):** `walk_forward_cutoffs()` scales evaluation density dynamically with dataset span (`15–45` short, `30–60` medium, `50–120` multi-year, `12–26` weekly), decouples periodic admissible retraining (`D + H + embargo <= C`), computes overlap-adjusted `n_eff`, and executes paired significance tests via `summarize_walk_forward()`.
- **Exact Astronomical Calendar (`features/calendar_engine.py`):** Fixes `B1` (Jalali/Hijri 0-day astronomical conversion via `jdatetime` + `hijridate`), `B6` (safe clamping for Safar 30 / Esfand 30), Nowruz / Ramadan 3-phase / Eid Fitr / Yalda / Muharram, plus holiday blocks and bridges.
- **Fourier, Amplitude Modulation & Causal Baselines (`features/signal_features.py`):** Fixes `B2` (`DeterministicCategoryEncoder`), `B3` (`hist_days` & `has_last_year` coverage flags), `B4` (`SeasonDowBaseline` hierarchically shrunk, defaulting unobserved indices to `1.0`), multi-order Fourier harmonics (`k=1..4`) + `Jalali × DOW` envelope cross-terms, horizon-safe `lag_sw1..4`, Winsorized priors, and 2nd-order acceleration.
- **Online Multilevel Causal HMM (`models/causal_hmm.py`):** 3-state diagonal `CausalGaussianHMM` fit strictly on `t <= cutoff` with canonical mean ordering and strictly online log-space forward filtering (never Viterbi/smoothing) producing lagged `.shift(1)` macro + group state probabilities and entropy.

## 2. Adaptive Walk-Forward M1–M8 Stack (`apps/api/sanjeh_ml/models/`)
- **M1 (`m1_segmentation.py`):** Rate-normalized `orders_per_30d`/`real_revenue_per_30d` (B3 fix), zero test HDBSCAN refitting, `align_clusters_hungarian` (B5 fix), `K=5` clustering with CausalHMM shares & weekly walk-forward ARI stability (`Sil=0.4501`, `ARI=0.8547`, `R²=0.6674`).
- **M2 (`m2_censored_demand.py`):** Shrunk category/weekend hourly curves, strict pre-0.40 warmup, log-residual quantile/Huber/CatBoost/MLP `Stacked-MNAR-Ensemble`, floor-aware bisection recentering `d_hat >= y_obs` (`MNAR WAPE=0.1574`, `n_cutoffs=15`, `paired_z=7.34`).
- **M3 (`m3_forward_buying.py`):** Astronomical calendar + strict forward-filled Iran macro spread/FX shock lags + `Ridge-PerishableLeadLag` (`Test WAPE=0.0368`, `Placebo=1.71%`, `n_cutoffs=40`, `paired_z=9.80`).
- **M4 (`m4_silent_churn.py`):** Zero-leakage admissible slicing (`D+67 <= cutoff`), vectorized batched CausalHMM (`0.05s`) + `PyMC-Marketing` MAP (`jitter=False`), Weibull/Poisson hazard, Optuna 3-seed LightGBM (`ROC-AUC=0.7802`, `WF-Median=0.7930`, `PR-AUC=0.2962`, `n_cutoffs=11`, `paired_z=7.045`).
- **M5 (`m5_probabilistic_forecast.py`):** Fourier modulation + `SeasonDowBaseline` + CausalHMM + PLIV/DML `init_score` + `DRFAM-SLSQP-Ensemble` + CQR/ACI + MinT-Shrink & PERMBU (`WAPE=0.0663`, `FVA=+6.09%`, `CQR Cov=80.18%`, `n_cutoffs=81`).
- **M6 (`m6_campaign_uplift.py`):** Known-propensity Criteo RCT (`0.8352`) + Nie & Wager R-loss Dummy guard + cross-fitted `DRLearner` (`Top30 Qini=0.08911`).
- **M7 (`m7_adstock_compounding.py`):** Weekly walk-forward (`n_cutoffs=28`), `DeterministicCategoryEncoder`, causal EWMA + national CausalHMM + Dual Adstock/Pantry kernel (`MMM WAPE=0.0383`).
- **M8 (`m8_price_allocation_opt.py`):** Cluster-level SAA + Rockafellar-Uryasev CVaR MILP via `HiGHS` + Optimizer's Curse guard (`Lift=19.5%`, `Shrunk=17.52%`, `333 ms`, `0` violations).

## 3. Apple Liquid Glass Zero-Scroll Desktop, Dash & iOS 26 Mobile (`apps/web`, `apps/api/analytics_studio`)
- **Frosted Pearl Light & Obsidian Dark (`globals.css`):** Brand aurora mesh (`sanjeh-logo.jpg`), `backdrop-filter: blur(24px) saturate(185%)`, inner `1px` specular highlights, commercial Persian UX naming, strict logical RTL (`dir="rtl" lang="fa"`, zero `ml-`/`mr-`/`pl-`/`pr-`/`text-left`/`text-right`).
- **11 Zero-Scroll Desktop Routes:** `100dvh` Bento layouts verified across both `1440×900` and `1366×768` (`scrollHeight <= innerHeight + 8`), anchored by standalone `/whisper` glowing orb voice stage and `/dash/` Liquid Glass Plotly Dash studio.
- **6 Distinct iOS 26 Mobile Routes (`/app/*`):** Max-width `430px` shell with floating 5-tab capsule dock (`>= 44px` tap targets), swipeable KPI story cards, 1-hop touch topology, field churn visit queue, thumb-zone price simulator, and mobile glowing voice orb.
