# SANJEH Verified Mathematical Extraction Draft (`P06 -> P07 Handoff`)

> **Purpose:** Complete, code-verified mathematical reference for Prompt `P07` to generate **11 standalone LaTeX/Markdown specification files** under `D:\sanjeh\MVP\docs\math\` with zero discrepancy against the implemented Python codebase. Every equation, constant, constraint, symbol, and function path below was directly verified from source files.

---

## File 01 (`01_m1_segmentation_and_migration.md`) — M1 Behavioral Segmentation & Monthly Migration

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m1_segmentation.py`: `prepare_features`, `fit_m1_preprocessing`, `align_clusters_hungarian`, `_compute_dbcv_proxy`, `compute_monthly_migration_from_assignments`, `compute_monthly_cluster_migration_matrix`, `run_m1_pipeline`
  - `apps/api/sanjeh_ml/models/causal_hmm.py`: `CausalGaussianHMM`

### Symbols
- $i \in \{1,\dots,N\}$: household/outlet entity (`household_key`), filtered to `order_freq >= 4`, top $N \le 600$ by `real_revenue_per_30d`.
- $w$: week index (`WEEK_NO`), split at $w_{\text{split}} = \lfloor 0.72 w_{\max} \rfloor$.
- $\text{CPI}_w = \bar{p}_w / \bar{p}_{w_0}$: weekly unit-price deflator, $\bar{p}_w = \sum_t \text{SALES\_VALUE}_{t} / (\sum_t \text{QUANTITY}_{t} + 10^{-6})$.
- $T_i^{\text{hist}} = \max(30, d_{\max} - d_{i,\min} + 1)$: observation history in days.
- $\mathbf{x}_i \in \mathbb{R}^8$: behavioral vector `[orders_per_30d, basket_depth, real_revenue_per_30d, promo_dependency, hoarding_index, category_entropy, interpurchase_cv, local_elasticity]`.
- $\mathbf{z}_i \in \mathbb{R}^2$: 2D manifold embedding (PCA, UMAP Euclidean, or UMAP Cosine `n_neighbors=25, min_dist=0.0`).
- $K = 5$: canonical clusters ordered descending by train mean `real_revenue_per_30d`.

### Core Equations
1. **CPI-Deflated Rate-Normalized Features (B3 Fix):**
   $$r_{i,30} = \frac{30}{T_i^{\text{hist}}} \sum_{b \in B_i} \frac{\text{Sales}_{i,b}}{\text{CPI}_{w(b)}}, \quad f_{i,30} = \frac{30 |B_i|}{T_i^{\text{hist}}}$$
   $$H_i^{\text{hoard}} = \frac{\max_b Q_{i,b}}{\bar{Q}_i + 10^{-6}}, \quad E_i^{\text{cat}} = -\sum_c p_{i,c} \ln(p_{i,c} + 10^{-9})$$
   $$\hat{\varepsilon}_i = \operatorname{clip}\!\left(\frac{\operatorname{Cov}(\ln(1 + Q_{i,b}), \ln \max(0.05, p_{i,b}))}{\operatorname{Var}(\ln \max(0.05, p_{i,b})) + 0.08},\; -2.8,\; -0.25\right)$$

2. **Preprocessing & Manifold Transform (fit strictly $\le w_{\text{split}}$):**
   $$\tilde{\mathbf{x}}_i = \frac{\psi_{\text{YJ}}(\mathbf{x}_i) - \boldsymbol{\mu}_{\text{tr}}}{\boldsymbol{\sigma}_{\text{tr}}}, \quad \mathbf{z}_i = \mathcal{M}_{\text{train}}(\tilde{\mathbf{x}}_i) \in \mathbb{R}^2$$
   where $\psi_{\text{YJ}}$ is Yeo-Johnson `PowerTransformer`.

3. **Hungarian Centroid Alignment (B5 Fix):**
   $$\pi^* = \arg\min_{\pi \in S_K} \sum_{c=0}^{K-1} \left\| \boldsymbol{\mu}_{c}^{(t)} - \boldsymbol{\mu}_{\pi(c)}^{\text{ref}} \right\|_2$$
   solved via `scipy.optimize.linear_sum_assignment`.

4. **Soft Membership Probabilities (KMeans / HDBSCAN):**
   $$p_{i,c}^{\text{KM}} = \frac{(d_{i,c} + 10^{-4})^{-1}}{\sum_{k=0}^{K-1} (d_{i,k} + 10^{-4})^{-1}}, \quad p_{i,c}^{\text{HDB}} = \frac{\exp(-d_{i,c})}{\sum_{k=0}^{K-1} \exp(-d_{i,k})}$$
   where $d_{i,c} = \|\mathbf{z}_i - \boldsymbol{\mu}_c\|_2$.

5. **Strictly Causal Monthly ($4$-week) Cluster Migration Matrix:**
   $$M_{a,b}^{(t)} = \sum_{i \in \mathcal{I}_{t-1} \cap \mathcal{I}_t} \mathbb{I}(c_i^{(t-1)} = a \land c_i^{(t)} = b), \quad P_{a,b}^{(t)} = \frac{M_{a,b}^{(t)}}{\max\!\left(1, \sum_{k=0}^{K-1} M_{a,k}^{(t)}\right)}$$
   - **Invariants:** $\sum_{b=0}^{K-1} P_{a,b}^{(t)} = 1$ when row sum $> 0$; Retention rate $= \operatorname{tr}(M)/\sum M$; Upgrades $= \sum_{a>b} M_{a,b}$; Downgrades $= \sum_{a<b} M_{a,b}$. All preprocessing, anchor products, and `prepare_features(..., max_week=wk_c)` strictly filter `WEEK_NO <= wk_c`.

---

## File 02 (`02_m2_censored_demand.md`) — M2 Censored Demand & Unfulfilled Order Signals

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m2_censored_demand.py`: `_learn_shrunk_hourly_curves`, `_attach_hourly_and_peer_features`, `_bisection_floor_recenter`, `build_m2_causal_frame`, `run_m2_pipeline`, `ingest_unfulfilled_demand_signals`, `reconstruct_demand_with_unfulfilled_signals`

### Symbols
- $y_{s,p,t}^{\text{obs}}$: observed censored sales (`observed_qty`).
- $I_{s,p,t}^{\text{SO}} \in \{0,1\}$: stockout indicator (`stock_hour6_22_cnt > 0` or 2-day zero streak fallback).
- $h \in \{0,\dots,23\}$: hour of day; $h^*_{s,p,t}$: first stockout hour.
- $w_{c,w,h}$: shrunk hourly demand share for category $c$ and weekend flag $w \in \{0,1\}$.
- $u_{s,p,t} = q^{\text{rej\_vis}}_{s,p,t} + q^{\text{aband}}_{s,p,t} + q^{\text{rej\_cred}}_{s,p,t}$: total unfulfilled demand signal.

### Core Equations
1. **Hierarchically Shrunk Hourly Demand Share Curve (fit strictly on uncensored rows $\le t_{\text{cut}}$):**
   $$\mathbf{w}_{c,w} = \frac{n_{c,w} \bar{\mathbf{h}}_{c,w} + 25\,\mathbf{w}_{\text{glob}}}{n_{c,w} + 25}, \quad \sum_{h=0}^{23} w_{c,w,h} = 1$$
   In-stock share & hourly profile extrapolation:
   $$s_{s,p,t}^{\text{in}} = \operatorname{clip}\!\left(\sum_{h=0}^{23} w_{c,w,h}\,\mathbb{I}(\text{in-stock}_h),\; 0.15,\; 1.0\right), \quad \hat{d}_{s,p,t}^{\text{prof}} = \frac{\text{pre\_stockout\_sales}_{s,p,t}}{s_{s,p,t}^{\text{in}}}$$

2. **Log-Residual Target & Same-Store Uncensored Traffic Anchor:**
   $$z_{s,p,t} = \ln(1 + y_{s,p,t}) - \ln(1 + b_{s,p,t}^{\text{season}}), \quad \omega_{s,p,t} = \sqrt{1 + y_{s,p,t}}$$
   $$\tau_{s,t}^{\text{traffic}} = \operatorname{clip}\!\left(\frac{\sum_{p' \neq p} \mathbb{I}(\neg I_{s,p',t}^{\text{SO}}) \frac{y_{s,p',t}^{\text{obs}}}{\bar{y}_{s,p',t}^{(28)} + 0.05}}{\max\!\left(1,\, \sum_{p' \neq p} \mathbb{I}(\neg I_{s,p',t}^{\text{SO}})\right)},\; 0.2,\; 4.0\right)$$
   $$\hat{a}_{s,p,t}^{\text{hybrid}} = s_{s,p,t}^{\text{in}} \hat{d}_{s,p,t}^{\text{prof}} + (1 - s_{s,p,t}^{\text{in}})\tau_{s,t}^{\text{traffic}} b_{s,p,t}^{\text{season}}$$

3. **Censored Asymmetric Pinball Loss (Custom LGBM Objective):**
   $$g_i = \begin{cases} 0, & I_i^{\text{SO}} = 1 \land (\hat{z}_i - z_i) > 0 \\ \tanh(3(\hat{z}_i - z_i)), & \text{otherwise} \end{cases}, \quad h_i = \begin{cases} 0.05, & I_i^{\text{SO}} = 1 \land (\hat{z}_i - z_i) > 0 \\ \max(0.05, 1 - \tanh^2(3(\hat{z}_i - z_i))), & \text{otherwise} \end{cases}$$

4. **28-Step Floor-Aware Bisection Recentering:**
   Find $\gamma^* \in [0.78, 1.25]$ solving $\sum_{i \in \mathcal{M}_{\text{val}}} \max(y_i^{\text{obs}},\, \gamma \hat{p}_i) = \sum_{i \in \mathcal{M}_{\text{val}}} y_i^{\text{true}}$, ensuring physical floor $\hat{d}_i = \max(y_i^{\text{obs}}, \gamma^* \hat{p}_i) \ge y_i^{\text{obs}}$.

5. **Unfulfilled Demand Signal Ingestion & Capture Ratio:**
   $$d_{i}^{\text{floor}} = y_i^{\text{obs}} + u_i, \quad \hat{\kappa}_{\text{cap}} = \operatorname{clip}\!\left(\frac{\sum_{i \in \mathcal{S}_{\text{tr}}} \max(0, y_i^{\text{true}} - y_i^{\text{obs}})}{\max(\sum_{i \in \mathcal{S}_{\text{tr}}} u_i, 10^{-6})},\; 1.0,\; 2.0\right)$$
   $$\hat{d}_i^{\text{rec}} = \max\!\left(d_i^{\text{floor}},\, \hat{f}_{\text{sig}}(\mathbf{x}_i^{\text{sig}})\right), \quad \text{floor violations} = 0$$
   - **Anti-leakage:** `lag1_*`, `roll7_*`, `roll28_*` use `.shift(1).over(g_cols)`, and $\hat{\kappa}_{\text{cap}}$ fits strictly on `cal_date <= cutoff_date`.

---

## File 03 (`03_m3_inflationary_forward_buying_and_fad.md`) — M3 Forward Buying & Fad vs. Trend Separator

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m3_forward_buying.py`: `_build_m3_raw_panel`, `build_m3_causal_features`, `run_m3_pipeline`, `separate_fad_vs_sustained_trend`, `summarize_fad_vs_trend`

### Symbols
- $y_t^{\text{stor}}$: daily sum of storable categories (`GROCERY I`, `CLEANING`, `BEVERAGES`, `PERSONAL CARE`, `HOME CARE`).
- $y_t^{\text{per}}$: daily sum of perishable control categories (`PRODUCE`, `BREAD/BAKERY`, `DAIRY`, `DELI`, `POULTRY`, `SEAFOOD`, `EGGS`).
- $F_t$: free-market FX rate (`fx_free`); $r_t^{\text{FX}} = (F_{t-1} - F_{t-2}) / (F_{t-2} + 10^{-6})$.
- $h = 7$: direct forecast horizon.

### Core Equations
1. **Strictly Causal FX Shock, Pre-Hike & Post-Hike Windows (No `np.roll`):**
   $$S_t^{\text{FX}} = \mathbb{I}(r_t^{\text{FX}} > 0.015 \lor \text{fx\_vel}_{7d,t} > 0.032)$$
   $$\text{pre\_hike}_t = \max_{k \in [0,3]} S_{t-k}^{\text{FX}}, \quad \text{post\_hike}_t = \max_{k \in [4,10]} S_{t-k}^{\text{FX}}$$
   All direct $H=7$ forecast features shift strictly by $h=7$ (`pre_hike_h`, `post_hike_h`, `p_ctrl_lag_h`, `hmm_low_h`, `fx_spread_h`, `cpi_idx_h`).

2. **Ex-Post Counterfactual Decomposition & Forward-Buy Conservation:**
   $$\hat{y}_t^{\text{org}} = \max\!\left(0,\, \mathbf{w}_{\text{calm}}^\top \tilde{\mathbf{x}}_t^{\text{cf}}\right), \quad r_t = y_t^{\text{stor}} - \hat{y}_t^{\text{org}}$$
   $$\text{fwd}_t = \begin{cases} \max(0, r_t), & \text{pre\_hike}_t > 0 \lor r_t > 0.06\,\hat{y}_t^{\text{org}} \\ \max(0, 0.25\,r_t), & \text{otherwise} \end{cases}$$
   $$\text{dip}_t = \begin{cases} |\min(0, r_t)|, & \text{post\_hike}_t > 0 \lor r_t < -0.05\,\hat{y}_t^{\text{org}} \\ |\min(0, 0.25\,r_t)|, & \text{otherwise} \end{cases}$$
   If $\sum_t \text{dip}_t > 1.05 \sum_t \text{fwd}_t$, rescale $\text{dip}_t \leftarrow \text{dip}_t \cdot \frac{0.85 \sum \text{fwd}}{\sum \text{dip}}$. Calm-period placebo gate: $|\text{mean}((y_t - \hat{y}_t^{\text{org}})/\hat{y}_t^{\text{org}})| \le 3.5\%$.

3. **Causal 6–8 Week Fad vs. Sustained Trend Separator (`separate_fad_vs_sustained_trend`):**
   Maintains a rolling organic baseline buffer $\mathcal{B}_t$ (past non-elevated observations within 120 calendar days, keeping $\ge 10$ anchors) with mean $\mu_t^{\text{org}}$ and floor-bounded std $\sigma_t^{\text{org}} = \max(\operatorname{std}(\mathcal{B}_t), 0.14\,\mu_t^{\text{org}}, 10^{-6})$.
   Let $\bar{y}_t^{(3)}, \bar{y}_t^{(6)}$ be causal 3-day and 6-day rolling means. Surge condition:
   $$\text{elevated}_t \iff |\mathcal{B}_t| \ge 3 \land \left[\left(\frac{\bar{y}_t^{(3)}}{\mu_t^{\text{org}}} \ge 1.32 \land \frac{\bar{y}_t^{(3)}-\mu_t^{\text{org}}}{\sigma_t^{\text{org}}} \ge 1.15\right) \lor \left(\frac{y_t}{\mu_t^{\text{org}}} \ge 1.48 \land \frac{y_t-\mu_t^{\text{org}}}{\sigma_t^{\text{org}}} \ge 1.40\right) \lor \left(\frac{\bar{y}_t^{(6)}}{\mu_t^{\text{org}}} \ge 1.28 \land \frac{\bar{y}_t^{(3)}-\mu_t^{\text{org}}}{\sigma_t^{\text{org}}} \ge 1.00\right)\right]$$
   Regime classification with streak duration $L_t$ (tolerating $\le 14$d gaps) and `fad_max_days = 56`, `sustained_min_days = 70`:
   $$\text{Regime}_t = \begin{cases} \text{INFLATION\_FORWARD\_BUY}, & \text{fx\_shock}_t \land (y_t/\mu_t^{\text{org}} \ge 1.15) \land L_t \le 28 \\ \text{SUSTAINED\_TREND}, & \text{elevated}_t \land (L_t > 56 \lor L_t \ge 70) \\ \text{SHORT\_FAD\_6\_8W}, & \text{elevated}_t \land L_t \le 56 \\ \text{ORGANIC\_BASELINE}, & \text{otherwise} \end{cases}$$

---

## File 04 (`04_m4_silent_churn_and_causal_hmm.md`) — M4 Silent Churn, Causal HMM & Survival AFT

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/causal_hmm.py`: `CausalGaussianHMM`, `attach_multilevel_causal_hmm`
  - `apps/api/sanjeh_ml/models/m4_silent_churn.py`: `_compute_causal_weekly_seasonal_index`, `_build_slice_features`, `_attach_vectorized_causal_hmm`, `_fit_pymc_marketing_clv`, `run_m4_pipeline`

### Core Equations
1. **Strictly Causal 3-State Log-Space Forward Filter (`CausalGaussianHMM`, NO Viterbi):**
   States sorted canonically $\mu_0 < \mu_1 < \mu_2$ (`0=Low/Dormant`, `1=Normal`, `2=High/Active`), $\sigma_k^2 \ge \text{cov\_floor} = 0.05$.
   $$\log \alpha_t(k) = \log p(x_t \mid \mu_k, \sigma_k^2) + \operatorname{logsumexp}_{i=0}^2\!\left(\log \alpha_{t-1}(i) + \log A_{i,k}\right) - \log Z_t$$
   $$\mathbb{E}[z_t \mid x_{1:t}] = \sum_{k=0}^2 \alpha_t(k)\mu_k, \quad \mathcal{H}_t = -\sum_{k=0}^2 \alpha_t(k)\ln(\alpha_t(k)+10^{-9}), \quad D_{\text{KL}}(\alpha_t \| \text{prior}_t) = \sum_{k=0}^2 \alpha_t(k)\ln\frac{\alpha_t(k)+10^{-9}}{\text{prior}_t(k)+10^{-9}}$$
   Activity observation for customer basket sequences: $x_{i,m} = \frac{\ln(b_{i,m}^{\text{seas}}+1) - \ln(\Delta d_{i,m}+1) - \mu_z}{\sigma_z}$. Panel attachments use `.shift(lag_steps)` (`lag_steps >= 1`).

2. **Embargoed Forward Silent Churn Label ($e=7$d embargo, $H=60$d horizon):**
   Admissible training slices strictly enforce $c + 67 \le c_{\text{val}}$.
   $$y_{i,c}^{\text{churn}} = \mathbb{I}\!\left(N_{i,(c+7,c+67]} = 0 \;\lor\; \left[S_{i,(c+7,c+67]}^{\text{seas}} < 0.20 \cdot \frac{60}{90} S_{i,90d} \land D_{i,(c+7,c+67]} < 0.35 D_{i,90d}\right]\right)$$

3. **Weibull & Poisson Overdue Hazards + XGBoost Survival AFT + PyMC Pareto/NBD:**
   $$k_i = \operatorname{clip}\!\left(\frac{1.10}{\text{CV}_{\text{gap},i} + 0.35},\, 0.65,\, 2.5\right), \quad h_i^{\text{Weib}} = \frac{k_i}{\lambda_i}\left(\frac{r_i + 1}{\lambda_i}\right)^{k_i - 1}, \quad p_i^{\text{zero},60} = \exp\!\left(-60\,\frac{\text{orders}_{90d,i}+0.5}{90}\right)$$
   XGBoost `survival:aft` bounds: `[lower, upper] = [max(1, r+1), max(2, r+43)]` if $y=1$, else `[max(r+1, p_{90}+22), +\infty)` (out-of-fold across training slices), risk $= (1 + \hat{T}_{\text{AFT}}/45)^{-1}$.
   `PyMC-Marketing` MAP fit for `ParetoNBDModel` ($p_{\text{alive}}$) + `GammaGammaModel` ($\text{CLV} = p_{\text{alive}} \cdot \mathbb{E}[N_{30}] \cdot \mathbb{E}[\text{spend}]$).

4. **Rank-Averaged Meta-Stacker + Monotone Val Platt Calibration:**
   $$s_i^{\text{rank}} = \sum_{m \in \mathcal{M}} w_m \frac{\operatorname{rank}(\hat{p}_{i,m}) + 0.5}{N}, \quad \hat{p}_i^{\text{cal}} = \sigma\!\left(\beta_0 + \beta_1 \operatorname{logit}(s_i^{\text{rank}})\right), \quad \beta_1 > 0$$
   Sample decay weights: $\omega_i = \exp(-0.0020 \cdot \max(0, c_{\text{eval}} - c_i))$. Explanations via `shap.TreeExplainer` mapped to Persian labels.

---

## File 05 (`05_m5_base_forecast_pliv_mint_permbu.md`) — M5 Base Probabilistic Forecast, PLIV-DML & MinT/PERMBU

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py`: `estimate_pliv_dml_elasticities`, `compute_pliv_init_score`, `predict_with_init_score`, `_mint_shrink_reconcile`, `_permbu_reconcile`, `run_m5_pipeline`
  - `apps/api/sanjeh_ml/features/signal_features.py`: `SeasonDowBaseline`, `add_fourier_and_modulation_features`, `add_horizon_safe_signal_features`, `DeterministicCategoryEncoder`
  - `apps/api/sanjeh_ml/features/calendar_engine.py`: `compute_calendar_features_for_date`, `attach_calendar_features`

### Core Equations
1. **PLIV-DML Price Elasticity with Hierarchical Bayesian Negative Shrinkage (train weeks $\le 0.72 w_{\max}$):**
   Using linear-detrended log-price $\tilde{p}$, log-qty $\tilde{q}$, and market-average log-price IV $\tilde{z}$:
   $$\hat{\varepsilon}_{\text{IV}} = \frac{\operatorname{Cov}(\tilde{q}, \tilde{z})}{\operatorname{Cov}(\tilde{p}, \tilde{z})}, \quad \hat{\varepsilon}_{\text{shrunk}} = \operatorname{clip}\!\left(\frac{n_{\text{obs}}\operatorname{clip}(\hat{\varepsilon}_{\text{IV}}, -3.2, -0.25) + 8.0 \cdot (-1.25)}{n_{\text{obs}} + 8.0},\; -2.5,\; -0.35\right)$$
   Causal price-response offset (`init_score` shared across train & serve):
   $$\text{init\_score}(r_p, \varepsilon) = \min(-0.05, \varepsilon) \cdot \ln\max(0.25, r_p), \quad \hat{y} = \max\!\left(0,\, \exp(\hat{m}(\mathbf{x}) + \text{init\_score}) - 1\right)$$

2. **Hierarchically Shrunk `SeasonDowBaseline` (B4 Fix, default = $1.0$, never $0.0$):**
   $$\tilde{\rho}_{s,d}^{(1)} = \operatorname{clip}\!\left(\frac{\sum \rho_{i} + 14.0 \cdot 1.0}{n_{s,d} + 14.0},\; 0.35,\; 2.8\right), \quad \tilde{\rho}_{e,s,d}^{(2)} = \operatorname{clip}\!\left(\frac{\sum \rho_{i} + 14.0\,\tilde{\rho}_{s,d}^{(1)}}{n_{e,s,d} + 14.0},\; 0.35,\; 2.8\right)$$
   $$b_{e,t} = \text{level}_{e,t}^{\text{causal}} \cdot \tilde{\rho}_{e,s(t),\text{dow}(t)}^{(2)}$$

3. **Log-Residual Target & 4-Stage Post-Processing:**
   $$z_t = \ln(1 + y_t) - \ln(1 + b_{e,t}) - \text{init\_score}_t, \quad \omega_t^{(z)} = \frac{e^{-0.0020 \Delta t}}{1 + \sigma_{\text{M2}}^2}\sqrt{1 + y_t}$$
   Stage 1 (Shrunk Empirical-Bayes Recenter on `cal_df`): $\gamma_{\text{rec}} = \operatorname{clip}(1 + 0.30(\frac{\sum y_{\text{cal}}}{\sum \hat{p}_{50,\text{cal}}} - 1), 0.985, 1.015)$.  
   Stage 2 (Non-Crossing Sort): $(\hat{q}_{10}, \hat{p}_{50}, \hat{q}_{90}) \leftarrow \operatorname{sort}([\hat{q}_{10}, \hat{p}_{50}, \hat{q}_{90}])$.  
   Stage 3 (CQR + H=7 Delayed ACI): $s_i = \max((\hat{q}_{10,i}-y_i)/\delta_i, (y_i-\hat{q}_{90,i})/\delta_i)$ with $\delta_i = \max(10, \hat{q}_{90,i}-\hat{q}_{10,i})$; $\alpha_t \leftarrow \operatorname{clip}(\alpha_t + 0.04(\alpha^* - \text{err}_{t-7}), 0.02, 0.45)$.  
   Stage 4 (`MinT-Shrink` + `PERMBU`):
   $$\hat{\mathbf{y}}_{\text{rec}} = S (S^\top W_{\text{LW}}^{-1} S)^{-1} S^\top W_{\text{LW}}^{-1} (S \hat{\mathbf{y}}_b), \quad W_{\text{LW}} = \Sigma_{\text{LedoitWolf}}(H_{\text{val}}) + 10^{-3} I$$

---

## File 06 (`06_m5_adaptive_multi_horizon_and_cqr_aci.md`) — Adaptive Multi-Horizon (7d..365d), Jalali/Hijri 11d Shift, CPI/FX Scenarios & BC-ACI

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py`: `HORIZON_SPECS`, `evaluate_horizon_availability`, `validate_horizon_access`, `compute_ramadan_annual_shift_diagnostics`, `fit_jalali_hijri_decomposition`, `predict_jalali_hijri_components`, `apply_iran_macro_scenario`, `_horizon_width_scale`, `calibrate_horizon_cqr_bc_aci`, `evaluate_rolling_origin_single_horizon`, `run_multi_horizon_rolling_backtest`, `simulate_adaptive_multi_horizon_forecast`
  - `apps/api/sanjeh_ml/contracts/schemas.py`, `apps/api/routers/v1.py`

### Core Equations
1. **Adaptive ERP History-Depth Gating:**
   Let $M_{\text{hist}}$ (`history_depth_months`) and $D_{\text{hist}}$ (`history_depth_days`, $1\text{ mo} = 30.4375\text{ d}$):
   $$\text{unlocked}(H) = \mathbb{I}\!\left(D_{\text{hist}} \ge D_{\min}(H) \;\lor\; M_{\text{hist}} \ge M_{\min}(H)\right)$$
   with $(D_{\min}, M_{\min})$: `(90, 3)` for $H \in \{7,14\}$; `(360, 12)` for $H \in \{30,90\}$; `(540, 18)` for $H=180$; `(1080, 36)` for $H=365$ (else `HTTP 422`).

2. **Separated Jalali Solar vs. 11-Day-Shifting Lunar Hijri Multiplicative Decomposition (fit strictly $\le t_{\text{cut}}$):**
   $$\ln(1 + y_{g,t}) = \beta_g^{\text{grp}} + \underbrace{\mathbf{x}_{t}^{\text{Jalali}\top}\boldsymbol{\beta}_J}_{\text{Solar } 365.25\text{d}} + \underbrace{\mathbf{x}_{t}^{\text{Hijri}\top}\boldsymbol{\beta}_H}_{\text{Lunar } 354.37\text{d}} + \underbrace{\mathbf{x}_{t}^{\text{DOW}\top}\boldsymbol{\beta}_W}_{\text{Weekly } 7\text{d}} + \underbrace{\mathbf{x}_{t}^{\text{Macro}\top}\boldsymbol{\beta}_M}_{\text{CPI/FX}} + z_{g,t}$$
   where $\mathbf{x}_{t}^{\text{Jalali}}$ contains $k=1..4$ harmonics at $\frac{2\pi k (\text{jdoy}-1)}{365.25}$ plus Nowruz, Yalda, Payday flags; $\mathbf{x}_{t}^{\text{Hijri}}$ contains $k=1..3$ harmonics at $\frac{2\pi k (\text{hdoy}-1)}{354.37}$ plus Ramadan phases, Eid al-Fitr, post-Eid trough, Muharram peak.
   Annual Ramadan shift relative to Jalali solar year: $\Delta_{\text{Ramadan}}(y) = (d_{\text{Ram}, y} - d_{\text{Ram}, y-1}) - L_{\text{solar}}(y) \in [-12, -10]\text{ days/yr}$ (verified `-10d, -11d, -11d` across 1401–1403).

3. **Iran CPI/FX Scenario Conditioning & Graceful Degradation:**
   If `macro_available = False`: $m_{\text{macro}}(d) = 1.0$, $u_{\text{scen}}(d) = 1 + 0.14\min(1, d/90)$ (`CALENDAR_ONLY_GRACEFUL_FALLBACK`).  
   Otherwise, given $\Delta\text{CPI} = (\text{CPI}_{\text{YoY}} - 38)/100$ and FX shock $\delta_{\text{FX}}$:
   $$m_{\text{erosion}}(d) = \exp\!\left(\operatorname{clip}\!\left(\varepsilon \cdot 0.28 (\Delta\text{CPI} + 0.55\delta_{\text{FX}})\frac{d}{365},\; -0.35,\; 0.22\right)\right)$$
   For storable SKUs when $\delta_{\text{FX}} > 0.02$: $m_{\text{fwd}}(d) = 1 + 0.18\delta_{\text{FX}} e^{-\max(0,d-5)/8}$, $m_{\text{dip}}(d) = 1 - 0.06\delta_{\text{FX}} e^{-|d-20|/6}$.

4. **Horizon-Adaptive Normalized CQR + Delayed-Feedback BC-ACI:**
   Horizon scaling: $s_{\text{base}}(H) = 1 + 0.14\ln(1 + H/7)$, $\kappa(H) = 0.24\ln(1 + H/7)$, step envelope $g(d,H) = \sqrt{1 + \kappa(H)\frac{d}{H}}$.
   Delayed EMA bias ($\tau_{\text{delay}} = \max(1, \min(H, \lfloor n/5 \rfloor))$, $\lambda = 0.15$):
   $$\hat{b}_t = (1-\lambda)\hat{b}_{t-1} + \lambda \operatorname{clip}\!\left(y_{t-\tau} - \hat{p}_{50,t-\tau},\, \pm 0.35\hat{p}_{50,t-\tau}\right), \quad \hat{p}_{50,t}^{\text{bc}} = \hat{p}_{50,t} + 0.5\hat{b}_t$$
   Pre-CQR horizon bounds $[\ell_t^{\text{pre}}, u_t^{\text{pre}}]$ scaled by $s_{\text{base}}(H)g(d,H)$, normalized scores $s_t = \max((\ell_t^{\text{pre}}-y_t)/\delta_t, (y_t-u_t^{\text{pre}})/\delta_t)$ with $\delta_t = \max(u_t^{\text{pre}}-\ell_t^{\text{pre}}, 0.10\hat{p}_{50,t}^{\text{bc}}, 1.0)$, and ACI update $\alpha_t \leftarrow \operatorname{clip}(\alpha_t + 0.04(0.20 - \text{err}_{t-\tau}), 0.04, 0.38)$.
   Band-width transparency metric: $W_{\%}(t) = \frac{\hat{p}_{90,t} - \hat{p}_{10,t}}{\max(\hat{p}_{50,t}, 10^{-6})} \times 100$.

---

## File 07 (`07_m6_causal_campaign_uplift.md`) — M6 Causal Campaign Uplift & Known-Propensity RCT

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m6_campaign_uplift.py`: `ConstantPropensityModel`, `_qini_uplift_top30`, `_calibrate_tau_on_val`, `_estimate_observational_meridian_campaigns`, `run_m6_pipeline`

### Core Equations
1. **Known Constant RCT Propensity & Variance-Reduced R-Loss:**
   On Criteo 60k strided RCT, confounders $W=\{f_0,f_4,f_6,f_7,f_8,f_{10}\}$ are separated from modifiers $X=\{f_1,f_2,f_3,f_5,f_9,f_{11}\}$. ML propensity is strictly disabled on RCT: $e(x) \equiv p_{\text{RCT}} = \frac{1}{n_{\text{tr}}}\sum_{i \in \text{tr}} T_i$.
   Nie & Wager R-learner pseudo-outcome & weights:
   $$\tilde{Y}_i = Y_i - \hat{m}_{\text{OOF}}(W_i, X_i), \quad \tilde{T}_i = T_i - p_{\text{RCT}}, \quad R_i = \frac{\tilde{Y}_i}{\tilde{T}_i}, \quad w_i^R = \tilde{T}_i^2$$
   Cross-fitted `DRLearner` and `CausalForestDML` (`cv=3`) compared against `DummyRegressor` CV MSE guard.

2. **Val AIPW Isotonic Calibration & Top-30% Qini Uplift:**
   $$\psi_i^{\text{val}} = Y_i\left(\frac{T_i}{p_{\text{RCT}}} - \frac{1-T_i}{1-p_{\text{RCT}}}\right), \quad \hat{\tau}^{\text{cal}}(x) = 0.25\,\hat{\tau}(x) + 0.75\,\hat{f}_{\text{iso}}(\hat{\tau}(x))$$
   $$\text{Top30\_Uplift} = \bar{Y}_{\text{top30}, T=1} - \bar{Y}_{\text{top30}, T=0}$$

3. **95% CI Lower-Bound Profitability Rule (Track A & Track B Meridian):**
   $$\text{CI}_{95,\text{LB}}^{\text{profit}} = \text{spend} \cdot \text{ROAS}_{95,\text{LB}} \cdot 0.34, \quad \text{verdict} = \text{SCALE\_UP} \iff \text{CI}_{95,\text{LB}}^{\text{profit}} > \text{spend}$$

---

## File 08 (`08_m7_geo_bayesian_mmm_adstock.md`) — M7 Geo-Level Dual-Kernel Bayesian MMM & 12-Week Phasing

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m7_adstock_compounding.py`: `geometric_adstock`, `weibull_adstock`, `hill_saturation`, `_optimize_12w_spend_phasing`, `build_m7_causal_features`, `run_m7_pipeline`

### Core Equations
1. **Inflation-Adjusted Per-Capita Normalization (fit strictly $< t_{\text{cut}}$):**
   $$d_t^{\text{merid}} = \operatorname{clip}\!\left(\frac{\bar{r}_t}{\bar{r}_0}, 0.7, 1.8\right), \quad y_{g,t}^{\text{norm}} = \frac{(\text{conv}_{g,t}/\text{pop}_g)\cdot 10^5}{\bar{y}_{\text{tr}}^{\text{pc}} + 10^{-6}}, \quad \tilde{x}_{g,t,j} = \frac{\text{spend}_{g,t,j}/(\text{pop}_g d_t^{\text{merid}})}{\bar{x}_{\text{tr},j} + 10^{-6}}$$

2. **Dual-Kernel Adstock + Hill Saturation + Pantry Pull-Forward:**
   $$A_t^{\text{geom}}(x; \alpha) = x_t + \alpha A_{t-1}^{\text{geom}}, \quad A_t^{\text{Weib}}(x; \alpha, s) = \sum_{l=0}^{L_{\max}-1} \tilde{w}_l x_{t-l}, \;\; w_l \propto \alpha^{(l+1)^s - 1}$$
   $$H(a; \text{ec}_{50}, \kappa) = \frac{a_+^\kappa}{a_+^\kappa + \text{ec}_{50}^\kappa}, \quad P_{g,t,j}^{\text{pantry}} = 0.65\,\tilde{x}_{g,t-1,j} + 0.35\,\tilde{x}_{g,t-2,j}$$

3. **Conjugate Bayesian Ridge Posterior with M6 Geo-Lift Priors:**
   $$\boldsymbol{\beta}_{\text{post}} = \left(Z_{\text{tr}}^\top Z_{\text{tr}} + \Lambda_{\text{prior}}\right)^{-1}\left(Z_{\text{tr}}^\top \mathbf{y}_{\text{tr}}^{\text{norm}} + \Lambda_{\text{prior}} \boldsymbol{\mu}_{\text{prior}}\right), \quad \Sigma_{\text{post}} = \hat{\sigma}^2 (Z_{\text{tr}}^\top Z_{\text{tr}} + \Lambda_{\text{prior}})^{-1}$$
   where $\Lambda_{\text{prior}}$ sets precision $0.05$ on geo FEs, $8.0$ on channel positive response (centered at M6 ROAS prior), $12.0$ on pantry pull-forward, and $1.0$ on controls. Optional `Geo-DualKernel-MMM+CausalResidualLGBM` adds $\lambda \hat{r}_{\text{LGBM}}(\mathbf{x}_{g,t}^{\text{causal}})$ tuned on Val.

4. **Compounding 30/90/180-Day Margin & 12-Week Phasing:**
   $$\text{half\_life}_j = \frac{\ln 0.5}{\ln \max(\hat{\alpha}_j, 0.05)}, \quad w_j^{\text{ch}} \propto \max(0.05, \hat{\beta}_j(1+\hat{\alpha}_j))$$

---

## File 09 (`09_m8_stochastic_milp_bundling_fair_pricing.md`) — M8 Two-Stage Stochastic MILP, Smart Bundling, A/B/C Capital & Fair Pricing

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m8_price_allocation_opt.py`: `build_cross_elasticity_matrix`, `_assign_abc_tiers`, `solve_smart_bundling_milp`, `_evaluate_fair_pricing_overrides`, `_optimizers_curse_posterior_check`, `solve_price_allocation_milp`

### Core Equations
1. **Cross-Elasticity Matrix (Train-Only ElasticNet + Dyadic Prior Shrinkage):**
   $$\hat{\gamma}_{i,j} = 0.35\,\hat{\beta}_{i,j}^{\text{EN}} + 0.65\,\gamma_{i,j}^{\text{prior}}, \quad \gamma_{i,i} = 0$$
   clipped to $[0.10, 0.55]$ for substitutes (`CANNIBALIZATION`) and $[-0.35, -0.05]$ for same-category complements (`HALO`).

2. **Two-Stage SAA + Rockafellar-Uryasev CVaR ($\alpha=0.80$) MILP (`highspy`):**
   Binary decisions $x_{s,c,o} \in \{0,1\}$ across discrete ladder $\Delta \in \{-8\%,\dots,+15\%\}$, continuous CVaR threshold $\eta \in \mathbb{R}$, shortfall $u_\omega \ge 0$ over 5 M5-calibrated scenarios $\omega \in \{1..5\}$ with weights $\pi_\omega = [0.15, 0.20, 0.30, 0.20, 0.15]$, and continuous capital variables $\text{cap}_s$:
   $$\max_{x,\eta,u,\text{cap}} \;\; (1 - \lambda_{\text{CVaR}}) \sum_{s,c,o} \mathbb{E}_\omega[M_{s,c,o,\omega}] x_{s,c,o} + \lambda_{\text{CVaR}}\left(\eta - \frac{1}{1-\alpha}\sum_{\omega=1}^5 \pi_\omega u_\omega\right) + 10^{-3}\sum_s m_s \text{cap}_s$$
   Subject to:
   - **Discrete choice:** $\sum_o x_{s,c,o} = 1 \;\;\forall s, c$
   - **CVaR shortfall:** $\sum_{s,c,o} M_{s,c,o,\omega} x_{s,c,o} - \eta + u_\omega \ge 0 \;\;\forall \omega$
   - **Portfolio margin floor:** $\sum_{s,c,o} (\mathbb{E}[M_{s,c,o}] - m_{\min}\mathbb{E}[R_{s,c,o}]) x_{s,c,o} \ge 0$
   - **Inter-cluster fairness corridor:** $|\sum_o \delta_{s,c,o} x_{s,c,o} - \sum_o \delta_{s,0,o} x_{s,0,o}| \le \rho_{\text{spread}}$ ($\rho_{\text{spread}} = 0.06$ default)
   - **3-Tier A/B/C capital allocation:** $\sum_s \text{cap}_s = B_{\text{tot}}$ and $b_T^{\text{lo}} B_{\text{tot}} \le \sum_{s \in T} \text{cap}_s \le b_T^{\text{hi}} B_{\text{tot}}$ for $T \in \{\text{A\_CORE}[60\%,70\%],\; \text{B\_EMERGING}[20\%,30\%],\; \text{C\_SLOW\_MOVING}[5\%,15\%]\}$.

3. **Fair Dynamic Pricing Guardrail (Zero Individual Gouging):**
   $$p_{s}^{\text{ceil}} = \min\!\left(p_s^{\text{ref}}(1 + \rho_{\text{spread}}),\; \max(p_s^{\text{ref}}, \text{COGS}_s (1 + \rho_{\text{markup}}))\right), \quad p_s^{\text{req}} > p_s^{\text{ceil}} \implies \text{BLOCKED}$$

4. **Margin-Safe Smart Bundling MILP (`solve_smart_bundling_milp`):**
   Binary $z_{s,a,d} \in \{0,1\}$ pairing slow SKU $s$ with anchor SKU $a$ at discount $d \in \{4\%,6\%,8\%,10\%,12\%\}$:
   - **Cash-Floor Lock:** $\frac{p_{s,a,d}^{\text{bundle}} - (\text{COGS}_s + \text{COGS}_a)}{p_{s,a,d}^{\text{bundle}}} \ge m_{\min}$ (filtered strictly prior to MILP).
   - **Cardinality:** $\sum_{a,d} z_{s,a,d} \le 1 \;\forall s$ and $\sum_{s,d} z_{s,a,d} \le 2 \;\forall a$.

5. **Optimizer's Curse Posterior Check:**
   200 Monte Carlo draws $\varepsilon_s^{(m)} \sim \mathcal{N}(\hat{\varepsilon}_s, \text{SE}_s^2)$ clipped to $[-3.0,-0.05]$; shrunk lift $= 0.70 \cdot \bar{L}_{\text{MC}} + 0.30 \cdot Q_{0.10}(L_{\text{MC}})$.

---

## File 10 (`10_m9_demand_transference_and_why_attribution.md`) — M9 Demand Transference, Migration Flow & 4-Driver Why-Attribution

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/m9_demand_transference.py`: `enrich_product_attributes`, `compute_why_attribution_4driver`, `estimate_transition_matrix`, `_fit_why_attribution_model`, `build_market_volume_migration_flow`, `run_m9_pipeline`
  - `apps/api/sanjeh_ml/contracts/schemas.py`: `WhyAttributionDrivers`, `ProductTopologyNode`, `TransferenceEdge`, `MigrationTimeBucket`

### Core Equations
1. **Attribute-Similarity Prior + Empirical Bayesian Blend ($P_{i \to j}$, Zero Self-Loop):**
   Prior affinity $A_{i,j}$ ($i \neq j$):
   $$A_{i,j} = 0.05 + 3.0\,\mathbb{I}(\text{sub}_i=\text{sub}_j) + 1.5\,\mathbb{I}(\text{cat}_i=\text{cat}_j) + 0.8\,\mathbb{I}(\text{tier}_i=\text{tier}_j) + 0.5\,\mathbb{I}(\text{brand}_i \neq \text{brand}_j \land \text{cat}_i=\text{cat}_j) + 0.4\,\mathbb{I}(\text{pack}_i=\text{pack}_j)$$
   With category walk-away retention cap $\eta = 0.88$ and prior strength $\lambda_{\text{prior}} = 12 \times 200 = 2400$:
   $$P_{i,j}^{\text{prior}} = \eta \frac{A_{i,j}}{\sum_{k \neq i} A_{i,k}}, \quad P_{i,j}^{\text{emp}} = \eta \frac{V_{i,j}^{(\le t_{\text{cut}})}}{\sum_{k \neq i} V_{i,k}^{(\le t_{\text{cut}})}}, \quad w_i = \frac{V_i}{V_i + 2400}$$
   $$P_{i,j} = w_i P_{i,j}^{\text{emp}} + (1 - w_i) P_{i,j}^{\text{prior}}, \quad P_{i,i} = 0, \quad P_{i,\text{walk-away}} = 1 - \sum_{j \neq i} P_{i,j} \ge 0$$

2. **Causal 4-Driver Why-Attribution Regression & Simplex Normalization:**
   4 independent `Ridge(alpha=5.0)` models fit strictly on events $\le t_{\text{cut}}$ using 9 causal features (`so_rate`, `promo_rate`, `fad_rate`, `price_rel`, `price_gap_ratio`, `src_el`, `season_sin`, `season_cos`, `transfer_probability`).
   Raw clipped predictions $r_k = \operatorname{clip}(\hat{y}_k, 0, 100)$ ($k \in \{\text{stockout}, \text{price\_gap}, \text{trend\_campaign}, \text{seasonality}\}$) are normalized and residual-adjusted on $\arg\max_k p_k$ so:
   $$\sum_{k=1}^{4} p_k = 100.00\%, \quad p_k \in [0, 100]$$

---

## File 11 (`11_ab_pilot_engine_and_governance.md`) — Controlled Regional A/B Pilot Engine & Zero-Egress Governance

- **Verified Python Sources:**
  - `apps/api/sanjeh_ml/models/ab_experiment_engine.py`: `_compute_daily_region_cash_margin`, `match_regional_pairs`, `evaluate_regional_ab_experiment`
  - `apps/api/sanjeh_ml/data_fabric/external_trend_feed.py`: `verify_zero_erp_egress_payload`, `sign_trend_payload`, `verify_feed_signature`, `filter_signals_causal`, `compute_cold_start_fusion_multipliers`
  - `apps/api/repositories/decision_context_repo.py`: `DecisionContextRepository` (`get_roi_summary`, `record_realized_outcome`)

### Core Equations
1. **Cash-Adjusted Daily Regional Margin (Check-Maturity Discounting, $r_m = 0.035$):**
   $$\delta_{i,t}^{\text{cash}} = s_{i,t}^{\text{cash}} + \frac{1 - s_{i,t}^{\text{cash}}}{(1 + r_m)^{m_{i,t}/30}}, \quad M_{r,t}^{\text{cash}} = \sum_{i \in r} M_{i,t}^{\text{gross}} \delta_{i,t}^{\text{cash}}$$

2. **Convex Synthetic Control Pre-Treatment Matching (`cal_date < start_date`):**
   Index each region to $100$ by pre-treatment mean. Solve over simplex $\mathbf{w} \in \Delta^{|\mathcal{C}|-1}$ via SLSQP (`treatment` $\cap$ `control` $= \emptyset$):
   $$\min_{\mathbf{w} \ge 0,\; \sum w_j = 1} \frac{1}{T_{\text{pre}}} \sum_{t < t_0} \left(Y_{t}^{\text{trt}} - \sum_{j \in \mathcal{C}} w_j Y_{j,t}^{\text{ctrl}}\right)^2 + 0.35 \cdot \frac{1}{3} \left\|\mathbf{C}_{\text{ctrl}} \mathbf{w} - \mathbf{c}_{\text{trt}}\right\|_2^2$$
   where $\mathbf{c}_r = [\text{margin\%}_r, \text{avg\_maturity}_r, \text{avg\_cash\_share}_r]^\top$.  
   Propensity match score $= \operatorname{clip}(\exp(-\text{RMSPE}_{\text{pre}}/85), 0.55, 0.995)$; parallel trends checked via OLS slope test on $Y_t^{\text{trt}} - \hat{Y}_t^{\text{synth}}$ ($p_{\text{slope}} \ge 0.05$ or $|\text{slope}| < 0.15$).

3. **60-Day DiD Lift & Circular Moving-Block Bootstrap ($B=800$, block $b \le 7$):**
   $$\Delta_t^{\text{DiD}} = \left(Y_t^{\text{trt}} - \hat{Y}_t^{\text{synth}}\right) - \frac{1}{T_{\text{pre}}}\sum_{\tau < t_0}\left(Y_\tau^{\text{trt}} - \hat{Y}_\tau^{\text{synth}}\right), \quad \text{Lift}_{\%} = \frac{\bar{\Delta}_{\text{post}}^{\text{DiD}}}{\bar{Y}_{\text{post}}^{\text{synth}}} \times 100$$
   Resample circular blocks of length $b$ on $\Delta_t^{\text{DiD}}$ to form $\text{CI}_{95} = [Q_{0.025}, Q_{0.975}]$ and two-sided $p = 2(1 - \Phi(|\text{Lift}_{\%}|/\text{SE}_{\text{boot}}))$. Promote iff $\text{Lift}_{\%} > 0 \land p < 0.05 \land \text{CI}_{95,\text{LB}} > 0$.

4. **One-Way Trend Feed Cold-Start Fusion & Zero-ERP-Egress Guard:**
   Rejects any outbound payload containing ERP/invoice/customer keys (`EgressGuardError`), verifies constant-time HMAC-SHA256, filters `observed_at <= cutoff_dt`, and fuses cold-start multiplier ($w_{\text{cold}} = \operatorname{clip}((42 - \min(42, D_{\text{hist}}))/30, 0.25, 1.0)$):
   $$m_{\text{M5}}^{\text{cold}} = \operatorname{clip}\!\left(1 + w_{\text{cold}} \sum_s c_s \cdot \text{strength}_s/100,\; 0.80,\; 1.45\right)$$
   with $c_s = 0.22$ for `SUSTAINED_TREND` and $0.06$ for `SHORT_FAD_6_8W` (dampening transient viral spikes).
