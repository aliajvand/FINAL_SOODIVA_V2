# SANJEH Mathematical Specifications Index & Formal Temporal Anti-Leakage Proofs

> **Scope / دامنه:** Publication-grade mathematical specifications for the SANJEH Causal ML, Stochastic MILP, and Demand-Topology Engine (`M01`–`M10`), strictly synchronized with `apps/api/sanjeh_ml/` and `apps/api/topology_engine/`.

---

## 1. Executive Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
در شبکه‌های پخش و خرده‌فروشی کالاهای تندمصرف (FMCG) در اقتصاد با تورم بالا و نوسانات ارزی ایران، مدل‌های یادگیری ماشین متعارف به دو دلیل شکست می‌خورند: (۱) **نشت اطلاعات زمانی و هم‌بستگی جعلی تورمی** که رشد اسمی ریالی را با رشد واقعی حجم اشتباه می‌گیرد، و (۲) **عدم جداسازی علّی** میان کمبود موجودی (سانسور تقاضا)، خرید احتیاطی پیش از جهش ارز، موج‌های زودگذر ۶ تا ۸ هفته‌ای، تقویم دوگانه شمسی/قمری، و انتقال تقاضای بین‌کالایی. سامانه **سنجه (SANJEH)** این چرخه را از طریق ۱۰ موتور ریاضی علّی، احتمالی و بهینه‌سازی تصادفی حل می‌کند که همگی تحت یک فیلتراسیون زمانی اکید $t \le t_0$، قیدهای صلب ضدنشت و ممیزی مالی CFO عمل می‌کنند.

**English:**
In high-inflation, multi-exchange-rate Iranian FMCG distribution networks, standard ML forecasting and pricing pipelines fail due to (1) **temporal data leakage and nominal inflationary confounding** that conflates price inflation with real unit growth, and (2) **lack of causal identification** across stockout censoring, FX-driven forward-buying, 6–8 week transient fads, dual Jalali-solar / Hijri-lunar calendars, and SKU-to-SKU demand transference. **SANJEH** resolves these failure modes through 10 tightly coupled causal, probabilistic, and stochastic optimization engines (`M01`–`M10`) governed by strict $\mathcal{F}_{t_0}$ filtration measurability, zero-egress data governance, and CFO-grade statistical verification.

---

## 2. Master Index of Mathematical Specifications (فهرست جامع مشخصات ریاضی)

| ID | Specification File | Title (EN / FA) | Mathematical Family | Key Formal Guarantee | Primary Source Modules |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `00` | [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md) | Master Index & Formal Anti-Leakage Proofs / فهرست کل و اثبات‌های ضدنشت | Filtration Theory, Walk-Forward, Zero-Egress | $\Phi_t \in \mathcal{F}_{t_0}$, Gate A invariance | `automl_selector.py`, `causal_features.py`, `causal_hmm.py`, `external_trend_feed.py` |
| `M01` | [M01_Behavioral_Clustering.md](./M01_Behavioral_Clustering.md) | Behavioral Clustering & Monthly Migration / خوشه‌بندی رفتاری و ماتریس مهاجرت ماهانه | Manifold Embedding, Hungarian Assignment, Markov Migration | $\sum_{b=0}^{K-1} P_{a,b}^{(t)} = 1$, $w \le w_{\text{split}}$ | `m1_segmentation.py`, `causal_hmm.py`, `graph_builder.py` |
| `M02` | [M02_Censored_Demand_and_Unfulfilled_Orders.md](./M02_Censored_Demand_and_Unfulfilled_Orders.md) | Censored Demand & Unfulfilled Orders / بازسازی تقاضای سانسورشده و سفارش‌های ردشده | Empirical-Bayes Shrinkage, Asymmetric Pinball LGBM, Bisection | $\hat{d}_i^{\text{rec}} \ge y_i^{\text{obs}} + u_i$ (zero floor violations) | `m2_censored_demand.py` |
| `M03` | [M03_Inflation_Forward_Buying_and_Fad_Separation.md](./M03_Inflation_Forward_Buying_and_Fad_Separation.md) | Inflation Forward-Buying & 6–8w Fad Separation / احتکار تورمی و تفکیک موج زودگذر از روند پایدار | Counterfactual Control, Causal Shock Windows, Streak Regime Classifier | Zero `np.roll`, calm placebo $\le 3.5\%$ | `m3_forward_buying.py`, `loaders.py`, `graph_builder.py` |
| `M04` | [M04_Silent_Churn_Causal_HMM.md](./M04_Silent_Churn_Causal_HMM.md) | Silent Churn Causal HMM, Survival AFT & TreeSHAP / ریزش خاموش، HMM علّی و تحلیل بقا | Forward-Filter HMM, Weibull/AFT, Pareto/NBD, Platt Calibration | $c + 67 \le c_{\text{val}}$, zero Viterbi | `causal_hmm.py`, `m4_silent_churn.py`, `graph_builder.py` |
| `M05` | [M05_MultiHorizon_Probabilistic_Forecast_and_CQR.md](./M05_MultiHorizon_Probabilistic_Forecast_and_CQR.md) | Multi-Horizon Probabilistic Forecast (`7d..365d`) & CQR / پیش‌بینی چندافقی احتمالی و کالیبراسیون | PLIV-DML, Jalali/Hijri Harmonic Separation, MinT/PERMBU, BC-ACI | Non-crossing $\hat{q}_{10} \le \hat{p}_{50} \le \hat{q}_{90}$, monotonic widening | `m5_probabilistic_forecast.py`, `signal_features.py`, `calendar_engine.py` |
| `M06` | [M06_Causal_Campaign_Uplift.md](./M06_Causal_Campaign_Uplift.md) | Causal Campaign Uplift & Anti-Waste Guardrail / لیفت علّی کمپین و سپر ضداسراف | Known-Propensity R-Loss, DRLearner, CausalForestDML, AIPW Isotonic | `SCALE_UP` iff $\text{CI}_{95,\text{LB}}^{\text{profit}} > \text{spend}$ | `m6_campaign_uplift.py` |
| `M07` | [M07_Adstock_Hill_Saturation_and_Compounding_Margin.md](./M07_Adstock_Hill_Saturation_and_Compounding_Margin.md) | Adstock, Hill Saturation & 30/90/180d Compounding Margin / ادستاک، اشباع هیل و حاشیه سود مرکب | Geometric/Weibull Kernels, Hill Response, Conjugate Bayesian Ridge | Dual pantry pull-forward & M6 Geo-Lift priors | `m7_adstock_compounding.py`, `causal_hmm.py` |
| `M08` | [M08_Stochastic_MILP_Pricing_CashFloor_and_Smart_Bundling.md](./M08_Stochastic_MILP_Pricing_CashFloor_and_Smart_Bundling.md) | Stochastic MILP Pricing, Cash-Floor, Smart Bundling & A/B/C Capital / قیمت‌گذاری MILP، قفل کف نقدی و باندل هوشمند | Two-Stage SAA, Rockafellar-Uryasev CVaR, HiGHS MILP, MC Guard | Cash-Floor Lock, A/B/C `[60-70/20-30/5-15]%`, Zero Gouging | `m8_price_allocation_opt.py`, `synthetic_fmcg_builder.py`, `ab_experiment_engine.py`, `graph_builder.py` |
| `M09` | [M09_Demand_Transference_Graph.md](./M09_Demand_Transference_Graph.md) | Demand Transference Graph & 4-Driver Attribution / گراف انتقال تقاضا و چرایی ۴ درایوری | Empirical-Bayes Transition Matrix, Causal Ridge Attribution | $P_{i,i}=0$, $\sum_{j\neq i} P_{i,j} \le \eta$, $\sum_{d=1}^4 w_d = 100\%$ | `m9_demand_transference.py`, `schemas.py`, `graph_builder.py` |
| `M10` | [M10_Regional_AB_Testing_and_Statistical_Proof.md](./M10_Regional_AB_Testing_and_Statistical_Proof.md) | Regional A/B Testing & CFO Statistical Audit / آزمون منطقه‌ای A/B و ممیزی آماری CFO | Convex Synthetic Control, Check-Adjusted DiD, Block Bootstrap | Disjoint $\mathcal{T}\cap\mathcal{C}=\emptyset$, $p<0.05 \land \text{CI}_{95,\text{LB}}>0$ | `ab_experiment_engine.py`, `decision_context_repo.py`, `external_trend_feed.py` |
| `M11` | [M11_Scale_Routing_Reconciliation_and_Drift.md](./M11_Scale_Routing_Reconciliation_and_Drift.md) | Scale Routing, MinT Reconciliation, Newsvendor, Drift & Cold-Start / روتر مقیاس، هم‌ترازی MinT، سود بهینه، پایش رانش و شروع سرد | 4-Tier Router, Croston-SBA/TSB, MinT-Shrinkage, Newsvendor $q^*$, PSI/Page-Hinkley, Empirical Bayes, Lagrangian MILP | $\text{CohErr} < 10^{-6}$, $\sum w_d=100\%$, Cash-Floor & Shadow Gate | `regime_router.py`, `memory_optimizer.py`, `intermittent_demand.py`, `hierarchical_reconciler.py`, `newsvendor.py`, `drift_detector.py`, `cold_start_engine.py`, `m8_price_allocation_opt.py`, `m9_demand_transference.py`, `retrain_manager.py` |

---

## 3. Master Global Notation & Conventions (جدول نمادهای مشترک و قراردادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $t, \tau$ | Discrete calendar time step (day or week) / گام زمانی گسسته (روز یا هفته) | Integer index / Date | $t \in \{1, \dots, T\}$ |
| $t_0, t_{\text{cut}}$ | Walk-forward cutoff timestamp / مرز زمانی قطع (بدون نشت آتی) | Date or integer | $t_0 < T$ |
| $\mathcal{F}_{t_0}$ | Filtration ($\sigma$-algebra) generated by all observations up to $t_0$ / فیلتراسیون اطلاعات تا لحظه $t_0$ | $\sigma$-algebra | $t \le t_0$ |
| $H, e$ | Forecast horizon and embargo gap / افق پیش‌بینی و فاصله امبارگو | Days or weeks ($\mathbb{Z}_{\ge 0}$) | $H \in \{1,\dots,365\}$ |
| $i, s, g, r$ | Customer/household ($i$), SKU ($s$), geo/store ($g$), region ($r$) / مشتری، کالا، فروشگاه، منطقه | Entity ID | Finite sets $\mathcal{I}, \mathcal{S}, \mathcal{G}, \mathcal{R}$ |
| $\text{CPI}_t, F_t$ | Iranian Consumer Price Index and free-market FX rate / شاخص تورم و نرخ ارز آزاد | Index / Toman per USD | $t \in \{1,\dots,T\}$ |
| $\delta_{i,t}^{\text{cash}}$ | Check-maturity cash discount factor / ضریب تنزیل نقدی چک‌های مدت‌دار | Dimensionless $\in (0, 1]$ | $(i, t)$ |
| $y, \hat{y}$ | Realized target and point/median forecast / مقدار واقعی و پیش‌بینی نقطه‌ای | Units or Toman | $\mathbb{R}_{\ge 0}$ |
| $\hat{q}_{10}, \hat{p}_{50}, \hat{q}_{90}$ | Calibrated 10th, 50th, 90th predictive quantiles / چندک‌های ۱۰، ۵۰ و ۹۰ کالیبره‌شده | Units or Toman | $\hat{q}_{10} \le \hat{p}_{50} \le \hat{q}_{90}$ |
| $\mathbb{I}(\cdot)$ | Indicator function returning $1$ if predicate holds else $0$ / تابع نشانگر دودویی | $\{0, 1\}$ | Boolean predicates |
| $\operatorname{clip}(x, a, b)$ | Projection $\min(b, \max(a, x))$ onto $[a, b]$ / برش مقدار درون بازه $[a,b]$ | $[a, b] \subset \mathbb{R}$ | $a \le b$ |
| $\operatorname{logsumexp}_k(u_k)$ | Numerically stabilized log-sum-exponential $\max_k u_k + \ln\sum_k e^{u_k - \max_k u_k}$ / جمع لگاریتمی پایدار | $\mathbb{R}$ | $k \in \{0,\dots,K-1\}$ |
| $\Delta^{m-1}$ | Standard $(m-1)$-simplex $\{\mathbf{w} \in \mathbb{R}_{\ge 0}^m : \sum_{j=1}^m w_j = 1\}$ / سیمپلکس احتمال استاندارد | Subset of $\mathbb{R}^m$ | $m \ge 1$ |

---

## 4. Formal Temporal Anti-Leakage Theorems (اثبات‌های رسمی ضدنشت زمانی)

### Theorem 1: Strict $\mathcal{F}_{t_0}$-Filtration Measurability (اندازه‌پذیری اکید روی فیلتراسیون $\mathcal{F}_{t_0}$)
Let $\mathcal{D} = \{(\mathbf{x}_\tau, y_\tau)\}_{\tau=1}^T$ be any chronological panel dataset and let $t_0 \in \{1,\dots,T-1\}$ denote a training cutoff. Every SANJEH feature map $\Phi_t(\mathcal{D})$ and fitted estimator $\hat{\theta}_{t_0}(\mathcal{D})$ used to score $t > t_0$ satisfies:

$$\Phi_t(\mathcal{D}) \in \mathcal{F}_{\min(t-1,\, t_0)} \quad \text{for lagged dynamics}, \qquad \hat{\theta}_{t_0}(\mathcal{D}) = \mathcal{A}\!\left(\mathcal{D}_{\le t_0}\right) \in \mathcal{F}_{t_0}$$

**Proof Sketch:** Every pipeline partitions data by strict temporal predicates (`WEEK_NO <= w_split`, `cal_date <= cutoff_date`, `_t_idx < cutoff_t_idx`) prior to estimating any distributional parameter (means, standard deviations, Yeo-Johnson $\lambda$, cluster centroids, hourly profiles, ElasticNet weights, Ridge matrices, or quantile residuals). Consequently, no parameter $\hat{\theta}_{t_0}$ depends on $\{(\mathbf{x}_\tau, y_\tau)\}_{\tau > t_0}$. $\blacksquare$

### Theorem 2: Lag-Shift & Zero-Wraparound Causality (علیت شیفت پس‌رو و منع چرخش حلقوی)
In `build_causal_time_features` and `add_horizon_safe_signal_features`, for any entity group $g$, raw target series $y_{g,t}$, rolling window $W \ge 1$, and forecast horizon $h \ge 1$, every autoregressive or rolling feature at time $t$ uses the strictly shifted sequence $\tilde{y}_{g,t}^{(h)} = y_{g,t-h}$:

$$f_{g,t}^{(W, h)} = \psi\!\left(y_{g, t-h},\; y_{g, t-h-1},\; \dots,\; y_{g, t-h-W+1}\right) \in \mathcal{F}_{t-h} \subseteq \mathcal{F}_{t-1}$$

Furthermore, circular array shifts (`np.roll`) are strictly forbidden because for $k > 0$, $(\operatorname{roll}(\mathbf{x}, k))_1 = x_{T-k+1}$ leaks future end-of-series values into early indices. Replacing circular shifts with null-padded causal shifts (`pl.col(...).shift(k)`) guarantees zero boundary wraparound leakage across `m3_forward_buying.py` and `m7_adstock_compounding.py`. $\blacksquare$

### Theorem 3: Embargoed Label Admissibility (قابل‌پذیرش‌بودن برچسب‌ها با فاصله امبارگو)
When a label $Y_{i,t}^{(H)}$ at slice origin $D_i$ depends on realized outcomes over $(D_i + e,\, D_i + e + H]$ (with embargo $e \ge 0$ and horizon $H \ge 1$), training up to validation cutoff $t_{\text{cutoff}}$ restricts admissible samples via `admissible_train_mask`:

$$\mathcal{M}_{\text{adm}}(t_{\text{cutoff}}, H, e) = \left\{ i : D_i + H + e \le t_{\text{cutoff}} \right\}$$

**Proof:** Any observation $i \in \mathcal{M}_{\text{adm}}$ has its label completely realized at or before $D_i + H + e \le t_{\text{cutoff}}$, ensuring zero temporal overlap between training targets and the evaluation regime $\tau > t_{\text{cutoff}}$ (e.g., $c + 60 + 7 \le c_{\text{val}}$ in `M04`). $\blacksquare$

### Theorem 4: Train-Only State-Space & Forward-Filter Causality (علیت فیلتر پیش‌رو در HMM و پیش‌پردازش)
Unlike bidirectional Baum-Welch / Viterbi decoding (which conditions on future observations $x_{t+1:T}$ via backward messages $\beta_t$), `CausalGaussianHMM.forward_filter` computes filtered posteriors strictly sequentially in log-space using only $x_{1:t}$:

$$\log \alpha_t(k) = \log p(x_t \mid \mu_k, \sigma_k^2) + \operatorname{logsumexp}_{j=0}^{K-1}\!\left(\log \alpha_{t-1}(j) + \log A_{j,k}\right) - \log Z_t \in \mathcal{F}_t$$

Attached panel features shift the filtered probabilities by `lag_steps >= 1` (`alpha_{t - lag_steps}`), ensuring $\alpha_{t - \text{lag}} \in \mathcal{F}_{t-1}$. Similarly, `DeterministicCategoryEncoder` maps unseen post-cutoff categories to an explicit unknown ID without updating vocabulary statistics on test rows. $\blacksquare$

### Theorem 5: Future-Perturbation Invariance — Gate A (ناوردایی نسبت به اغتشاش آینده)
Let $\mathcal{D}'$ be constructed from $\mathcal{D}$ by arbitrarily corrupting all observations at $\tau > t_0$ (e.g., multiplying future sales/targets by $100\times$ or injecting `NaN`/extreme spikes) while keeping $\mathcal{D}'_{\le t_0} \equiv \mathcal{D}_{\le t_0}$. By Theorems 1–4, all features, encoders, HMM posteriors, and model weights up to $t_0$ depend solely on $\mathcal{D}_{\le t_0}$, yielding exact bit-level invariance:

$$\left\| \Phi_{\le t_0}(\mathcal{D}) - \Phi_{\le t_0}(\mathcal{D}') \right\|_\infty = 0, \qquad \left\| \hat{\mathbf{y}}_{\le t_0}(\mathcal{D}) - \hat{\mathbf{y}}_{\le t_0}(\mathcal{D}') \right\|_\infty = 0$$

This property is directly enforced as an automated regression test (`Gate A`) in `test_sanjeh_ml.py`, `test_p05_moat_and_upgrades.py`, and `test_p06_multi_horizon.py`. $\blacksquare$

### Theorem 6: Zero-ERP-Egress & Causal External Feed Boundary (مرز امن خروج صفر ERP و فید بیرونی)
Outbound payloads inspected by `verify_zero_erp_egress_payload` reject any payload containing forbidden ERP/PII keys (`invoice_id`, `customer_name`, `phone`, `erp_sku_cost`, etc.), raising `EgressGuardError`. Inbound trend signals require constant-time HMAC-SHA256 verification (`hmac.compare_digest` in `verify_feed_signature`) and causal timestamp filtering (`observed_at <= cutoff_dt` in `filter_signals_causal`) before cold-start fusion into `M03`, `M05`, `M06`, and `M08`. $\blacksquare$

---

## 5. Shared Evaluation & Adaptive Walk-Forward Equations (معیارهای ارزیابی و رولینگ تطبیقی)

### 5.1 Weighted Absolute Percentage Error (WAPE), Bias & FVA
For evaluation set $\mathcal{E}$ with realized targets $y_i$ and predictions $\hat{y}_i$:

$$\text{WAPE} = \frac{\sum_{i \in \mathcal{E}} |y_i - \hat{y}_i|}{\max\!\left(10^{-9},\, \sum_{i \in \mathcal{E}} |y_i|\right)}, \qquad \text{Bias} = \frac{\sum_{i \in \mathcal{E}} (\hat{y}_i - y_i)}{\max\!\left(10^{-9},\, \sum_{i \in \mathcal{E}} |y_i|\right)}$$

$$\text{FVA} = \text{WAPE}_{\text{naive}} - \text{WAPE}_{\text{model}}$$

### 5.2 Adaptive Sequential Walk-Forward Summary (`walk_forward_cutoffs` & `summarize_walk_forward`)
Across $K$ chronological walk-forward cutoffs yielding cutoff metrics $\{m_k\}_{k=1}^K$ with tail quantile $Q_{\text{tail}} = Q_{0.10}$ (if higher is better) or $Q_{0.90}$ (if lower is better), and key-season subset median $m_{\text{key}}$:

$$S_{\text{comp}} = 0.50\,\operatorname{median}(\{m_k\}) + 0.30\,Q_{\text{tail}}(\{m_k\}) + 0.20\,m_{\text{key}}$$

Overlap-adjusted effective sample size $n_{\text{eff}}$ accounts for multi-step horizon correlation across cutoff stride $\Delta_{\text{stride}}$ and horizon $H$, preventing inflated $z$-statistics against the naive baseline.

---

## 6. Master Code-to-Proof Traceability Table (جدول ردیابی کد به اثبات)

| Mathematical Construct / Theorem | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Theorem 1 & 3: Chronological cutoffs & embargo mask $D_i + H + e \le t_{\text{cut}}$ | `apps/api/sanjeh_ml/automl_selector.py` | `WalkForwardCutoff`, `walk_forward_cutoffs`, `admissible_train_mask`, `summarize_walk_forward`, `select_champion` |
| Theorem 2 & 5.1: Causal `.shift(1)` / `.shift(h)` features & WAPE/Bias | `apps/api/sanjeh_ml/features/causal_features.py` | `build_causal_time_features`, `compute_wape`, `compute_bias` |
| Theorem 1 & 4: Deterministic encoder, Fourier modulation & `SeasonDowBaseline` | `apps/api/sanjeh_ml/features/signal_features.py` | `DeterministicCategoryEncoder`, `add_fourier_and_modulation_features`, `add_horizon_safe_signal_features`, `SeasonDowBaseline` |
| Dual Calendar Engine: Jalali solar vs. Hijri lunar & holiday blocks | `apps/api/sanjeh_ml/features/calendar_engine.py` | `safe_jalali_to_gregorian`, `safe_hijri_to_gregorian`, `compute_calendar_features_for_date`, `_compute_holiday_blocks_for_dates`, `attach_calendar_features` |
| Theorem 4: Log-space forward-only 3-state HMM (zero Viterbi) | `apps/api/sanjeh_ml/models/causal_hmm.py` | `_logsumexp_1d`, `CausalGaussianHMM.fit`, `CausalGaussianHMM.forward_filter`, `attach_multilevel_causal_hmm` |
| Theorem 6: Zero-ERP-Egress guard, HMAC-SHA256 & causal cold-start fusion | `apps/api/sanjeh_ml/data_fabric/external_trend_feed.py` | `verify_zero_erp_egress_payload`, `sign_trend_payload`, `verify_feed_signature`, `filter_signals_causal`, `compute_cold_start_fusion_multipliers` |
| Unified 4-mode topology graph dispatcher | `apps/api/topology_engine/graph_builder.py` | `build_topology_graph` |

---

**Navigation:** [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M01 Behavioral Clustering →](./M01_Behavioral_Clustering.md)
