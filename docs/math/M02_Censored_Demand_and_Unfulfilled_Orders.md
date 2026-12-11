# M02: Censored Demand Reconstruction & Unfulfilled Order Signals

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
در نظام پخش مویرگی، فروش ثبت‌شده در ERP ($y_{s,p,t}^{\text{obs}}$) زمانی که قفسه یا انبار دچار کمبود موجودی ($I_{s,p,t}^{\text{SO}} = 1$) شود، به‌صورت **سانسور از راست (Right-Censoring / MNAR)** دچار کم‌برآوردی شدید می‌گردد. موتور **M02** تقاضای پنهان واقعی را در دو لایه بازسازی می‌کند: (۱) برون‌یابی پروفیل ساعتی فروش پیش از تمام‌شدن موجودی و رگرسیون گرادیان‌بوستینگ با تابع هزینه نامتقارن سانسورشده همراه با لنگر ترافیک هم‌فروشگاهی و (۲) **جذب سیگنال‌های تقاضای برآورده‌نشده** شامل سفارش‌های ردشده ویزیتور، سبدهای رهاشده و سفارش‌های ردشده اعتباری ($u_{s,p,t}$) تا کف فیزیکی تقاضا بدون هیچ‌گونه نقض کف ($0$ violations) تضمین شود.

**English:**
When stockouts occur ($I_{s,p,t}^{\text{SO}} = 1$), observed ERP sales $y_{s,p,t}^{\text{obs}}$ are **right-censored under Missing-Not-At-Random (MNAR)** dynamics, causing standard forecasters to under-predict true demand and perpetuate chronic under-ordering. **M02** reconstructs latent uncensored demand via (1) hierarchically shrunk 24-hour demand-share curves combined with a custom censored asymmetric pinball-smoothed LightGBM objective, peer-store traffic anchors, and 28-step floor-aware bisection recentering; and (2) **ingestion of unfulfilled order signals** (rejected visitor orders, abandoned carts, and credit-rejected orders) that enforce a strict physical demand floor with zero floor violations.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $s, p, c, t$ | Store ($s$), product/SKU ($p$), category ($c$), day ($t$) / فروشگاه، کالا، دسته، روز | Entity / Date | $(s, p, t)$ |
| $y_{s,p,t}^{\text{obs}}, y_{s,p,t}^{\text{true}}$ | Observed censored sales and latent/true uncensored demand / فروش مشاهده‌شده و تقاضای واقعی | Units ($\mathbb{R}_{\ge 0}$) | $(s, p, t)$ |
| $I_{s,p,t}^{\text{SO}}$ | Stockout censoring indicator (`stock_hour6_22_cnt > 0` or 2-day zero-streak) / نشانگر کسری موجودی | $\{0, 1\}$ | $(s, p, t)$ |
| $h, w_{c,w,h}$ | Hour of day and shrunk hourly demand share for category $c$, weekend flag $w \in \{0,1\}$ / سهم تقاضای ساعتی | $[0, 1]$, $\sum_h w_{c,w,h}=1$ | $h \in \{0,\dots,23\}$ |
| $s_{s,p,t}^{\text{in}}$ | Cumulative in-stock demand share during active hours / سهم ساعتی در دسترس‌بودن کالا | $[0.15, 1.0]$ | $(s, p, t)$ |
| $\tau_{s,t}^{\text{traffic}}$ | Same-store uncensored peer traffic multiplier / ضریب ترافیک هم‌فروشگاهی بدون سانسور | $[0.2, 4.0]$ | $(s, t)$ |
| $b_{s,p,t}^{\text{season}}$ | Causal seasonal baseline (`SeasonDowBaseline`) / خط پایه فصلی علّی | Units ($\mathbb{R}_{> 0}$) | $(s, p, t)$ |
| $z_{s,p,t}, \hat{z}_{s,p,t}$ | Log-residual target and model prediction / هدف لگاریتمی باقیمانده | $\mathbb{R}$ | $(s, p, t)$ |
| $\gamma^*$ | 28-step bisection recentering factor / ضریب بازمرکزدهی دوبخشی | $[0.78, 1.25]$ | Scalar |
| $q^{\text{rej\_vis}}, q^{\text{aband}}, q^{\text{rej\_cred}}$ | Rejected visitor orders, abandoned carts, credit-rejected orders / سفارش‌های برآورده‌نشده | Units ($\mathbb{R}_{\ge 0}$) | $(s, p, t)$ |
| $u_{s,p,t}, d_i^{\text{floor}}$ | Total unfulfilled signal sum and physical demand floor / جمع سیگنال برآورده‌نشده و کف تقاضا | Units ($\mathbb{R}_{\ge 0}$) | $i = (s,p,t)$ |
| $\hat{\kappa}_{\text{cap}}$ | Train-only capture ratio of latent excess over $u_i$ / ضریب جذب تقاضای پنهان | $[1.0, 2.0]$ | Train $\le t_{\text{cut}}$ |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Hierarchically Shrunk Hourly Curves & Traffic Anchor (منحنی ساعتی و لنگر ترافیک)
Using strictly uncensored rows ($I_{s,p,t}^{\text{SO}} = 0$) with $t \le t_{\text{cut}}$, empirical-Bayes hourly demand shares shrink category-weekend curves $\bar{\mathbf{h}}_{c,w} \in \Delta^{23}$ toward the global curve $\mathbf{w}_{\text{glob}} \in \Delta^{23}$ with prior strength $25$:

$$\mathbf{w}_{c,w} = \frac{n_{c,w}\,\bar{\mathbf{h}}_{c,w} + 25\,\mathbf{w}_{\text{glob}}}{n_{c,w} + 25}, \qquad \sum_{h=0}^{23} w_{c,w,h} = 1$$

For a day with observed in-stock hours $\mathcal{H}_{s,p,t}^{\text{in}} \subseteq \{0,\dots,23\}$ and pre-stockout sales $y_{s,p,t}^{\text{pre}}$, the in-stock share and hourly profile extrapolation are:

$$s_{s,p,t}^{\text{in}} = \operatorname{clip}\!\left(\sum_{h=0}^{23} w_{c,w,h}\,\mathbb{I}(h \in \mathcal{H}_{s,p,t}^{\text{in}}),\; 0.15,\; 1.0\right), \qquad \hat{d}_{s,p,t}^{\text{prof}} = \frac{y_{s,p,t}^{\text{pre}}}{s_{s,p,t}^{\text{in}}}$$

To stabilize deep stockouts ($s_{s,p,t}^{\text{in}} \to 0.15$), M02 computes a same-store uncensored peer traffic anchor $\tau_{s,t}^{\text{traffic}}$ using lagged 28-day baselines $\bar{y}_{s,p',t}^{(28)}$:

$$\tau_{s,t}^{\text{traffic}} = \operatorname{clip}\!\left(\frac{\sum_{p' \neq p} \mathbb{I}(\neg I_{s,p',t}^{\text{SO}})\,\frac{y_{s,p',t}^{\text{obs}}}{\bar{y}_{s,p',t}^{(28)} + 0.05}}{\max\!\left(1,\, \sum_{p' \neq p} \mathbb{I}(\neg I_{s,p',t}^{\text{SO}})\right)},\; 0.2,\; 4.0\right), \qquad \hat{a}_{s,p,t}^{\text{hybrid}} = s_{s,p,t}^{\text{in}} \hat{d}_{s,p,t}^{\text{prof}} + (1 - s_{s,p,t}^{\text{in}})\,\tau_{s,t}^{\text{traffic}}\,b_{s,p,t}^{\text{season}}$$

### 3.2 Log-Residual Target & Censored Asymmetric Pinball Objective (تابع هدف سانسورشده نامتقارن)
Target residuals and sample weights are defined relative to the causal baseline $b_{s,p,t}^{\text{season}}$:

$$z_{s,p,t} = \ln(1 + y_{s,p,t}) - \ln(1 + b_{s,p,t}^{\text{season}}), \qquad \omega_{s,p,t} = \sqrt{1 + y_{s,p,t}}$$

For LightGBM custom boosting (`run_m2_pipeline`), when an observation is stockout-censored ($I_i^{\text{SO}} = 1$) and the model predicts *above* the censored value ($\hat{z}_i > z_i$), the upward residual is **not penalized** (zero gradient), implementing right-censored survival regression with smoothed $\tanh$ gradients:

$$g_i = \begin{cases} 0, & I_i^{\text{SO}} = 1 \;\land\; (\hat{z}_i - z_i) > 0 \\ \tanh\!\big(3(\hat{z}_i - z_i)\big), & \text{otherwise} \end{cases}, \qquad h_i = \begin{cases} 0.05, & I_i^{\text{SO}} = 1 \;\land\; (\hat{z}_i - z_i) > 0 \\ \max\!\left(0.05,\; 1 - \tanh^2\!\big(3(\hat{z}_i - z_i)\big)\right), & \text{otherwise} \end{cases}$$

### 3.3 28-Step Floor-Aware Bisection Recentering (بازمرکزدهی با قید کف فیزیکی)
Let $\hat{p}_i = \max(0, (1 + b_i^{\text{season}}) e^{\hat{z}_i} - 1)$ be the raw point reconstruction. On validation mask $\mathcal{M}_{\text{val}}$, `_bisection_floor_recenter` executes 28 bisection iterations to find $\gamma^* \in [0.78, 1.25]$ solving:

$$\sum_{i \in \mathcal{M}_{\text{val}}} \max\!\left(y_i^{\text{obs}},\, \gamma \hat{p}_i\right) = \sum_{i \in \mathcal{M}_{\text{val}}} y_i^{\text{true}} \quad \Longrightarrow \quad \hat{d}_i = \max\!\left(y_i^{\text{obs}},\, \gamma^* \hat{p}_i\right) \ge y_i^{\text{obs}}$$

### 3.4 Unfulfilled Order Signal Ingestion & Zero-Violation Floor (سفارش‌های ردشده و سبد رهاشده)
In `ingest_unfulfilled_demand_signals` and `reconstruct_demand_with_unfulfilled_signals`, total unfulfilled demand and the hard physical demand floor are:

$$u_{s,p,t} = q_{s,p,t}^{\text{rej\_vis}} + q_{s,p,t}^{\text{aband}} + q_{s,p,t}^{\text{rej\_cred}}, \qquad d_i^{\text{floor}} = y_i^{\text{obs}} + u_i$$

On training rows $\mathcal{S}_{\text{tr}}$ (`cal_date <= cutoff_date`), M02 estimates the shrunk excess capture ratio $\hat{\kappa}_{\text{cap}}$ and combines it with causal signal features $\mathbf{x}_i^{\text{sig}}$ via Ridge/LightGBM predictor $\hat{f}_{\text{sig}}(\mathbf{x}_i^{\text{sig}})$:

$$\hat{\kappa}_{\text{cap}} = \operatorname{clip}\!\left(\frac{\sum_{i \in \mathcal{S}_{\text{tr}}} \max\!\left(0,\, y_i^{\text{true}} - y_i^{\text{obs}}\right)}{\max\!\left(\sum_{i \in \mathcal{S}_{\text{tr}}} u_i,\; 10^{-6}\right)},\; 1.0,\; 2.0\right), \qquad \hat{d}_i^{\text{rec}} = \max\!\left(d_i^{\text{floor}},\, \hat{f}_{\text{sig}}(\mathbf{x}_i^{\text{sig}})\right)$$

By construction, physical floor violations equal zero: $\sum_i \mathbb{I}(\hat{d}_i^{\text{rec}} < d_i^{\text{floor}} - 10^{-9}) = 0$.

### 3.5 Evaluation Metrics (معیارهای ارزیابی)
- **MNAR Recensoring WAPE & Aggregate Daily WAPE:** $\text{WAPE}$ evaluated over held-out masked/censored slices (`_simulate_mnar_slice`) and daily totals.
- **Weighted Percentage Error (WPE):** Signed relative bias $\frac{\sum (\hat{d}_i - y_i^{\text{true}})}{\sum y_i^{\text{true}}}$.
- **Demand-Sales Correlation $\rho_{\text{DS}}$:** Pearson correlation between reconstructed demand $\hat{d}_i$ and true uncensored demand $y_i^{\text{true}}$.
- **Floor Violations & Lost Sales:** Count of $\hat{d}_i^{\text{rec}} < y_i^{\text{obs}} + u_i$ (must equal $0$) and total lost sales $\sum_i \max(0, \hat{d}_i - y_i^{\text{obs}})$.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Strict `.shift(1).over(g_cols)` Lagging:** Every autoregressive lag and rolling window (`lag1_*`, `roll7_*`, `roll28_*`) in `prepare_features`, `build_m2_causal_frame`, and `ingest_unfulfilled_demand_signals` applies `.shift(1).over(["store_id", "product_id"])` (or `sku_id`), ensuring row $t$ never observes sales or stockouts from $\tau \ge t$.
2. **Train-Only Parameter Fitting:** `_learn_shrunk_hourly_curves`, `SeasonDowBaseline`, `CausalGaussianHMM`, $\hat{\kappa}_{\text{cap}}$, and `_bisection_floor_recenter` fit **exclusively** on rows with `cal_date <= cutoff_date` (or `train` mask).
3. **Zero Future Contamination of Peer Traffic:** While $\tau_{s,t}^{\text{traffic}}$ aggregates uncensored peer SKUs in store $s$ on day $t$, all baseline denominators $\bar{y}_{s,p',t}^{(28)}$ are strictly shifted by $1$ day (`roll28` with `.shift(1)`).

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Zero-sales streak stockout fallback ($I_{s,p,t}^{\text{SO}}$) | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `infer_zero_sales_streak_stockout` |
| 24-hour demand share extraction & shrunk curves $\mathbf{w}_{c,w}$ (Eq. 3.1) | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `_extract_hourly_metrics`, `_learn_shrunk_hourly_curves` |
| In-stock share $s_{s,p,t}^{\text{in}}$, traffic anchor $\tau_{s,t}^{\text{traffic}}$, hybrid anchor $\hat{a}^{\text{hybrid}}$ (Eq. 3.1) | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `_attach_hourly_and_peer_features` |
| Causal `.shift(1)` lags & feature matrix assembly | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `prepare_features`, `build_m2_causal_frame` |
| MNAR censoring mask simulation for honest validation | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `_simulate_mnar_slice` |
| 28-step floor-aware bisection recentering $\gamma^*$ (Eq. 3.3) | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `_bisection_floor_recenter` |
| Censored asymmetric pinball LGBM & residual MLP tournament (Eq. 3.2) | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `run_m2_pipeline`, `_TabularResidualMLP`, `_fit_predict_mlp` |
| Unfulfilled demand ingestion ($u_i, d_i^{\text{floor}}, \hat{\kappa}_{\text{cap}}, \hat{d}_i^{\text{rec}}$) (Eq. 3.4) | `apps/api/sanjeh_ml/models/m2_censored_demand.py` | `load_benchmark_unfulfilled_signals`, `ingest_unfulfilled_demand_signals`, `reconstruct_demand_with_unfulfilled_signals` |

---

**Navigation:** [← M01 Behavioral Clustering](./M01_Behavioral_Clustering.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M03 Inflation Forward-Buying & Fad Separation →](./M03_Inflation_Forward_Buying_and_Fad_Separation.md)
