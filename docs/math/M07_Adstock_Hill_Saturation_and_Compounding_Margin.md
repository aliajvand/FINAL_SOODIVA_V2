# M07: Adstock, Hill Saturation & 30/90/180-Day Compounding Margin

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
موتور **M07** یک مدل آمیخته بازاریابی بیزی استانی-مکانی دوهسته‌ای (`Geo-DualKernel-BayesianMMM`) است که اثر بلندمدت هزینه‌کرد ۵ کانال تبلیغاتی را با در نظر گرفتن سه پدیده واقعی بازار ایران می‌سنجد: (۱) **اثر ماندگاری تبلیغات (Adstock Carryover)** با دو هسته هندسی و وایبول و نیمه‌عمر کانال؛ (۲) **اشباع بازده نزولی (Hill Saturation)** و تعدیل تورمی سرانه مخارج تبلیغاتی؛ و (۳) **جلوکشی تقاضای انبار خانگی (Pantry Pull-Forward)** که از فروش واقعی، جریمه مصرف زودهنگام هفته‌های آتی را کسر کرده و **حاشیه سود مرکب ۳۰، ۹۰ و ۱۸۰ روزه** و زمان‌بندی ۱۲ هفته‌ای بودجه را محاسبه می‌کند.

**English:**
**M07** implements a geo-level, inflation-adjusted **Dual-Kernel Bayesian Marketing Mix Model (`Geo-DualKernel-BayesianMMM`)** over 40 geographical units and 156 weeks. Standard MMM ignores currency/price inflation in spend, conflates temporary pantry pull-forward with genuine incremental demand, and fails to separate carryover decay from diminishing returns. M07 solves these via inflation-deflated per-capita normalization, dual Geometric/Weibull adstock + Hill saturation curves, lagged pantry pull-forward penalty kernels, conjugate Bayesian Ridge posteriors informed by M6 Geo-Lift ROAS priors, **30/90/180-day compounding cohort margins**, and 12-week budget phasing.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $g, t, j$ | Geographical region ($g$), week index ($t$), marketing channel ($j$) / منطقه، هفته و کانال | Entity / Time / Channel | $g \in \{0,\dots,n_g-1\}$, $j \in \{0,\dots,4\}$ |
| $d_t^{\text{merid}}$ | Inflation/revenue-per-conversion deflator $\operatorname{clip}(\bar{r}_t / \bar{r}_0, 0.7, 1.8)$ / تعدیل‌گر تورمی | $[0.7, 1.8]$ | $t \in \{0,\dots,n_t-1\}$ |
| $y_{g,t}^{\text{norm}}, \tilde{x}_{g,t,j}$ | Train-normalized per-capita conversions and deflated spend / فروش و هزینه نرمال‌شده | Dimensionless $\ge 0$ | $(g, t, j)$ |
| $\alpha_j, s$ | Channel adstock decay rate and Weibull shape ($s=1.35$ or $1.4$) / نرخ ماندگاری و شکل وایبول | $\alpha_j \in [0.08, 0.88]$ | $j \in \{0,\dots,4\}$ |
| $\text{ec}_{50,j}, \kappa$ | Hill half-saturation ratio and slope ($\kappa = 1.5$) / نقطه نیمه‌اشباع هیل و شیب | $\text{ec}_{50,j} \in [0.35, 3.0]$ | $j \in \{0,\dots,4\}$ |
| $P_{g,t,j}^{\text{pantry}}$ | Pantry pull-forward lag kernel $0.65\tilde{x}_{g,t-1,j} + 0.35\tilde{x}_{g,t-2,j}$ / هسته جلوکشی انبار | Dimensionless | $(g, t, j)$ |
| $\Lambda_{\text{prior}}, \boldsymbol{\mu}_{\text{prior}}$ | Conjugate Bayesian Ridge prior precision diagonal and M6 prior mean / ماتریس دقت و میانگین پیشین | $\mathbb{R}^{p\times p}, \mathbb{R}^p$ | Feature vector $Z$ |
| $\hat{\beta}_j, \gamma_j^{\text{pantry}}$ | Posterior channel response and pantry pull-forward penalty coef / ضریب پاسخ و جریمه جلوکشی | $\mathbb{R}_{\ge 0}$ | $j \in \{0,\dots,4\}$ |
| $N_{30,j}, N_{90,j}, N_{180,j}$ | Net compounding cohort margin at 30, 90, and 180 days / حاشیه سود مرکب ۳۰، ۹۰ و ۱۸۰ روزه | Toman ($\mathbb{R}$) | $j \in \{0,\dots,4\}$ |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Inflation-Adjusted Per-Capita Normalization (نرمال‌سازی تورم‌زدوده سرانه)
Strictly using training weeks $t < t_{\text{cut}}$ for denominator scaling (`tr_mean_ypc`, `mean_spend_tr`), per-capita conversions and deflated per-capita channel spends are normalized as:

$$d_t^{\text{merid}} = \operatorname{clip}\!\left(\frac{\bar{r}_t}{\bar{r}_0},\; 0.7,\; 1.8\right), \qquad y_{g,t}^{\text{norm}} = \frac{(\text{conv}_{g,t} / \text{pop}_g)\cdot 10^5}{\bar{y}_{\text{tr}}^{\text{pc}} + 10^{-6}}, \qquad \tilde{x}_{g,t,j} = \frac{\text{spend}_{g,t,j} / (\text{pop}_g\,d_t^{\text{merid}})}{\bar{x}_{\text{tr},j} + 10^{-6}}$$

Causal geo controls (`geo_lag_1`, `geo_lag_4`, `geo_lag_52`, `geo_causal_ewma4`, `geo_causal_ewma12`, `stockout_supply_control`) use `.shift(1).over("geo")`, while national `CausalGaussianHMM` posteriors are fit strictly on $t < t_{\text{cut}}$ and lagged by $1$ week.

### 3.2 Dual-Kernel Adstock, Hill Saturation & Pantry Pull-Forward (ادستاک دوهسته‌ای و اشباع هیل)
Geometric adstock (`geometric_adstock`) and normalized Weibull adstock (`weibull_adstock` with $L_{\max} = 6$) capture temporal carryover:

$$A_t^{\text{geom}}(x; \alpha) = x_t + \alpha\,A_{t-1}^{\text{geom}}, \qquad A_t^{\text{Weib}}(x; \alpha, s) = \sum_{l=0}^{L_{\max}-1} \tilde{w}_l\,x_{t-l}, \quad w_l = \max(\alpha, 0.05)^{(l+1)^s - 1}, \quad \tilde{w}_l = \frac{w_l}{\sum_m w_m + 10^{-9}}$$

Hill diminishing returns saturation (`hill_saturation`, $\kappa = 1.5$) and the 2-week pantry pull-forward lag kernel are:

$$H(a; \text{ec}_{50}, \kappa) = \frac{a_+^\kappa}{a_+^\kappa + \max(\text{ec}_{50}, 10^{-6})^\kappa}, \qquad P_{g,t,j}^{\text{pantry}} = 0.65\,\tilde{x}_{g,t-1,j} + 0.35\,\tilde{x}_{g,t-2,j}$$

### 3.3 Conjugate Bayesian Ridge Posterior with M6 Priors (پسین بیزی با پیشین M6)
Design matrix $Z = [X_{\text{ctrl}},\, H(A^{\text{Weib}}),\, P^{\text{pantry}}]$ stacks geo fixed effects, seasonal harmonics ($k=1..3$ over $52$ weeks), lagged HMM/supply controls, saturated channel adstocks, and pantry pull-forward kernels. With diagonal precision $\Lambda_{\text{prior}}$ setting precision $0.05$ on geo FEs, $8.0$ on channel positive response (centered at normalized M6 ROAS priors $\boldsymbol{\mu}_{\text{M6}}$), $12.0$ on pantry pull-forward, and $1.0$ on controls:

$$\boldsymbol{\beta}_{\text{post}} = \left(Z_{\text{tr}}^\top Z_{\text{tr}} + \Lambda_{\text{prior}}\right)^{-1}\left(Z_{\text{tr}}^\top \mathbf{y}_{\text{tr}}^{\text{norm}} + \Lambda_{\text{prior}}\,\boldsymbol{\mu}_{\text{prior}}\right), \qquad \Sigma_{\text{post}} = \hat{\sigma}_{\text{tr}}^2 \left(Z_{\text{tr}}^\top Z_{\text{tr}} + \Lambda_{\text{prior}}\right)^{-1}$$

In the `Geo-DualKernel-MMM+CausalResidualLGBM` candidate, an L1 `LGBMRegressor` models training residuals $r_{\text{tr}} = y_{\text{tr}}^{\text{norm}} - Z_{\text{tr}}\boldsymbol{\beta}_{\text{post}}$ on causal geo features $\mathbf{x}_{g,t}^{\text{causal}}$ with blend weight $\lambda \in \{0, 0.25, 0.5, 0.75, 0.9\}$ tuned strictly on validation.

### 3.4 Half-Life, 30/90/180-Day Compounding Cohort Margin & 12-Week Phasing
Channel parameters $(\hat{\alpha}_j, \widehat{\text{ec}}_{50,j})$ are estimated via regularized Nelder-Mead on the training slice ($t < s_{1,t}$) minimizing MSE plus $0.05(\alpha - \alpha_{\text{prior},j})^2$, yielding adstock half-life:

$$\text{half\_life}_j = \frac{\ln 0.5}{\ln \max(\hat{\alpha}_j, 0.05)}$$

Let $S_{30,j}$ denote 30-day baseline Toman spend (`x_scale * 4.33 * n_g * 2200`), $\hat{\beta}_j = \max(0.01, \beta_{\text{post},j})$, and $\gamma_j^{\text{pantry}} = |\min(0, \beta_{\text{post},j}^{\text{pantry}})|$. Effective blended ROAS, 30-day gross margin ($0.34$), and pantry penalty are:

$$\text{ROAS}_j^{\text{eff}} = 0.55\,\text{ROAS}_j^{\text{M6}} + 0.45\,\frac{\hat{\beta}_j}{\bar{\beta} + 10^{-6}}\cdot 1.65, \qquad G_{30,j} = S_{30,j}\cdot \text{ROAS}_j^{\text{eff}}\cdot 0.34, \qquad P_j^{\text{pen}} = S_{30,j}\cdot \gamma_j^{\text{pantry}}\cdot 1.8$$

Net compounding cohort margins at **30, 90, and 180 days** incorporate carryover accumulation weighted by $\hat{\alpha}_j$ minus spend and pantry cannibalization penalties:

$$N_{30,j} = G_{30,j} - 0.35\,S_{30,j} - 0.4\,P_j^{\text{pen}}$$

$$N_{90,j} = G_{30,j}\left(1 + 0.95\,\hat{\alpha}_j\right) - 0.35\,S_{30,j} - P_j^{\text{pen}}$$

$$N_{180,j} = G_{30,j}\left(1 + 1.45\,\hat{\alpha}_j\right) - 0.35\,S_{30,j} - 1.1\,P_j^{\text{pen}}$$

Channel verdict classifies as `ارزش‌آفرین` if $N_{90,j} > 0.15\,S_{30,j}$, `سودسوز` if $N_{90,j} \le 0$, else `خنثی`. `_optimize_12w_spend_phasing` distributes budget across channels with share $w_j^{\text{ch}} \propto \max(0.05, \hat{\beta}_j(1 + \hat{\alpha}_j))$ modulated by a normalized 12-week pulsing envelope.

### 3.5 Evaluation Metrics (معیارهای ارزیابی)
- **`mmm_test_wape` (National Weekly WAPE):** Weekly aggregated conversion WAPE across all 40 geos on $t \ge s_{2,t}$.
- **`geo_panel_wape`:** Granular geo $\times$ week normalized WAPE.
- **Weekly Adaptive Walk-Forward WAPE:** Rolling refits strictly at $t < w_t$ benchmarked against `geo_causal_ewma4`.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Train-Cutoff Normalization & Encoding:** `build_m7_causal_features(..., cutoff_t_idx)` fits `DeterministicCategoryEncoder`, `tr_mean_ypc`, channel spend means, competitor z-scores, and `CausalGaussianHMM` **strictly** on `_t_idx < cutoff_t_idx`.
2. **Causal Lagged Geo & HMM Features:** Every autoregressive geo feature (`geo_lag_*`, `geo_causal_ewma*`, `stockout_supply_control`) uses `.shift(1).over("geo")`, and national HMM states are shifted forward by $1$ week (`np.concatenate([[0.33], ff[:-1]])`).
3. **Walk-Forward Refit Discipline:** In `run_m7_pipeline`, every walk-forward retrain recomputes `build_m7_causal_features(mmm_raw, cutoff_t_idx=wt)` and solves Bayesian Ridge strictly on `t_idx < wt`.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Geometric & Weibull adstock kernels (Eq. 3.2) | `apps/api/sanjeh_ml/models/m7_adstock_compounding.py` | `geometric_adstock`, `weibull_adstock` |
| Hill diminishing-returns saturation $H(a; \text{ec}_{50}, \kappa)$ (Eq. 3.2) | `apps/api/sanjeh_ml/models/m7_adstock_compounding.py` | `hill_saturation` |
| Inflation-adjusted per-capita features & causal HMM (Eq. 3.1) | `apps/api/sanjeh_ml/models/m7_adstock_compounding.py` | `build_m7_causal_features` |
| 12-week budget phasing optimization (Sec. 3.4) | `apps/api/sanjeh_ml/models/m7_adstock_compounding.py` | `_optimize_12w_spend_phasing` |
| Conjugate Bayesian Ridge, 30/90/180d compounding margin & walk-forward (Eq. 3.3–3.4) | `apps/api/sanjeh_ml/models/m7_adstock_compounding.py` | `run_m7_pipeline` |
| National latent demand regime state | `apps/api/sanjeh_ml/models/causal_hmm.py` | `CausalGaussianHMM` |

---

**Navigation:** [← M06 Causal Campaign Uplift](./M06_Causal_Campaign_Uplift.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M08 Stochastic MILP Pricing, Cash-Floor & Smart Bundling →](./M08_Stochastic_MILP_Pricing_CashFloor_and_Smart_Bundling.md)
