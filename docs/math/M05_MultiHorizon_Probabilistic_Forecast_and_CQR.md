# M05: Multi-Horizon Probabilistic Forecast (`7d..365d`), PLIV-DML, Jalali/Hijri Separation & BC-ACI

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
موتور **M05** قلب پیش‌بینی تقاضای احتمالی چندافقی (`7d` تا `365d`) در سنجه است که هم‌زمان پنج مسئله پیچیده بازار ایران را حل می‌کند: (۱) **تورش هم‌زمانی قیمت (Price Endogeneity)** از طریق متغیر ابزاری دوگانه شبه‌خطی (PLIV-DML) با جمع‌شدگی بیزی منفی؛ (۲) **قفل تطبیقی عمق تاریخچه ERP** که افق‌های بلندمدت‌تر را تنها با عمق داده کافی باز می‌کند (یا `HTTP 422` برمی‌گرداند)؛ (۳) **جداسازی تقویم خورشیدی جلالی (۳۶۵.۲۵ روز) از تقویم قمری هجری (۳۵۴.۳۷ روز با شیفت سالانه ۱۰ تا ۱۲ روزه ماه رمضان و عید فطر)**؛ (۴) **شرطی‌سازی سناریوهای تورم/ارز ایران و سقوط ایمن تقویمی (`CALENDAR_ONLY_GRACEFUL_FALLBACK`)**؛ و (۵) **کالیبراسیون چندک تطبیقی CQR + BC-ACI با بازخورد تاخیری** همراه با تضمین غیرتقاطعی ($\hat{q}_{10} \le \hat{p}_{50} \le \hat{q}_{90}$)، بازشدن یکنوای افق و آشتی سلسله‌مراتبی `MinT-Shrink / PERMBU`.

**English:**
**M05** is SANJEH's multi-horizon (`7d..365d`) causal probabilistic forecasting engine solving five coupled challenges: (1) **price endogeneity** via Partial Linear Instrumental Variable Double ML (`PLIV-DML`) with Bayesian negative shrinkage and monotonic serving `init_score`; (2) **adaptive ERP history-depth gating** (`HTTP 422` enforcement when history depth is insufficient for $H \in \{7,14,30,90,180,365\}$); (3) **explicit spectral separation of Jalali solar seasonality ($365.25$d) from the 11-day-shifting Hijri lunar cycle ($354.37$d)**; (4) **Iranian CPI/FX scenario conditioning with graceful calendar-only fallback**; and (5) **horizon-adaptive Conformalized Quantile Regression with Bias-Corrected Adaptive Conformal Inference (`CQR + BC-ACI`) under delayed feedback**, coupled with `MinT-Shrink + PERMBU` hierarchical reconciliation and guaranteed non-crossing, monotonically widening uncertainty bands.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $e, g, t$ | Entity/SKU ($e$), category/group ($g$), and day ($t$) / کالا، گروه و روز | Entity / Date | $(e, g, t)$ |
| $H, d$ | Target forecast horizon and step index within horizon / افق پیش‌بینی و گام روزانه | Days | $H \in \{7,14,30,90,180,365\}$, $d \in \{1,\dots,H\}$ |
| $D_{\text{hist}}, M_{\text{hist}}$ | Available ERP history depth in days and months ($1\text{ mo} = 30.4375\text{ d}$) / عمق تاریخچه ERP | Days / Months | Scalar $\ge 0$ |
| $\hat{\varepsilon}_{\text{IV}}, \hat{\varepsilon}_{\text{shrunk}}$ | PLIV-DML own-price elasticity and shrunk Bayesian elasticity / کشش قیمتی علّی | $[-2.5, -0.35]$ | SKU / category |
| $r_p, \text{init\_score}$ | Relative price ratio $p/p_{\text{base}}$ and monotonic log-offset / نسبت قیمت و آفست علّی | Ratio / $\mathbb{R}_{\le 0}$ | $(e, t)$ |
| $\tilde{\rho}_{e,s,d}^{(2)}, b_{e,t}$ | Hierarchically shrunk Season-DOW index and causal multiplicative baseline / شاخص فصلی و خط پایه | $[0.35, 2.8]$, Units | $(e, t)$ |
| $\text{jdoy}, \text{hdoy}$ | Jalali day-of-year ($1..366$) and Hijri day-of-year ($1..355$) / روز سال شمسی و قمری | Integer | Date $t$ |
| $\Delta_{\text{Ramadan}}(y)$ | Annual Ramadan drift relative to Jalali year / شیفت سالانه رمضان نسبت به سال شمسی | Days/yr ($[-12, -10]$) | Jalali year $y$ |
| $\Delta\text{CPI}, \delta_{\text{FX}}$ | Excess YoY CPI $(\text{CPI}_{\text{YoY}}-38)/100$ and FX shock fraction / مازاد تورم و شوک ارز | Dimensionless | Scenario input |
| $s_{\text{base}}(H), g(d,H)$ | Horizon width scale and step-growth envelope / مقیاس پهنای افق و رشد گام | $\mathbb{R}_{\ge 1}$ | $d \in \{1,\dots,H\}$ |
| $\hat{b}_t, \tau_{\text{delay}}, \alpha_t$ | Delayed EMA bias, feedback delay $\tau_{\text{delay}}$, and ACI miscoverage level / بایاس تاخیری و آلفای تطبیقی | Units / Days / $[0.04, 0.38]$ | $t \in \{1,\dots,T\}$ |
| $S, W_{\text{LW}}$ | Hierarchical summing matrix and Ledoit-Wolf shrunk covariance / ماتریس جمع و کوواریانس آشتی | $\mathbb{R}^{n_{\text{tot}} \times n_b}$, $\mathbb{R}^{n_b \times n_b}$ | Hierarchy levels |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 PLIV-DML Price Elasticity & Shrunk Causal Baseline (کشش قیمتی PLIV-DML و خط پایه علّی)
On training weeks $w \le \lfloor 0.72\,w_{\max} \rfloor$, using linear-detrended log-price $\tilde{p}$, log-quantity $\tilde{q}$, and market-average log-price instrumental variable $\tilde{z}$:

$$\hat{\varepsilon}_{\text{IV}} = \frac{\operatorname{Cov}(\tilde{q}, \tilde{z})}{\operatorname{Cov}(\tilde{p}, \tilde{z})}, \qquad \hat{\varepsilon}_{\text{shrunk}} = \operatorname{clip}\!\left(\frac{n_{\text{obs}}\operatorname{clip}(\hat{\varepsilon}_{\text{IV}}, -3.2, -0.25) + 8.0 \cdot (-1.25)}{n_{\text{obs}} + 8.0},\; -2.5,\; -0.35\right)$$

Both training and serving (`predict_with_init_score`, `simulate_what_if`) share the exact causal price-response offset (`init_score`), guaranteeing strictly non-positive price-hike demand monotonicity:

$$\text{init\_score}(r_p, \varepsilon) = \min(-0.05, \varepsilon) \cdot \ln \max(0.25, r_p), \qquad \hat{y} = \max\!\left(0,\; \exp\!\big(\hat{m}(\mathbf{x}) + \text{init\_score}\big) - 1\right)$$

`SeasonDowBaseline` fits hierarchically shrunk season $\times$ day-of-week multipliers with prior strength $14.0$ and neutral default $1.0$ (never $0.0$):

$$\tilde{\rho}_{s,d}^{(1)} = \operatorname{clip}\!\left(\frac{\sum \rho_i + 14.0 \cdot 1.0}{n_{s,d} + 14.0},\; 0.35,\; 2.8\right), \qquad \tilde{\rho}_{e,s,d}^{(2)} = \operatorname{clip}\!\left(\frac{\sum \rho_i + 14.0\,\tilde{\rho}_{s,d}^{(1)}}{n_{e,s,d} + 14.0},\; 0.35,\; 2.8\right), \qquad b_{e,t} = \text{level}_{e,t}^{\text{causal}} \cdot \tilde{\rho}_{e,s(t),\text{dow}(t)}^{(2)}$$

The base learner trains on uncertainty- and recency-weighted log-residuals incorporating M2 censoring variance $\sigma_{\text{M2}}^2$:

$$z_t = \ln(1 + y_t) - \ln(1 + b_{e,t}) - \text{init\_score}_t, \qquad \omega_t^{(z)} = \frac{e^{-0.0020\,\Delta t}}{1 + \sigma_{\text{M2}}^2}\sqrt{1 + y_t}$$

### 3.2 Base 4-Stage Post-Processing & `MinT-Shrink / PERMBU` Reconciliation (پساپردازش ۴مرحله‌ای و آشتی سلسله‌مراتبی)
1. **Shrunk Empirical-Bayes Recentering (`cal_df`):** $\gamma_{\text{rec}} = \operatorname{clip}\!\left(1 + 0.30\left(\frac{\sum y_{\text{cal}}}{\sum \hat{p}_{50,\text{cal}}} - 1\right),\, 0.985,\, 1.015\right)$.
2. **Non-Crossing Quantile Sort:** $(\hat{q}_{10}, \hat{p}_{50}, \hat{q}_{90}) \leftarrow \operatorname{sort}([\hat{q}_{10}, \hat{p}_{50}, \hat{q}_{90}])$.
3. **Normalized CQR + Delayed ACI ($H=7$):** $s_i = \max\!\left(\frac{\hat{q}_{10,i}-y_i}{\delta_i}, \frac{y_i-\hat{q}_{90,i}}{\delta_i}\right)$ with $\delta_i = \max(10, \hat{q}_{90,i} - \hat{q}_{10,i})$, $\alpha_t \leftarrow \operatorname{clip}(\alpha_t + 0.04(\alpha^* - \text{err}_{t-7}), 0.02, 0.45)$.
4. **`MinT-Shrink` + `PERMBU`:** Using Ledoit-Wolf shrinkage covariance $W_{\text{LW}} = \Sigma_{\text{LedoitWolf}}(H_{\text{val}}) + 10^{-3} I$ over hierarchy summing matrix $S$:

$$\hat{\mathbf{y}}_{\text{rec}} = S\left(S^\top W_{\text{LW}}^{-1} S\right)^{-1} S^\top W_{\text{LW}}^{-1} \left(S \hat{\mathbf{y}}_b\right)$$

### 3.3 Adaptive ERP History-Depth Gating (قفل تطبیقی عمق تاریخچه ERP)
Horizon access is gated deterministically via `evaluate_horizon_availability` and enforced with `HTTP 422` in `validate_horizon_access`:

$$\text{unlocked}(H) = \mathbb{I}\!\left(D_{\text{hist}} \ge D_{\min}(H) \;\lor\; M_{\text{hist}} \ge M_{\min}(H)\right)$$

| Horizon $H$ (Days) | $7$ | $14$ | $30$ | $90$ | $180$ | $365$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Minimum History $(D_{\min}, M_{\min})$ | $(90\text{d}, 3\text{m})$ | $(90\text{d}, 3\text{m})$ | $(360\text{d}, 12\text{m})$ | $(360\text{d}, 12\text{m})$ | $(540\text{d}, 18\text{m})$ | $(1080\text{d}, 36\text{m})$ |

### 3.4 Separated Jalali Solar vs. 11-Day Hijri Lunar Decomposition (جداسازی تقویم شمسی و قمری)
Fit strictly on $t \le t_{\text{cut}}$ via Ridge regression (`fit_jalali_hijri_decomposition`), log-demand separates Solar $365.25$d harmonics from Lunar $354.37$d harmonics:

$$\ln(1 + y_{g,t}) = \beta_g^{\text{grp}} + \underbrace{\mathbf{x}_t^{\text{Jalali}\top}\boldsymbol{\beta}_J}_{\text{Solar } 365.25\text{d}} + \underbrace{\mathbf{x}_t^{\text{Hijri}\top}\boldsymbol{\beta}_H}_{\text{Lunar } 354.37\text{d}} + \underbrace{\mathbf{x}_t^{\text{DOW}\top}\boldsymbol{\beta}_W}_{\text{Weekly } 7\text{d}} + \underbrace{\mathbf{x}_t^{\text{Macro}\top}\boldsymbol{\beta}_M}_{\text{CPI/FX}} + z_{g,t}$$

where $\mathbf{x}_t^{\text{Jalali}}$ holds $k=1..4$ harmonics at $\frac{2\pi k(\text{jdoy}-1)}{365.25}$ plus Nowruz (`1..13 Farvardin`), Yalda, and Payday/Subsidy (`day >= 25 or day <= 5`) flags; and $\mathbf{x}_t^{\text{Hijri}}$ holds $k=1..3$ harmonics at $\frac{2\pi k(\text{hdoy}-1)}{354.37}$ plus Ramadan phases ($1..3$), Eid al-Fitr, post-Eid trough, and Muharram peak. The annual Ramadan solar drift satisfies:

$$\Delta_{\text{Ramadan}}(y) = (d_{\text{Ram},y} - d_{\text{Ram},y-1}) - L_{\text{solar}}(y) \in [-12, -10]\text{ days/yr}$$

verified empirically as $-10\text{d}, -11\text{d}, -11\text{d}$ across Jalali years `1401–1403`.

### 3.5 Iran CPI/FX Scenario Conditioning & Graceful Degradation (شرطی‌سازی تورم/ارز و سقوط ایمن)
When `macro_available = False`, M05 enters `CALENDAR_ONLY_GRACEFUL_FALLBACK` with neutral macro multiplier $m_{\text{macro}}(d) = 1.0$ and expanding uncertainty envelope $u_{\text{scen}}(d) = 1 + 0.14\min(1, d/90)$. When macro inputs are available, given $\Delta\text{CPI} = (\text{CPI}_{\text{YoY}} - 38)/100$ and FX shock $\delta_{\text{FX}}$:

$$m_{\text{erosion}}(d) = \exp\!\left(\operatorname{clip}\!\left(\varepsilon \cdot 0.28\left(\Delta\text{CPI} + 0.55\,\delta_{\text{FX}}\right)\frac{d}{365},\; -0.35,\; 0.22\right)\right)$$

For storable SKUs when $\delta_{\text{FX}} > 0.02$, front-loaded forward-buying and post-shock dip modulate short-term demand:

$$m_{\text{fwd}}(d) = 1 + 0.18\,\delta_{\text{FX}}\,e^{-\max(0, d-5)/8}, \qquad m_{\text{dip}}(d) = 1 - 0.06\,\delta_{\text{FX}}\,e^{-|d-20|/6}$$

### 3.6 Horizon-Adaptive Normalized CQR + Delayed-Feedback BC-ACI & Monotonic Guarantees
In `_horizon_width_scale` and `calibrate_horizon_cqr_bc_aci`, pre-conformal quantile half-widths scale strictly monotonically in both horizon $H$ and step $d \in \{1,\dots,H\}$:

$$s_{\text{base}}(H) = 1 + 0.14\ln\!\left(1 + \frac{H}{7}\right), \qquad \kappa(H) = 0.24\ln\!\left(1 + \frac{H}{7}\right), \qquad g(d, H) = \sqrt{1 + \kappa(H)\frac{d}{H}}$$

Delayed-feedback EMA bias correction ($\tau_{\text{delay}} = \max(1, \min(H, \lfloor n/5 \rfloor))$, $\lambda = 0.15$) updates only from realized observations at $t - \tau_{\text{delay}}$:

$$\hat{b}_t = (1 - \lambda)\hat{b}_{t-1} + \lambda \operatorname{clip}\!\left(y_{t-\tau_{\text{delay}}} - \hat{p}_{50,\, t-\tau_{\text{delay}}},\; \pm 0.35\,\hat{p}_{50,\, t-\tau_{\text{delay}}}\right), \qquad \hat{p}_{50,t}^{\text{bc}} = \hat{p}_{50,t} + 0.5\,\hat{b}_t$$

Normalized nonconformity scores $s_t = \max\!\left(\frac{\ell_t^{\text{pre}} - y_t}{\delta_t}, \frac{y_t - u_t^{\text{pre}}}{\delta_t}\right)$ with $\delta_t = \max(u_t^{\text{pre}} - \ell_t^{\text{pre}},\, 0.10\,\hat{p}_{50,t}^{\text{bc}},\, 1.0)$ drive the delayed ACI miscoverage update and band-width transparency ratio:

$$\alpha_t \leftarrow \operatorname{clip}\!\left(\alpha_{t-1} + 0.04\left(0.20 - \text{err}_{t-\tau_{\text{delay}}}\right),\; 0.04,\; 0.38\right), \qquad W_{\%}(t) = \frac{\hat{p}_{90,t} - \hat{p}_{10,t}}{\max(\hat{p}_{50,t}, 10^{-6})} \times 100$$

**Formal Guarantees:**
1. **Non-Crossing:** Enforced pointwise at serving via $\hat{q}_{10,t} \le \hat{p}_{50,t} \le \hat{q}_{90,t}$ (zero crossing violations).
2. **Monotonic Horizon Widening:** Since $\frac{\partial s_{\text{base}}(H)}{\partial H} > 0$ and $\frac{\partial g(d,H)}{\partial d} > 0$, calibrated relative widths satisfy $W_{\%}(H_1) \le W_{\%}(H_2)$ for $H_1 < H_2$ across `7d -> 30d -> 90d -> 180d -> 365d`.

### 3.7 Evaluation Metrics (معیارهای ارزیابی)
- **WAPE, Aggregate Daily WAPE, Walk-Forward Median WAPE, FVA, Bias** (defined in Index `00`).
- **CQR Empirical Coverage (%) & Non-Zero CQR Coverage (%):** Target $80\%$ nominal coverage for $[\hat{q}_{10}, \hat{q}_{90}]$.
- **MinT Reconciliation Gap (%):** Relative discrepancy between reconciled bottom-level sum and top-level aggregate (near $0\%$).
- **Monotonic Widening & Non-Crossing Violation Count:** Must equal $0$ across all horizons `7d..365d`.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Train-Only Elasticity, Baseline & Calendar Fit:** `estimate_pliv_dml_elasticities`, `SeasonDowBaseline`, `DeterministicCategoryEncoder`, and `fit_jalali_hijri_decomposition` fit **strictly** on rows with date/week $\le t_{\text{cut}}$.
2. **Delayed Feedback Causality in BC-ACI:** Both the EMA bias state $\hat{b}_t$ and the ACI miscoverage level $\alpha_t$ read realized ground-truth $y_{t-\tau_{\text{delay}}}$ strictly lagged by $\tau_{\text{delay}} \ge 1$ steps; at inference step $d$, no future realization is accessed.
3. **Rolling-Origin Single-Horizon Backtest:** `evaluate_rolling_origin_single_horizon` and `run_multi_horizon_rolling_backtest` enforce `origin + d <= T` and fit the Jalali/Hijri decomposition + CQR calibrator strictly on `cal_date <= origin_date`.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| PLIV-DML elasticity & Bayesian negative shrinkage (Eq. 3.1) | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `estimate_pliv_dml_elasticities` |
| Shared causal `init_score` & monotonic serving (Eq. 3.1) | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `compute_pliv_init_score`, `predict_with_init_score` |
| `MinT-Shrink` & `PERMBU` reconciliation (Eq. 3.2) | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `_mint_shrink_reconcile`, `_permbu_reconcile` |
| Causal features & full M5 base tournament pipeline | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `build_m5_causal_features`, `run_m5_pipeline` |
| Adaptive ERP history-depth unlock / `HTTP 422` gate (Sec. 3.3) | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `_resolve_history_depth`, `evaluate_horizon_availability`, `validate_horizon_access` |
| Jalali solar vs. 11d Hijri Ramadan shift decomposition (Eq. 3.4) | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `compute_ramadan_annual_shift_diagnostics`, `_build_calendar_design_matrix`, `fit_jalali_hijri_decomposition`, `predict_jalali_hijri_components` |
| Iran CPI/FX scenarios & graceful degradation (Eq. 3.5) | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `apply_iran_macro_scenario` |
| Horizon width scaling, BC-ACI, rolling backtest & What-If (Eq. 3.6) | `apps/api/sanjeh_ml/models/m5_probabilistic_forecast.py` | `_horizon_width_scale`, `calibrate_horizon_cqr_bc_aci`, `evaluate_rolling_origin_single_horizon`, `run_multi_horizon_rolling_backtest`, `simulate_adaptive_multi_horizon_forecast`, `simulate_what_if` |
| Hierarchically shrunk `SeasonDowBaseline` & encoders | `apps/api/sanjeh_ml/features/signal_features.py` | `SeasonDowBaseline`, `DeterministicCategoryEncoder`, `add_fourier_and_modulation_features`, `add_horizon_safe_signal_features` |
| Jalali/Hijri deterministic calendar engine | `apps/api/sanjeh_ml/features/calendar_engine.py` | `compute_calendar_features_for_date`, `attach_calendar_features` |

---

**Navigation:** [← M04 Silent Churn Causal HMM](./M04_Silent_Churn_Causal_HMM.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M06 Causal Campaign Uplift →](./M06_Causal_Campaign_Uplift.md)
