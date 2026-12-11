# M06: Causal Campaign Uplift Estimation & Anti-Waste Discount Guardrail

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
در تخفیف‌گذاری و کمپین‌های بازاریابی، تخصیص بودجه بر اساس نرخ تبدیل خام به اشتباه مشتریانی را هدف می‌گیرد که بدون تخفیف هم خرید می‌کردند (**Sure Things**) یا در واکنش به تبلیغ ریزش می‌کنند (**Sleeping Dogs**). موتور **M06** در دو مسیر هم‌زمان، **اثر علّی خالص (CATE $\tau(x)$)** را استخراج می‌کند: (۱) مسیر RCT با گرایش درمان ثابت معلوم (منع اکید برازش مدل ML روی گرایش درمان RCT)، تابع زیان واریانس‌کاهش‌یافته Nie & Wager (`R-Loss`) با گارد `DummyRegressor` و کالیبراسیون ایزوتونیک AIPW؛ و (۲) مسیر مشاهداتی Geo-Lift برای کانال‌های تبلیغاتی همراه با **سپر ضداسراف کران پایین اطمینان ۹۵٪** که افزایش بودجه (`SCALE_UP`) را منحصراً به سودآوری کران پایین آماری مشروط می‌سازد.

**English:**
Targeting promotions by raw conversion probability wastes margin on **Sure Things** (who buy regardless) and harms retention among **Sleeping Dogs** (negative responders). **M06** estimates heterogeneous **Conditional Average Treatment Effects (CATE)** across two complementary tracks: (1) an RCT track (`Criteo 60k`) using deterministic known constant propensity (`ConstantPropensityModel`—strictly disabling ML propensity estimation on RCT arms), Nie & Wager variance-reduced R-loss with a `DummyRegressor` CV guard, cross-fitted `DRLearner` / `CausalForestDML`, and validation AIPW isotonic calibration; and (2) an observational Geo-Lift track (`Meridian 40-geo x 156-week`) enforcing an **Anti-Waste 95% CI Lower-Bound Profitability Guardrail** before approving any campaign scale-up.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $W_i, X_i$ | Disjoint prognostic confounders ($W=\{f_0,f_4,f_6,f_7,f_8,f_{10}\}$) and modifiers ($X=\{f_1,f_2,f_3,f_5,f_9,f_{11}\}$) / متغیرهای مخدوش‌گر و تعدیل‌گر | $\mathbb{R}^6, \mathbb{R}^6$ | $i \in \{1,\dots,N\}$ |
| $T_i, Y_i$ | Binary treatment indicator and realized outcome (visit/revenue) / شاخص تیمار و پیامد | $\{0, 1\}$, $\mathbb{R}$ | $i \in \{1,\dots,N\}$ |
| $e(x), p_{\text{RCT}}$ | Propensity score and known RCT treatment proportion / احتمال گرایش تیمار | $(0, 1)$ | $p_{\text{RCT}} = \bar{T}_{\text{tr}}$ |
| $\tilde{Y}_i, \tilde{T}_i, R_i, w_i^R$ | R-learner residualized outcome, residualized treatment, pseudo-outcome, and weight / شبه‌پیامد و وزن R-Loss | $\mathbb{R}, \mathbb{R}_{\ge 0}$ | $i \in \text{tr}$ |
| $\tau(x), \hat{\tau}^{\text{cal}}(x)$ | True CATE and AIPW isotonic-calibrated CATE / اثر علّی ناهمگون کالیبره‌شده | Outcome units | $x \in \mathcal{X}$ |
| $\psi_i^{\text{val}}$ | Validation Horvitz-Thompson / AIPW RCT pseudo-outcome / شبه‌پیامد ارزیابی RCT | Outcome units | $i \in \text{val}$ |
| $\text{ROAS}_j, \text{ROAS}_{95,\text{LB},j}$ | Causal channel ROAS and 95% CI lower bound / بازده علّی و کران پایین ۹۵٪ | Ratio $\ge 0$ | Channel $j \in \{0,\dots,4\}$ |
| $\text{spend}_j, \text{CI}_{95,\text{LB},j}^{\text{profit}}$ | Channel spend (Toman) and 95% lower-bound gross profit / هزینه و کف سود ۹۵٪ | Toman ($\mathbb{R}_{\ge 0}$) | Channel $j \in \{0,\dots,4\}$ |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Known Constant RCT Propensity & Variance-Reduced R-Loss (گرایش ثابت RCT و R-Loss)
On the RCT track (`60%` train, `20%` val, `20%` test), `ConstantPropensityModel` fixes the propensity deterministically to the training arm assignment rate—**never** fitting an ML classifier on $T_i$:

$$e(x) \equiv p_{\text{RCT}} = \operatorname{clip}\!\left(\frac{1}{|\mathcal{I}_{\text{tr}}|} \sum_{i \in \mathcal{I}_{\text{tr}}} T_i,\; 0.01,\; 0.99\right)$$

Using 4-fold out-of-fold nuisance outcome regressions $\hat{m}_{\text{OOF}}(W_i, X_i)$ on train, Nie & Wager's R-learner residualizes both outcome and treatment to prevent $1/(1 - p_{\text{RCT}})$ inverse-propensity variance blowup:

$$\tilde{Y}_i = Y_i - \hat{m}_{\text{OOF}}(W_i, X_i), \qquad \tilde{T}_i = T_i - p_{\text{RCT}}, \qquad R_i = \frac{\tilde{Y}_i}{\operatorname{sign}(\tilde{T}_i)\max(|\tilde{T}_i|, 10^{-3})}, \qquad w_i^R = \tilde{T}_i^2$$

A regularized `Ridge(alpha=5000.0)` CATE learner minimizes $\sum_i w_i^R (R_i - \hat{\tau}(X_i))^2$ across 4 CV folds and must strictly beat a `DummyRegressor` weighted MSE baseline (`beats_dummy_cv = True`) before cross-fitted `DRLearner` and `CausalForestDML` (`cv=3`) compete in the tournament.

### 3.2 Validation AIPW Isotonic Calibration & Top-30% Qini Uplift (کالیبراسیون ایزوتونیک و Qini)
On the held-out validation slice, unbiased RCT pseudo-outcomes $\psi_i^{\text{val}}$ train a monotonic `IsotonicRegression` calibrator $\hat{f}_{\text{iso}}$ blended conservatively ($25\% / 75\%$) with raw CATE predictions:

$$\psi_i^{\text{val}} = Y_i \left(\frac{T_i}{p_{\text{RCT}}} - \frac{1 - T_i}{1 - p_{\text{RCT}}}\right), \qquad \hat{\tau}^{\text{cal}}(x) = 0.25\,\hat{\tau}(x) + 0.75\,\hat{f}_{\text{iso}}(\hat{\tau}(x))$$

Out-of-sample ranking quality is measured via Top-30% Qini uplift over the top $k = \max(100, \lfloor 0.30\,N_{\text{eval}} \rfloor)$ scored entities $\mathcal{T}_{30}$:

$$\text{Top30\_Uplift} = \frac{\sum_{i \in \mathcal{T}_{30}} Y_i T_i}{\max(1, \sum_{i \in \mathcal{T}_{30}} T_i)} - \frac{\sum_{i \in \mathcal{T}_{30}} Y_i (1 - T_i)}{\max(1, \sum_{i \in \mathcal{T}_{30}} (1 - T_i))}$$

### 3.3 Observational Geo-Lift & Anti-Waste 95% CI Profitability Guardrail (سپر ضداسراف کمپین)
In `_estimate_observational_meridian_campaigns`, each channel $j \in \{0,\dots,4\}$ defines binary high-vs.-low spend treatment $T_{g,t,j} = \mathbb{I}(s_{g,t,j} > \operatorname{median}(s_{\cdot,\cdot,j}))$, placing all other channels $j' \neq j$ and macro/store controls inside confounder matrix $W_j$, and fits a cross-fitted trimmed `DRLearner` (`min_propensity=0.05`, `cv=3`). With incremental spend $\Delta s_j = \bar{s}_{j,T=1} - \bar{s}_{j,T=0}$ and clustered geo-panel standard error $\text{SE}_j$:

$$\text{ROAS}_j = \operatorname{clip}\!\left(\frac{\overline{\hat{\tau}}_j}{\max(1, \Delta s_j)},\; 0.25,\; 5.5\right), \qquad \text{ROAS}_{95,\text{LB},j} = \operatorname{clip}\!\left(\frac{\overline{\hat{\tau}}_j - 1.96\,\text{SE}_j}{\max(1, \Delta s_j)},\; 0.0,\; \text{ROAS}_j\right)$$

Applying the FMCG gross margin factor $0.34$, the **Anti-Waste Profitability Guardrail** gates budget expansion strictly on the 95% lower-bound incremental gross profit:

$$\text{CI}_{95,\text{LB},j}^{\text{profit}} = \text{spend}_j \cdot \text{ROAS}_{95,\text{LB},j} \cdot 0.34, \qquad \text{Verdict}_j = \begin{cases} \text{SCALE\_UP}, & \text{CI}_{95,\text{LB},j}^{\text{profit}} > \text{spend}_j \\ \text{OPTIMIZE}, & \text{GP}_j^{\text{inc}} > 0.95 \cdot \text{spend}_j \\ \text{HOLD}, & \text{ROAS}_j \ge 1.0 \\ \text{DESTRUCTIVE}, & \text{otherwise} \end{cases}$$

where $\text{GP}_j^{\text{inc}} = \text{spend}_j \cdot \text{ROAS}_j \cdot 0.34$. Channels with negative CATE ($\hat{\tau}_i < 0$) are flagged as `sleeping_dogs_pct` to suppress wasteful discounting.

### 3.4 Evaluation Metrics (معیارهای ارزیابی)
- **`top30_qini_uplift`:** Incremental conversion/outcome lift in the top $30\%$ CATE cohort.
- **`ate_visit_lift` & `ate_95ci_halfwidth`:** Average treatment effect and Wald 95% confidence interval half-width from `CausalForestDML`.
- **`tau_calibration_slope`:** Quintile calibration slope between predicted $\hat{\tau}^{\text{cal}}$ and observed RCT difference-in-means.
- **`beats_dummy_cv` & `dr_balance_passed`:** Boolean verification of R-loss signal over constant baseline and doubly robust covariate balance.
- **`persuadables_pct` / `sleeping_dogs_pct` / `sure_things_pct`:** Actionable uplift quadrant shares.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Strict Partitioning & Out-of-Fold Nuisance Estimation:** Train/Val/Test partitions (`60/20/20`) never share samples; nuisance regressions $\hat{m}_{\text{OOF}}$ and `DRLearner` / `CausalForestDML` (`cv=3`) estimate all nuisance functions strictly out-of-fold inside the training slice.
2. **Prohibition of ML Propensity Overfitting on RCT:** `ConstantPropensityModel` locks $e(x) = p_{\text{RCT}}$ using only `t_tr`, preventing spurious propensity weighting leakage from confounders $W$ on randomized experiments.
3. **Validation-Only Isotonic Calibration:** `_calibrate_tau_on_val` fits `IsotonicRegression` exclusively on `(W_va, X_va, t_va, y_va)` and evaluates `top30_qini_uplift` on untouched `X_te, t_te, y_te`.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Deterministic known RCT propensity $e(x) \equiv p_{\text{RCT}}$ (Eq. 3.1) | `apps/api/sanjeh_ml/models/m6_campaign_uplift.py` | `ConstantPropensityModel.fit`, `ConstantPropensityModel.predict`, `ConstantPropensityModel.predict_proba` |
| Validation AIPW isotonic calibration $\hat{\tau}^{\text{cal}}$ & slope (Eq. 3.2) | `apps/api/sanjeh_ml/models/m6_campaign_uplift.py` | `_calibrate_tau_on_val` |
| Out-of-sample Top-30% Qini uplift (Eq. 3.2) | `apps/api/sanjeh_ml/models/m6_campaign_uplift.py` | `_qini_uplift_top30` |
| Observational Meridian Geo-Lift DRLearner & 95% CI guardrail (Eq. 3.3) | `apps/api/sanjeh_ml/models/m6_campaign_uplift.py` | `_estimate_observational_meridian_campaigns` |
| R-loss CV guard, DRLearner/CausalForestDML tournament & metrics (Eq. 3.1–3.4) | `apps/api/sanjeh_ml/models/m6_campaign_uplift.py` | `run_m6_pipeline` |

---

**Navigation:** [← M05 Multi-Horizon Forecast](./M05_MultiHorizon_Probabilistic_Forecast_and_CQR.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M07 Adstock, Hill Saturation & Compounding Margin →](./M07_Adstock_Hill_Saturation_and_Compounding_Margin.md)
