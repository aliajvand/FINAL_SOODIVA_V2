# M10: Controlled Regional A/B Testing, Synthetic Control & CFO Statistical Audit

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
در شبکه‌های پخش B2B، آزمون A/B تصادفی در سطح کالا یا فروشگاه به دلیل سرریز تقاضا (Spillover) و تغییرات هم‌زمان شرایط چک و تورم نامعتبر است. موتور **M10** (`ab_experiment_engine.py`) پیش از تعمیم سراسری هر تصمیم قیمت‌گذاری یا کمپین، یک **پایلوت کنترل‌شده منطقه‌ای (Regional Controlled Pilot)** اجرا می‌کند: (۱) محاسبه حاشیه سود روزانه تعدیل‌شده با سررسید چک ($r_m = 3.5\%$ ماهانه)؛ (۲) جفت‌سازی **کنترل مصنوعی محدب (Convex Synthetic Control)** روی دوره پیشاتیمار (`cal_date < start_date`) با آزمون روندهای موازی؛ (۳) برآورد **لیفت خالص تفاضل در تفاضل (DiD) ۶۰ روزه** با **بوت‌استرپ بلوکی دایره‌ای ($B=800$)** برای محاسبه بازه اطمینان ۹۵٪ و $p$-value ممیزی CFO؛ و (۴) تلفیق با ردیابی بازده تصمیم‌های واقعی مدیران (`DecisionContextRepository`) و فید یک‌طرفه ترندهای بیرونی با گارد `Zero-ERP-Egress`.

**English:**
Randomized item-level testing in B2B distribution suffers from within-region substitution spillovers and heterogeneous credit terms. **M10** provides CFO-grade causal proof prior to national rollout via a **Controlled Regional A/B Pilot Engine**: (1) cash-adjusted daily regional margin accounting for B2B check maturities ($r_m = 0.035$/month); (2) strictly pre-treatment **Convex Synthetic Control** region pairing (`cal_date < start_date`) with OLS parallel-trends verification and disjoint spillover guard ($\mathcal{T} \cap \mathcal{C} = \emptyset$); (3) **60-day Difference-in-Differences (DiD)** net cash-margin lift with **Circular Moving-Block Bootstrap ($B=800$, block $b \le 7$)** confidence intervals and two-sided $p$-values; and (4) closed-loop ROI tracking (`DecisionContextRepository`) plus `Zero-ERP-Egress` cold-start trend fusion.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $r, \mathcal{T}, \mathcal{C}$ | Region index, disjoint treatment set, and candidate control pool / منطقه، تیمار و کنترل | Region IDs | $\mathcal{T} \cap \mathcal{C} = \emptyset$ |
| $t_0, t_1$ | Pilot `start_date` and `end_date` / تاریخ شروع و پایان پایلوت | Date | $t_1 > t_0$ |
| $\delta_{i,t}^{\text{cash}}, r_m$ | Check-maturity cash discount factor and monthly financing rate ($0.035$) / ضریب تنزیل چک | $(0, 1]$, $0.035$ | $(i, t)$ |
| $M_{r,t}^{\text{cash}}$ | Daily cash-adjusted regional net margin / حاشیه سود روزانه تعدیل‌شده نقدی منطقه | Toman ($\mathbb{R}$) | $(r, t)$ |
| $Y_t^{\text{trt}}, Y_{j,t}^{\text{ctrl}}$ | Pre-treatment indexed ($100$) daily margin for treatment and control $j$ / شاخص حاشیه سود | Index ($\mathbb{R}_{\ge 0}$) | $t < t_0$ or $t \in [t_0, t_1]$ |
| $\mathbf{w} \in \Delta^{|\mathcal{C}|-1}$ | Convex synthetic-control region weights / وزن‌های کنترل مصنوعی | $[0,1]$, $\sum_j w_j = 1$ | $j \in \mathcal{C}$ |
| $\mathbf{c}_r \in \mathbb{R}^3$ | Pre-period covariate vector $[\text{margin\%}_r, \text{avg\_maturity}_r, \text{avg\_cash\_share}_r]^\top$ / بردار هم‌متغیرها | Mixed | $r \in \mathcal{T} \cup \mathcal{C}$ |
| $\Delta_t^{\text{DiD}}, \text{Lift}_{\%}$ | Daily Synthetic-Control DiD effect and percentage net cash-margin lift / اثر DiD و درصد رشد | Index / $\%$ | $t \in [t_0, t_1]$ |
| $B, b, \text{CI}_{95}, p$ | Bootstrap draws ($800$), circular block length ($\le 7$), 95% CI, and two-sided $p$-value / بوت‌استرپ و سطح معناداری | Counts / $\%$ / $[0,1]$ | Statistical audit |
| $m_{\text{M5}}^{\text{cold}}, w_{\text{cold}}$ | Cold-start external trend multiplier and history decay weight / ضریب شروع سرد ترند | $[0.80, 1.45], [0.25, 1.0]$ | Category / SKU |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Cash-Adjusted Regional Margin with Check-Maturity Discounting (حاشیه سود تعدیل‌شده نقدی)
Using cash share $s_{i,t}^{\text{cash}} = \text{cash\_share\_pct}_{i,t} / 100$, check maturity $m_{i,t}$ (days), and monthly discount rate $r_m = 0.035$:

$$\delta_{i,t}^{\text{cash}} = s_{i,t}^{\text{cash}} + \frac{1 - s_{i,t}^{\text{cash}}}{(1 + r_m)^{m_{i,t}/30}}, \qquad M_{r,t}^{\text{cash}} = \sum_{i \in r} M_{i,t}^{\text{gross}}\,\delta_{i,t}^{\text{cash}}$$

### 3.2 Pre-Treatment Convex Synthetic Control Matching (`cal_date < start_date`)
Each region's time series is normalized so its pre-treatment mean equals $100.0$: $Y_{r,t} = \frac{M_{r,t}^{\text{cash}}}{\bar{M}_{r,\text{pre}}^{\text{cash}} + 10^{-9}} \cdot 100$. Over the strictly disjoint pool $\mathcal{C}$ ($\mathcal{T} \cap \mathcal{C} = \emptyset$), `match_regional_pairs` solves via SLSQP over the probability simplex $\Delta^{|\mathcal{C}|-1}$:

$$\min_{\mathbf{w} \ge 0,\; \sum_{j \in \mathcal{C}} w_j = 1} \;\; \frac{1}{T_{\text{pre}}} \sum_{t < t_0} \left(Y_t^{\text{trt}} - \sum_{j \in \mathcal{C}} w_j Y_{j,t}^{\text{ctrl}}\right)^2 + 0.35 \cdot \frac{1}{3} \left\|\mathbf{C}_{\text{ctrl}}\,\mathbf{w} - \mathbf{c}_{\text{trt}}\right\|_2^2$$

where $\mathbf{c}_r = [\text{margin\%}_r,\, \text{avg\_maturity}_r,\, \text{avg\_cash\_share}_r]^\top$. Synthetic counterfactual trajectory, pre-period RMSPE, propensity match score, and OLS parallel-trends check on $d_t = Y_t^{\text{trt}} - \hat{Y}_t^{\text{synth}}$ are:

$$\hat{Y}_t^{\text{synth}} = \sum_{j \in \mathcal{C}} w_j^* Y_{j,t}^{\text{ctrl}}, \qquad \text{RMSPE}_{\text{pre}} = \sqrt{\frac{1}{T_{\text{pre}}} \sum_{t < t_0} \left(Y_t^{\text{trt}} - \hat{Y}_t^{\text{synth}}\right)^2}$$

$$\text{MatchScore} = \operatorname{clip}\!\left(\exp\!\left(-\frac{\text{RMSPE}_{\text{pre}}}{85.0}\right),\; 0.55,\; 0.995\right), \qquad \text{ParallelOK} \iff \left(p_{\text{slope}} \ge 0.05 \;\lor\; |\text{slope}| < 0.15\right)$$

### 3.3 60-Day DiD Net Cash-Margin Lift & Circular Block Bootstrap Inference
Over the post-treatment pilot window $t \in [t_0, t_1]$ (e.g., $60$ days), `evaluate_regional_ab_experiment` computes the Synthetic-Control Difference-in-Differences series and net percentage lift:

$$\Delta_t^{\text{DiD}} = \left(Y_t^{\text{trt}} - \hat{Y}_t^{\text{synth}}\right) - \frac{1}{T_{\text{pre}}} \sum_{\tau < t_0} \left(Y_\tau^{\text{trt}} - \hat{Y}_\tau^{\text{synth}}\right), \qquad \text{Lift}_{\%} = \frac{\frac{1}{n_{\text{post}}} \sum_{t=t_0}^{t_1} \Delta_t^{\text{DiD}}}{\max\!\left(10^{-6},\, \frac{1}{n_{\text{post}}} \sum_{t=t_0}^{t_1} \hat{Y}_t^{\text{synth}}\right)} \times 100$$

To preserve serial autocorrelation across daily residuals, $B = 800$ circular moving-block bootstrap replicates resample contiguous blocks of length $b = \min(7, \max(1, \lfloor n_{\text{post}} / 3 \rfloor))$ modulo $n_{\text{post}}$ to form $\text{CI}_{95}$, bootstrap standard error $\text{SE}_{\text{boot}}$, $z$-statistic, two-sided $p$-value, and the **CFO Audit Verdict**:

$$\text{CI}_{95} = \left[Q_{0.025}\!\left(\{\text{Lift}_{\%}^{(m)}\}_{m=1}^B\right),\; Q_{0.975}\!\left(\{\text{Lift}_{\%}^{(m)}\}_{m=1}^B\right)\right], \qquad z = \frac{\text{Lift}_{\%}}{\max(10^{-6}, \text{SE}_{\text{boot}})}, \qquad p = 2\big(1 - \Phi(|z|)\big)$$

$$\text{Verdict} = \begin{cases} \text{PROMOTE}, & \text{Lift}_{\%} > 0 \;\land\; p < 0.05 \;\land\; \text{CI}_{95,\text{LB}} > 0 \\ \text{EXTEND\_PILOT}, & \text{Lift}_{\%} > 0 \;\land\; p \ge 0.05 \\ \text{HALT}, & \text{otherwise} \end{cases}$$

### 3.4 Decision Context ROI & One-Way Cold-Start Governance (ردیابی بازده تصمیم و فید بدون خروج ERP)
`DecisionContextRepository` tracks realized vs. expected Toman impact (`realized_roi_ratio`, `win_rate_pct`) per organization (`org_id`). Simultaneously, `external_trend_feed.py` fuses HMAC-verified, causally filtered (`observed_at <= cutoff_dt`) external signals into M5 cold-start priors with history-depth weight $w_{\text{cold}} = \operatorname{clip}((42 - \min(42, D_{\text{hist}}))/30,\, 0.25,\, 1.0)$:

$$m_{\text{M5}}^{\text{cold}} = \operatorname{clip}\!\left(1 + w_{\text{cold}} \sum_{s \in \mathcal{S}_{\text{match}}} c_s \cdot \frac{\text{strength}_s}{100},\; 0.80,\; 1.45\right), \qquad c_s = \begin{cases} 0.22, & \text{SUSTAINED\_TREND} \\ 0.06, & \text{SHORT\_FAD\_6\_8W} \end{cases}$$

dampening short 6–8 week fads by $3.67\times$ relative to sustained structural trends while enforcing zero ERP egress (`EgressGuardError`).

### 3.5 Evaluation Metrics (معیارهای ارزیابی)
- **`pre_rmspe`, `propensity_match_score`, `pre_trend_p_value`, `spillover_guard_ok`:** Pre-treatment synthetic fit quality, parallel-trends validity, and strict disjointness ($\mathcal{T} \cap \mathcal{C} = \emptyset$).
- **`cash_margin_lift_pct`, `ci_95_lower`, `ci_95_upper`, `p_value`, `verdict`:** CFO statistical audit outputs over 60-day cash-adjusted margin.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Pre-Treatment Weight Solving:** `match_regional_pairs` filters `panel_df` strictly to `cal_date < start_date` before normalizing trajectories, computing covariates, or solving SLSQP weights $\mathbf{w}^*$.
2. **Post-Horizon Upper Bound:** `evaluate_regional_ab_experiment` filters `daily` strictly to `cal_date <= end_date` and validates `end_date > start_date` and `treatment_regions ∩ control_regions == ∅`.
3. **Causal External Trend Filtering:** `filter_signals_causal` excludes any signal with `observed_at > cutoff_dt`, and `verify_zero_erp_egress_payload` guarantees no internal ERP/invoice fields leave the boundary.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Check-maturity cash discount factor $\delta_{i,t}^{\text{cash}}$ & regional margin (Eq. 3.1) | `apps/api/sanjeh_ml/models/ab_experiment_engine.py` | `_compute_daily_region_cash_margin` |
| Convex synthetic control SLSQP matching & parallel-trends OLS (Eq. 3.2) | `apps/api/sanjeh_ml/models/ab_experiment_engine.py` | `match_regional_pairs` |
| 60d DiD lift, circular block bootstrap ($B=800$) & CFO verdict (Eq. 3.3) | `apps/api/sanjeh_ml/models/ab_experiment_engine.py` | `evaluate_regional_ab_experiment`, `ABExperimentRepository` |
| Closed-loop decision ROI tracking & org isolation (Sec. 3.4) | `apps/api/repositories/decision_context_repo.py` | `DecisionContextRepository.record_realized_outcome`, `DecisionContextRepository.get_roi_summary` |
| Zero-ERP-Egress guard, HMAC-SHA256 & cold-start fusion $m_{\text{M5}}^{\text{cold}}$ (Eq. 3.4) | `apps/api/sanjeh_ml/data_fabric/external_trend_feed.py` | `verify_zero_erp_egress_payload`, `sign_trend_payload`, `verify_feed_signature`, `filter_signals_causal`, `compute_cold_start_fusion_multipliers` |

---

**Navigation:** [← M09 Demand Transference Graph](./M09_Demand_Transference_Graph.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md)
