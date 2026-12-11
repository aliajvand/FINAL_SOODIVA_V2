# M08: Stochastic MILP Pricing, Replacement Cost, Check-Maturity Cash-Floor Lock, Smart Bundling & 3-Tier Capital

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
در پخش FMCG ایران، تصمیم‌گیری قیمت‌گذاری و تخصیص سرمایه بدون لحاظ کردن هم‌زمان **بهای جایگزینی روزانه (Replacement Cost)**، **هزینه مالی چک‌های مدت‌دار (Check Maturity Financing)** و **هم‌خواری بین‌کالایی (Cannibalization)** منجر به فروش با حاشیه سود منفی واقعی و قفل‌شدن نقدینگی در کالاهای کندگردش می‌شود. موتور **M08** یک مسئله بهینه‌سازی **برنامه‌ریزی خطی عددصحیح مختلط تصادفی دومرحله‌ای (Two-Stage SAA + Rockafellar-Uryasev CVaR MILP)** را با حل‌گر `HiGHS` حل می‌کند که شامل ۵ سپر مالی است: (۱) قفل کف حاشیه سود نقدی (**Cash-Floor Lock**)، (۲) **باندل هوشمند حافظ حاشیه سود (Smart Bundling)** برای تخلیه کالاهای کندگردش پساشوک M3، (۳) **تخصیص سرمایه ۳سطحی A/B/C** (`60–70% / 20–30% / 5–15%`)، (۴) **سپر قیمت‌گذاری منصفانه** (منع قیمت‌گذاری سلیقه‌ای فردی و کریدور بین‌خوشه‌ای)، و (۵) **گارد پسین نفرین بهینه‌ساز (Optimizer's Curse Monte Carlo Guard)**.

**English:**
In inflationary B2B distribution, pricing without **daily replacement cost**, **check-maturity financing discounts**, and **cross-SKU cannibalization** erodes real cash margin and traps working capital in slow-moving inventory. **M08** solves a **Two-Stage Sample Average Approximation (SAA) + Rockafellar-Uryasev CVaR ($\alpha = 0.80$) MILP** via `highspy` enforcing five structural safeguards: (1) **Cash-Floor Lock** over replacement-adjusted margin; (2) **Margin-Safe Smart Bundling MILP** pairing slow post-M3 SKUs with anchor SKUs; (3) **3-Tier A/B/C Capital Allocation** (`A_CORE [60,70]%`, `B_EMERGING [20,30]%`, `C_SLOW_MOVING [5,15]%`); (4) **Fair Dynamic Pricing Guardrail** blocking arbitrary gouging and bounding inter-cluster price spread; and (5) a **200-draw Monte Carlo Optimizer's Curse posterior haircut**.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $s, c, o, \omega$ | SKU ($s$), pricing-zone cluster ($c$), price-ladder option ($o$), SAA scenario ($\omega$) / کالا، خوشه، پله قیمت، سناریو | Indices | $s \in \mathcal{S}$, $c \in \{0..n_c-1\}$, $\omega \in \{1..5\}$ |
| $\text{RCI}_t, \delta_{i,t}^{\text{cash}}$ | Daily replacement cost index and check-maturity cash discount factor / شاخص بهای جایگزینی و تنزیل چک | $\mathbb{R}_{>0}$, $(0, 1]$ | $(i, t)$ |
| $r_m, m_{i,t}, s_{i,t}^{\text{cash}}$ | Monthly financing rate ($0.035$), check maturity ($15..90$d), cash share / نرخ مالی، سررسید چک و سهم نقدی | Fraction / Days | $(i, t)$ |
| $\hat{\gamma}_{i,j}$ | Shrunk cross-price elasticity between driver $j$ and affected $i$ / کشش متقاطع جفت‌کالا | $[-0.35, 0.55]$ | $i \neq j \in \mathcal{S}$ |
| $x_{s,c,o}$ | Binary decision selecting price option $o$ for $(s, c)$ / متغیر دودویی انتخاب پله قیمتی | $\{0, 1\}$ | $(s, c, o)$ |
| $\delta_{s,c,o}, p_{s,c,o}$ | Relative price change $(p_{s,c,o} - p_s^{\text{base}})/p_s^{\text{base}}$ and candidate price / درصد تغییر و قیمت کاندیدا | Fraction / Toman | $(s, c, o)$ |
| $M_{s,c,o,\omega}, R_{s,c,o,\omega}$ | Scenario gross margin and revenue net of cannibalization/halo / حاشیه سود و درآمد سناریو | Toman ($\mathbb{R}$) | $(s, c, o, \omega)$ |
| $\eta, u_\omega, \lambda_{\text{CVaR}}$ | CVaR VaR threshold, shortfall slack, and risk weight ($0.18$) / آستانه و کمبود CVaR | $\mathbb{R}, \mathbb{R}_{\ge 0}, [0,1]$ | $\omega \in \{1..5\}$ |
| $\text{cap}_s, B_{\text{tot}}$ | Continuous working capital allocated to SKU $s$ and total budget / سرمایه در گردش تخصیص‌یافته | Toman ($\mathbb{R}_{\ge 0}$) | $s \in \mathcal{S}$ |
| $z_{s,a,d}$ | Binary bundling decision pairing slow SKU $s$ with anchor $a$ at discount $d$ / متغیر باندل هوشمند | $\{0, 1\}$ | $d \in \{4\%,6\%,8\%,10\%,12\%\}$ |
| $m_{\min}, \rho_{\text{spread}}, \rho_{\text{markup}}$ | Portfolio Cash-Floor margin ($0.18$), cluster spread ($0.06$), fair cost markup ($0.65$) / کف نقدی و کریدور منصفانه | Fractions | Scalar parameters |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Replacement Cost & Check-Maturity Financing Economics (بهای جایگزینی و تنزیل سررسید چک)
In `synthetic_fmcg_builder.py` and `ab_experiment_engine.py`, unit replacement cost reacts instantaneously to Iranian CPI and $35\%$ of free-market FX shocks, while B2B credit invoices with check maturity $m_{i,t} \in [15, 90]$ days and cash share $s_{i,t}^{\text{cash}} \in [0, 1]$ incur monthly financing discount $r_m = 0.035$:

$$\text{RCI}_t = 0.65\,\frac{\text{CPI}_t}{100} + 0.35\,\frac{F_t}{F_0}, \qquad \delta_{i,t}^{\text{cash}} = s_{i,t}^{\text{cash}} + \frac{1 - s_{i,t}^{\text{cash}}}{(1 + r_m)^{m_{i,t}/30}}, \qquad M_{i,t}^{\text{cash}} = \left(p_{i,t} - \text{COGS}_{i,t}^{\text{repl}}\right) q_{i,t}\,\delta_{i,t}^{\text{cash}}$$

These cash-adjusted replacement margins govern the Cash-Floor Lock across both pricing and smart bundling.

### 3.2 Train-Only Cross-Elasticity Matrix & Scenario Demand (ماتریس کشش متقاطع و تقاضای سناریوها)
Fit strictly on training weeks $\le \lfloor 0.72 w_{\max} \rfloor$ using detrended log-quantities and log-prices via zero-diagonal `ElasticNet(alpha=0.05, l1_ratio=0.5)` shrunk toward dyadic category priors:

$$\hat{\gamma}_{i,j} = 0.35\,\hat{\beta}_{i,j}^{\text{EN}} + 0.65\,\gamma_{i,j}^{\text{prior}}, \qquad \gamma_{i,i} = 0$$

clipped to $[0.10, 0.55]$ for same-subgroup substitutes (`CANNIBALIZATION`, $\gamma^{\text{prior}}=0.28$) and $[-0.35, -0.05]$ for same-category complements (`HALO`, $\gamma^{\text{prior}}=-0.15$). Over 5 M5-calibrated SAA scenarios $\omega \in \{1..5\}$ with weights $\pi_\omega = [0.15, 0.20, 0.30, 0.20, 0.15]$ and multipliers $m_\omega$, scenario sales and net margin for option $(s, c, o)$ are:

$$q_{s,c,o,\omega} = \min\!\left(\text{cap}_{s,c}^{\text{inv}},\; q_{s,c}^{\text{base}}\cdot \max(0.3, 1 + \delta_{s,c,o})^{\varepsilon_{s,c}}\cdot m_\omega\right), \qquad M_{s,c,o,\omega} = q_{s,c,o,\omega}\,(p_{s,c,o} - \text{COGS}_s) - \text{pen}_{s,c,o,\omega}^{\text{cannib}} + \text{gain}_{s,c,o,\omega}^{\text{halo}}$$

### 3.3 Two-Stage SAA + Rockafellar-Uryasev CVaR ($\alpha=0.80$) MILP Objective & Constraints
Let $\alpha_{\text{CVaR}} = 0.80$, $\lambda_{\text{CVaR}} = 0.18$, and $\Delta_{\text{ladder}} = \{-0.08, -0.05, -0.02, 0.0, 0.03, 0.06, 0.09, 0.12, 0.15\}$. `solve_price_allocation_milp` maximizes risk-adjusted expected margin plus margin-weighted capital efficiency:

$$\max_{x,\eta,u,\text{cap}} \;\; (1 - \lambda_{\text{CVaR}}) \sum_{s,c,o} \mathbb{E}_\omega[M_{s,c,o,\omega}]\,x_{s,c,o} + \lambda_{\text{CVaR}}\left(\eta - \frac{1}{1 - \alpha_{\text{CVaR}}} \sum_{\omega=1}^{5} \pi_\omega u_\omega\right) + 10^{-3}\sum_{s \in \mathcal{S}} m_s^{\text{rate}}\,\text{cap}_s$$

Subject strictly to:
1. **Discrete Price Choice:** $\displaystyle \sum_{o} x_{s,c,o} = 1 \quad \forall s \in \mathcal{S},\, c \in \{0,\dots,n_c-1\}$.
2. **Rockafellar-Uryasev CVaR Shortfall:** $\displaystyle \sum_{s,c,o} M_{s,c,o,\omega}\,x_{s,c,o} - \eta + u_\omega \ge 0, \quad u_\omega \ge 0 \quad \forall \omega \in \{1..5\}$.
3. **Portfolio Cash-Floor Margin Lock:** $\displaystyle \sum_{s,c,o} \left(\mathbb{E}_\omega[M_{s,c,o,\omega}] - m_{\min}\,\mathbb{E}_\omega[R_{s,c,o,\omega}]\right) x_{s,c,o} \ge 0$.
4. **Inter-Cluster Fairness Corridor:** $\displaystyle -\rho_{\text{spread}} \le \sum_o \delta_{s,c,o}\,x_{s,c,o} - \sum_o \delta_{s,0,o}\,x_{s,0,o} \le \rho_{\text{spread}} \quad \forall s \in \mathcal{S},\, c \ge 1$ ($\rho_{\text{spread}} = 0.06$).
5. **3-Tier A/B/C Capital Allocation:** $\displaystyle \sum_{s \in \mathcal{S}} \text{cap}_s = B_{\text{tot}}$ and tier budget corridors:

$$b_T^{\text{lo}}\,B_{\text{tot}} \le \sum_{s \in T} \text{cap}_s \le b_T^{\text{hi}}\,B_{\text{tot}}, \qquad T \in \left\{\text{A\_CORE}[60\%,70\%],\; \text{B\_EMERGING}[20\%,30\%],\; \text{C\_SLOW\_MOVING}[5\%,15\%]\right\}$$

If infeasible, the solver returns `status = "INFEASIBLE"` with exact IIS conflict diagnostics and achievable margin relaxation guidance.

### 3.4 Margin-Safe Smart Bundling MILP (`solve_smart_bundling_milp`)
Slow-moving or post-M3 stagnant SKUs $s \in \mathcal{S}_{\text{slow}}$ are paired with high-velocity anchors $a \in \mathcal{S}_{\text{anchor}}$ across discount ladder $d \in \{4\%, 6\%, 8\%, 10\%, 12\%\}$. Candidate bundle price $p_{s,a,d}^{\text{bundle}} = \operatorname{round}((p_s + p_a)(1 - d), -2)$ must strictly pass the **Cash-Floor Lock** before entering the MILP:

$$\frac{p_{s,a,d}^{\text{bundle}} - (\text{COGS}_s + \text{COGS}_a)}{p_{s,a,d}^{\text{bundle}}} \ge m_{\min}$$

Maximizing $\sum_{s,a,d} M_{s,a,d}^{\text{exp}}\,(1 + 0.35\,\text{boost}_{s,a,d})\,z_{s,a,d}$ subject to one-to-many cardinality limits:

$$\sum_{a,d} z_{s,a,d} \le 1 \quad \forall s \in \mathcal{S}_{\text{slow}}, \qquad \sum_{s,d} z_{s,a,d} \le 2 \quad \forall a \in \mathcal{S}_{\text{anchor}}, \qquad z_{s,a,d} \in \{0, 1\}$$

### 3.5 Fair Dynamic Pricing Guardrail & Optimizer's Curse Check (سپر قیمت منصفانه و گارد پسین)
Any manual or individual price override $p_s^{\text{req}}$ is audited against the replacement-cost and cluster fairness ceiling (`_evaluate_fair_pricing_overrides`):

$$p_s^{\text{ceil}} = \min\!\left(p_s^{\text{ref}}\,(1 + \rho_{\text{spread}}),\; \max\!\big(p_s^{\text{ref}},\, \text{COGS}_s\,(1 + \rho_{\text{markup}})\big)\right), \qquad p_s^{\text{req}} > p_s^{\text{ceil}} \implies \text{BLOCKED}$$

Finally, `_optimizers_curse_posterior_check` runs $M = 200$ Monte Carlo draws $\varepsilon_s^{(m)} \sim \mathcal{N}(\hat{\varepsilon}_s, \text{SE}_s^2)$ clipped to $[-3.0, -0.05]$ to compute the conservative shrunk margin lift:

$$\text{Shrunk\_Lift}_{\%} = 0.70\,\bar{L}_{\text{MC}} + 0.30\,Q_{0.10}(L_{\text{MC}})$$

### 3.6 Evaluation Metrics (معیارهای ارزیابی)
- **`solve_time_ms` & `mip_gap`:** HiGHS wall-clock solve latency ($<15\text{s}$ SLA) and optimality gap ($0.0$).
- **`net_margin_lift_pct` & `calibrated_shrunk_lift_pct`:** Expected and Optimizer's-Curse-shrunk margin lift over baseline.
- **`constraint_violations`, `cash_floor_violations`, `blocked_gouging_count`:** Hard feasibility & guardrail compliance ($0$ violations).

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Train-Only Cross-Elasticity Estimation:** `build_cross_elasticity_matrix` filters `dunnhumby` transactions strictly to `WEEK_NO <= int(max_wk * 0.72)` before running ElasticNet regressions.
2. **Causal Upstream Conditioning:** All demand baselines (`baseline_daily_p50`), elasticities (`own_price_elasticity`, `elasticity_se`), and CQR scenario quantiles (`_cqr_test_quantiles`) are supplied strictly from causal train-cutoff `M5` and `M1` artifacts.
3. **Out-of-Sample Posterior Haircut:** Optimizer's Curse Monte Carlo simulation propagates parametric uncertainty $\text{SE}_s$ independently of deterministic MILP point estimates.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Replacement cost index $\text{RCI}_t$ & check maturity panel (Eq. 3.1) | `apps/api/sanjeh_ml/data_fabric/synthetic_fmcg_builder.py` | `_build_dim_calendar_macro`, `_build_fact_fmcg_panel` |
| Check-maturity cash-discount factor $\delta_{i,t}^{\text{cash}}$ (Eq. 3.1) | `apps/api/sanjeh_ml/models/ab_experiment_engine.py` | `_compute_daily_region_cash_margin` |
| Train-only ElasticNet cross-elasticity matrix $\hat{\gamma}_{i,j}$ (Eq. 3.2) | `apps/api/sanjeh_ml/models/m8_price_allocation_opt.py` | `build_cross_elasticity_matrix` |
| 3-Tier A/B/C capital tier assignment (Eq. 3.3) | `apps/api/sanjeh_ml/models/m8_price_allocation_opt.py` | `_assign_abc_tiers` |
| Two-stage SAA + Rockafellar-Uryasev CVaR MILP (Eq. 3.3) | `apps/api/sanjeh_ml/models/m8_price_allocation_opt.py` | `solve_price_allocation_milp`, `run_m8_pipeline` |
| Margin-safe Smart Bundling MILP with Cash-Floor Lock (Eq. 3.4) | `apps/api/sanjeh_ml/models/m8_price_allocation_opt.py` | `solve_smart_bundling_milp` |
| Fair Dynamic Pricing Guardrail & Optimizer's Curse MC check (Eq. 3.5) | `apps/api/sanjeh_ml/models/m8_price_allocation_opt.py` | `_evaluate_fair_pricing_overrides`, `_optimizers_curse_posterior_check` |
| Price cannibalization topology graph | `apps/api/topology_engine/graph_builder.py` | `_build_price_cannibalization_graph` |

---

**Navigation:** [← M07 Adstock & Compounding Margin](./M07_Adstock_Hill_Saturation_and_Compounding_Margin.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M09 Demand Transference Graph →](./M09_Demand_Transference_Graph.md)
