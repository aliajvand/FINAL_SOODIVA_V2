# M11: Regime-Aware Scale Routing, Hierarchical Reconciliation, Newsvendor Pricing, Drift & Cold-Start Twins

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
یک پلتفرم هوش مصنوعی فروش و زنجیره تأمین در مقیاس واقعی باید هم‌زمان برای استارتاپ‌های دارای داده محدود (کمتر از ۵۰ هزار ردیف یا کمتر از ۱۲ ماه سابقه) بدون بیش‌برازش، برای بنگاه‌های میانی (۵۰ هزار تا ۲ میلیون ردیف) با حداکثر دقت، و برای هلدینگ‌های کلان‌داده (بیش از ۲۰ میلیون ردیف و بیش از ۱۰ هزار SKU) بدون سرریز حافظه و در زمان واقعی عمل کند. موتور **M11** لایه‌های زیرساختی و دقت سنجه را در ۷ جزء ریاضی یکپارچه می‌سازد: (۱) **روتر رژیم حجم داده (۴ رده)** و فشرده‌سازی/کدگذاری هدف علّی `.shift(1)`؛ (۲) **موتور تقاضای متناوب ABC-XYZ** با **Croston-SBA** و **TSB**؛ (۳) **آشتی سلسله‌مراتبی MinT-Shrinkage و Middle-Out** با هم‌ترازی صددرصدی؛ (۴) **چندک سودبهینه Newsvendor ($q^*$)**؛ (۵) **پایشگر رانش PSI و تغییر رژیم Page-Hinkley**؛ (۶) **موتور شروع سرد همتایان ویژگی با کوچک‌سازی بیزی تجربی**؛ و (۷) **مقیاس‌پذیری ۱۰,۰۰۰+ SKU برای M8 (لاگرانژی دسته‌کالایی) و M9 (هرس Top-K درون‌دسته‌ای)** به‌همراه **دروازه سایه قهرمان-چالشگر**.

**English:**
Enterprise FMCG forecasting and optimization platforms must operate seamlessly across heterogeneous customer scales—preventing overfitting on small/short-history firms (`N < 50k` or `< 12m`), maximizing tournament accuracy on medium enterprises (`50k..2M`), and executing out-of-core without RAM exhaustion on holding-scale data (`> 20M` rows, `10,000+` SKUs). **M11** formalizes seven production mathematical pillars: (1) **4-Tier Regime Routing** with causal `.shift(1)` Bayesian target encoding; (2) **ABC-XYZ Intermittent Demand** via vectorized **Croston-SBA / TSB**; (3) **MinT-Shrinkage & Middle-Out Hierarchical Reconciliation**; (4) **Asymmetric Profit-Optimal Newsvendor Quantile ($q^*$)**; (5) **$O(N)$ PSI & Page-Hinkley Drift Detection**; (6) **Cosine Attribute Twin Cold-Start + Empirical Bayes Shrinkage**; and (7) **Category-Decomposed Lagrangian Relaxation for M8** + **Within-Category Sparse Top-$K$ M9 Pruning** governed by a **Champion-Challenger Shadow Gate**.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $N, H_{\text{hist}}$ | Dataset row count and history depth in days / تعداد ردیف و عمق سابقه | $\mathbb{Z}_{\ge 1}$ | Dataset profile |
| $m, \bar{y}_{\text{global}, t-1}$ | Bayesian smoothing prior and causal global mean prior up to $t-1$ / هموارسازی و میانگین کل علّی | $\mathbb{R}_{>0}, \mathbb{R}_{\ge 0}$ | Group $g$, time $t$ |
| $\text{ADI}, CV^2$ | Average Inter-Demand Interval and squared coefficient of variation / فاصله و ضریب پراکندگی | $\mathbb{R}_{\ge 1}, \mathbb{R}_{\ge 0}$ | SKU $i$ |
| $\alpha, \alpha_d, \alpha_p$ | Smoothing parameters for Croston-SBA and TSB / نرخ‌های هموارسازی متناوب | $(0, 1)$ | SKU $i$ |
| $\mathbf{S}, \mathbf{W}_h, \mathbf{G}$ | Summing matrix, residual covariance, and MinT projection matrix / ماتریس جمع و نگاشت MinT | $\mathbb{R}^{n_{\text{nodes}} \times n_b}$ | Hierarchy |
| $c_u, c_o, q_i^*$ | Unit underage margin, overage holding/spoilage cost, and critical ratio / نسبت بحرانی سود | Toman, $[0.10, 0.90]$ | SKU $i$ |
| $\text{PSI}, PH_t$ | Population Stability Index and Page-Hinkley statistic / شاخص رانش و شکست ساختاری | $\mathbb{R}_{\ge 0}$ | Feature / Residual |
| $k, \hat{y}_{\text{twin}}, n$ | Shrinkage strength ($14$), twin curve prior, and live observation count / شروع سرد بیزی | $\mathbb{R}_{>0}, \mathbb{R}_{\ge 0}, \mathbb{Z}_{\ge 0}$ | Cold-start SKU |
| $\lambda_{\text{cash}}$ | Lagrangian dual multiplier on the Cash-Floor portfolio lock / ضریب دوگان قفل کف سود | $\mathbb{R}_{\ge 0}$ | M8 Decomposition |

---

## 3. Exact Mathematical Formulations (فرمول‌بندی دقیق ریاضی)

### 3.1 Regime-Aware Data-Volume Router & Causal Target Encoding (`regime_router.py`, `memory_optimizer.py`)
Given dataset row count $N$ and history depth $H_{\text{hist}}$ (days), `route_execution_regime` assigns deterministic tier $\tau \in \{1, 2, 3, 4\}$:

$$\tau(N, H_{\text{hist}}) = \begin{cases} 4 \;(\text{HOLDING\_BIG\_DATA}), & N > 2 \times 10^7 \\ 3 \;(\text{LARGE\_ENTERPRISE}), & 2 \times 10^6 < N \le 2 \times 10^7 \\ 1 \;(\text{SMALL\_STARTUP}), & N < 5 \times 10^4 \;\lor\; H_{\text{hist}} < 360 \\ 2 \;(\text{MEDIUM\_ENTERPRISE}), & \text{otherwise} \end{cases}$$

To eliminate same-day and future target leakage in `causal_expanding_target_encode`, daily group totals $S_{g,d} = \sum_{i \in g, t_i = d} y_i$ and counts $C_{g,d}$ are strictly shifted by one calendar day before cumulative summation:

$$\hat{\mu}_{g, d}^{\text{causal}} = \frac{\left(\sum_{\tau < d} S_{g, \tau}\right) + m \cdot \bar{y}_{\text{global}, < d}}{\left(\sum_{\tau < d} C_{g, \tau}\right) + m} \in \mathcal{F}_{d-1}$$

### 3.2 ABC-XYZ Classification, Croston-SBA & TSB (`intermittent_demand.py`)
Strictly on $t \le t_0$, cumulative prior revenue shares partition SKUs into $A$ ($<80\%$), $B$ ($80\%\text{–}95\%$), and $C$ ($\ge 95\%$), while Syntetos-Boylan thresholds ($\text{ADI} = 1.32$, $CV^2 = 0.49$, or zero ratio $\ge 0.35$) route smooth/erratic ($X/Y$) SKUs to `LightGBM (Tweedie/Poisson)` and intermittent/lumpy ($Z$) SKUs to **Croston-SBA** and **TSB**:

$$\hat{y}_{i, t+1}^{\text{SBA}} = \left(1 - \frac{\alpha}{2}\right)\frac{z_{i,t}}{p_{i,t}}, \qquad \hat{y}_{i, t+1}^{\text{TSB}} = d_{i,t}\,z_{i,t}$$

where TSB updates occurrence probability every period via $d_{i,t} = d_{i,t-1} + \alpha_p (\mathbb{I}[y_{i,t} > 0] - d_{i,t-1})$ and positive demand size $z_{i,t}$ on non-zero arrivals, paired with zero-inflated Gamma quantile intervals $\hat{q}_{10} \le \hat{p}_{50} \le \hat{q}_{90}$.

### 3.3 Hierarchical Reconciliation: MinT-Shrinkage & Middle-Out (`hierarchical_reconciler.py`)
For summing matrix $\mathbf{S} \in \{0, 1\}^{n_{\text{nodes}} \times n_b}$ over `National -> Region -> Category -> SKU` and strictly historical in-sample residuals $\mathbf{R}_{\le t_0}$ yielding shrunk Ledoit-Wolf covariance $\mathbf{W}_h$, `mint_shrink_reconcile` computes the minimum-trace generalized least squares projection:

$$\mathbf{G} = \left(\mathbf{S}^\top \mathbf{W}_h^{-1} \mathbf{S}\right)^{-1} \mathbf{S}^\top \mathbf{W}_h^{-1}, \qquad \tilde{\mathbf{y}}_b = \max\!\left(\mathbf{0},\, \mathbf{G}\,\hat{\mathbf{y}}_{\text{hier}}\right), \qquad \tilde{\mathbf{y}}_{\text{hier}} = \mathbf{S}\,\tilde{\mathbf{y}}_b$$

guaranteeing additive coherence $\|\tilde{\mathbf{y}}_{\text{hier}} - \mathbf{S}\tilde{\mathbf{y}}_b\|_\infty < 10^{-6}$ across all horizons $H \in \{7,\dots,365\}$.

### 3.4 Asymmetric Profit-Optimal Newsvendor Quantile (`newsvendor.py`)
For unit selling price $P_i$, replacement cost $C_i$, holding rate $r_{\text{hold}}$, financing rate $r_{\text{fin}}$, spoilage rate $r_{\text{spoil}}$, and salvage ratio $s_{\text{salv}}$ over horizon $H$:

$$c_{u,i} = \max(10^{-6}, P_i - C_i), \qquad c_{o,i} = \max\!\left(10^{-6},\, C_i \left[(r_{\text{hold}} + r_{\text{fin}})\frac{H}{30} + (1 - s_{\text{salv}}) r_{\text{spoil}}\right]\right)$$

$$q_i^* = \operatorname{clip}\!\left(\frac{c_{u,i}}{c_{u,i} + c_{o,i}},\, 0.10,\, 0.90\right), \qquad Q_i^{\text{NV}} = \operatorname{Interp}_{\text{CQR}}\!\left(\hat{q}_{10,i}, \hat{p}_{50,i}, \hat{q}_{90,i};\, q_i^*\right)$$

### 3.5 Drift & Regime-Shift Monitor: PSI + Page-Hinkley (`drift_detector.py`)
Using reference quantile bins fit on $t \le t_0$ and sequential normalized residuals $z_t = e_t / \hat{\sigma}_0$:

$$\text{PSI} = \sum_{b=1}^{B} (p_b^{\text{curr}} - p_b^{\text{ref}}) \ln\!\left(\frac{\max(p_b^{\text{curr}}, \epsilon)}{\max(p_b^{\text{ref}}, \epsilon)}\right), \qquad PH_t = \max\!\left(m_t^+ - \min_{s \le t} m_s^+,\; \max_{s \le t} m_s^- - m_t^-\right)$$

where $m_t^{\pm} = \sum_{s=1}^t (z_s - \bar{z}_t \mp \delta)$, triggering `CRITICAL_REGIME_SHIFT` when $\max \text{PSI} \ge 0.25$ or $PH_t > \tau_{\text{PH}}$.

### 3.6 Cold-Start Attribute Twin Matching & Empirical Bayes Shrinkage (`cold_start_engine.py`)
For a new SKU with standardized attribute vector $\mathbf{a}_{\text{new}}$, cosine similarity against established catalog vectors $\mathbf{a}_j$ selects the top-$5$ Twin SKUs with normalized weights $w_j \propto \frac{1}{2}(\cos(\mathbf{a}_{\text{new}}, \mathbf{a}_j) + 1)$. Over $n \in \{0,\dots,30\}$ live sales days with prior strength $k = 14$:

$$\hat{y}_{\text{blend}}(n) = \left(\frac{n}{n + k}\,\bar{y}_{\text{live}, 1..n} + \frac{k}{n + k}\,\bar{y}_{\text{twin}}\right) \cdot s_{\text{twin}}(t)$$

### 3.7 10,000-SKU Scalability (`M8` Lagrangian & `M9` Sparse Top-$K$) + Shadow Gate
- **M9 Sparse Top-$K$:** Restricting substitution search within category blocks and pruning each row via `argpartition` to top-$K=15$ receivers reduces edge construction from $\mathcal{O}(N^2)$ to $\mathcal{O}(N K)$ while strictly enforcing $P_{i,i}=0$ and $\sum_{d=1}^4 w_d = 100.00\%$.
- **M8 Category-Decomposed Lagrangian Relaxation:** Relaxing the global Cash-Floor constraint $\sum_s (\text{margin}_s - m_{\min}\,\text{rev}_s) \ge 0$ with dual multiplier $\lambda_{\text{cash}} \ge 0$ decouples the 10,000-SKU optimization into independent vectorized category subproblems with Warm-Start dual updates and a primal Cash-Floor repair pass guaranteeing zero violations in $< 5\,\text{s}$.
- **Champion-Challenger Shadow Gate (`evaluate_champion_challenger_shadow_gate`):** A Challenger candidate is promoted if and only if schema, `VERIFIED_ZERO_LEAK`, rubric scores, SLA latency, MinT coherence, WAPE/AUC non-degradation, **and** realized Newsvendor/M8 net cash margin ($\text{Margin}_{\text{cand}} \ge \text{Margin}_{\text{champ}}$) all pass simultaneously.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Daily Shifted Target Encoding:** `causal_expanding_target_encode` groups by `[group_col, date_col]` first and applies `.shift(1)` prior to cumulative summation so neither future dates nor same-day sibling rows leak into $\hat{\mu}_{g,d}^{\text{causal}}$.
2. **Pre-Cutoff ABC-XYZ, MinT & Cold-Start Catalog:** All ABC revenue shares, Syntetos-Boylan intermittency ratios, Ledoit-Wolf residual covariances, and Twin attribute matrices use strictly observations $t \le t_0$.
3. **Reference-Locked PSI Bins:** Drift quantile edges are fit solely on the historical baseline window before scoring live/recent batches.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| 4-Tier Regime Routing $\tau(N, H_{\text{hist}})$ & DuckDB Out-of-Core Rollup | `apps/api/sanjeh_ml/core/regime_router.py` | `profile_dataset_for_routing`, `route_execution_regime`, `run_tier1_regularized_baselines`, `run_tier4_duckdb_out_of_core_rollup` |
| Downcasting, Polars Streaming & Causal Target Encoding $\hat{\mu}_{g,d}^{\text{causal}}$ | `apps/api/sanjeh_ml/core/memory_optimizer.py` | `collect_lazy_streaming`, `downcast_polars_frame`, `causal_expanding_target_encode` |
| ABC-XYZ Classification, Croston-SBA & TSB | `apps/api/sanjeh_ml/models/intermittent_demand.py` | `classify_abc_xyz_strict_causal`, `croston_sba_forecast_batch`, `tsb_forecast_batch`, `zero_inflated_quantile_intervals`, `route_and_forecast_abc_xyz` |
| MinT-Shrinkage & Middle-Out Reconciliation ($\mathbf{G}, \tilde{\mathbf{y}}_{\text{hier}}$) | `apps/api/sanjeh_ml/core/hierarchical_reconciler.py` | `build_summing_matrix`, `mint_shrink_reconcile`, `middle_out_reconcile`, `verify_hierarchy_coherence` |
| Newsvendor Critical Ratio $q^*$ & Realized Profit | `apps/api/sanjeh_ml/core/newsvendor.py` | `compute_newsvendor_critical_ratio`, `interpolate_cqr_quantile_demand`, `evaluate_newsvendor_realized_profit`, `build_sku_newsvendor_plan` |
| PSI & Page-Hinkley Regime-Shift Detector | `apps/api/sanjeh_ml/mlops/drift_detector.py` | `compute_psi`, `page_hinkley_test`, `detect_drift_and_regime_shift`, `evaluate_live_drift_status` |
| Cold-Start Twin Matching & Empirical Bayes Shrinkage | `apps/api/sanjeh_ml/models/cold_start_engine.py` | `match_attribute_twins`, `empirical_bayes_cold_start_blend`, `forecast_cold_start_sku` |
| 10k-SKU M8 Lagrangian & M9 Sparse Top-$K$ | `apps/api/sanjeh_ml/models/m8_price_allocation_opt.py`, `m9_demand_transference.py` | `solve_price_allocation_decomposed_lagrangian`, `build_sparse_topk_transference_graph` |
| Fast Refit & Champion-Challenger Shadow Gate | `apps/api/sanjeh_ml/mlops/retrain_manager.py` | `evaluate_champion_challenger_shadow_gate`, `RetrainManager._run_fast_refit_staging` |

---

**Navigation:** [← M10 Regional A/B Testing](./M10_Regional_AB_Testing_and_Statistical_Proof.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md)
