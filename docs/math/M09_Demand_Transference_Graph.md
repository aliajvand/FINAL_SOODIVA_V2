# M09: Product-Centric Demand Transference Graph, Migration Flow & 4-Driver Attribution

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
موتور **M09** یک مدل گراف **انتقال تقاضای محصول‌محور (Product-Centric Demand Transference)** است که در زمان کسری موجودی، شکاف قیمتی، کمپین یا تغییر فصلی در یک کالای مبدأ $i$، دقیقاً مشخص می‌کند چه کسری از تقاضای ازدست‌رفته به کدام کالای جایگزین $j$ منتقل می‌شود ($P(j \mid i)$) و چه کسری از شبکه خارج می‌گردد (**Walk-Away**). این موتور علاوه بر ردیابی **جریان مهاجرت حجم بازار در طول زمان** در دوره‌های شمسی، علت هر جریان انتقال را با چهار رگرسور مستقل `Ridge` در قالب **چراگرایی ۴ درایوری (`Why-Attribution`)** با قانون پایستگی صددرصدی ($\sum_{d=1}^4 w_d = 100.00\%$) تفکیک کرده و مستقیماً به حالت ۴ گراف توپولوژی متصل می‌کند.

**English:**
**M09** models **product-centric SKU-to-SKU demand transference** whenever stockouts, relative price gaps, viral/campaign surges, or seasonal shifts displace demand from a source SKU $i$ to target SKUs $j \neq i$ or out of the store (**Walk-Away**). M09 estimates a strictly causal, zero-self-loop transition matrix $P(j \mid i)$ via attribute-similarity priors shrunk toward empirical pre-cutoff migration volumes, tracks **Market Volume Migration Flow** across Jalali periods, and decomposes every transference edge and focal node using a **4-Driver Why-Attribution** model (`stockout_pct`, `price_gap_pct`, `trend_campaign_pct`, `seasonality_pct`) satisfying exact simplex conservation $\sum_{d=1}^{4} w_d = 100.00\%$.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $i, j$ | Source SKU ($i$) and target SKU ($j$) / کالای مبدأ و کالای مقصد | SKU ID | $i, j \in \mathcal{S}_{\text{top}}$ ($K \le 24$) |
| $A_{i,j}$ | Attribute-similarity prior affinity between $i$ and $j$ / شباهت ویژگی پیشین | $\mathbb{R}_{> 0}$ | $i \neq j$ |
| $\eta, \lambda_{\text{prior}}$ | Category walk-away retention cap ($\eta = 0.88$) and prior strength ($2400$) / سقف ماندگاری و قدرت پیشین | Dimensionless / Units | Scalar constants |
| $V_{i,j}^{(\le t_{\text{cut}})}, V_i$ | Pre-cutoff observed migrated units $i \to j$ and total source volume $\sum_{k\neq i} V_{i,k}$ / حجم مهاجرت مشاهده‌شده | Units ($\mathbb{R}_{\ge 0}$) | $i \neq j$ |
| $P_{i,j}, P_{i,\text{walk-away}}$ | Empirical-Bayes transition probability $P(j \mid i)$ and walk-away probability / احتمال انتقال و خروج | $[0, 1]$ | $i, j \in \mathcal{S}_{\text{top}}$ |
| $\mathbf{x}_{i \to j, t}^{\text{why}} \in \mathbb{R}^9$ | 9D causal attribution feature vector / بردار ۹ ویژگی علّی چراگرایی | Mixed real | Edge $(i \to j, t)$ |
| $r_d, w_d$ | Raw clipped Ridge driver score and conserved percentage share / سهم خام و درصد پایسته درایور | $[0, 100]\%$ | $d \in \{1, 2, 3, 4\}$ |
| $\tau$ | Jalali period bucket (`jalali_period`) / دوره زمانی شمسی | String (`YYYY/MM`) | Chronological |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Attribute-Similarity Prior & Empirical-Bayes Transition Matrix $P(j \mid i)$
For any pair $i \neq j$ enriched with `sub_group`, `category`, `price_tier`, `brand`, and `pack_size_usage` (`enrich_product_attributes`), prior substitution affinity $A_{i,j}$ rewards shared subgroup, category, price tier, cross-brand switching within category, and matching pack usage:

$$A_{i,j} = 0.05 + 3.0\,\mathbb{I}(\text{sub}_i = \text{sub}_j) + 1.5\,\mathbb{I}(\text{cat}_i = \text{cat}_j) + 0.8\,\mathbb{I}(\text{tier}_i = \text{tier}_j) + 0.5\,\mathbb{I}(\text{brand}_i \neq \text{brand}_j \land \text{cat}_i = \text{cat}_j) + 0.4\,\mathbb{I}(\text{pack}_i = \text{pack}_j)$$

With category retention cap $\eta = 0.88$ (reserving at least $12\%$ minimum walk-away mass) and prior strength $\lambda_{\text{prior}} = 12 \times 200 = 2400$ units, prior and pre-cutoff empirical probabilities blend cleanly:

$$P_{i,j}^{\text{prior}} = \eta\,\frac{A_{i,j}}{\sum_{k \neq i} A_{i,k}}, \qquad P_{i,j}^{\text{emp}} = \eta\,\frac{V_{i,j}^{(\le t_{\text{cut}})}}{\max\!\left(10^{-9},\, \sum_{k \neq i} V_{i,k}^{(\le t_{\text{cut}})}\right)}, \qquad w_i = \frac{V_i}{V_i + \lambda_{\text{prior}}}$$

$$P_{i,j} = w_i\,P_{i,j}^{\text{emp}} + (1 - w_i)\,P_{i,j}^{\text{prior}} \quad (i \neq j), \qquad P_{i,i} = 0, \qquad P_{i,\text{walk-away}} = 1 - \sum_{j \neq i} P_{i,j} \ge 1 - \eta = 0.12$$

**Matrix Invariants:**
1. Zero self-loop: $\operatorname{diag}(P) = \mathbf{0}$ (`diagonal_max <= 1e-9`).
2. Sub-stochastic conservation: $0 \le \sum_{j \neq i} P_{i,j} \le \eta < 1$ for every row $i$.

### 3.2 Causal 4-Driver Why-Attribution & Exact $100\%$ Conservation Law
Using strictly pre-cutoff training events and panel statistics (`cal_date <= cutoff_date`), `_fit_why_attribution_model` fits four independent `Ridge(alpha=5.0)` models over 9 causal features $\mathbf{x}^{\text{why}} = [\text{so\_rate}, \text{promo\_rate}, \text{fad\_rate}, \text{price\_rel}, \text{price\_gap\_ratio}, \text{src\_el}, \text{season\_sin}, \text{season\_cos}, \text{transfer\_probability}]^\top$:

$$\hat{\boldsymbol{\beta}}_d = \arg\min_{\boldsymbol{\beta}} \sum_{n \in \mathcal{E}_{\le t_{\text{cut}}}} \left(y_{n,d}^{\text{drv}} - \boldsymbol{\beta}^\top \mathbf{x}_n^{\text{why}}\right)^2 + 5.0\,\|\boldsymbol{\beta}\|_2^2, \qquad d \in \{\text{stockout}, \text{price\_gap}, \text{trend\_campaign}, \text{seasonality}\}$$

Raw clipped outputs $r_d = \operatorname{clip}(\hat{\boldsymbol{\beta}}_d^\top \mathbf{x}^{\text{why}}, 0, 100)$ are normalized (`compute_why_attribution_4driver`) with an argmax-element residual adjustment so that exact two-decimal rounding preserves $100.00\%$ conservation (enforced by `WhyAttributionDrivers.validate_sum_100`):

$$\tilde{w}_d = \operatorname{round}\!\left(\frac{r_d}{\sum_{k=1}^4 r_k}\cdot 100,\; 2\right), \qquad w_{d^*} = \operatorname{round}\!\left(\tilde{w}_{d^*} + \left(100.0 - \sum_{k=1}^4 \tilde{w}_k\right),\; 2\right), \quad d^* = \arg\max_k \tilde{w}_k \implies \sum_{d=1}^4 w_d = 100.00\%$$

### 3.3 Market Volume Migration Flow & Dual-Wing Topology Construction
`build_market_volume_migration_flow` aggregates migrated volume $V_{i \to j, \tau} = \sum_{t \in \tau} V_{i,j,t}$ and Toman value $M_{i \to j, \tau}$ by `jalali_period` $\tau$, labeling each corridor bucket with its dominant driver $\arg\max_d w_d$. `_build_demand_transference_graph` maps focal SKU $i^*$ to outbound target receivers (left wing, sorted by $P_{i^* \to j}$) and inbound donor SKUs (right wing, sorted by $P_{j \to i^*}$).

### 3.4 Evaluation Metrics (معیارهای ارزیابی)
- **`transition_matrix_valid` & `diagonal_max`:** Confirms $\max_i |P_{i,i}| \le 10^{-9}$ and $0 \le \sum_{j \neq i} P_{i,j} \le 1$.
- **`top5_receiver_hit_rate_pct`:** Out-of-sample hit rate on `ev_test` (`cal_date > cutoff_date`) checking whether the realized target SKU lies in the top-5 predicted receivers $\operatorname{Top5}(P_{i,\cdot})$.
- **`why_attribution_driver_mae_pct`, `why_attribution_sum_violations`, `dominant_driver_accuracy_pct`:** Out-of-sample driver MAE, count of $|\sum_{d=1}^4 w_d - 100| > 0.1$ (must equal $0$), and dominant-driver classification accuracy.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Pre-Cutoff Transition Matrix Estimation:** `estimate_transition_matrix(..., cutoff_date)` filters `events` strictly to `cal_date <= cutoff_date` prior to accumulating empirical volumes $V_{i,j}$.
2. **Pre-Cutoff Why-Attribution Training:** `_fit_why_attribution_model` receives only `ev_train` (`cal_date <= cutoff_date`) and `panel_train` (`cal_date <= cutoff_date`), so SKU stockout rates, promo rates, fad rates, and price relatives used for Ridge training never observe test rows.
3. **Out-of-Sample Validation Split:** `run_m9_pipeline` evaluates both `top5_receiver_hit_rate_pct` and `why_attribution_driver_mae_pct` strictly on `ev_test` (`cal_date > cutoff_date`).

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Product attribute enrichment (`sub_group`, `price_tier`, `pack_size_usage`) | `apps/api/sanjeh_ml/models/m9_demand_transference.py` | `load_benchmark_transference_inputs`, `enrich_product_attributes` |
| Prior affinity $A_{i,j}$ & empirical-Bayes transition matrix $P_{i,j}$ (Eq. 3.1) | `apps/api/sanjeh_ml/models/m9_demand_transference.py` | `estimate_transition_matrix` |
| Causal 4-driver Ridge training & batch prediction (Eq. 3.2) | `apps/api/sanjeh_ml/models/m9_demand_transference.py` | `_fit_why_attribution_model`, `_predict_why_drivers_batch` |
| Simplex normalization & $\sum w_d = 100\%$ conservation (Eq. 3.2) | `apps/api/sanjeh_ml/models/m9_demand_transference.py` | `compute_why_attribution_4driver` |
| Pydantic $100\%$ sum validator & topology DTOs | `apps/api/sanjeh_ml/contracts/schemas.py` | `WhyAttributionDrivers.validate_sum_100`, `ProductTopologyNode`, `TransferenceEdge`, `MigrationTimeBucket` |
| Market volume migration flow over Jalali periods (Sec. 3.3) | `apps/api/sanjeh_ml/models/m9_demand_transference.py` | `build_market_volume_migration_flow`, `run_m9_pipeline` |
| Mode 4 Dual-Wing demand transference topology builder | `apps/api/topology_engine/graph_builder.py` | `build_topology_graph`, `_build_demand_transference_graph` |

---

**Navigation:** [← M08 Stochastic MILP & Bundling](./M08_Stochastic_MILP_Pricing_CashFloor_and_Smart_Bundling.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M10 Regional A/B Testing & Statistical Proof →](./M10_Regional_AB_Testing_and_Statistical_Proof.md)
