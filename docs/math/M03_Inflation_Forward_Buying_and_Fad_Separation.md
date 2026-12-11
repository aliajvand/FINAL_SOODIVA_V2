# M03: Inflation Forward-Buying & 6–8 Week Fad vs. Sustained Trend Separation

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
در بازار ایران با تورم بالا و شوک‌های ناگهانی نرخ ارز، جهش‌های کوتاه‌مدت فروش در کالاهای انبارپذیر (مانند روغن، برنج، شوینده و کنسرو) دو منشأ کاملاً متفاوت دارند: (۱) **خرید احتیاطی/انبارکردن پیش از گرانی (Forward-Buying)** که بلافاصله با افت تقاضا (Post-Hike Dip) خنثی می‌شود، و (۲) **موج‌های زودگذر ۶ تا ۸ هفته‌ای (Short-Lived Fads)** در مقایسه با **روندهای پایدار (Sustained Trends)**. موتور **M03** با استفاده از کالاهای فاسدشدنی به‌عنوان گروه کنترل هم‌زمان، نرخ ارز آزاد علّی، مدل‌سازی افق مستقیم $H=7$، آزمون دارونمای دوره آرام (Placebo Gate $\le 3.5\%$) و بافر خط پایه ۱۲۰روزه، این سه رژیم را بدون نشت اطلاعات آینده تفکیک می‌کند تا انبار دچار موجودی راکد (Dead Stock) نشود.

**English:**
Under high inflation and abrupt FX shocks, short-term demand spikes in storable FMCG categories stem from fundamentally distinct mechanisms: (1) **inflationary forward-buying** ahead of anticipated price hikes (followed by a compensatory post-hike demand dip), and (2) **transient 6–8 week social/viral fads** versus **durable structural demand shifts**. **M03** identifies forward-buying using perishable categories as an exogenous control panel, causal FX shock windows, a direct $H=7$ forecaster, and an ex-post conservation counterfactual verified by a calm-period placebo gate ($\le 3.5\%$). In parallel, M03 runs a strictly causal 120-day rolling baseline separator (`separate_fad_vs_sustained_trend`) that isolates `SHORT_FAD_6_8W`, `SUSTAINED_TREND`, and `INFLATION_FORWARD_BUY` regimes to prevent chronic over-ordering and dead stock.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $y_t^{\text{stor}}$ | Daily aggregate sales of storable categories (`GROCERY I`, `CLEANING`, `BEVERAGES`, `PERSONAL CARE`, `HOME CARE`) / فروش روزانه کالاهای انبارپذیر | Units ($\mathbb{R}_{\ge 0}$) | $t \in \{1,\dots,T\}$ |
| $y_t^{\text{per}}$ | Daily aggregate sales of perishable control categories (`PRODUCE`, `BREAD/BAKERY`, `DAIRY`, `DELI`, `POULTRY`, `SEAFOOD`, `EGGS`) / فروش کالاهای فاسدشدنی کنترل | Units ($\mathbb{R}_{\ge 0}$) | $t \in \{1,\dots,T\}$ |
| $F_t, r_t^{\text{FX}}$ | Free-market FX rate (`fx_free`) and causal daily FX return / نرخ ارز آزاد و بازده روزانه علّی | Toman / Dimensionless | $t \ge 3$ |
| $S_t^{\text{FX}}$ | Causal FX shock indicator / نشانگر شوک ارزی | $\{0, 1\}$ | $t \in \{1,\dots,T\}$ |
| $\text{pre\_hike}_t, \text{post\_hike}_t$ | Causal pre-hike $[0,3]$d and post-hike $[4,10]$d shock windows / پنجره‌های پیش و پس از شوک | $\{0, 1\}$ | $t \ge 11$ |
| $h$ | Direct forecast horizon ($h = 7$ days) / افق پیش‌بینی مستقیم | Days ($7$) | Fixed $h=7$ |
| $\hat{y}_t^{\text{org}}, r_t$ | Counterfactual organic baseline and hoarding residual $y_t^{\text{stor}} - \hat{y}_t^{\text{org}}$ / خط پایه ارگانیک و باقیمانده | Units | $t \in \{1,\dots,T\}$ |
| $\text{fwd}_t, \text{dip}_t$ | Decomposed forward-buying pull-forward and post-hike dip / حجم پیش‌خرید و افت پساشوک | Units ($\mathbb{R}_{\ge 0}$) | $t \in \{1,\dots,T\}$ |
| $\mathcal{B}_t, \mu_t^{\text{org}}, \sigma_t^{\text{org}}$ | 120-day causal non-elevated baseline buffer, mean, and floor-bounded std / بافر پایه ۱۲۰روزه | Units | $t \in \{1,\dots,T\}$ |
| $\bar{y}_t^{(3)}, \bar{y}_t^{(6)}$ | Causal 3-day and 6-day rolling means of demand $y_t$ / میانگین متحرک ۳ و ۶ روزه علّی | Units ($\mathbb{R}_{\ge 0}$) | $t \in \{1,\dots,T\}$ |
| $L_t$ | Active elevated streak duration (days, $\le 14$d gap tolerance) / طول رشته جهش تقاضا | Days ($\mathbb{Z}_{\ge 0}$) | $t \in \{1,\dots,T\}$ |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Causal FX Shock Detection & Direct $H=7$ Shift (تشخیص شوک ارزی علّی بدون `np.roll`)
All FX returns strictly use backward shifts (never `np.roll` circular wraparound):

$$r_t^{\text{FX}} = \frac{F_{t-1} - F_{t-2}}{F_{t-2} + 10^{-6}}, \qquad S_t^{\text{FX}} = \mathbb{I}\!\left(r_t^{\text{FX}} > 0.015 \;\lor\; \text{fx\_vel}_{7d,t} > 0.032\right)$$

Pre-hike hoarding and post-hike hangover windows are defined causally via rolling maxima over $[0,3]$ and $[4,10]$ lagged days, and all direct $H=7$ forecast covariates are shifted by $h=7$:

$$\text{pre\_hike}_t = \max_{k \in [0, 3]} S_{t-k}^{\text{FX}}, \qquad \text{post\_hike}_t = \max_{k \in [4, 10]} S_{t-k}^{\text{FX}}, \qquad \text{pre\_hike}_{h,t} = \text{pre\_hike}_{t-h}, \qquad \text{post\_hike}_{h,t} = \text{post\_hike}_{t-h}$$

The same strict $h=7$ shift applies to `p_ctrl_lag_h`, `hmm_low_h`, `fx_spread_h`, and `cpi_idx_h`, alongside `SeasonDowBaseline` and `CausalGaussianHMM` fit strictly on `date <= cutoff_date`.

### 3.2 Ex-Post Counterfactual Decomposition & Conservation Law (تجزیه خلاف‌واقع و پایستگی حجم)
Fitting a ridge counterfactual baseline $\mathbf{w}_{\text{calm}}$ strictly on calm periods (no FX shock) using perishable controls and calendar harmonics $\tilde{\mathbf{x}}_t^{\text{cf}}$ yields:

$$\hat{y}_t^{\text{org}} = \max\!\left(0,\, \mathbf{w}_{\text{calm}}^\top \tilde{\mathbf{x}}_t^{\text{cf}}\right), \qquad r_t = y_t^{\text{stor}} - \hat{y}_t^{\text{org}}$$

$$\text{fwd}_t = \begin{cases} \max(0, r_t), & \text{pre\_hike}_t > 0 \;\lor\; r_t > 0.06\,\hat{y}_t^{\text{org}} \\ \max(0, 0.25\,r_t), & \text{otherwise} \end{cases}, \qquad \text{dip}_t = \begin{cases} |\min(0, r_t)|, & \text{post\_hike}_t > 0 \;\lor\; r_t < -0.05\,\hat{y}_t^{\text{org}} \\ |\min(0, 0.25\,r_t)|, & \text{otherwise} \end{cases}$$

**Conservation & Placebo Gates:**
- If total post-hike dip exceeds $1.05 \sum_t \text{fwd}_t$, dips are rescaled to preserve forward-buy mass conservation: $\text{dip}_t \leftarrow \text{dip}_t \cdot \frac{0.85 \sum_\tau \text{fwd}_\tau}{\sum_\tau \text{dip}_\tau}$.
- **Calm-Period Placebo Gate:** Across calm non-shock dates $\mathcal{T}_{\text{calm}}$, the relative counterfactual bias must satisfy $\left|\frac{1}{|\mathcal{T}_{\text{calm}}|} \sum_{t \in \mathcal{T}_{\text{calm}}} \frac{y_t^{\text{stor}} - \hat{y}_t^{\text{org}}}{\hat{y}_t^{\text{org}}}\right| \le 0.035$ ($3.5\%$).

### 3.3 Causal 6–8 Week Fad vs. Sustained Trend Separator (جداکننده موج زودگذر ۶–۸ هفته‌ای)
In `separate_fad_vs_sustained_trend`, each time step $t$ maintains a strictly historical buffer $\mathcal{B}_t$ of non-elevated observations within the past $120$ calendar days (retaining at least $10$ most recent baseline anchors), with empirical mean $\mu_t^{\text{org}} = \operatorname{mean}(\mathcal{B}_t)$ and floor-bounded standard deviation:

$$\sigma_t^{\text{org}} = \max\!\left(\operatorname{std}(\mathcal{B}_t),\; 0.14\,\mu_t^{\text{org}},\; 10^{-6}\right)$$

Using causal 3-day and 6-day rolling means $\bar{y}_t^{(3)}, \bar{y}_t^{(6)}$, the elevated surge predicate triggers iff $|\mathcal{B}_t| \ge 3$ and at least one multi-scale threshold is crossed:

$$\text{elevated}_t \iff |\mathcal{B}_t| \ge 3 \;\land\; \left[\left(\frac{\bar{y}_t^{(3)}}{\mu_t^{\text{org}}} \ge 1.32 \;\land\; \frac{\bar{y}_t^{(3)} - \mu_t^{\text{org}}}{\sigma_t^{\text{org}}} \ge 1.15\right) \;\lor\; \left(\frac{y_t}{\mu_t^{\text{org}}} \ge 1.48 \;\land\; \frac{y_t - \mu_t^{\text{org}}}{\sigma_t^{\text{org}}} \ge 1.40\right) \;\lor\; \left(\frac{\bar{y}_t^{(6)}}{\mu_t^{\text{org}}} \ge 1.28 \;\land\; \frac{\bar{y}_t^{(3)} - \mu_t^{\text{org}}}{\sigma_t^{\text{org}}} \ge 1.00\right)\right]$$

Tracking streak duration $L_t$ (tolerating gaps $\le 14$ days) with `fad_max_days = 56` and `sustained_min_days = 70`, every observation is classified causally into one of four regimes:

$$\text{Regime}_t = \begin{cases} \text{INFLATION\_FORWARD\_BUY}, & \text{fx\_shock}_t \;\land\; (y_t / \mu_t^{\text{org}} \ge 1.15) \;\land\; L_t \le 28 \\ \text{SUSTAINED\_TREND}, & \text{elevated}_t \;\land\; (L_t > 56 \;\lor\; L_t \ge 70) \\ \text{SHORT\_FAD\_6\_8W}, & \text{elevated}_t \;\land\; L_t \le 56 \\ \text{ORGANIC\_BASELINE}, & \text{otherwise} \end{cases}$$

### 3.4 Evaluation Metrics (معیارهای ارزیابی)
- **$H=7$ Direct Forecast Test WAPE & Counterfactual Placebo WAPE.**
- **Calm-Period Placebo Lift (%):** Must satisfy $|\text{lift}_{\text{calm}}| \le 3.5\%$.
- **Forward-Buy Share (%) & Post-Hike Dip Ratio (%):** $\frac{\sum \text{fwd}_t}{\sum y_t^{\text{stor}}}$ and $\frac{\sum \text{dip}_t}{\sum \text{fwd}_t}$.
- **Fad Detection Recall & Lift:** Recall on ground-truth 6–8 week fad windows and lift over baseline rate (`summarize_fad_vs_trend`).

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Zero Circular Wraparound:** No `np.roll` is used anywhere in M03; `fx_ret_lag1`, `pre_hike`, `post_hike`, and `h_lag_*` use strict backward `.shift(...)`.
2. **Horizon-Safe Covariates:** All forecasting predictors at target day $t$ are shifted by at least $h = 7$ days (`SeasonDowBaseline` and `CausalGaussianHMM` fit strictly on `date <= cutoff_date`, with HMM posteriors shifted by $h=7$).
3. **Single-Pass Causal Buffer $\mathcal{B}_t$:** `separate_fad_vs_sustained_trend` updates $\mathcal{B}_t$, $\mu_t^{\text{org}}$, $\sigma_t^{\text{org}}$, and streak length $L_t$ strictly chronologically ($t = 1, 2, \dots, T$), appending day $t$ to $\mathcal{B}_{t+1}$ only *after* classifying day $t$ when $\neg\text{elevated}_t$.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Iranian CPI & FX macro alignment ($F_t$, `cpi_index`) | `apps/api/sanjeh_ml/data_fabric/loaders.py` | `load_iran_cpi_series`, `load_iran_fx_series`, `load_iran_macro_aligned` |
| Storable vs. perishable control panel construction ($y_t^{\text{stor}}, y_t^{\text{per}}$) | `apps/api/sanjeh_ml/models/m3_forward_buying.py` | `_build_m3_raw_panel` |
| Causal FX shock $S_t^{\text{FX}}$, `pre_hike_h`, `post_hike_h` & $H=7$ features (Eq. 3.1) | `apps/api/sanjeh_ml/models/m3_forward_buying.py` | `build_m3_causal_features` |
| Counterfactual $\hat{y}_t^{\text{org}}$, $\text{fwd}_t/\text{dip}_t$ conservation & placebo gate (Eq. 3.2) | `apps/api/sanjeh_ml/models/m3_forward_buying.py` | `run_m3_pipeline` |
| Causal 120-day buffer & 6–8w Fad vs. Sustained Trend classifier (Eq. 3.3) | `apps/api/sanjeh_ml/models/m3_forward_buying.py` | `separate_fad_vs_sustained_trend`, `summarize_fad_vs_trend` |
| Demand shock topology graph view | `apps/api/topology_engine/graph_builder.py` | `_build_demand_shocks_graph` |

---

**Navigation:** [← M02 Censored Demand](./M02_Censored_Demand_and_Unfulfilled_Orders.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M04 Silent Churn & Causal HMM →](./M04_Silent_Churn_Causal_HMM.md)
