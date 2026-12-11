# M04: Silent Churn Hazard, Causal Gaussian HMM, Survival AFT & TreeSHAP

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
در پخش B2B، «ریزش خاموش (Silent Churn)» زمانی رخ می‌دهد که مشتری پیش از توقف کامل خرید، سهم سبد خود را به‌تدریج به رقبا منتقل کند یا فاصله بین سفارش‌هایش به‌شکل غیرعادی کش بیاید. موتور **M04** برای ایجاد **رادار ۶۰روزه ریزش خاموش** با فاصله امبارگوی $e=7$ روز، یک زنجیره مارکوف پنهان گوسی ۳وضعیتی کاملاً علّی (`CausalGaussianHMM` بدون الگوریتم ویتربی)، مدل‌های مخاطره وایبول/پواسون، رگرسیون بقای `XGBoost survival:aft` خارج‌ازفولد، مدل بیزی `PyMC-Marketing` (`Pareto/NBD + Gamma-Gamma`) و استکر رتبه‌ای کالیبره‌شده با پلات (Platt Calibration) را ترکیب کرده و دلایل ریسک را با `TreeSHAP` به برچسب‌های فارسی قابل اقدام تبدیل می‌کند.

**English:**
In B2B FMCG distribution, **silent churn** manifests weeks before total account dormancy through eroding wallet share and stretching inter-purchase intervals. **M04** powers a **60-day forward churn radar** under a strict $e=7$-day embargo by combining a strictly causal 3-state log-space `CausalGaussianHMM` forward filter (explicitly forbidding Viterbi/backward smoothing), Weibull/Poisson overdue hazard rates, out-of-fold XGBoost `survival:aft` time-to-event modeling, `PyMC-Marketing` `Pareto/NBD + Gamma-Gamma` lifetime value estimation, and a rank-averaged meta-stacker with monotone validation Platt calibration and Persian-mapped `TreeSHAP` explanations.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $i, c$ | Customer/outlet entity ($i$) and snapshot cutoff day ($c$) / مشتری و روز برش زمانی | Entity / Day | $i \in \mathcal{I},\; c \le c_{\text{val}}$ |
| $e, H$ | Label embargo ($e = 7$ days) and radar horizon ($H = 60$ days) / فاصله امبارگو و افق رادار | Days ($7$, $60$) | Fixed $(7, 60)$ |
| $k$ | Canonical HMM latent state ($0=\text{Low/Dormant}$, $1=\text{Normal}$, $2=\text{High/Active}$) / وضعیت پنهان | $\{0, 1, 2\}$ | $\mu_0 < \mu_1 < \mu_2$ |
| $\alpha_t(k)$ | Causal filtered state posterior $P(z_t = k \mid x_{1:t})$ / احتمال پیش‌روی وضعیت پنهان | $[0, 1]$, $\sum_k \alpha_t(k)=1$ | $k \in \{0,1,2\}$ |
| $A_{j,k}, \sigma_k^2$ | Transition matrix entry and floored state variance ($\sigma_k^2 \ge 0.05$) / ماتریس انتقال و واریانس | $[0,1]$, $\mathbb{R}_{\ge 0.05}$ | $j,k \in \{0,1,2\}$ |
| $x_{i,m}$ | Standardized basket log-activity observation for basket $m$ / مشاهده فعالیت سبد | $\mathbb{R}$ | $m \in \{1,\dots,M_i\}$ |
| $y_{i,c}^{\text{churn}}$ | Embargoed 60-day silent churn binary label / برچسب دودویی ریزش خاموش | $\{0, 1\}$ | $c + 67 \le c_{\text{val}}$ |
| $r_i, \lambda_i, \text{CV}_{\text{gap},i}$ | Customer recency (days), mean inter-purchase gap, and gap CV / تازگی و تغییرپذیری فاصله خرید | Days / Ratio | $i \in \mathcal{I}$ |
| $h_i^{\text{Weib}}, p_i^{\text{zero},60}$ | Weibull instantaneous overdue hazard and Poisson 60d zero-order probability / مخاطره وایبول و پواسون | $\mathbb{R}_{\ge 0}, [0,1]$ | $i \in \mathcal{I}$ |
| $\hat{T}_{\text{AFT},i}, s_i^{\text{rank}}, \hat{p}_i^{\text{cal}}$ | AFT expected survival time, rank-averaged meta-score, Platt-calibrated probability / زمان بقا و احتمال نهایی | Days / $[0,1]$ | $i \in \mathcal{I}$ |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 Strictly Causal 3-State Log-Space Forward Filter (`CausalGaussianHMM`, Zero Viterbi)
States are canonically ordered by emission mean $\mu_0 < \mu_1 < \mu_2$ with emission variance floor $\sigma_k^2 \ge \text{cov\_floor} = 0.05$. At observation $x_t$, the log-filtered posterior depends **strictly** on $x_{1:t}$:

$$\log \alpha_t(k) = \log p(x_t \mid \mu_k, \sigma_k^2) + \operatorname{logsumexp}_{j=0}^{2}\!\left(\log \alpha_{t-1}(j) + \log A_{j,k}\right) - \log Z_t$$

From $\alpha_t \in \Delta^2$, M04 derives expected latent activity $\mathbb{E}[z_t \mid x_{1:t}]$, state Shannon entropy $\mathcal{H}_t$, and one-step KL-divergence regime surprise $D_{\text{KL}}(\alpha_t \| \text{prior}_t)$ where $\text{prior}_t = A^\top \alpha_{t-1}$:

$$\mathbb{E}[z_t \mid x_{1:t}] = \sum_{k=0}^{2} \alpha_t(k)\,\mu_k, \qquad \mathcal{H}_t = -\sum_{k=0}^{2} \alpha_t(k)\ln\!\big(\alpha_t(k) + 10^{-9}\big), \qquad D_{\text{KL}}(\alpha_t \| \text{prior}_t) = \sum_{k=0}^{2} \alpha_t(k)\ln\frac{\alpha_t(k) + 10^{-9}}{\text{prior}_t(k) + 10^{-9}}$$

For customer basket sequences $m = 1, \dots, M_i$ with seasonally adjusted spend $b_{i,m}^{\text{seas}}$ and inter-basket gap $\Delta d_{i,m}$, the causal activity sequence is $x_{i,m} = \frac{\ln(b_{i,m}^{\text{seas}}+1) - \ln(\Delta d_{i,m}+1) - \mu_z}{\sigma_z}$. Macro/category panel attachments shift filtered HMM posteriors by `lag_steps >= 1`.

### 3.2 Embargoed Forward Silent Churn Label ($e=7$d, $H=60$d)
For slice cutoff $c$, training admissibility strictly enforces $c + 67 \le c_{\text{val}}$. Customer $i$ is labeled silent-churn ($y_{i,c}^{\text{churn}} = 1$) if they either place zero orders in $(c+7, c+67]$ **or** exhibit severe dual collapse in seasonally adjusted spend and category depth relative to their trailing 90-day baseline:

$$y_{i,c}^{\text{churn}} = \mathbb{I}\!\left(N_{i,(c+7,\, c+67]} = 0 \;\lor\; \left[S_{i,(c+7,\, c+67]}^{\text{seas}} < 0.20 \cdot \frac{60}{90}\,S_{i,90d} \;\land\; D_{i,(c+7,\, c+67]} < 0.35\,D_{i,90d}\right]\right)$$

### 3.3 Parametric Hazards, Out-of-Fold Survival AFT & PyMC Pareto/NBD
M04 computes Weibull and Poisson overdue hazards from trailing interpurchase regularity:

$$k_i = \operatorname{clip}\!\left(\frac{1.10}{\text{CV}_{\text{gap},i} + 0.35},\; 0.65,\; 2.5\right), \qquad h_i^{\text{Weib}} = \frac{k_i}{\lambda_i}\left(\frac{r_i + 1}{\lambda_i}\right)^{k_i - 1}, \qquad p_i^{\text{zero},60} = \exp\!\left(-60\,\frac{\text{orders}_{90d,i} + 0.5}{90}\right)$$

An out-of-fold `XGBoost` `survival:aft` regressor trains on censored interval bounds $[L_i, U_i]$:

$$[L_i, U_i] = \begin{cases} [\max(1, r_i + 1),\; \max(2, r_i + 43)], & y_{i,c}^{\text{churn}} = 1 \\ [\max(r_i + 1,\; p_{90,i} + 22),\; +\infty), & y_{i,c}^{\text{churn}} = 0 \end{cases}, \qquad \text{risk}_i^{\text{AFT}} = \frac{1}{1 + \hat{T}_{\text{AFT},i} / 45}$$

In parallel, `_fit_pymc_marketing_clv` fits MAP `ParetoNBDModel` ($p_{\text{alive},i}$) and `GammaGammaModel` ($\mathbb{E}[\text{spend}_i]$) strictly on training transactions:

$$\text{CLV}_{30,i} = p_{\text{alive},i} \cdot \mathbb{E}[N_{30,i}] \cdot \mathbb{E}[\text{spend}_i]$$

### 3.4 Rank-Averaged Meta-Stacker, Platt Calibration & TreeSHAP
Base learners (`LightGBM`, `CatBoost`, `ChurnResNetMLP`, `XGBoost AFT`, `Logistic`) are weighted with exponential recency decay $\omega_i = \exp(-0.0020 \cdot \max(0, c_{\text{eval}} - c_i))$, combined via percentile rank averaging, and calibrated on the validation slice via monotone Platt scaling ($\beta_1 > 0$):

$$s_i^{\text{rank}} = \sum_{m \in \mathcal{M}} w_m\,\frac{\operatorname{rank}(\hat{p}_{i,m}) + 0.5}{N}, \qquad \hat{p}_i^{\text{cal}} = \sigma\!\left(\beta_0 + \beta_1 \operatorname{logit}(s_i^{\text{rank}})\right), \quad \beta_1 > 0$$

Exact `shap.TreeExplainer` decomposes log-odds predictions into additive feature contributions $\hat{f}(\mathbf{x}_i) = \phi_0 + \sum_j \phi_{i,j}$ mapped to executive Persian risk explanations (`فاصله از آخرین خرید`, `تضعیف رژیم خرید پنهان HMM`, `افت شاخص CLV`).

### 3.5 Evaluation Metrics (معیارهای ارزیابی)
- **ROC-AUC & Walk-Forward Median AUC:** Discrimination over embargoed 60-day holdout slices.
- **PR-AUC:** Precision-Recall area under silent churn class imbalance.
- **Value-Weighted Recall@Top20%:** Fraction of total at-risk CLV captured in the top $20\%$ ranked risk alert cohort.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Embargo Horizon Constraint:** Every training slice $c$ strictly satisfies $c + e + H = c + 67 \le c_{\text{val}}$ (`admissible_train_mask`), ensuring zero outcome overlap with validation/test horizons.
2. **Causal Weekly Seasonal Index:** `_compute_causal_weekly_seasonal_index` computes weekly seasonality strictly using historical weeks $\le c_{\text{train}}$ without looking ahead into post-cutoff holidays.
3. **Forward-Only HMM & Out-of-Fold AFT:** `CausalGaussianHMM.forward_filter` never reads $x_{\tau}$ for $\tau > t$, panel HMM features shift by `lag_steps >= 1`, and XGBoost AFT predictions on training slices are strictly out-of-fold.

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| Log-sum-exp & 3-state causal forward filter $\log \alpha_t(k)$ (Eq. 3.1) | `apps/api/sanjeh_ml/models/causal_hmm.py` | `_logsumexp_1d`, `CausalGaussianHMM.fit`, `CausalGaussianHMM.forward_filter`, `attach_multilevel_causal_hmm` |
| Causal weekly seasonal index for spend adjustment | `apps/api/sanjeh_ml/models/m4_silent_churn.py` | `_compute_causal_weekly_seasonal_index` |
| Vectorized customer basket HMM attachment | `apps/api/sanjeh_ml/models/m4_silent_churn.py` | `_attach_vectorized_causal_hmm` |
| Embargoed 60d label, Weibull/Poisson hazards & slice features (Eq. 3.2–3.3) | `apps/api/sanjeh_ml/models/m4_silent_churn.py` | `_build_slice_features`, `build_m4_causal_slice` |
| `PyMC-Marketing` MAP `ParetoNBDModel` & `GammaGammaModel` CLV (Eq. 3.3) | `apps/api/sanjeh_ml/models/m4_silent_churn.py` | `_fit_pymc_marketing_clv` |
| Residual MLP learner, rank-averaging, Platt calibration & TreeSHAP (Eq. 3.4) | `apps/api/sanjeh_ml/models/m4_silent_churn.py` | `_ChurnResNetMLP`, `_fit_predict_churn_mlp`, `_rank_pct`, `run_m4_pipeline` |
| Customer network churn radar topology view | `apps/api/topology_engine/graph_builder.py` | `_build_network_churn_graph` |

---

**Navigation:** [← M03 Forward-Buying & Fad](./M03_Inflation_Forward_Buying_and_Fad_Separation.md) | [Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M05 Multi-Horizon Probabilistic Forecast & CQR →](./M05_MultiHorizon_Probabilistic_Forecast_and_CQR.md)
