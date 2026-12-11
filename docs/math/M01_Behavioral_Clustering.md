# M01: Behavioral Clustering & Monthly Cluster Migration Matrix

> **Parent Index:** [00_Math_Index_and_AntiLeakage_Proofs.md](./00_Math_Index_and_AntiLeakage_Proofs.md)

---

## 1. Problem Statement (بیانیه مسئله — فارسی و انگلیسی)

**فارسی:**
موتور **M01** مسئول خوشه‌بندی رفتاری مشتریان و فروشگاه‌های B2B/خرده‌فروشی بر پایه بردارهای رفتاری تورم‌زدایی‌شده و نرخ‌نرمال‌شده است تا به جای برچسب‌های ایستا، **احتمال عضویت نرم (Soft Membership)** در $K=5$ ناحیه قیمتی کانونیک و **ماتریس مهاجرت ماهانه (۴ هفته‌ای)** بین خوشه‌ها را به‌صورت کاملاً علّی محاسبه کند. چالش اصلی در داده‌های تورمی آن است که بدون هم‌ترازی مجارستانی مراکز خوشه (Hungarian Alignment) و نرمال‌سازی زمانی نسبت به $w \le w_{\text{split}}$، جابه‌جایی اسمی فروش با تغییر رفتار واقعی مشتری اشتباه گرفته می‌شود و برچسب خوشه‌ها در پنجره‌های زمانی دچار جابه‌جایی (Label Switching) می‌گردد.

**English:**
**M01** segments customers and retail outlets using CPI-deflated, observation-rate-normalized behavioral features into $K=5$ canonical pricing zones with **soft membership probabilities** and a **strictly causal monthly (4-week) cluster migration matrix**. In inflationary FMCG panels, naive clustering conflates nominal price escalation with genuine behavioral upgrades and suffers from centroid label-switching across retraining periods. M01 eliminates both failure modes via train-only Yeo-Johnson manifold fitting (`PCA` / `UMAP`), Hungarian optimal centroid alignment, and causal sliding-window migration tracking.

---

## 2. Notation Table (جدول نمادها)

| Symbol | Definition (EN / FA) | Unit / Domain | Index Set |
| :--- | :--- | :--- | :--- |
| $i$ | Customer/outlet entity (`household_key`), `order_freq >= 4`, top $N \le 600$ / شناسه مشتری یا فروشگاه | Entity ID | $i \in \{1, \dots, N\}$ |
| $w, w_{\text{split}}$ | Week index (`WEEK_NO`) and train cutoff $w_{\text{split}} = \lfloor 0.72 w_{\max} \rfloor$ / شماره هفته و مرز آموزش | Weeks ($\mathbb{Z}_{\ge 1}$) | $w \in \{1, \dots, w_{\max}\}$ |
| $\text{CPI}_w$ | Weekly unit-price deflator $\bar{p}_w / \bar{p}_{w_0}$ / شاخص تعدیل تورم هفتگی | Dimensionless $> 0$ | $w \ge w_0$ |
| $B_i, Q_{i,b}$ | Set of baskets for entity $i$ and basket quantity / مجموعه سبدها و تعداد در سبد | Units | $b \in B_i$ |
| $T_i^{\text{hist}}$ | Observation span in days $\max(30, d_{\max} - d_{i,\min} + 1)$ / طول سابقه مشاهده (روز) | Days ($\ge 30$) | $i \in \{1, \dots, N\}$ |
| $\mathbf{x}_i \in \mathbb{R}^8$ | 8D behavioral vector (`orders_per_30d`, `basket_depth`, `real_revenue_per_30d`, `promo_dependency`, `hoarding_index`, `category_entropy`, `interpurchase_cv`, `local_elasticity`) | Mixed real | $i \in \{1, \dots, N\}$ |
| $\mathbf{z}_i \in \mathbb{R}^2$ | 2D manifold embedding (`PCA`, `UMAP-Euclidean`, `UMAP-Cosine`) / نگاشت منیفولد دوبعدی | $\mathbb{R}^2$ | $i \in \{1, \dots, N\}$ |
| $K$ | Number of canonical clusters ($K = 5$), ordered descending by train mean `real_revenue_per_30d` | Integer ($5$) | $c \in \{0, \dots, K-1\}$ |
| $\boldsymbol{\mu}_c^{(t)}, \boldsymbol{\mu}_c^{\text{ref}}$ | Cluster centroids at window $t$ and canonical reference centroids / مراکز خوشه | $\mathbb{R}^2$ | $c \in \{0, \dots, K-1\}$ |
| $p_{i,c}$ | Soft cluster membership probability of entity $i$ in cluster $c$ / احتمال عضویت نرم | $[0, 1]$, $\sum_c p_{i,c}=1$ | $(i, c)$ |
| $M_{a,b}^{(t)}, P_{a,b}^{(t)}$ | 4-week migration count and transition probability from cluster $a$ to $b$ / ماتریس مهاجرت ماهانه | Counts / $[0, 1]$ | $a, b \in \{0, \dots, K-1\}$ |

---

## 3. Exact Mathematical Formulation (فرمول‌بندی دقیق ریاضی)

### 3.1 CPI Deflation & Rate-Normalized Feature Extraction (پیش‌پردازش و تورم‌زدایی)
For weekly unit-price average $\bar{p}_w = \frac{\sum_{\tau \in w} \text{SALES\_VALUE}_\tau}{\sum_{\tau \in w} \text{QUANTITY}_\tau + 10^{-6}}$, the weekly deflator and rate-normalized 30-day revenue and order frequency are:

$$\text{CPI}_w = \frac{\bar{p}_w}{\bar{p}_{w_0}}, \qquad r_{i,30} = \frac{30}{T_i^{\text{hist}}} \sum_{b \in B_i} \frac{\text{Sales}_{i,b}}{\text{CPI}_{w(b)}}, \qquad f_{i,30} = \frac{30\,|B_i|}{T_i^{\text{hist}}}$$

Hoarding intensity $H_i^{\text{hoard}}$, category Shannon entropy $E_i^{\text{cat}}$, and bounded local price elasticity $\hat{\varepsilon}_i$ are computed as:

$$H_i^{\text{hoard}} = \frac{\max_{b \in B_i} Q_{i,b}}{\bar{Q}_i + 10^{-6}}, \qquad E_i^{\text{cat}} = -\sum_{c \in \mathcal{C}} p_{i,c}^{\text{cat}} \ln\!\left(p_{i,c}^{\text{cat}} + 10^{-9}\right)$$

$$\hat{\varepsilon}_i = \operatorname{clip}\!\left(\frac{\operatorname{Cov}_{b \in B_i}\!\big(\ln(1 + Q_{i,b}),\, \ln \max(0.05, p_{i,b})\big)}{\operatorname{Var}_{b \in B_i}\!\big(\ln \max(0.05, p_{i,b})\big) + 0.08},\; -2.8,\; -0.25\right)$$

### 3.2 Train-Only Manifold Preprocessing & Clustering Objective (نرمال‌سازی و منیفولد آموزش‌محور)
Let $\psi_{\text{YJ}}(\cdot)$ denote the Yeo-Johnson `PowerTransformer`, $(\boldsymbol{\mu}_{\text{tr}}, \boldsymbol{\sigma}_{\text{tr}})$ the feature-wise mean and standard deviation estimated strictly on $w \le w_{\text{split}}$, and $\mathcal{M}_{\text{train}}$ the 2D manifold embedder (`UMAP` with `n_neighbors=25, min_dist=0.0` or `PCA`):

$$\tilde{\mathbf{x}}_i = \frac{\psi_{\text{YJ}}(\mathbf{x}_i) - \boldsymbol{\mu}_{\text{tr}}}{\boldsymbol{\sigma}_{\text{tr}}}, \qquad \mathbf{z}_i = \mathcal{M}_{\text{train}}(\tilde{\mathbf{x}}_i) \in \mathbb{R}^2$$

Candidate clusterings (`KMeans`, `GMM`, `HDBSCAN`) minimize within-cluster inertia or maximize density separation in $\mathbb{R}^2$, and canonical labels $\{0,\dots,K-1\}$ are sorted descending by training mean $r_{i,30}$.

### 3.3 Hungarian Centroid Alignment & Soft-Membership Calibration (هم‌ترازی مجارستانی و عضویت نرم)
To eliminate label switching between windows or model families, `align_clusters_hungarian` solves the linear assignment problem over the permutation group $S_K$ via `scipy.optimize.linear_sum_assignment`:

$$\pi^* = \arg\min_{\pi \in S_K} \sum_{c=0}^{K-1} \left\| \boldsymbol{\mu}_{c}^{(t)} - \boldsymbol{\mu}_{\pi(c)}^{\text{ref}} \right\|_2$$

Given Euclidean distance $d_{i,c} = \|\mathbf{z}_i - \boldsymbol{\mu}_c\|_2$ in the aligned manifold, soft membership probabilities are computed via inverse-distance weighting (`KMeans`) or temperature-1 softmax (`HDBSCAN` / `GMM`):

$$p_{i,c}^{\text{KM}} = \frac{(d_{i,c} + 10^{-4})^{-1}}{\sum_{k=0}^{K-1} (d_{i,k} + 10^{-4})^{-1}}, \qquad p_{i,c}^{\text{HDB}} = \frac{\exp(-d_{i,c})}{\sum_{k=0}^{K-1} \exp(-d_{i,k})}, \qquad \sum_{c=0}^{K-1} p_{i,c} = 1$$

### 3.4 Causal Monthly (4-Week) Migration Matrix (ماتریس مهاجرت ماهانه علّی)
For consecutive 4-week evaluation cutoffs $w_{t-1}$ and $w_t = w_{t-1} + 4$, let $\mathcal{I}_t$ be entities scored using strictly `WEEK_NO <= w_t` and $c_i^{(t)} = \arg\max_c p_{i,c}^{(t)}$:

$$M_{a,b}^{(t)} = \sum_{i \in \mathcal{I}_{t-1} \cap \mathcal{I}_t} \mathbb{I}\!\left(c_i^{(t-1)} = a \;\land\; c_i^{(t)} = b\right), \qquad P_{a,b}^{(t)} = \frac{M_{a,b}^{(t)}}{\max\!\left(1,\, \sum_{k=0}^{K-1} M_{a,k}^{(t)}\right)}$$

Because canonical cluster indices are ordered descending by real revenue ($0$ = highest-value tier, $K-1$ = lowest-value tier), retention, upgrade, and downgrade rates satisfy exact conservation:

$$\text{Retention}^{(t)} = \frac{\operatorname{tr}(M^{(t)})}{\sum_{a,b} M_{a,b}^{(t)}}, \qquad \text{Upgrades}^{(t)} = \sum_{a > b} M_{a,b}^{(t)}, \qquad \text{Downgrades}^{(t)} = \sum_{a < b} M_{a,b}^{(t)}$$

### 3.5 Evaluation Metrics (معیارهای ارزیابی)
- **Silhouette Score & DBCV Proxy (`_compute_dbcv_proxy`):** Density-based cluster validity using core-distance mutual reachability separation in $\mathbb{R}^2$.
- **Pricing-Zone Homogeneity $R^2$:** Variance of local elasticity $\hat{\varepsilon}_i$ explained by canonical cluster means.
- **Temporal Stability ARI:** Adjusted Rand Index between train-fitted assignments and Hungarian-aligned post-cutoff assignments.
- **Monthly Retention Rate (%):** $100 \times \text{Retention}^{(t)}$ aggregated across sliding 4-week migration periods.

---

## 4. Formal Temporal Anti-Leakage Boundary Conditions (شرایط مرزی ضدنشت زمانی)

1. **Train-Only Manifold & Deflator Cutoff:** `fit_m1_preprocessing` fits `PowerTransformer`, `StandardScaler`, `UMAP`/`PCA`, and reference cluster centroids **exclusively** on rows satisfying $\text{WEEK\_NO} \le w_{\text{split}} = \lfloor 0.72\,w_{\max} \rfloor$.
2. **Causal Migration Windows:** In `compute_monthly_cluster_migration_matrix`, for every 4-week snapshot cutoff `wk_c`, `prepare_features(..., max_week=wk_c)` filters the raw transaction table strictly to `WEEK_NO <= wk_c` before computing $\text{CPI}_w$, $r_{i,30}$, $f_{i,30}$, and $\hat{\varepsilon}_i$, and transforms features using the frozen training preprocessor (`fit_m1_preprocessing`).
3. **Zero Backward HMM Contamination:** Temporal entity regime attachments via `CausalGaussianHMM` use `forward_filter` exclusively (no Viterbi or backward smoothing).

---

## 5. Code-to-Equation Traceability Table (جدول ردیابی کد به معادلات)

| Equation / Component | Exact File Path | Verified Function / Class / Method |
| :--- | :--- | :--- |
| CPI deflation, $r_{i,30}, f_{i,30}, H_i^{\text{hoard}}, E_i^{\text{cat}}, \hat{\varepsilon}_i$ (Eq. 3.1) | `apps/api/sanjeh_ml/models/m1_segmentation.py` | `prepare_features` |
| Train-only Yeo-Johnson + Scaler + UMAP/PCA ($\le w_{\text{split}}$) (Eq. 3.2) | `apps/api/sanjeh_ml/models/m1_segmentation.py` | `fit_m1_preprocessing` |
| Hungarian centroid alignment $\pi^*$ (Eq. 3.3) | `apps/api/sanjeh_ml/models/m1_segmentation.py` | `align_clusters_hungarian` |
| Density-based validity proxy (Sec. 3.5) | `apps/api/sanjeh_ml/models/m1_segmentation.py` | `_compute_dbcv_proxy` |
| Monthly migration counts $M_{a,b}^{(t)}$ & transition probabilities $P_{a,b}^{(t)}$ (Eq. 3.4) | `apps/api/sanjeh_ml/models/m1_segmentation.py` | `compute_monthly_migration_from_assignments`, `compute_monthly_cluster_migration_matrix` |
| Tournament orchestration, soft memberships & metrics | `apps/api/sanjeh_ml/models/m1_segmentation.py` | `run_m1_pipeline` |
| Latent customer activity state attachment | `apps/api/sanjeh_ml/models/causal_hmm.py` | `CausalGaussianHMM` |
| Network & cluster churn topology rendering | `apps/api/topology_engine/graph_builder.py` | `_build_network_churn_graph` |

---

**Navigation:** [← Master Index (00)](./00_Math_Index_and_AntiLeakage_Proofs.md) | Next: [M02 Censored Demand & Unfulfilled Orders →](./M02_Censored_Demand_and_Unfulfilled_Orders.md)
