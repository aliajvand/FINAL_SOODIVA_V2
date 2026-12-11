# سند مشخصات نیازمندی‌های نرم‌افزار و معماری ماژولار SOTA (SRS)
## پلتفرم هوشمندی تصمیم‌گیری «سَنجه» (SANJEH) — نسخه 3.2

**استاندارد مرجع:** IEEE 29148  
**نسخه:** 3.2 (معماری تمام‌ماژولار + Plotly/Dash Analytics Engine + 3-Stage Topology Engine + GPU SOTA M1–M8 + گیت Zero-Abandonment)

---

## ۱. معماری تمام‌ماژولار سیستم (Plugin-Ready Modular Architecture)

سیستم به **۵ دامنه کاملاً تفکیک‌شده و قابل توسعه مستقل** تقسیم می‌شود (در هر دو سمت بک‌اند و فرانت‌اند) تا افزودن مدل جدید، نمودار تحلیلی جدید یا Industry Pack بدون تغییر در هسته انجام شود:

```text
+---------------------------------------------------------------------------------+
|                MODULAR PRESENTATION LAYER (apps/web — Next.js 15)               |
|  src/modules/                                                                   |
|  ├── briefing/    (5-Act Interactive Cinematic Player)                          |
|  ├── analytics/   (Customer EDA + Model Diagnostics + Plotly.js + Dash Embed)   |
|  ├── topology/    (3-Stage Constellation + Dual-Wing Radial Fan Graph M1-M8)    |
|  ├── track1/      (M1 Clusters, M2 Stockout, M3 Inflation, M4 Silent Churn)     |
|  ├── track2/      (M5 Fan/What-If, M6/M7 Campaigns/Adstock, M8 Optimizer)       |
|  ├── whisper/     (Voice/Text AI Copilot + Live Plotly Chart Renderer)          |
|  └── mobile/      (/app PWA + Desktop<->Mobile Interactive Preview Switcher)    |
+---------------------------------------+-----------------------------------------+
                                        | REST / JSON (Plotly Figure JSON) / SSE
+---------------------------------------v-----------------------------------------+
|                 MODULAR FASTAPI + DASH PLATFORM (apps/api)                      |
|  ├── routers/             (Thin OpenAPI 3.1 routers per module)                 |
|  ├── analytics_studio/    (Plotly Figure Builders + Mounted Python Dash App)    |
|  │   ├── customer_eda.py  (Pure functions -> Plotly JSON for uploaded/raw data) |
|  │   ├── model_insights.py(Pure functions -> Plotly JSON for M1-M8 diagnostics) |
|  │   └── dash_app.py      (Modular Plotly Dash app mounted via WSGIMiddleware)  |
|  ├── topology_engine/     (Builds 3-stage Constellation & Dual-Wing payloads    |
|  │                         from M1/M4, M2/M3, and M8 Cross-Elasticity graphs)   |
|  ├── agents/              (LangGraph-style Whisper + Analytics AI Agent         |
|  │                         calling sanjeh_ml & analytics_studio — ZERO LLM math)|
|  └── sanjeh_ml/           (Function-First GPU-Accelerated M1-M8 Engine)         |
+--------------------+--------------------------------------+---------------------+
                     |                                      |
+--------------------v-------------------+ +----------------v---------------------+
|     DATA FABRIC & ANALYTICAL STORE     | |     OPERATIONAL DB, CACHE & GPU      |
|  - Polars (Streaming) + DuckDB Parquet | |  - Supabase / PostgreSQL 16 + RLS    |
|  - Pandera Data Quality Contracts      | |  - Redis 7 (What-If PWL & Manifest)  |
|  - artifacts/model_manifest.json       | |  - NVIDIA CUDA GPU w/ CPU Fallback   |
+----------------------------------------+ +--------------------------------------+
```

---

## ۲. مشخصات فنی استودیوی تحلیلی و موتور گراف

### `FR-11` — استودیوی تحلیل دوگانه با Plotly، Dash و AI Agent (`analytics_studio/`)
1. **تحلیلگر خودکار داده مشتری (`customer_eda.py` — توابع خالص Polars/DuckDB → Plotly JSON):**
   - `build_pareto_abc_figure(df)`: منحنی پارتو ۸۰/۲۰ فروش و سود به تفکیک SKU و نقطه فروش.
   - `build_seasonality_heatmap(df)`: هیت‌مپ تقاضا در ماتریس روز هفته × ماه شمسی.
   - `build_price_volume_scatter(df)`: نمودار پراکندگی قیمت نسبی در برابر حجم + تشخیص نقاط پرت و تخفیف‌های غیرعادی.
   - `build_stockout_promo_profile(df)`: نرخ کمبود موجودی و سهم پروموشن به تفکیک دسته و منطقه.
2. **تحلیلگر عمیق خروجی مدل‌ها (`model_insights.py` — توابع خالص → Plotly JSON):**
   - `build_backtest_residuals_figure(eval_df)`: نمودار خطای WAPE/Bias در پنجره‌های Rolling-Origin و توزیع باقیمانده‌ها.
   - `build_shap_importance_figure(shap_df)`: نمودار میله‌ای و Swarm اهمیت ویژگی‌های M4 و M5 به فارسی.
   - `build_cross_elasticity_heatmap(matrix_df)`: ماتریس تعاملی کشش متقاطع (هم‌خواری قرمز / مکمل زمردی) از M8.
   - `build_campaign_saturation_curves(mmm_df)`: منحنی‌های بازدهی نزولی Hill و مقایسه ROI کانال‌ها و اینفلوئنسرها (M6/M7).
3. **اپلیکیشن ماژولار Plotly Dash (`dash_app.py`):**
   - ساخته شده با `dash` + `plotly.express` / `plotly.graph_objects` با تم هماهنگ Dark/Light و فونت `Vazirmatn` (RTL)، مانت‌شده به‌صورت تمیز روی `/dash/` داخل FastAPI (از طریق `a2wsgi` / `WSGIMiddleware`) و قابل باز کردن هم به‌صورت Embedded داخل `/analytics` و هم تمام‌صفحه برای تحلیل‌گران داده.
4. **ایجنت تحلیلگر هوشمند (AI Analytics Tool inside Whisper & `/analytics`):**
   - استخراج پارامترهای فیلتر و نوع نمودار توسط `gemini-flash-latest` و اجرای توابع قطعی `analytics_studio` یا کوئری Read-Only روی DuckDB با خروجی `{summary_fa, plotly_figure_json, key_metrics, agent_trace}`. هیچ کد SQL مخرب یا عددسازی توسط LLM مجاز نیست.

### `FR-12` — موتور گراف تعاملی ۳‌مرحله‌ای شبکه و جانشینی (`topology_engine/`)
- تولید خروجی گراف استاندارد (`nodes`, `edges`, `clusters`, `ranking`, `timeline_snapshots`, `dual_wing_subgraph`, `detail_rows`) در ۳ حالت کاملاً هم‌تراز با محصول:
  1. `mode = "network_churn"` (**M1 + M4**): خوشه‌های رفتاری، شعب پرریسک ریزش خاموش، بال چپ = کالاهای لنگر حذف‌شده، بال راست = شعب هم‌خوشه و تیم ویزیتور.
  2. `mode = "demand_shocks"` (**M2 + M3**): کانون‌های فروش ازدست‌رفته Stockout و موج‌های خرید پیش‌دستانه تورمی به تفکیک منطقه و دسته، با اسلایدر زمانی ماهانه.
  3. `mode = "price_cannibalization"` (**M8**): گراف هم‌خواری و مکمل کالاها (`cross_elasticity > 0` جانشین / `< 0` مکمل)؛ بال چپ = کالاهای آسیب‌دیده از تخفیف/تغییر قیمت، بال راست = کالاهای مکمل و خوشه‌های قیمتی حساس.

---

## ۳. مشخصات فنی Tier-1 SOTA برای ۸ مدل (`sanjeh_ml/models/`)

هر ۸ ماژول در `sanjeh_ml/models/` با رابط فانکشنال یکسان (`prepare_features`, `fit_model`, `calibrate_model`, `predict_model`, `evaluate_backtest`, `explain_prediction`) و شتاب‌دهی GPU (با Fallback خودکار CPU) پیاده‌سازی می‌شوند:
- **M1 (`m1_segmentation.py`):** بردار رفتاری تعدیل‌شده با تورم (CPI-Deflated Monetary, Hoarding Index, Promo Share, Category Entropy, Stockout Rate) + `GMM` (انتخاب K با BIC) / `HDBSCAN` + `UMAP` + ماتریس مهاجرت ماهانه.
- **M2 (`m2_censored_demand.py`):** `Quantile-LightGBM Iterative Imputer` با قید فیزیکی `reconstructed >= observed`، لنگر هم‌خوشه (`Cross-Store Anchor`)، تابع زیان Right-Censored Pinball و خروجی واریانس عدم‌قطعیت برای وزن‌دهی M5 + Fallback الگوریتم Zero-Sales Streak.
- **M3 (`m3_forward_buying.py`):** ممیزی Counterfactual با `BSTS / CausalImpact` (کنترل از کالاهای غیرانبارپذیر) + مدل `Global LightGBM Distributed Lead-Lag` با داده‌های واقعی ارز آزاد، نیما و تورم ایران و قید نرم بقای جرم.
- **M4 (`m4_silent_churn.py`):** `PyMC-Marketing ParetoNBDModel (MAP) + GammaGammaModel` برای `P(Alive)` و `CLV` + `Multi-Slicing LightGBM/CatBoost` با Embargo Gap و `Value-Weighted Loss` + `TreeSHAP` فارسی.
- **M5 (`m5_probabilistic_forecast.py`):** معماری `Hybrid Semi-Parametric` (Offset کشش علیتی از `PLIV-DML / Hierarchical Bayes` برای برون‌یابی ایمن تورمی + `LightGBM/CatBoost` یکنواخت با `monotone_constraints` روی GPU) + کالیبراسیون الزامی `CQR / ACI` (`MAPIE`) روی پنجره جداگانه + آشتی‌دهی `MinT-Shrink / PERMBU` + تقویم شمسی/قمری + کش سطوح PWL در Redis برای What-If زیر `< 500ms`.
- **M6 (`m6_campaign_uplift.py`):** `EconML DRLearner` (با Sample Trimming) + `CausalForestDML` (بازه اطمینان ۹۵٪ فردی برای جداسازی `Persuadables` از `Sleeping Dogs`) + `Geo-Lift` برای کانال‌های تبلیغاتی و تک‌تک اینفلوئنسرها.
- **M7 (`m7_adstock_compounding.py`):** `PyMC-Marketing Bayesian MMM` (کرنل Adstock مثبت برای رسانه + Lead-Lag منفی برای تفکیک Pantry Loading + اشباع Hill روی اکسپوژر واقعی تعدیل‌شده با تورم) + سود مرکب کوهورتی ۳۰/۹۰/۱۸۰ روزه.
- **M8 (`m8_price_allocation_opt.py`):** ماتریس کشش متقاطع (`Low-Rank Aggregators / Zero-Diagonal Elastic Net`) + `Two-Stage Stochastic MILP` (نردبان قیمت گسسته سطح خوشه M1 + تخصیص موجودی سطح شعبه + ۵ سناریوی SAA/CVaR + تجزیه لاگرانژی دسته‌ای) با حل‌کننده **`highspy` (HiGHS)** / **`OR-Tools MathOpt`** (`< 15s` SLA) + **IIS Conflict Resolver**.

---

## ۴. قانون اساسی ضد-نشت داده (Anti-Data-Leakage) و تست خودکار (`pytest`)
1. صفر تقسیم تصادفی روی سری زمانی یا پنل مشتری (`Rolling-Origin` با `train < cal < test` و `Multi-Slicing` با Embargo Gap).
2. تمام Scalerها، Imputerها، خوشه‌بندهای M1 و Encoderها فقط روی train fold `.fit()` می‌شوند.
3. گارد اکید `.shift(1)` روی تمام Lag/Rolling/Expandingها.
4. ضد ارزیابی دوری (`M2 -> M5`): ارزیابی فقط با Controlled MNAR Re-censoring روی روزهای غیرسانسور + وزن معکوس واریانس در M5 + انتقال ویژگی‌های M3 به‌صورت غیرمخرب.
5. حداقل ۶ تست خودکار اجباری پیش از اتمام فاز بک‌اند (`0` failed, `0` skipped):
   - `test_no_future_leakage_in_features`
   - `test_train_serve_feature_parity` (`<= 1e-6`)
   - `test_monotonic_price_elasticity`
   - `test_m8_zero_constraint_violation_and_iis`
   - `test_graceful_degraded_health_gate`
   - `test_analytics_plotly_and_topology_contracts`

---

## ۵. گیت کیفیت Zero-Abandonment و ممنوعیت کامل کار نیمه‌کاره (Quality Enforcement)
- **۰ کد ناتمام:** وجود هرگونه `TODO`، `FIXME`، `NotImplementedError`، `pass` به‌جای منطق، یا صفحه/نمودار Placeholder در ریپو موجب رد شدن گیت QA است.
- **۰ رهاسازی یا حذف بی‌سر‌و‌صدا:** در صورت بروز خطای نصب پکیج، GPU، بیلد Next.js، اتصال Dash یا شکست تست، سیستم موظف به ریشه‌یابی و اصلاح واقعی است؛ رها کردن تسک، حذف ویژگی یا `skip` کردن تست مطلقاً ممنوع است.
- **تأیید زنده ۱۰۰٪:** کل ۱۷ مسیر رابط کاربری (۱۱ وب + ۶ موبایل)، `/dash/`، کل ۸ مدل آموزش‌دیده و تمام اندپوینت‌های FastAPI باید با اجرای واقعی مرورگر (Playwright) و `pytest` تأیید شوند و ماتریس تحویل ۱۰۰٪ تیک بخورد.
