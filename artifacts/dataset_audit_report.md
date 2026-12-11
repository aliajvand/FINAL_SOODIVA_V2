# SANJEH Dataset Schema & Metadata Audit Report (P08)

**روش ممیزی:** خوانش سبک متادیتا و اسکیما با `Polars (scan_parquet/scan_csv)` و `DuckDB` بدون بارگذاری فایل‌های سنگین خام در حافظه.  
**مسیرهای ممیزی‌شده:** `D:\sanjeh\MVP\data\raw\` (۱۴۷ فایل) و `D:\sanjeh\MVP\data\processed\` (۲ فایل).

---

## ۱. جدول جامع دیتاست‌های خام (`data/raw/`)

| خانواده / مسیر | فایل‌های کلیدی | حجم (MB) | تعداد ردیف | تعداد ستون | نوع کاربرد در مدل‌های M1–M9 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `criteo/attribution` | `pcb_dataset_final.tsv` | 2,469.91 | 16,468,027 | 22 | مرجع Attribution چندنقطه‌ای (تست مقیاس/جریان) |
| `criteo/uplift_v2_1` | `criteo-uplift-v2.1.csv` | 3,097.64 | 13,979,592 | 16 | **M6** (DRLearner / CausalForestDML با Propensity شناخته‌شده RCT) |
| `dunnhumby` | `dunnhumby.parquet` | 20.19 | 2,595,732 | 12 | **M1** (خوشه‌بندی)، **M4** (ریزش خاموش)، **M8** (ElasticNet) |
| `favorita_store_sales` | `train.csv`, `transactions.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv` | 118.98 | 3,143,788 (جمع) | 2–6 | **M3** و **M5** (پیش‌بینی سلسله‌مراتبی ۵۹۰ روزه و تفکیک دسته‌کالا) |
| `freshretailnet_50k` | `train.parquet`, `eval.parquet` | 109.56 | 4,850,000 | 19 | **M2** (بازیابی تقاضای سانسورشده MNAR قفسه خالی ساعتی) |
| `golrang_ofogh/01_freshretail_stockout` | `freshretail_train.parquet`, `freshretail_eval.parquet` | 1,828.68 | 4,850,000 | 19 | کپی آرشیو FreshRetailNet (دارای ستون‌های `hours_sale`, `hours_stock_status`) |
| `golrang_ofogh/02_online_retail_b2b` | `online_retail_II.xlsx` | 43.51 | — | — | تراکنش‌های B2B / مرجوعی فاکتورها |
| `golrang_ofogh/04_dominicks_fmcg_golrang` | `upcdid.csv`, `upcsha.csv`, `upcsdr.csv` + `.sd2`/`.sas7bdat` | ~2,817 | متغیر | 3–30 | بنچمارک تاریخی قیمت‌گذاری و هم‌خواری دسته‌های FMCG (Dominick's) |
| `golrang_ofogh/05_meridian_mmm_campaigns` | `geo_all_channels.csv` | 0.92 | 6,240 | 20 | **M7** (Geo-Geometric-Adstock-Hill روی ۴۰ منطقه × ۱۵۶ هفته × ۵ کانال) |
| `golrang_ofogh/06_zenodo_hierarchical` | `train.csv`, `test.csv` | 59.69 | 1,246,526 | 9–10 | بنچمارک سری زمانی سلسله‌مراتبی (`SalesQuantity`, `X1..X7`) |
| `golrang_ofogh/07_iran_macro_and_fmcg/iran_cpi_food_inflation` | `iran_cpi_food_inflation.csv`, `world_bank_iran_cpi.csv` | 0.02 | 67 / 132 | 5 | **M3 / M7** (تورم سالانه کل و خوراکی ایران، World Bank + IMF) |
| `golrang_ofogh/07_iran_macro_and_fmcg/iran_fmcg_okala_snapp` | ۶ فایل CSV روند قیمت دیجیکالا/اکالا/اسنپ | 0.13 | ~1,353 | 3–6 | **M3 / M8** (بهای بازار آنلاین و رصد قیمت‌گذاری دسته‌های FMCG ایران) |
| `golrang_ofogh/07_iran_macro_and_fmcg/iran_usd_free_market` | `Dollar_Rial_Price_Dataset.csv` | 0.23 | 4,021 | 8 | **M3 / M5 / M8** (نرخ روزانه ارز آزاد + تاریخ شمسی/میلادی) |
| `golrang_ofogh/07_iran_macro_and_fmcg/iran_usd_nima` | `tgju_nima_buy_usd-1397-1404.csv` | 0.11 | 1,648 | 8 | **M3** (نرخ ارز نیمایی ۱۳۹۷ تا ۱۴۰۴ و شکاف ارز آزاد/نیما) |
| `google_meridian_mmm` | `geo_all_channels.csv` | 0.92 | 6,240 | 20 | کپی Meridian MMM 40x156 |

---

## ۲. جدول دیتاست‌های پردازش‌شده (`data/processed/`)

| فایل | حجم (MB) | ردیف | ستون | اسکیما و وضعیت |
| :--- | ---: | ---: | ---: | :--- |
| `iran_cpi_food_inflation.csv` | 0.00 | 67 | 5 | `year:Int64`, `cpi_index_2010_100:Float64`, `cpi_inflation_yoy_pct:Float64`, `food_inflation_yoy_pct:Float64`, `source:String` |
| `iran_macro_aligned.parquet` | 0.15 | 4,021 | 18 | `cal_date:Date`, `jalali_date:String`, `fx_free:Float64`, `fx_change_pct:Float64`, `fx_nima:Float64`, `fx_spread_pct:Float64`, `fx_vel_7d:Float64` (+۱۱ ویژگی هم‌ترازشده) |

---

## ۳. شکاف‌های شناسایی‌شده (Gaps Requiring Iran 36-Month Synthetic Benchmark)

1. **عدم وجود پنل یکپارچه ۳۶ماهه بومی پخش مویرگی ایران:** دیتاست‌های خام پراکنده هستند (Dunnhumby فاقد نرخ ارز/تورم و تاریخ شمسی-قمری است؛ FreshRetailNet فاقد سررسید چک و سفارش‌های ردشده ویزیتور است؛ Favorita فاقد سررسید چک ۱۵–۹۰ روزه و انتقال تقاضای M9 است).
2. **نیاز به افق ۳۶ ماه (۳ سال کامل شمسی) برای M5 و آزمون چرخش قمری:** برای فعال‌سازی و تست افق‌های `180d/365d` در `/forecast` و ثبت ۳ چرخه چرخش ۱۱روزه رمضان و محرم، دیتاست بنچمارک باید دقیقاً **۳۶ ماه (۱۰۹۵ روز)** پوشش داشته باشد.
3. **نیاز به Ground Truth برای ماژول‌های جدید (M9 Why-Attribution, Smart Bundle, Fad vs Trend):** دیتاست‌های خام برچسب تفکیک‌شده ۴ درایور کوچ تقاضا (`stockout_pct`, `price_gap_pct`, `trend_campaign_pct`, `seasonality_pct` با مجموع `100%`)، برچسب موج ۶–۸ هفته‌ای `Fad`، و لاگ سررسید چک/سفارش ردشده ویزیتور را ندارند.

**راه‌حل P08:** تولید بنچمارک استاندارد ۳۶ ماهه ایران در `data/processed/benchmark_iran_36m/` با اسکریپت قطعی و اعتبارسنجی‌شده با `Pandera` در [`synthetic_fmcg_builder.py`](file:///D:/sanjeh/MVP/apps/api/sanjeh_ml/data_fabric/synthetic_fmcg_builder.py).
