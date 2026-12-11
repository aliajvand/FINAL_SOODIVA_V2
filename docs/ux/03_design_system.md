# SANJEH Flagship Enterprise Fintech Design System (`P03`)

**نسخه:** `6.3-Pro` | **زیبایی‌شناسی:** Apple Liquid Glass × Linear Precision | **جهت:** `100% Persian RTL (dir="rtl", lang="fa")`  
**حالت پیش‌فرض:** Dark-Mode-First (`[data-theme="dark"]`) + Crisp Light Mode (`[data-theme="light"]`)  
**مرجع وایرفریم و قراردادها:** [`01_wireframes.md`](file:///D:/sanjeh/MVP/docs/ux/01_wireframes.md) · [`02_product_flows.md`](file:///D:/sanjeh/MVP/docs/ux/02_product_flows.md)

---

## ۱. فلسفه بصری و اصول معماری

1. **شیشه‌مایع ابسیدین و دقت خطی (Obsidian Liquid Glass × Linear Precision):**
   - سطوح نیمه‌شفاف (`backdrop-filter: blur(...) saturate(...)`) روی بوم عمیق ابسیدین (`#060911`) در تم تاریک و بوم خنثای شفاف (`#F4F6FA`) در تم روشن.
   - مرزهای مویی `1px` با درخشش اسپکیولار بالایی (`inset 0 1px 0 var(--border-specular)`)؛ بدون کلاتر نئونی، بدون گرادیان‌های شلوغ و بدون سایه‌های سنگین کارتونی.
2. **قانون مطلق صفر مقدار خام در کامپوننت‌ها:**
   - تمام فایل‌های `apps/web/src/components/ui/*.tsx` منحصراً از متغیرهای CSS معنایی در `apps/web/src/styles/tokens.css` و کلاس‌های Tailwind متصل به `@theme inline` استفاده می‌کنند.
   - تمام آیکون‌ها منحصراً از `lucide-react` (SVG) هستند؛ استفاده از ایموجی در کروم رابط کاربری ممنوع است.
3. **پالت معنایی مالی (Semantic Finance Palette):**

| مفهوم مالی / عملیاتی | توکن CSS | مقدار Dark (`[data-theme="dark"]`) | مقدار Light (`[data-theme="light"]`) | کاربرد |
| :--- | :--- | :---: | :---: | :--- |
| **سود نقدی (Cash Profit Emerald)** | `--finance-profit` | `#10B981` | `#047857` | رشد سود M8، قبولی ۲۷/۲۷ تست ضدنشت، Lift مثبت |
| **نشت حاشیه سود (Margin Leakage Crimson)** | `--finance-leakage` | `#F43F5E` | `#BE123C` | ریزش بحرانی M4، کسری شدید، نقض کف سود |
| **تورم و کمبود (Inflation / Stockout Amber)** | `--finance-warning` | `#F59E0B` | `#B45309` | خرید پیش‌دستانه M3، موج Fad، وضعیت `DEGRADED` |
| **هوش مصنوعی و شبیه‌ساز (AI Electric Blue)** | `--finance-ai` | `#38BDF8` | `#1D4ED8` | افق پیش‌بینی M5، باند P10–P90، سیگنال ترند |
| **گرافیت خنثی (Neutral Graphite)** | `--finance-neutral` | `#94A3B8` | `#475569` | خط مبنا، داده‌های خنثی، متادیتای ثانویه |
| **نشان سَنجه (Restrained Brand Ember)** | `--brand-accent` | `#FF6B4A` | `#D94420` | اکتیو ناوبری، کانون تعاملی اصلی (مقید و کنترل‌شده) |

---

## ۲. معماری توکن‌های سه‌لایه (`Primitive → Semantic → Component`)

فایل مرجع: [`tokens.css`](file:///D:/sanjeh/MVP/apps/web/src/styles/tokens.css)

### ۲.۱ لایه اول — Primitives (`--raw-*`)
* مقیاس خنثای ابسیدین (`--raw-obsidian-950: #060911`, `--raw-obsidian-900: #0C1220`, `--raw-obsidian-850: #11192C`, `--raw-slate-100..900`).
* مقیاس رنگ‌های مالی خام (`--raw-emerald-*`, `--raw-crimson-*`, `--raw-amber-*`, `--raw-blue-*`, `--raw-ember-*`).
* مقیاس شعاع گردی (`--radius-sm: 10px`, `--radius-md: 14px`, `--radius-lg: 20px`, `--radius-xl: 24px`, `--radius-pill: 9999px`).
* مقیاس تاری شیشه (`--blur-pill: 16px`, `--blur-glass: 24px`, `--blur-elevated: 30px`).

### ۲.۲ لایه دوم — Semantic Tokens (`[data-theme="dark"]` و `[data-theme="light"]`)
* **بوم و سطوح:** `--bg-canvas`, `--bg-surface`, `--bg-surface-elevated`, `--bg-surface-subtle`, `--bg-surface-hover`
* **مرز و اسپکیولار:** `--border-hairline` (`rgba(255,255,255,0.085)` در تاریک / `rgba(15,23,42,0.085)` در روشن)، `--border-strong`, `--border-specular`
* **جوهر متن (حداقل کنتراست `4.5:1`):**
  - Dark: `--text-primary: #F8FAFC`, `--text-secondary: #CBD5E1`, `--text-muted: #8B9BB4`
  - Light: `--text-primary: #0B1220`, `--text-secondary: #334155`, `--text-muted: #52627A`
* **توکن‌های معنایی مالی:** برای هر ۵ محور (`profit`, `leakage`, `warning`, `ai`, `neutral`) و `brand-accent` سه زیرتوکن تعریف می‌شود: `--finance-<k>`, `--finance-<k>-soft`, `--finance-<k>-border`.
* **سازگاری عقب‌رو (Legacy Aliases):** تمام متغیرهای قدیمی `--sanjeh-*` به توکن‌های لایه ۲ نگاشت شده‌اند تا مسیرهای فعلی بدون هیچ رگرسیونی اجرا شوند.

### ۲.۳ لایه سوم — Component Tokens
* `--shell-sidebar-w: 240px` | `--shell-sidebar-collapsed-w: 68px`
* `--shell-header-h: 52px` | `--provenance-bar-h: 44px`
* `--card-radius: 20px` | `--table-row-h: 42px`
* `--slider-track-h: 6px` | `--slider-thumb-size: 18px`

---

## ۳. نردبان ارتفاع و متریال شیشه‌ای (Elevation & Glass Ladder)

| سطح | کلاس CSS | تاری (`backdrop-filter`) | مرز و درخشش | کاربرد |
| :--- | :--- | :--- | :--- | :--- |
| **L0 — Canvas** | `.aurora-canvas` | ندارد | گرادیان محیطی بسیار ملایم و کنترل‌شده | پس‌زمینه کل صفحه |
| **L1 — Liquid Glass** | `.liquid-glass` | `blur(24px) saturate(180%)` | `1px solid var(--border-hairline)` + `inset 0 1px 0 var(--border-specular)` | کارت‌ها، سایدبار، هدر، فیلتربار |
| **L2 — Elevated Glass** | `.liquid-glass-elevated` | `blur(30px) saturate(195%)` | `1px solid var(--border-strong)` + سایه عمقی | Drawer، BottomSheet، پاپ‌اورها، ویسپر شناور |
| **L3 — Floating / Drawer** | `.sanjeh-drawer-panel` | `blur(32px) saturate(200%)` | `1px solid var(--border-strong)` | پنل کشویی خطای مدل و SHAP |
| **L4 — Pill / Subtle** | `.liquid-pill` | `blur(16px) saturate(165%)` | `1px solid var(--border-hairline)` | چیپ‌ها، `StatusPill`, `SegmentedControl`, دکمه‌های اکشن |

> **دسترس‌پذیری شفافیت:** در `@media (prefers-reduced-transparency: reduce)` تمام `backdrop-filter`ها حذف شده و پس‌زمینه سطوح به رنگ مات هم‌ارز با کنتراست کامل برمی‌گردد.

---

## ۴. تایپوگرافی RTL و اعداد مالی (`tabular-nums`)

* **پشته فونت فارسی (`--font-sans-fa`):** `"Dana", "Vazirmatn", system-ui, -apple-system, sans-serif`
* **پشته فونت عددی و مالی (`--font-numeric`):** `"Dana FaNum", "Inter", "Vazirmatn", ui-sans-serif, system-ui, sans-serif`
* **پشته فونت مونو/کد (`--font-mono`):** `"JetBrains Mono", "Inter", ui-monospace, SFMono-Regular, monospace`
* **قانون اعداد مالی (`.tabular-num`):**
  ```css
  .tabular-num {
    font-family: var(--font-numeric);
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum" 1;
    unicode-bidi: isolate;
  }
  ```
  تمام KPIها، درصدها، مبالغ تومان، بازه‌های `P10–P90` و ستون‌های عددی `ExecutiveTable` همراه با `dir="ltr"` درون کانتینر ایزوله رندر می‌شوند تا در چیدمان RTL هیچ برهم‌ریختگی علامت منفی یا اعشار رخ ندهد.

---

## ۵. استاندارد حرکت مقید و فنری (`animate` Skill)

* **منحنی‌های استاندارد (تنها منحنی‌های مجاز در سیستم):**
  * `--ease-out: cubic-bezier(0.23, 1, 0.32, 1)` — ورودها، بازشدن پنل، دکمه‌ها
  * `--ease-in-out: cubic-bezier(0.77, 0, 0.175, 1)` — جابه‌جایی شاخص روی صفحه
  * `--ease-drawer: cubic-bezier(0.32, 0.72, 0, 1)` — کشوی خطای مدل / SHAP و موبایل
  * `--ease-spring: cubic-bezier(0.22, 1.15, 0.36, 1)` — ریزتعامل کنترل‌شده فنری روی کارت/سگمنت
* **بازه زمانی:** `120ms` (`--duration-fast`) برای فشردن دکمه، `180ms` (`--duration-base`) برای تغییر حالت و فیلتر، `240ms` (`--duration-slow`) برای مودال و کشو.
* **محدودیت‌های سخت‌گیرانه (`Never Ship`):**
  * ممنوعیت `transition: all` (فقط نام دقیق پراپرتی‌های GPU: `transform`, `opacity`, `border-color`, `background-color`).
  * ممنوعیت `scale(0)` برای ورود المان‌ها (حداقل `scale(0.96)` همراه با `opacity: 0`).
  * گیت هاور لمسی: `@media (hover: hover) and (pointer: fine)` برای تمام افکت‌های `:hover`.
  * پشتیبانی کامل `@media (prefers-reduced-motion: reduce)` با تبدیل انیمیشن‌های جابه‌جایی به Fade ملایم.

---

## ۶. فهرست کامپوننت‌های هسته (`apps/web/src/components/ui/`)

| کامپوننت | فایل | وظیفه و قرارداد کلیدی |
| :--- | :--- | :--- |
| `AppShell` | `AppShell.tsx` | سایدبار باریک جمع‌شونده RTL با پوشش ۱۴ مسیر وب (+۴ مسیر جدید با `prefetch={false}` تا P04)، هدر `52px` با نشان دیتاست زنده، سوییچ دسکتاپ↔موبایل، آپلود سریع ERP و دکمه Retrain، و تغییر تم |
| `LiveModelProvenanceBar` | `LiveModelProvenanceBar.tsx` | خواندن زنده از `/api/v1/health` (`model_manifest.json`): نام مدل قهرمان، دقت واقعی خارج از نمونه، بازه اطمینان/پوشش، تاریخ شمسی آخرین آموزش، نشان `۲۷/۲۷ ضدنشت PASS` و کشوی تعاملی خطای Walk-Forward + جدول تورنمنت |
| `GlobalFilterBar` | `GlobalFilterBar.tsx` | فیلترهای `GlobalFilterParams` (بازه شمسی، منطقه، دسته‌کالا، خوشه M1، جستجوی SKU)، شمارنده شفافیت `نمایش X از Y ردیف`، عمق سابقه دیتاست و Undo/Reset |
| `GlassCard` | `GlassCard.tsx` | کارت استاندارد ۴گانه (`default | elevated | subtle | interactive`) با هدر اختیاری، نشان، اکشن و `fillHeight` |
| `KpiMetricTile` | `KpiMetricTile.tsx` | کاشی متریک فین‌تک با عدد `tabular-num`، نشانگر روند (`up/down/flat`)، اسپارک‌لاین SVG و حالت Skeleton |
| `SegmentedControl` | `SegmentedControl.tsx` | سگمنت دسترس‌پذیر RTL با `role="tablist"`، ناوبری کیبورد، و پشتیبانی از حالت قفل‌شده (`lockReason` برای افق `365d`) |
| `DataHealthBadge` | `DataHealthBadge.tsx` | نشانگر استاندارد `READY | DEGRADED | BLOCKED | VERIFIED_ZERO_LEAK | SYNCING` همراه با آیکون SVG |
| `WhatIfSlider` | `WhatIfSlider.tsx` | اسلایدر شبیه‌ساز زیر `500ms` با بازخوانی زنده `tabular-num`، خط مبنا، و دکمه‌های Preset |
| `StatusPill` | `StatusPill.tsx` | قرص وضعیت معنایی برای ۶ تن رنگ مالی و نقطه‌ضربان اختیاری |
| `ExecutiveTable` | `ExecutiveTable.tsx` | جدول متراکم RTL با سورت ستونی، هدر شیشه‌ای چسبان، ستون‌های عددی هم‌تراز، اسکلتون بارگذاری و انتخاب ردیف |
| `WhyAttributionBar` | `WhyAttributionBar.tsx` | نوار شکست ۴درایوری `100%` برای انتقال تقاضای M9 (`کسری موجودی`، `شکاف قیمت`، `ترند/کمپین`، `فصلیت`) با تضمین جمع صددرصدی |

---

## ۷. هم‌ترازی پیکسلی Plotly و Dash (`apps/api/analytics_studio/plotly_theme.py`)

تمامی نمودارهای بک‌اند (`customer_eda.py`، `model_insights.py`، `dash_app.py`) و فرانت‌اند (`PlotlyChart.tsx`) از مقادیر یکسان استفاده می‌کنند:
* **قالب‌های ثبت‌شده Plotly:** `sanjeh_dark` و `sanjeh_light` (بوم شفاف `rgba(0,0,0,0)` برای ترکیب یکدست روی `.liquid-glass`).
* **فونت یکپارچه:** `"Dana, Vazirmatn, Inter, Tahoma, system-ui, sans-serif"`.
* **ننگاشت رنگ:** رنگ‌های `FINANCE_PALETTE` و `WHY_ATTRIBUTION_COLORS` در `plotly_theme.py` عیناً برابر مقادیر `--finance-*` در `tokens.css` هستند و CSS فایل `assets/sanjeh_bespoke.css` در `/dash/` مستقیماً با `[data-theme="dark"]` و `[data-theme="light"]` هم‌تراز است.
