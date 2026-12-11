# SANJEH Product Flows, API Data Contracts & Supabase RLS Specification (P02)

**نسخه:** `6.3-Pro` | **مبنای وایرفریم:** [`01_wireframes.md`](file:///D:/sanjeh/MVP/docs/ux/01_wireframes.md)  
**اسکیمای پایه Supabase:** [`001_sanjeh_v3_2_schema.sql`](file:///D:/sanjeh/MVP/supabase/migrations/001_sanjeh_v3_2_schema.sql)  
**قراردادهای FastAPI موجود:** [`schemas.py`](file:///D:/sanjeh/MVP/apps/api/sanjeh_ml/contracts/schemas.py)

---

## ۱. قراردادهای قفل‌شده سراسری (Locked Cross-Cutting API & State Contracts)

تمام اندپوینت‌های تحلیلی در `apps/api/routers/v1.py` و State فرانت‌اند در `apps/web` ملزم به پیاده‌سازی ۴ قرارداد زیر هستند:

### ۱.۱ قرارداد `GlobalFilterBar` و شفافیت داده (`DataTransparencyMeta`)
همه اندپوینت‌های `GET` تحلیلی (`/network/*`, `/demand/*`, `/forecast/*`, `/optimize/*`, `/campaigns/*`, `/topology/graph`, `/analytics/*`, `/experiments`, `/decisions`) پارامترهای Query زیر را می‌پذیرند و متادیتای یکسان برمی‌گردانند:

```typescript
export interface GlobalFilterParams {
  jalali_from?: string;   // e.g. "1403-01-01" (YYYY-MM-DD شمسی)
  jalali_to?: string;     // e.g. "1403-12-29"
  region_id?: string;     // "ALL" | کد منطقه
  category_id?: string;   // "ALL" | کد دسته‌کالا
  cluster_id?: string;    // "ALL" | "C0".."C4" (خوشه‌های M1)
  sku_id?: string;        // "ALL" | کد SKU
}

export interface DataTransparencyMeta {
  active_dataset_name: string;   // از /ingestion/health یا نام فایل ERP آپلودشده
  dataset_source: string;        // مسیر/منبع دقیق (e.g. "benchmark_iran_24m" یا "rahkaran_1403.parquet")
  last_erp_sync_at: string;      // ISO-8601 UTC + معادل شمسی در UI
  total_row_count: number;       // کل ردیف‌های پنل فعال
  filtered_row_count: number;    // تعداد دقیق ردیف‌های باقی‌مانده پس از اعمال GlobalFilterParams
  history_depth_months: number;  // عمق سابقه مشتری به ماه (تعیین‌کننده قفل/باز شدن افق ۳۶۵ روزه)
  applied_filters: GlobalFilterParams;
}
```

### ۱.۲ قرارداد یکپارچه `LiveModelProvenance` (خواندن مستقیم از `model_manifest.json`)
هیچ صفحه یا کارتی اجازه ندارد دقت مدل، بازه اطمینان یا تعداد تست را هاردکد کند. نوار `LiveModelProvenanceBar` مستقیماً به خروجی `GET /api/v1/health` (یا آبجکت `provenance` در پاسخ اندپوینت هر صفحه) متصل می‌شود:

```typescript
export interface LiveModelProvenance {
  module_id: "M1" | "M2" | "M3" | "M4" | "M5" | "M6" | "M7" | "M8";
  champion_model: string;            // e.g. "DRFAM-SLSQP-Ensemble"
  dataset_source: string;            // از model_manifest.models[Mx].dataset_source
  trained_at: string;                // ISO-8601 از manifest.trained_at
  train_seconds: number;             // از model_manifest.models[Mx].train_seconds
  out_of_sample_metric: {
    name: string;                    // e.g. "wape", "roc_auc", "silhouette_score", "net_margin_lift_pct"
    label_fa: string;                // e.g. "خطای WAPE خارج از نمونه"
    value: number;                   // مقدار خام عددی دقیق از manifest
    aggregate_name?: string;         // e.g. "aggregate_daily_wape"
    aggregate_value?: number;
  };
  confidence_interval: {
    label_fa: string;                // e.g. "پوشش تجربی CQR/ACI" | "CI 95%"
    coverage_pct?: number;           // e.g. 79.64
    halfwidth?: number;              // e.g. 0.00125
  };
  leakage_audit: {
    status: "VERIFIED_ZERO_LEAK" | "DEGRADED" | "BLOCKED";
    passed_tests: number;            // 27
    total_tests: number;             // 27
  };
  diagnostics_drawer_ref: {
    walk_forward_cutoffs: number;
    cutoff_values_sample: string[];
    cutoff_metrics_sample: number[];
    tournament_url: string;          // "/api/v1/analytics/model-diagnostics?module=M5"
  };
}
```

### ۱.۳ قرارداد کامل حالت ۴ `/topology` (`demand_transference`)
قرارداد `TopologyGraphResponse` در `schemas.py` به ۴ حالت ارتقا می‌یابد و برای `mode = "demand_transference"` ساختار محصول-محور، جریان کوچ زمانی و موتور چراگرایی ۴درایوری (`sum == 100.0`) را اجباری می‌کند:

```python
class WhyAttributionDrivers(BaseModel):
    stockout_pct: float = Field(ge=0.0, le=100.0)
    price_gap_pct: float = Field(ge=0.0, le=100.0)
    trend_campaign_pct: float = Field(ge=0.0, le=100.0)
    seasonality_pct: float = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_sum_100(self) -> "WhyAttributionDrivers":
        total = round(
            self.stockout_pct + self.price_gap_pct + self.trend_campaign_pct + self.seasonality_pct,
            2,
        )
        if abs(total - 100.0) > 0.1:
            raise ValueError(f"Why-attribution drivers must sum to 100%, got {total}")
        return self

class ProductTopologyNode(BaseModel):
    sku_id: str
    sku_name_fa: str
    category: str
    current_price_toman: float
    days_of_cover: float
    is_stockout: bool
    own_price_elasticity: float
    velocity_tier: Literal["A_CORE", "B_EMERGING", "C_SLOW_MOVING"]
    x: float
    y: float
    why_attribution: WhyAttributionDrivers

class TransferenceEdge(BaseModel):
    source_sku_id: str
    target_sku_id: str
    transfer_probability: float = Field(ge=0.0, le=1.0)
    migrated_volume_units: float = Field(ge=0.0)
    migrated_value_toman: float = Field(ge=0.0)
    why_attribution: WhyAttributionDrivers

class MigrationTimeBucket(BaseModel):
    jalali_period: str              # e.g. "1403-07-W1"
    source_sku_id: str
    target_sku_id: str
    migrated_volume_units: float
    migrated_value_toman: float
    dominant_driver: Literal["stockout", "price_gap", "trend_campaign", "seasonality"]
```

### ۱.۴ قرارداد افق تطبیقی `/forecast` (`7d / 30d / 90d / 180d` + تا `365d`)
```python
class AdaptiveForecastRequest(BaseModel):
    sku_id: str
    filters: GlobalFilterParams
    horizon_days: Literal[7, 30, 90, 180, 365] = 30
    price_change_pct: float = Field(default=0.0, ge=-0.5, le=1.0)
    promo_discount_pct: float = Field(default=0.0, ge=0.0, le=0.6)
    include_cannibalization: bool = True

class HorizonAvailability(BaseModel):
    horizon_days: Literal[7, 30, 90, 180, 365]
    unlocked: bool
    required_history_months: int     # 3 برای 7/30، 6 برای 90، 12 برای 180، 36 برای 365
    lock_reason_fa: str | None = None

class AdaptiveForecastSeriesPoint(BaseModel):
    date: str
    jalali_date: str
    p10: float
    p50: float
    p90: float
    band_width_pct: float            # ((p90 - p10) / max(p50, 1e-6)) * 100 — شفافیت بازشدن بازه اطمینان
```
* **قانون سروری:** اگر `horizon_days == 365` درخواست شود اما `history_depth_months < 36` باشد، API با `HTTP 422` و پیام فارسی شفاف پاسخ می‌دهد (`"پیش‌بینی ۱۲ ماهه نیازمند حداقل ۳۶ ماه سابقه دیتاست است"`). همچنین در حالت مجاز، SLA پاسخ شبیه‌ساز What-If زیر `500ms` قفل می‌شود.

---

## ۲. فلوهای ۸ گانه محصول (Mermaid Diagrams & Exact Contracts)

### ۲.۱ فلو ۱: آپلود ERP ← پاک‌سازی ایجنتی ← دروازه سلامت Pandera (`/data-health`)
```mermaid
sequenceDiagram
    actor Admin as مدیر داده / IT
    participant UI as Next.js (/data-health)
    participant API as FastAPI (/api/v1/ingestion/upload)
    participant Norm as Agent 1: ERP Normalizer
    participant DE as Agent 2: Data Engineering (.shift(1))
    participant Gate as Pandera Contract Gate
    participant Store as Parquet / DuckDB + Redis

    Admin->>UI: انتخاب نوع ERP (راهکاران/ورآنگار/مبنا) + آپلود فایل
    UI->>API: POST /api/v1/ingestion/upload (Multipart + erp_vendor)
    API->>Norm: نگاشت ستون‌ها، اصلاح عطف‌به‌ماسَبَق، جداسازی اشانتیون، تاریخ شمسی
    Norm->>DE: تولید ویژگی‌های زمان‌محور ضدنشت (.shift(1))
    DE->>Gate: اجرای قراردادهای Pandera + محاسبه history_depth_months
    alt خطای ساختاری بحرانی
        Gate-->>API: overall_score < 60, module_readiness=BLOCKED
        API-->>UI: 202 DataHealthReport (BLOCKED + لیست خطاهای ستونی)
    else آماده یا قابل‌مصرف
        Gate->>Store: ذخیره Parquet استاندارد + ابطال کش Redis
        API-->>UI: 202 DataHealthReport (READY/DEGRADED + دکمه بازآموزش)
    end
```

### ۲.۲ فلو ۲: کف نقدینگی CFO و باندل سودآور M8 ← گراف تصمیم (`/optimizer` → `/decisions`)
```mermaid
sequenceDiagram
    actor CFO as مدیر مالی / فروش
    participant Opt as UI (/optimizer)
    participant M8 as FastAPI + HiGHS MILP (/optimize/run)
    participant Shield as Fair Pricing & A/B/C Guardrail
    participant DecAPI as FastAPI (/api/v1/decisions)
    participant Supa as Supabase (decision_context_logs)

    CFO->>Opt: تنظیم کف سود نقدی، بودجه A/B/C، سپر قیمت منصفانه و تب Smart Bundle
    Opt->>M8: POST /api/v1/optimize/run (constraints + enable_smart_bundling + abc_budget)
    M8->>Shield: بررسی سقف قیمت منصفانه (بر پایه COGS/جایگزینی/خوشه)
    alt تناقض قیدها (Infeasible)
        M8-->>Opt: status="INFEASIBLE" + گزارش IIS Conflict Resolver + پیشنهاد اصلاح
    else حل بهینه زیر 3s
        M8-->>Opt: سبد قیمت + جفت‌های باندل سودآور + Optimizer's Curse Guard
        CFO->>Opt: تأیید یا ویرایش دستی + انتخاب برچسب چرایی (Why Tag)
        Opt->>DecAPI: POST /api/v1/decisions (scenario_id, action_type, why_tags, reason_fa)
        DecAPI->>Supa: INSERT INTO decision_context_logs (with org_id RLS)
        Note over Supa: Job پیگیری خودکار ۳۰ و ۶۰ روز بعد سود واقعی را مقایسه می‌کند
    end
```

### ۲.۳ فلو ۳: کسری موجودی و سفارش ردشده (M2) ← انتقال تقاضا (`/demand` → `/topology` → `/optimizer`)
```mermaid
flowchart LR
    A["لاگ فروش + سفارش‌های ردشده ویزیتور/آنلاین"] --> B["M2: Stacked-MNAR-Ensemble<br/>بازسازی تقاضای واقعی"]
    B --> C["تشخیص گره/محصول دارای Stockout یا Price Gap"]
    C --> D["/topology?mode=demand_transference<br/>محاسبه P_ij + جریان کوچ زمانی"]
    D --> E["موتور Why-Attribution<br/>(Stockout + PriceGap + Trend + Season = 100%)"]
    E --> F["تزریق ضرایب انتقال به M8 (/optimizer)<br/>برای جلوگیری از تخفیف هرز یا کمبود زنجیره‌ای"]
```
* **قرارداد انتقال بین صفحات:** کلیک روی `ارسال به بهینه‌ساز` در `/topology` پارامترهای `?source_sku=...&transference_mode=true` را به `/optimizer` منتقل می‌کند.

### ۲.۴ فلو ۴: حلقه موبایل ریزش خاموش (`M4` → `/app/churn` → `/decisions`)
```mermaid
sequenceDiagram
    participant M4 as M4 Radar (RankAvg + HMM)
    participant WF as Workflows Engine (/settings/workflows)
    actor Rep as مدیر فروش / ویزیتور (PWA)
    participant Mobile as /app/churn
    participant DB as Supabase (alert_actions + decision_context_logs)

    M4->>WF: شناسایی مشتری بحرانی (risk_tier="CRITICAL", TreeSHAP reasons)
    WF->>Rep: اعلان پیام‌رسان / نوتیفیکیشن با Deep Link به /app/churn?node_id=...
    Rep->>Mobile: مشاهده امتیاز HMM + ۳ دلیل فارسی TreeSHAP + دکمه‌های ۴۶px
    Rep->>Mobile: لمس [ثبت ویزیت فوری] یا [تخفیف هدفمند] + انتخاب دلیل
    Mobile->>DB: POST /api/v1/workflows/exceptions/{id}/action + log to decision_context_logs
    DB-->>Mobile: به‌روزرسانی وضعیت به ACTIONED و کسر از صف بحرانی
```

### ۲.۵ فلو ۵: اثبات پایلوت کنترل‌شده A/B منطقه‌ای (`/experiments`)
```mermaid
sequenceDiagram
    actor Lead as مدیر فروش / تحلیلگر رشد
    participant ExpUI as UI (/experiments)
    participant API as FastAPI (/api/v1/experiments/*)
    participant Supa as Supabase (ab_experiments)

    Lead->>ExpUI: انتخاب هدف (قیمت‌گذاری M8 یا باندل رسوبی) + منطقه آزمون
    ExpUI->>API: POST /api/v1/experiments/match-pairs (filters + target_metric)
    API-->>ExpUI: جفت منطقه/خوشه هم‌تراز (Propensity Score + Pre-trend Parallel Check)
    Lead->>ExpUI: تأیید و شروع پایلوت ۶۰ روزه
    ExpUI->>API: POST /api/v1/experiments (treatment_regions, control_regions, start_date, end_date)
    API->>Supa: INSERT INTO ab_experiments (status='RUNNING')
    Note over API,Supa: تجمیع روزانه حاشیه سود نقدی + آزمون t/bootstrap برای معناداری
    ExpUI->>API: GET /api/v1/experiments/{id}/results
    API-->>ExpUI: cash_margin_lift_pct (+3%..+7%), p_value, ci_95_lower/upper, spill_guard_ok
```

### ۲.۶ فلو ۶: فید یک‌طرفه سرور ترند خارجی (`/trends` — Zero ERP Egress)
```mermaid
flowchart LR
    EXT["سرور ابری ترند خارجی<br/>(شبکه‌های اجتماعی، نرخ ارز، بورس کالا، جست‌وجو)"] -->|"One-Way Signed Pull/Push (TLS + HMAC)<br/>۰ بایت خروج داده ERP مشتری"| SYNC["Worker داخلی Docker<br/>(/api/v1/trends/sync)"]
    SYNC --> SUPA["Supabase: external_trend_feeds<br/>(Read-Only برای کاربران)"]
    SUPA --> M3["M3: فیلتر موج ۶–۸ هفته‌ای Fad vs روند پایدار"]
    SUPA --> M5["M5: تعدیل Cold-Start و پیش‌بینی چندافقی"]
    SUPA --> M6["M6: سیگنال وایرال کمپین‌ها"]
```
* **قانون امنیتی قفل‌شده:** کانتینر مدل و دیتابیس مشتری هیچ Endpoint خروجی به سرور ترند برای ارسال فاکتور یا شناسه مشتری ندارد (`Zero Egress`).

### ۲.۷ فلو ۷: ویسپر و پایپلاین صفر-توهم-عددی (`/whisper` & `/app/whisper`)
```mermaid
sequenceDiagram
    actor User as مدیر / CFO
    participant UI as /whisper یا /app/whisper
    participant Agent as Whisper Router (/api/v1/whisper/chat)
    participant MCP as Deterministic Tools (M1..M8 + DuckDB)

    User->>UI: پرسش صوتی (STT) یا متنی فارسی (همراه با GlobalFilterParams)
    UI->>Agent: POST /api/v1/whisper/chat (query, channel, active_context)
    Agent->>MCP: فراخوانی ابزارهای قطعی (e.g. get_m4_churn, run_m8_bundle)
    MCP-->>Agent: خروجی JSON + اعداد دقیق + جدول/Plotly JSON
    Agent-->>UI: پاسخ فارسی متکی بر مقادیر خروجی ابزار + آرایه agent_trace (نام تابع، پارامتر، زمان ms)
    Note over UI,Agent: هرگونه عدد بدون منبع ابزار در لایه Guardrail رد یا جایگزین می‌شود
```

### ۲.۸ فلو ۸: بازآموزش یک‌کلیکی (SSE) و بازگشت ایمن (`/data-health`)
```mermaid
sequenceDiagram
    actor Admin as مدیر داده / ادمین
    participant UI as /data-health
    participant API as FastAPI (/api/v1/mlops/retrain)
    participant Supa as Supabase (mlops_retrain_jobs)
    participant ML as Training Runner + 27 Leakage Tests

    Admin->>UI: کلیک روی [شروع بازآموزش امن]
    UI->>API: POST /api/v1/mlops/retrain -> باز شدن EventSource (SSE)
    API->>Supa: INSERT mlops_retrain_jobs (status='RUNNING', prev_manifest_version)
    API-->>UI: event: progress (گام ۱: اعتبارسنجی Pandera)
    API->>ML: اجرای آموزش و تورنمنت روی دیتای جدید
    API->>ML: اجرای اجباری ۲۷ تست ضدنشت (pytest zero-leakage suite)
    alt تست ضدنشت رد شود یا دقت از آستانه افت کند
        ML-->>API: gate_passed=false
        API->>Supa: UPDATE status='ROLLED_BACK', rollback_reason=...
        API-->>UI: event: rollback (نگهداری مدل قبلی + گزارش خطا)
    else ۲۷/۲۷ PASS و بهبود یا ثبات معیارها
        API->>Supa: UPDATE status='PROMOTED', new_manifest_version
        API-->>UI: event: complete (آپدیت LiveModelProvenanceBar در کل اپ)
    end
```

---

## ۳. مایگریشن دقیق Supabase و سیاست‌های سخت‌گیرانه RLS (`002_sanjeh_v6_3_enterprise_contracts.sql`)

مایگریشن زیر مطابق استانداردهای `supabase` و `supabase-postgres-best-practices` طراحی شده است:
* استفاده انحصاری از `TO authenticated` (عدم استفاده از `auth.role()` منسوخ).
* جداسازی دقیق سطح سازمان (`org_id`) با خواندن `app_metadata` از JWT (`auth.jwt() -> 'app_metadata' ->> 'org_id'`) — ممنوعیت مطلق استفاده از `user_metadata` قابل‌ویرایش کاربر.
* کش‌کردن توابع Auth با `(select auth.uid())` و `(select ...)` برای کارایی بالا (`InitPlan` optimization).
* اجبار کامل RLS (`ENABLE` + `FORCE ROW LEVEL SECURITY`) روی تمام ۴ جدول و ایندکس‌گذاری تمام ستون‌های کلیدی RLS و فیلتر.
* تنظیم Viewها با `WITH (security_invoker = true)` در Postgres 16.

```sql
-- ============================================================================
-- SANJEH v6.3 Enterprise Contracts Migration (P02)
-- Tables: decision_context_logs, ab_experiments, external_trend_feeds, mlops_retrain_jobs
-- ============================================================================

-- Helper schema & strict JWT app_metadata extractors (SECURITY INVOKER, search_path locked)
CREATE SCHEMA IF NOT EXISTS sanjeh_auth;

CREATE OR REPLACE FUNCTION sanjeh_auth.current_org_id()
RETURNS UUID
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = ''
AS $$
  SELECT NULLIF((auth.jwt() -> 'app_metadata' ->> 'org_id'), '')::uuid;
$$;

CREATE OR REPLACE FUNCTION sanjeh_auth.current_sanjeh_role()
RETURNS TEXT
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = ''
AS $$
  SELECT COALESCE(auth.jwt() -> 'app_metadata' ->> 'sanjeh_role', 'viewer');
$$;

-- ----------------------------------------------------------------------------
-- 1. DECISION CONTEXT LOGS (Organizational Memory & 30-60d Closed Loop)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.decision_context_logs (
    decision_id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID NOT NULL,
    actor_user_id           UUID NOT NULL,
    actor_role              TEXT NOT NULL CHECK (actor_role IN ('cfo', 'sales_manager', 'category_manager', 'visitor', 'admin')),
    source_module           TEXT NOT NULL CHECK (source_module IN ('M4', 'M5', 'M8', 'TOPOLOGY_M4', 'MOBILE_PWA')),
    entity_type             TEXT NOT NULL CHECK (entity_type IN ('SKU', 'BUNDLE', 'NODE', 'CLUSTER', 'REGION')),
    entity_id               VARCHAR(128) NOT NULL,
    scenario_id             UUID REFERENCES public.opt_scenarios(scenario_id) ON DELETE SET NULL,
    model_recommended_json  JSONB NOT NULL,
    human_decision_json     JSONB NOT NULL,
    decision_action         TEXT NOT NULL CHECK (decision_action IN ('APPROVED', 'MODIFIED', 'REJECTED')),
    why_tags                TEXT[] NOT NULL DEFAULT '{}',
    rationale_fa            TEXT NOT NULL CHECK (char_length(trim(rationale_fa)) >= 3),
    expected_margin_delta   NUMERIC(20, 2) NOT NULL DEFAULT 0,
    actual_margin_30d       NUMERIC(20, 2),
    actual_margin_60d       NUMERIC(20, 2),
    outcome_status          TEXT NOT NULL DEFAULT 'PENDING_30D' CHECK (outcome_status IN ('PENDING_30D', 'EVALUATED_30D', 'EVALUATED_60D', 'CANCELLED')),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    evaluated_at            TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_dcl_org_created ON public.decision_context_logs (org_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_dcl_actor ON public.decision_context_logs (actor_user_id);
CREATE INDEX IF NOT EXISTS idx_dcl_entity ON public.decision_context_logs (org_id, entity_type, entity_id);
CREATE INDEX IF NOT EXISTS idx_dcl_why_tags_gin ON public.decision_context_logs USING GIN (why_tags);

ALTER TABLE public.decision_context_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.decision_context_logs FORCE ROW LEVEL SECURITY;

CREATE POLICY dcl_select_org ON public.decision_context_logs
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));

CREATE POLICY dcl_insert_actor ON public.decision_context_logs
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND actor_user_id = (select auth.uid())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager', 'category_manager', 'visitor')
    );

-- Managers/admins may update outcome fields or append follow-up within same org without reassigning org_id/actor
CREATE POLICY dcl_update_org_managers ON public.decision_context_logs
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (
            actor_user_id = (select auth.uid())
            OR (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo')
        )
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (
            actor_user_id = (select auth.uid())
            OR (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo')
        )
    );

-- ----------------------------------------------------------------------------
-- 2. CONTROLLED REGIONAL A/B EXPERIMENTS (60-Day Cash Margin Proof)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.ab_experiments (
    experiment_id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID NOT NULL,
    created_by_user_id      UUID NOT NULL,
    title_fa                VARCHAR(255) NOT NULL,
    hypothesis_fa           TEXT NOT NULL,
    target_module           TEXT NOT NULL CHECK (target_module IN ('M6', 'M8', 'M8_BUNDLE')),
    treatment_regions       TEXT[] NOT NULL CHECK (cardinality(treatment_regions) >= 1),
    control_regions         TEXT[] NOT NULL CHECK (cardinality(control_regions) >= 1),
    propensity_match_score  NUMERIC(6, 4) NOT NULL CHECK (propensity_match_score BETWEEN 0 AND 1),
    pre_trend_parallel_ok   BOOLEAN NOT NULL DEFAULT FALSE,
    start_date              DATE NOT NULL,
    end_date                DATE NOT NULL,
    status                  TEXT NOT NULL DEFAULT 'DRAFT' CHECK (status IN ('DRAFT', 'RUNNING', 'COMPLETED', 'HALTED', 'PROMOTED')),
    cash_margin_lift_pct    NUMERIC(8, 4),
    p_value                 NUMERIC(10, 6),
    ci_95_lower             NUMERIC(8, 4),
    ci_95_upper             NUMERIC(8, 4),
    metrics_snapshot_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_ab_dates CHECK (end_date > start_date),
    CONSTRAINT chk_ab_disjoint_regions CHECK (NOT (treatment_regions && control_regions))
);

CREATE INDEX IF NOT EXISTS idx_ab_org_status ON public.ab_experiments (org_id, status, start_date DESC);
CREATE INDEX IF NOT EXISTS idx_ab_creator ON public.ab_experiments (created_by_user_id);

ALTER TABLE public.ab_experiments ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ab_experiments FORCE ROW LEVEL SECURITY;

CREATE POLICY ab_select_org ON public.ab_experiments
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));

CREATE POLICY ab_insert_org_lead ON public.ab_experiments
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND created_by_user_id = (select auth.uid())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager', 'analyst')
    );

CREATE POLICY ab_update_org_lead ON public.ab_experiments
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager')
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager')
    );

-- ----------------------------------------------------------------------------
-- 3. EXTERNAL ONE-WAY TREND FEEDS (Zero ERP Egress, Read-Only for Tenants)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.external_trend_feeds (
    feed_id                 UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID,  -- NULL = Verified Global Iran Market Feed; UUID = Org-subscribed category feed
    signal_source           TEXT NOT NULL CHECK (signal_source IN ('SOCIAL_VIRAL', 'FX_IME_COMMODITY', 'SEARCH_VELOCITY', 'COMPETITOR_INDEX')),
    category_tag            VARCHAR(100) NOT NULL,
    signal_title_fa         VARCHAR(255) NOT NULL,
    signal_strength         NUMERIC(6, 3) NOT NULL CHECK (signal_strength >= 0),
    estimated_lifespan_wks  SMALLINT NOT NULL CHECK (estimated_lifespan_wks BETWEEN 1 AND 104),
    fad_classification      TEXT NOT NULL CHECK (fad_classification IN ('SHORT_FAD_6_8W', 'SUSTAINED_TREND', 'MACRO_SHOCK')),
    signature_hmac          VARCHAR(128) NOT NULL,
    is_enabled_for_models   BOOLEAN NOT NULL DEFAULT TRUE,
    observed_at             TIMESTAMPTZ NOT NULL,
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    payload_json            JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_etf_org_source ON public.external_trend_feeds (org_id, signal_source, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_etf_category ON public.external_trend_feeds (category_tag, fad_classification);

ALTER TABLE public.external_trend_feeds ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.external_trend_feeds FORCE ROW LEVEL SECURITY;

-- Strictly Read-Only SELECT for authenticated tenants; only backend service_role ingests verified feeds
CREATE POLICY etf_select_tenant_or_global ON public.external_trend_feeds
    FOR SELECT TO authenticated
    USING (org_id IS NULL OR org_id = (select sanjeh_auth.current_org_id()));

-- Authenticated admins/analysts may toggle model-injection switch ONLY on their org-scoped rows
CREATE POLICY etf_update_toggle_org ON public.external_trend_feeds
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'category_manager', 'analyst')
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'category_manager', 'analyst')
    );

-- ----------------------------------------------------------------------------
-- 4. MLOPS RETRAIN & ROLLBACK JOBS (27 Leakage Tests Gate)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.mlops_retrain_jobs (
    job_id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID NOT NULL,
    triggered_by_user_id    UUID NOT NULL,
    dataset_name            VARCHAR(255) NOT NULL,
    dataset_row_count       BIGINT NOT NULL CHECK (dataset_row_count >= 0),
    history_depth_months    SMALLINT NOT NULL CHECK (history_depth_months >= 0),
    prev_manifest_version   VARCHAR(32) NOT NULL,
    new_manifest_version    VARCHAR(32),
    status                  TEXT NOT NULL DEFAULT 'QUEUED' CHECK (status IN ('QUEUED', 'PANDERA_GATE', 'TRAINING', 'LEAKAGE_AUDIT', 'PROMOTED', 'ROLLED_BACK', 'FAILED')),
    pandera_score           NUMERIC(5, 2),
    leakage_tests_passed    SMALLINT NOT NULL DEFAULT 0,
    leakage_tests_total     SMALLINT NOT NULL DEFAULT 27,
    metrics_diff_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    rollback_reason_fa      TEXT,
    started_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at             TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_mrj_org_started ON public.mlops_retrain_jobs (org_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_mrj_status ON public.mlops_retrain_jobs (org_id, status);

ALTER TABLE public.mlops_retrain_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mlops_retrain_jobs FORCE ROW LEVEL SECURITY;

CREATE POLICY mrj_select_org ON public.mlops_retrain_jobs
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));

CREATE POLICY mrj_insert_engineer ON public.mlops_retrain_jobs
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND triggered_by_user_id = (select auth.uid())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'data_engineer')
    );

-- State progression & rollback written by backend worker (service_role) or admin rollback trigger
CREATE POLICY mrj_update_admin_rollback ON public.mlops_retrain_jobs
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) = 'admin'
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) = 'admin'
        AND status IN ('ROLLED_BACK')
    );

-- ----------------------------------------------------------------------------
-- 5. SECURITY INVOKER ANALYTICAL VIEW (Closed-Loop Decision ROI)
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW public.v_decision_roi_summary
WITH (security_invoker = true) AS
SELECT
    org_id,
    source_module,
    decision_action,
    COUNT(*) AS total_decisions,
    COALESCE(SUM(expected_margin_delta), 0) AS expected_margin_sum,
    COALESCE(SUM(actual_margin_30d), 0) AS realized_30d_margin_sum,
    COALESCE(SUM(actual_margin_60d), 0) AS realized_60d_margin_sum
FROM public.decision_context_logs
GROUP BY org_id, source_module, decision_action;
```

---

## ۴. چک‌لیست تست و پذیرش امنیتی (Critic & Strix RLS Verification)

1. **آزمون ایزوله‌سازی مستأجر (Multi-Tenant BOLA Test):** کاربر سازمان A با توکن `authenticated` نباید بتواند حتی ۱ ردیف از سازمان B را در هر ۴ جدول بخواند یا تغییر دهد.
2. **آزمون منع دست‌کاری فید یک‌طرفه (`external_trend_feeds`):** هیچ کاربر `authenticated` نباید مجاز به `INSERT` یا `DELETE` روی `external_trend_feeds` باشد؛ ردیف‌های عمومی (`org_id IS NULL`) توسط هیچ مستأجری قابل `UPDATE` نیستند.
3. **آزمون صحت قراردادها:**
   * جمع درایورهای `WhyAttributionDrivers` همیشه برابر با `100.0` است.
   * افق `365d` در `/forecast` فقط زمانی باز می‌شود که `history_depth_months >= 36`.
   * تمام اندپوینت‌های تحلیلی `DataTransparencyMeta` و `LiveModelProvenance` را برمی‌گردانند.
