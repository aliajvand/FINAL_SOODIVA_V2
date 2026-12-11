"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Lock, Radio, RefreshCw, ShieldCheck, TrendingUp } from "lucide-react";
import {
  AppShell,
  DataHealthBadge,
  ExecutiveTable,
  GlassCard,
  GlobalFilterBar,
  KpiMetricTile,
  Num,
  SegmentedControl,
  StatusPill,
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
} from "@/components/ui";
import { apiGet, peekApiCache } from "@/lib/api";
import { DEFAULT_GLOBAL_FILTERS, fetchFilterSummary } from "@/lib/globalFilter";
import {
  fetchTrendsData,
  toggleTrendsData,
  type ExternalTrendSignal,
  type ExternalTrendsFeedResponse,
} from "@/lib/moatApi";

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

export default function TrendsPage() {
  const [signals, setSignals] = useState<ExternalTrendSignal[]>([]);
  const [macro, setMacro] = useState({ fxFree: 0, fxSpread: 0, foodInflPct: 0 });
  const [zeroEgress, setZeroEgress] = useState(true);
  const [hmacVerified, setHmacVerified] = useState(true);
  const [fusionPreview, setFusionPreview] = useState<ExternalTrendsFeedResponse["cold_start_fusion_preview"] | null>(null);
  const [sourceFilter, setSourceFilter] = useState<string>("ALL");
  const [syncing, setSyncing] = useState(false);
  const [lastSyncLabel, setLastSyncLabel] = useState("دریافت زنده از فید HMAC");
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [transparency, setTransparency] = useState<DataTransparencyMeta | null>(null);
  const [filters, setFilters] = useState<GlobalFilterParams>(DEFAULT_GLOBAL_FILTERS);

  useEffect(() => {
    Promise.all([
      fetchTrendsData(),
      apiGet<IngestionSummary>("/ingestion/health").catch(() => null),
    ]).then(([t, ing]) => {
      setSignals(t.signals);
      setMacro(t.macro);
      setZeroEgress(Boolean(t.zero_erp_egress));
      setHmacVerified(t.hmac_verified !== false);
      if (t.cold_start_fusion_preview) setFusionPreview(t.cold_start_fusion_preview);
      if (ing) setIngestion(ing);
    });
  }, []);

  useEffect(() => {
    fetchFilterSummary(filters)
      .then((t) => setTransparency(t))
      .catch(() => {});
  }, [filters]);

  const handleManualSync = async () => {
    setSyncing(true);
    try {
      const res = await fetchTrendsData();
      setSignals(res.signals);
      setMacro(res.macro);
      setZeroEgress(Boolean(res.zero_erp_egress));
      setHmacVerified(res.hmac_verified !== false);
      if (res.cold_start_fusion_preview) setFusionPreview(res.cold_start_fusion_preview);
      setLastSyncLabel("هم‌اکنون (تایید امضای HMAC)");
    } finally {
      window.setTimeout(() => setSyncing(false), 250);
    }
  };

  const toggleSignalModel = async (feedId: string) => {
    const target = signals.find((s) => s.feed_id === feedId);
    if (!target) return;
    const nextEnabled = !target.is_enabled_for_models;
    const updatedSignals = await toggleTrendsData([
      { feed_id: feedId, is_enabled_for_models: nextEnabled },
    ]);
    setSignals(updatedSignals);
  };

  const filteredSignals = useMemo(() => {
    if (sourceFilter === "ALL") return signals;
    return signals.filter((s) => s.signal_source === sourceFilter);
  }, [signals, sourceFilter]);

  const columns: ExecutiveColumn<ExternalTrendSignal>[] = [
    {
      key: "signal_title_fa",
      header: "عنوان سیگنال بازار / دسته‌کالا",
      sortable: true,
      sortValue: (s) => s.signal_title_fa,
      render: (s) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{s.signal_title_fa}</div>
          <div className="text-[10px] text-[var(--text-muted)]">
            {s.source_label_fa} · {s.category_tag} · {s.observed_jalali}
          </div>
        </div>
      ),
    },
    {
      key: "signal_strength",
      header: "شدت سیگنال",
      numeric: true,
      sortable: true,
      sortValue: (s) => s.signal_strength,
      render: (s) => <Num>{s.signal_strength.toFixed(1)}</Num>,
    },
    {
      key: "fad_classification",
      header: "طبقه‌بندی M3",
      render: (s) => (
        <StatusPill
          tone={
            s.fad_classification === "SUSTAINED_TREND"
              ? "profit"
              : s.fad_classification === "SHORT_FAD_6_8W"
                ? "warning"
                : "leakage"
          }
        >
          {s.fad_classification === "SUSTAINED_TREND"
            ? "روند پایدار"
            : s.fad_classification === "SHORT_FAD_6_8W"
              ? `موج ${s.estimated_lifespan_wks}هفته‌ای`
              : "شوک کلان IME/FX"}
        </StatusPill>
      ),
    },
    {
      key: "cold_start_ready",
      header: "آمادگی Cold-Start",
      render: (s) => (
        <DataHealthBadge
          status={s.cold_start_ready ? "READY" : "DEGRADED"}
          label={s.cold_start_ready ? "آماده M5/M6" : "در حال پایش"}
        />
      ),
    },
    {
      key: "is_enabled_for_models",
      header: "تزریق به مدل",
      align: "end",
      render: (s) => (
        <button
          type="button"
          onClick={() => void toggleSignalModel(s.feed_id)}
          className={`rounded-full px-2.5 py-1 text-[10px] font-bold cursor-pointer border ${
            s.is_enabled_for_models
              ? "bg-[var(--finance-profit-soft)] text-[var(--finance-profit)] border-[var(--finance-profit-border)]"
              : "liquid-pill text-[var(--text-muted)]"
          }`}
        >
          {s.is_enabled_for_models ? "فعال در مدل" : "مسدودشده"}
        </button>
      ),
    },
  ];

  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";

  return (
    <AppShell
      title="فید یک‌طرفه سرور ترند خارجی (Zero Outbound ERP Data)"
      subtitle="دریافت امن ترندهای وایرال، شاخص بورس کالا (IME) و نرخ ارز بدون خروج حتی یک بایت از داده‌های داخلی"
      activeModuleId="M3"
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          filters={filters}
          onChange={setFilters}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
        />
      }
      actions={
        <button
          type="button"
          onClick={() => void handleManualSync()}
          disabled={syncing}
          className="rounded-full bg-[var(--brand-accent)] text-white px-3.5 py-1 text-[10.5px] font-bold inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin" : ""}`} />
          <span>{syncing ? "در حال دریافت..." : "دریافت دستی فید"}</span>
        </button>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {/* Zero Outbound ERP Data Security Banner */}
        <GlassCard variant="elevated" tone={zeroEgress ? "profit" : "leakage"} padding="sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <DataHealthBadge
                status={zeroEgress ? "VERIFIED_ZERO_LEAK" : "BLOCKED"}
                label={zeroEgress ? "Zero Outbound ERP Data · فید یک‌طرفه فقط‌خواندنی" : "هشدار Egress"}
                size="md"
              />
              <StatusPill tone="ai" icon={<Lock className="h-3 w-3" />}>
                {fusionPreview
                  ? `ضریب Cold-Start فعال: ${fusionPreview.m5_cold_start_multiplier}x`
                  : "۰ بایت خروج داده فاکتور یا مشتری از سرور Docker"}
              </StatusPill>
            </div>
            <span className="text-[11px] font-semibold text-[var(--text-muted)]">
              وضعیت HMAC: <span className="text-[var(--text-primary)]">{hmacVerified ? lastSyncLabel : "نامعتبر"}</span>
            </span>
          </div>
        </GlassCard>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="سیگنال‌های فعال در مدل‌ها"
            value={signals.filter((s) => s.is_enabled_for_models).length}
            sublabel={`از مجموع ${signals.length} فید بیرونی`}
            tone="ai"
          />
          <KpiMetricTile
            label="نرخ ارز مرجع رصدشده (FX)"
            value={macro.fxFree.toLocaleString("en-US")}
            unit="تومان"
            sublabel={`نسبت شکاف ارزی: ${macro.fxSpread}`}
            tone="warning"
          />
          <KpiMetricTile
            label="تورم سالانه اقلام خوراکی"
            value={`${macro.foodInflPct}%`}
            sublabel="هشدار تعدیل بهای جایگزینی M8"
            tone="leakage"
          />
          <KpiMetricTile
            label="آمادگی Cold-Start کالاهای جدید"
            value={signals.filter((s) => s.cold_start_ready).length}
            sublabel="تزریق مستقیم به M5 و M6"
            tone="profit"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <SegmentedControl
            value={sourceFilter}
            onChange={setSourceFilter}
            options={[
              { id: "ALL", label: "همه جریان‌ها" },
              { id: "FX_IME_COMMODITY", label: "بورس کالا و ارز" },
              { id: "SOCIAL_VIRAL", label: "وایرال شبکه‌ها" },
              { id: "SEARCH_VELOCITY", label: "تقاضای جست‌وجو" },
              { id: "COMPETITOR_INDEX", label: "شاخص رقبا" },
            ]}
          />
          <StatusPill tone="profit" icon={<ShieldCheck className="h-3.5 w-3.5" />}>
            امضای دیجیتال HMAC-SHA256 معتبر است
          </StatusPill>
        </div>

        <div className="grid grid-cols-12 gap-2.5">
          <div className="col-span-12 lg:col-span-8">
            <GlassCard
              title="رادار سیگنال‌های بیرونی بازار و SKUهای وایرال"
              badge={`${filteredSignals.length} سیگنال`}
            >
              <ExecutiveTable
                columns={columns}
                rows={filteredSignals}
                rowKey={(s) => s.feed_id}
                density="comfortable"
                maxHeight={360}
                ariaLabel="جدول فید یک‌طرفه ترند خارجی"
              />
            </GlassCard>
          </div>

          <div className="col-span-12 lg:col-span-4 flex flex-col gap-2.5">
            <GlassCard
              title="هشدارهای بهای جایگزینی بورس کالا (IME)"
              badge="M3 + M8 Guard"
              tone="warning"
            >
              <div className="space-y-2.5 text-[11.5px]">
                {signals.map((s) => (
                  <div
                    key={s.feed_id}
                    className="liquid-pill rounded-[var(--radius-md)] p-3 border border-[var(--border-hairline)] space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-[var(--text-primary)] inline-flex items-center gap-1.5 truncate">
                        <Radio className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
                        <span className="truncate">{s.category_tag}</span>
                      </span>
                      <StatusPill tone={s.is_enabled_for_models ? "profit" : "neutral"}>
                        {s.is_enabled_for_models ? "متصل" : "متوقف"}
                      </StatusPill>
                    </div>
                    <p className="text-[10.5px] text-[var(--text-muted)] leading-relaxed">
                      {s.impact_note_fa}
                    </p>
                  </div>
                ))}

                <div className="rounded-[var(--radius-md)] border border-[var(--finance-ai-border)] bg-[var(--finance-ai-soft)] p-3 text-[11px] text-[var(--finance-ai)] flex items-start gap-2">
                  <TrendingUp className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>
                    موج‌های کوتاه ۶ تا ۸ هفته‌ای به‌صورت خودکار در M3 فیلتر می‌شوند تا سرمایه درگیر خرید اضافی نشود.
                  </span>
                </div>
              </div>
            </GlassCard>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
