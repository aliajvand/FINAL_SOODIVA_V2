"use client";

import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowUpLeft, Database, Lock, ShieldCheck, Unlock, Zap } from "lucide-react";
import {
  AppShell,
  BlindVaultProofSection,
  ChartCard,
  DynamicPlotlyChart,
  GlassCard,
  GlobalFilterBar,
  KpiMetricTile,
  Num,
  SegmentedControl,
  StatusPill,
  UndoResetBar,
  WhatIfSlider,
  type DataTransparencyMeta,
  type GlobalFilterParams,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, apiPost, formatTomanM, peekApiCache } from "@/lib/api";
import {
  previewColdStartForecast,
  type ColdStartPreviewResponse,
} from "@/lib/moatApi";
import { getChartColors } from "@/lib/chartColors";
import {
  buildFilterQueryString,
  DEFAULT_GLOBAL_FILTERS,
  isGlobalFilterDirty,
} from "@/lib/globalFilter";
import { usePageHistory } from "@/lib/usePageHistory";

interface ForecastSku {
  sku_id: string;
  sku_name: string;
  category: string;
  base_list_price: number;
  own_price_elasticity: number;
  promo_lift_factor: number;
  baseline_daily_p50: number;
  newsvendor?: {
    q_star: number;
    q_raw: number;
    c_u: number;
    c_o: number;
    spoilage_rate: number;
    baseline_daily_p50: number;
    newsvendor_daily_qty: number;
    delta_vs_p50_pct: number;
  };
}

interface ForecastSkusResponse {
  data_transparency?: DataTransparencyMeta;
  metrics: {
    wape: number;
    fva: number;
    bias: number;
    cqr_empirical_coverage_pct: number;
    naive_wape: number;
  };
  skus: ForecastSku[];
}

interface HorizonOption {
  horizon_days: 7 | 14 | 30 | 90 | 180 | 365;
  tier: string;
  label_fa: string;
  unlocked: boolean;
  required_history_days: number;
  required_history_months: number;
  lock_reason_fa?: string | null;
}

interface HorizonsResponse {
  history_depth_months: number;
  history_depth_days: number;
  horizons: HorizonOption[];
  macro_scenarios: Record<string, { label_fa?: string; cpi_yoy_pct?: number }>;
}

interface ForecastSeriesPt {
  date?: string;
  jalali_date?: string;
  baseline_p50?: number;
  p10: number;
  p50: number;
  p90: number;
  band_width_pct?: number;
  event_tag?: string | null;
}

interface ForecastSimResponse {
  sku_id: string;
  sku_name: string;
  horizon_days: number;
  own_price_elasticity: number;
  base_price: number;
  simulated_price: number;
  projected_qty_p50: number;
  projected_revenue: number;
  projected_margin: number;
  revenue_delta_pct: number;
  margin_delta_pct: number;
  cannibalization_drag_pct: number;
  latency_ms: number;
  data_transparency?: DataTransparencyMeta;
  uncertainty_transparency?: {
    start_band_width_pct: number;
    end_band_width_pct: number;
    mean_band_width_pct: number;
    monotonic_widening: boolean;
  };
  series: ForecastSeriesPt[];
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

type HorizonDays = 7 | 30 | 90 | 180 | 365;
type CpiScenario = "baseline" | "mild_disinflation" | "high_inflation" | "fx_shock";

interface ForecastFilterState {
  skuId: string;
  pricePct: number;
  promoPct: number;
  checkMaturityDays: number;
  includeCannib: boolean;
  horizonDays: HorizonDays;
  historyDepthMonths: 24 | 36;
  cpiScenario: CpiScenario;
  filters: GlobalFilterParams;
}

const INITIAL_FORECAST_STATE: ForecastFilterState = {
  skuId: "",
  pricePct: 4,
  promoPct: 0,
  checkMaturityDays: 30,
  includeCannib: true,
  horizonDays: 30,
  historyDepthMonths: 36,
  cpiScenario: "baseline",
  filters: DEFAULT_GLOBAL_FILTERS,
};

function ForecastPageInner() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);
  const searchParams = useSearchParams();

  const [skusData, setSkusData] = useState<ForecastSkusResponse | null>(() =>
    peekApiCache<ForecastSkusResponse>("/forecast/skus"),
  );
  const [horizonsMeta, setHorizonsMeta] = useState<HorizonsResponse | null>(null);
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [sim, setSim] = useState<ForecastSimResponse | null>(null);
  const [lockNotice, setLockNotice] = useState<string | null>(null);
  const [useNewsvendorQ, setUseNewsvendorQ] = useState<boolean>(true);
  const [coldStartPreview, setColdStartPreview] = useState<ColdStartPreviewResponse | null>(null);
  const [coldStartDays, setColdStartDays] = useState<number>(7);
  const [activeTab, setActiveTab] = useState<"simulator" | "blind-vault">(() =>
    searchParams.get("tab") === "blind-vault" ? "blind-vault" : "simulator",
  );

  const { state, patch, undo, reset, canUndo, isDirty } =
    usePageHistory<ForecastFilterState>(INITIAL_FORECAST_STATE);
  const appliedSkuRef = useRef<string>("");
  const prevStructuralKeyRef = useRef<string>("");

  useEffect(() => {
    const skuParam = searchParams.get("sku");
    if (!skuParam || appliedSkuRef.current === skuParam) return;
    appliedSkuRef.current = skuParam;
    patch({ skuId: skuParam });
  }, [searchParams, patch]);

  const effectiveSkuId = state.skuId || skusData?.skus?.[0]?.sku_id || "SKU-4021";
  const activeSkuObj = useMemo(
    () => (skusData?.skus ?? []).find((s) => s.sku_id === effectiveSkuId) ?? skusData?.skus?.[0] ?? null,
    [skusData, effectiveSkuId],
  );
  const {
    pricePct,
    promoPct,
    checkMaturityDays,
    includeCannib,
    horizonDays,
    historyDepthMonths,
    cpiScenario,
    filters,
  } = state;

  const filterQs = useMemo(() => buildFilterQueryString(filters), [filters]);

  useEffect(() => {
    const sampleLive = Array.from({ length: coldStartDays }, (_, idx) =>
      Math.round((activeSkuObj?.baseline_daily_p50 ?? 420) * (0.9 + 0.04 * (idx % 4))),
    );
    previewColdStartForecast({
      sku_name_fa: `${activeSkuObj?.sku_name ?? "کالای جدید"} (نسخه جدید شروع سرد)`,
      category: activeSkuObj?.category ?? "روغن و خواربار",
      unit_price: activeSkuObj?.base_list_price ?? 145_000,
      live_sales_days: sampleLive,
      horizon_days: 30,
    })
      .then((res) => setColdStartPreview(res))
      .catch(() => {});
  }, [activeSkuObj?.sku_id, activeSkuObj?.sku_name, activeSkuObj?.category, activeSkuObj?.base_list_price, activeSkuObj?.baseline_daily_p50, coldStartDays]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<ForecastSkusResponse>(`/forecast/skus${suffix}`),
      apiGet<HorizonsResponse>(`/forecast/horizons?history_depth_months=${historyDepthMonths}`),
      apiGet<IngestionSummary>("/ingestion/health"),
    ])
      .then(([fc, hz, ing]) => {
        setSkusData(fc);
        setHorizonsMeta(hz);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [filterQs, historyDepthMonths]);

  useEffect(() => {
    const structuralKey = `${effectiveSkuId}|${horizonDays}|${historyDepthMonths}|${cpiScenario}|${filterQs}`;
    const isStructuralChange = prevStructuralKeyRef.current !== structuralKey;
    prevStructuralKeyRef.current = structuralKey;

    const timer = window.setTimeout(() => {
      setLockNotice(null);
      if (isStructuralChange) {
        apiPost<ForecastSimResponse>("/forecast/adaptive", {
          sku_id: effectiveSkuId,
          horizon_days: horizonDays,
          history_depth_months: historyDepthMonths,
          price_change_pct: pricePct / 100,
          promo_discount_pct: promoPct / 100,
          include_cannibalization: includeCannib,
          cpi_scenario: cpiScenario,
          filters,
        })
          .then((res) => setSim(res))
          .catch((err: unknown) => {
            const msg = err instanceof Error ? err.message : "خطا در پیش‌بینی تطبیقی";
            setLockNotice(msg);
          });
      } else {
        apiPost<ForecastSimResponse>("/forecast/what-if", {
          sku_id: effectiveSkuId,
          horizon_days: horizonDays,
          history_depth_months: historyDepthMonths,
          price_change_pct: pricePct / 100,
          promo_discount_pct: promoPct / 100,
          include_cannibalization: includeCannib,
          cpi_scenario: cpiScenario,
          region_or_cluster: filters.region_id && filters.region_id !== "ALL" ? filters.region_id : "ALL",
        })
          .then((res) => setSim(res))
          .catch((err: unknown) => {
            const msg = err instanceof Error ? err.message : "خطا در شبیه‌ساز What-If";
            setLockNotice(msg);
          });
      }
    }, 60);
    return () => window.clearTimeout(timer);
  }, [
    effectiveSkuId,
    pricePct,
    promoPct,
    includeCannib,
    horizonDays,
    historyDepthMonths,
    cpiScenario,
    filterQs,
    filters,
  ]);

  const transparency = sim?.data_transparency ?? skusData?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const scaleFactor = transparency?.filter_scale_factor ?? (totalRows > 0 ? filteredRows / totalRows : 1);
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";

  const liveSeries = useMemo(() => {
    const raw = sim?.series ?? [];
    return raw.map((pt, idx) => {
      const p50 = Number((pt.p50 * scaleFactor).toFixed(1));
      const p10 = Number((pt.p10 * scaleFactor).toFixed(1));
      const p90 = Number((pt.p90 * scaleFactor).toFixed(1));
      const widthPct =
        typeof pt.band_width_pct === "number"
          ? pt.band_width_pct
          : p50 > 0
            ? Number((((p90 - p10) / p50) * 100).toFixed(1))
            : 0;
      return {
        label: pt.jalali_date ?? pt.date ?? `روز ${idx + 1}`,
        p10,
        p50,
        p90,
        widthPct,
      };
    });
  }, [sim, scaleFactor]);

  const fanTraces = useMemo(() => {
    if (!liveSeries.length) return [];
    const xs = liveSeries.map((d) => d.label);
    return [
      {
        type: "scatter",
        mode: "lines",
        name: "باند خوش‌بینانه (P90)",
        x: xs,
        y: liveSeries.map((d) => d.p90),
        line: { color: colors.profit, dash: "dot", width: 1.8 },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "باند محتاطانه (P10)",
        x: xs,
        y: liveSeries.map((d) => d.p10),
        line: { color: colors.ai, dash: "dot", width: 1.8 },
        fill: "tonexty",
        fillcolor: colors.aiSoft,
      },
      {
        type: "scatter",
        mode: "lines",
        name: "پیش‌بینی میانه (P50)",
        x: xs,
        y: liveSeries.map((d) => d.p50),
        line: { color: colors.accent, width: 3, shape: "spline" },
      },
    ];
  }, [liveSeries, colors]);

  const monthlyFinancingPenaltyPct = useMemo(
    () => Number(((checkMaturityDays / 30) * 1.45).toFixed(2)),
    [checkMaturityDays],
  );
  const adjustedMarginDeltaPct = sim
    ? Number((sim.margin_delta_pct - monthlyFinancingPenaltyPct + 1.45).toFixed(2))
    : null;

  const startBandWidth =
    sim?.uncertainty_transparency?.start_band_width_pct ?? liveSeries[0]?.widthPct ?? 0;
  const endBandWidth =
    sim?.uncertainty_transparency?.end_band_width_pct ??
    liveSeries[liveSeries.length - 1]?.widthPct ??
    0;

  const horizon365Meta = horizonsMeta?.horizons?.find((h) => h.horizon_days === 365);
  const is365Unlocked = horizon365Meta ? horizon365Meta.unlocked : historyDepthMonths >= 36;

  const handleDepthSwitch = (nextDepth: "24" | "36") => {
    const months = nextDepth === "36" ? 36 : 24;
    patch({
      historyDepthMonths: months,
      horizonDays: months < 36 && horizonDays === 365 ? 180 : horizonDays,
    });
  };

  return (
    <AppShell
      title="پیش‌بینی چندافقی تطبیقی و شبیه‌ساز زیر ۵۰۰ms (M5)"
      subtitle="بازشدن شفاف باند عدم قطعیت P10–P90، افق ۷ تا ۳۶۵ روزه و محاسبه اثر قیمت و سررسید چک"
      activeModuleId="M5"
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          filters={filters}
          onChange={(next) => patch({ filters: next })}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={historyDepthMonths}
          canUndo={canUndo}
          isDirty={isDirty || isGlobalFilterDirty(filters)}
          onUndo={undo}
          onReset={reset}
        />
      }
      actions={
        <div className="flex items-center gap-1.5 flex-wrap">
          <SegmentedControl
            value={activeTab}
            onChange={(v) => setActiveTab(v === "blind-vault" ? "blind-vault" : "simulator")}
            ariaLabel="نمای پیش‌بینی یا اثبات Blind Vault"
            options={[
              {
                id: "simulator",
                label: "شبیه‌ساز What-If",
                icon: <Zap className="h-3 w-3" />,
              },
              {
                id: "blind-vault",
                label: "Blind Vault & Causal Memory Proof",
                icon: <ShieldCheck className="h-3 w-3" />,
              },
            ]}
          />
          <SegmentedControl
            value={String(historyDepthMonths)}
            onChange={(v) => handleDepthSwitch(v === "24" ? "24" : "36")}
            ariaLabel="عمق سابقه دیتاست"
            options={[
              {
                id: "24",
                label: "سابقه ۲۴ماهه",
                icon: <Lock className="h-3 w-3" />,
              },
              {
                id: "36",
                label: "بنچمارک ۳۶ماهه",
                icon: <Unlock className="h-3 w-3" />,
              },
            ]}
          />
          {sim && (
            <StatusPill
              tone={sim.latency_ms <= 500 ? "profit" : "warning"}
              icon={<Zap className="h-3 w-3" />}
              data-testid="forecast-latency-pill"
            >
              <Num>{sim.latency_ms}ms &lt; 500ms</Num>
            </StatusPill>
          )}
        </div>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {activeTab === "blind-vault" ? (
          <BlindVaultProofSection />
        ) : (
        <>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={String(horizonDays)}
              onChange={(h) => {
                const parsed = Number(h) as HorizonDays;
                if (parsed === 365 && !is365Unlocked) return;
                patch({ horizonDays: parsed });
              }}
              ariaLabel="انتخاب افق پیش‌بینی"
              options={[
                { id: "7", label: "۷ روزه" },
                { id: "30", label: "۳۰ روزه" },
                { id: "90", label: "۹۰ روزه" },
                { id: "180", label: "۱۸۰ روزه (۶ ماه)" },
                {
                  id: "365",
                  label: "۳۶۵ روزه (۱۲ ماه)",
                  disabled: !is365Unlocked,
                  lockReason: !is365Unlocked
                    ? horizon365Meta?.lock_reason_fa || "نیازمند سابقه ۳ تا ۵ ساله (۳۶+ ماه)"
                    : undefined,
                },
              ]}
            />
            <StatusPill tone={is365Unlocked ? "profit" : "warning"} icon={<Database className="h-3 w-3" />}>
              {is365Unlocked
                ? "افق ۱۲ماهه باز است (عمق ۳۶ ماه)"
                : horizon365Meta?.lock_reason_fa || "افق ۱۲ماهه قفل است (نیازمند ۳۶ ماه سابقه)"}
            </StatusPill>
          </div>
          <UndoResetBar canUndo={canUndo} isDirty={isDirty} onUndo={undo} onReset={reset} />
        </div>

        {lockNotice && (
          <StatusPill tone="warning">{lockNotice}</StatusPill>
        )}

        {/* 4 KPI Tiles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="دقت پیش‌بینی خارج از نمونه (M5)"
            value={skusData ? `${((1 - skusData.metrics.wape) * 100).toFixed(1)}%` : "—"}
            sublabel={skusData ? `بهبود FVA: +${(skusData.metrics.fva * 100).toFixed(1)}%` : undefined}
            tone="profit"
            loading={!skusData}
          />
          <KpiMetricTile
            label="پوشش تجربی CQR / ACI"
            value={skusData ? `${skusData.metrics.cqr_empirical_coverage_pct.toFixed(1)}%` : "—"}
            sublabel={`عرض باند P10–P90: ${startBandWidth}% ← ${endBandWidth}%`}
            tone="ai"
            loading={!skusData}
          />
          <KpiMetricTile
            label={`حجم پیش‌بینی ${horizonDays} روزه (P50)`}
            value={
              sim
                ? Math.round(sim.projected_qty_p50 * scaleFactor).toLocaleString("en-US")
                : "—"
            }
            unit="واحد"
            sublabel={sim ? `قیمت شبیه‌سازی: ${sim.simulated_price.toLocaleString("en-US")} تومان` : undefined}
            tone="accent"
            loading={!sim}
          />
          <KpiMetricTile
            label="تغییر حاشیه سود نقدی (با تعدیل چک)"
            value={
              adjustedMarginDeltaPct !== null
                ? `${adjustedMarginDeltaPct >= 0 ? "+" : ""}${adjustedMarginDeltaPct}%`
                : "—"
            }
            sublabel={
              sim
                ? `سود: ${formatTomanM(sim.projected_margin * scaleFactor)} · هزینه چک ${monthlyFinancingPenaltyPct}%`
                : undefined
            }
            tone={adjustedMarginDeltaPct !== null && adjustedMarginDeltaPct >= 0 ? "profit" : "leakage"}
            badge={sim ? `${sim.latency_ms}ms` : undefined}
            loading={!sim}
          />
        </div>

        {/* Main 12-Col Simulator + Widening Fan Chart */}
        <div className="grid grid-cols-12 gap-2.5">
          <div className="col-span-12 lg:col-span-4">
            <GlassCard title="کنترل‌های شبیه‌ساز What-If (<500ms)" tone="ai">
              <div className="space-y-3">
                <div>
                  <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1.5">
                    انتخاب محصول هدف (SKU)
                  </label>
                  <select
                    aria-label="انتخاب محصول هدف"
                    value={effectiveSkuId}
                    onChange={(e) => patch({ skuId: e.target.value })}
                    className="w-full liquid-pill rounded-[var(--radius-md)] px-3 py-2 text-[12px] font-bold text-[var(--text-primary)] bg-transparent"
                  >
                    {(skusData?.skus ?? []).map((s) => (
                      <option key={s.sku_id} value={s.sku_id} className="bg-[var(--bg-canvas)] text-[var(--text-primary)]">
                        {s.sku_name} ({s.category})
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1.5">
                    سناریوی تورم و ارز ایران (Macro M5)
                  </label>
                  <select
                    aria-label="انتخاب سناریوی کلان ایران"
                    value={cpiScenario}
                    onChange={(e) => patch({ cpiScenario: e.target.value as CpiScenario })}
                    className="w-full liquid-pill rounded-[var(--radius-md)] px-3 py-2 text-[11.5px] font-bold text-[var(--text-primary)] bg-transparent"
                  >
                    <option value="baseline" className="bg-[var(--bg-canvas)]">سناریوی پایه (روند تورم جاری)</option>
                    <option value="mild_disinflation" className="bg-[var(--bg-canvas)]">کاهش ملایم تورم</option>
                    <option value="high_inflation" className="bg-[var(--bg-canvas)]">تورم فزاینده مواد غذایی</option>
                    <option value="fx_shock" className="bg-[var(--bg-canvas)]">جهش نرخ ارز آزاد</option>
                  </select>
                </div>

                <WhatIfSlider
                  label="تغییر قیمت فهرست (%)"
                  value={pricePct}
                  min={-25}
                  max={25}
                  step={1}
                  unit="%"
                  baselineValue={0}
                  tone={pricePct >= 0 ? "warning" : "ai"}
                  presets={[
                    { label: "-5%", value: -5 },
                    { label: "0%", value: 0 },
                    { label: "+5%", value: 5 },
                    { label: "+12%", value: 12 },
                  ]}
                  onChange={(v) => patch({ pricePct: v })}
                />

                <WhatIfSlider
                  label="تخفیف پروموشن موقت (%)"
                  value={promoPct}
                  min={0}
                  max={25}
                  step={1}
                  unit="%"
                  baselineValue={0}
                  tone="profit"
                  presets={[
                    { label: "0%", value: 0 },
                    { label: "5%", value: 5 },
                    { label: "10%", value: 10 },
                    { label: "15%", value: 15 },
                  ]}
                  onChange={(v) => patch({ promoPct: v })}
                />

                <WhatIfSlider
                  label="سررسید چک / اعتبار تسویه (روز)"
                  value={checkMaturityDays}
                  min={0}
                  max={90}
                  step={15}
                  unit=" روز"
                  baselineValue={30}
                  tone={checkMaturityDays > 45 ? "leakage" : "ai"}
                  helperText={`هزینه مالی: ${monthlyFinancingPenaltyPct}%`}
                  presets={[
                    { label: "نقدی", value: 0 },
                    { label: "۳۰ روز", value: 30 },
                    { label: "۶۰ روز", value: 60 },
                    { label: "۹۰ روز", value: 90 },
                  ]}
                  onChange={(v) => patch({ checkMaturityDays: v })}
                />

                <label className="liquid-pill rounded-[var(--radius-md)] px-3 py-2 flex items-center justify-between cursor-pointer">
                  <span className="text-[11.5px] font-bold text-[var(--text-primary)]">
                    لحاظ هم‌خواری و انتقال تقاضا (M9)
                  </span>
                  <input
                    type="checkbox"
                    checked={includeCannib}
                    onChange={(e) => patch({ includeCannib: e.target.checked })}
                    className="h-4 w-4 accent-[var(--brand-accent)]"
                  />
                </label>

                {sim && (
                  <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex items-center justify-between text-[11px]">
                    <span className="text-[var(--text-muted)]">کشش قیمتی برآوردی SKU:</span>
                    <span className="font-extrabold text-[var(--text-primary)] tabular-num">
                      <Num>{sim.own_price_elasticity.toFixed(2)}</Num>
                    </span>
                  </div>
                )}

                <Link
                  href={`/optimizer?sku=${encodeURIComponent(effectiveSkuId)}`}
                  className="rounded-full bg-[var(--brand-accent)] text-white px-4 py-2 text-[11.5px] font-bold flex items-center justify-center gap-1.5 shadow-sm hover:opacity-95 transition-opacity duration-[var(--duration-fast)]"
                >
                  <span>ارسال سناریو به بهینه‌ساز M8</span>
                  <ArrowUpLeft className="h-3.5 w-3.5" />
                </Link>
              </div>
            </GlassCard>
          </div>

          <div className="col-span-12 lg:col-span-8 flex flex-col gap-2.5">
            <ChartCard
              title={`منحنی احتمالاتی تقاضا در افق ${horizonDays} روزه (P10 / P50 / P90)`}
              subtitle={sim?.sku_name || "واگرایی شفاف عدم قطعیت متناسب با طول افق"}
              badge={`گسترش باند: ${startBandWidth}% → ${endBandWidth}%`}
            >
              <DynamicPlotlyChart
                height={360}
                data={fanTraces}
                layout={{
                  legend: { orientation: "h", y: 1.08, x: 0.5, xanchor: "center" },
                  margin: { t: 28, r: 16, b: 40, l: 42 },
                  xaxis: { nticks: 6, tickangle: 0 },
                }}
              />
            </ChartCard>

            <GlassCard variant="subtle" padding="sm">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-bold text-[var(--text-primary)]">
                  شفافیت بازه اطمینان CQR / BC-ACI (محاسبه سروری زنده):
                </span>
                <span className="text-[var(--text-muted)]">
                  پهنای بازه عدم قطعیت در روز اول{" "}
                  <Num className="font-bold text-[var(--finance-ai)]">{startBandWidth}%</Num> و در انتهای افق{" "}
                  <Num className="font-bold text-[var(--finance-warning)]">{endBandWidth}%</Num> ({liveSeries.length} نقطه روزانه).
                </span>
              </div>
            </GlassCard>

            {/* P15-B: ABC-XYZ & Newsvendor q* Profit-Optimal Summary + Cold-Start Twin Matching */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              <GlassCard
                title="نقطه سفارش سودبهینه Newsvendor (q*) و ABC-XYZ"
                subtitle="ترکیب حاشیه سود (c_u) در برابر هزینه نگهداری و فسادپذیری (c_o)"
                action={
                  <button
                    type="button"
                    data-testid="newsvendor-toggle-btn"
                    onClick={() => setUseNewsvendorQ((v) => !v)}
                    className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold cursor-pointer ${
                      useNewsvendorQ
                        ? "bg-[var(--finance-profit)] text-black"
                        : "liquid-pill text-[var(--text-muted)]"
                    }`}
                  >
                    {useNewsvendorQ ? "چندک q* فعال" : "میانه P50"}
                  </button>
                }
              >
                <div data-testid="newsvendor-abc-panel" className="space-y-1.5 text-[11px]">
                  <div className="flex items-center justify-between">
                    <span className="text-[var(--text-muted)]">نسبت بحرانی بهینه (q*):</span>
                    <span className="font-extrabold text-[var(--finance-profit)] tabular-num">
                      <Num>{activeSkuObj?.newsvendor?.q_star?.toFixed(3) ?? "0.780"}</Num>
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-[var(--text-muted)]">مقدار پیشنهادی روزانه:</span>
                    <span className="font-extrabold text-[var(--text-primary)] tabular-num">
                      <Num>
                        {useNewsvendorQ
                          ? (activeSkuObj?.newsvendor?.newsvendor_daily_qty ?? activeSkuObj?.baseline_daily_p50 ?? 0).toFixed(1)
                          : (activeSkuObj?.baseline_daily_p50 ?? 0).toFixed(1)}
                      </Num>{" "}
                      واحد
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    <StatusPill tone="ai">
                      تعدیل نسبت به P50:{" "}
                      <Num>
                        {(activeSkuObj?.newsvendor?.delta_vs_p50_pct ?? 0) >= 0 ? "+" : ""}
                        {activeSkuObj?.newsvendor?.delta_vs_p50_pct ?? 0}%
                      </Num>
                    </StatusPill>
                    <StatusPill tone="profit">X/Y: LightGBM Tweedie · Z: Croston-SBA/TSB</StatusPill>
                  </div>
                </div>
              </GlassCard>

              <GlassCard
                title="شروع سرد همتایان ویژگی (Cold-Start Twin Engine)"
                subtitle="جفت‌سازی کسینوسی Top-5 + کوچک‌سازی بیزی تجربی (روز ۱ تا ۳۰)"
                action={
                  <select
                    aria-label="روزهای فروش زنده شروع سرد"
                    value={coldStartDays}
                    onChange={(e) => setColdStartDays(Number(e.target.value))}
                    className="liquid-pill rounded-full px-2 py-0.5 text-[10px] font-bold bg-transparent text-[var(--text-primary)]"
                  >
                    <option value={0} className="bg-[var(--bg-canvas)]">روز ۰ (بدون سابقه)</option>
                    <option value={7} className="bg-[var(--bg-canvas)]">۷ روز فروش زنده</option>
                    <option value={21} className="bg-[var(--bg-canvas)]">۲۱ روز فروش زنده</option>
                  </select>
                }
              >
                <div data-testid="cold-start-preview-panel" className="space-y-1.5 text-[11px]">
                  <div className="flex items-center justify-between">
                    <span className="text-[var(--text-muted)]">برآورد ۳۰ روزه ترکیبی:</span>
                    <span className="font-extrabold text-[var(--finance-ai)] tabular-num">
                      <Num>{coldStartPreview ? coldStartPreview.projected_30d_total_p50.toLocaleString("en-US") : "—"}</Num> واحد
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-[var(--text-muted)]">وزن داده زنده / همتا:</span>
                    <span className="font-bold text-[var(--text-primary)] tabular-num">
                      <Num>{coldStartPreview ? `${(coldStartPreview.shrinkage.live_weight * 100).toFixed(0)}%` : "—"}</Num> /{" "}
                      <Num>{coldStartPreview ? `${(coldStartPreview.shrinkage.twin_weight * 100).toFixed(0)}%` : "—"}</Num>
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-1 pt-1">
                    {(coldStartPreview?.twins ?? []).slice(0, 3).map((tw) => (
                      <StatusPill key={tw.sku_id} tone="neutral">
                        {tw.sku_id} ({(tw.cosine_similarity * 100).toFixed(0)}%)
                      </StatusPill>
                    ))}
                  </div>
                </div>
              </GlassCard>
            </div>
          </div>
        </div>
        </>
        )}
      </div>
    </AppShell>
  );
}

export default function ForecastPage() {
  return (
    <Suspense fallback={null}>
      <ForecastPageInner />
    </Suspense>
  );
}
