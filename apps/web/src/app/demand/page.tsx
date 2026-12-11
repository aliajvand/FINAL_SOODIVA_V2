"use client";

import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { AlertTriangle, ArrowUpLeft, PackageX, ShieldAlert, TrendingUp, UserX } from "lucide-react";
import {
  AppShell,
  BottomSheet,
  ChartCard,
  DynamicPlotlyChart,
  ExecutiveTable,
  GlassCard,
  GlobalFilterBar,
  KpiMetricTile,
  Num,
  SegmentedControl,
  StatusPill,
  UndoResetBar,
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
  type ModuleId,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, formatTomanM, peekApiCache } from "@/lib/api";
import { getChartColors } from "@/lib/chartColors";
import {
  buildFilterQueryString,
  DEFAULT_GLOBAL_FILTERS,
  isGlobalFilterDirty,
} from "@/lib/globalFilter";
import { usePageHistory } from "@/lib/usePageHistory";

interface SkuHotspot {
  sku_id: string;
  sku_name: string;
  category: string;
  observed_qty: number;
  reconstructed_demand: number;
  lost_sales_qty: number;
  lost_sales_value: number;
  stockout_days: number;
}

interface UnfulfilledByCategory {
  category: string;
  rejected_visitor_orders_qty: number;
  abandoned_cart_qty: number;
  credit_rejected_orders_qty: number;
  recovered_demand_qty: number;
}

interface CensoredResponse {
  data_transparency?: DataTransparencyMeta;
  metrics: {
    mnar_recensoring_wape: number;
    wpe: number;
    stockout_rate_pct: number;
    total_lost_sales_qty: number;
    total_lost_sales_value: number;
    benchmark_unfulfilled_wape?: number;
    benchmark_unfulfilled_improvement_pct?: number;
  };
  stockout_hour_profile: { hour: number; demand_share_pct: number }[];
  daily_series: {
    date: string;
    observed_qty: number;
    reconstructed_demand: number;
    lost_sales_qty: number;
    stockout_rate_pct: number;
  }[];
  sku_hotspots: SkuHotspot[];
  unfulfilled_demand_signals?: {
    total_rejected_orders_qty: number;
    total_abandoned_cart_qty: number;
    total_credit_rejected_qty: number;
    total_rejected_orders_value_toman: number;
    wape_baseline_sales_only: number;
    wape_with_unfulfilled_signals: number;
    wape_improvement_pct: number;
    by_category?: UnfulfilledByCategory[];
  };
}

interface InflationaryResponse {
  data_transparency?: DataTransparencyMeta;
  iran_live_macro_regime: {
    latest_date: string;
    latest_fx_free: number;
    latest_fx_spread_ratio: number;
    latest_food_inflation_yoy_pct: number;
  };
  metrics: {
    test_wape: number;
    forward_buy_share_pct: number;
    post_hike_dip_ratio_pct: number;
    placebo_calm_lift_pct: number;
    detected_fx_shocks: number;
    benchmark_fad_recall_pct?: number;
    benchmark_fad_precision_lift?: number;
    fad_window_rows?: number;
    sustained_trend_rows?: number;
  };
  fad_vs_trend_analysis?: {
    fad_rows: number;
    sustained_trend_rows: number;
    fad_share_pct: number;
    sustained_trend_share_pct: number;
    total_fad_component_qty: number;
    total_sustained_trend_component_qty: number;
    benchmark_iran_36m?: {
      fad_rows: number;
      sustained_trend_rows: number;
      fad_share_pct: number;
      sustained_trend_share_pct: number;
      total_fad_component_qty: number;
      total_sustained_trend_component_qty: number;
      ground_truth_validation?: {
        fad_recall: number;
        precision_lift_over_base: number;
      };
    };
  };
  series: {
    date: string;
    jalali_date: string;
    fx_close: number;
    observed_demand: number;
    organic_demand: number;
    forward_buy_qty: number;
    post_hike_dip_qty: number;
  }[];
}

interface ChurnAlert {
  node_id: string;
  node_name: string;
  region: string;
  territory_manager?: string;
  risk_score: number;
  risk_tier?: string;
  p_alive?: number;
  aft_survival_days?: number;
  basket_depth_delta_pct?: number;
  recency_days: number;
  expected_clv_at_risk: number;
  dropped_anchor_skus?: { sku_id: string; sku_name: string }[];
  shap_drivers?: { feature: string; driver_fa: string; impact: number }[];
  action_status?: string;
}

interface ChurnResponse {
  data_transparency?: DataTransparencyMeta;
  alerts: ChurnAlert[];
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
  history_depth_months?: number;
}

interface DemandFilterState {
  mode: "stockout" | "inflation" | "churn";
  trendRegime: "fad" | "sustained";
  selectedCategory: string;
  selectedSkuId: string | null;
  selectedCustomerId: string | null;
  windowDays: 14 | 30 | 999;
  filters: GlobalFilterParams;
}

const INITIAL_DEMAND_STATE: DemandFilterState = {
  mode: "stockout",
  trendRegime: "fad",
  selectedCategory: "همه",
  selectedSkuId: null,
  selectedCustomerId: null,
  windowDays: 999,
  filters: DEFAULT_GLOBAL_FILTERS,
};

function DemandPageInner() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);
  const searchParams = useSearchParams();

  const [censored, setCensored] = useState<CensoredResponse | null>(() =>
    peekApiCache<CensoredResponse>("/demand/censored"),
  );
  const [infl, setInfl] = useState<InflationaryResponse | null>(() =>
    peekApiCache<InflationaryResponse>("/demand/inflationary"),
  );
  const [churn, setChurn] = useState<ChurnResponse | null>(() =>
    peekApiCache<ChurnResponse>("/network/silent-churn"),
  );
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [sheetOpen, setSheetOpen] = useState(false);

  const { state, patch, undo, reset, canUndo, isDirty } =
    usePageHistory<DemandFilterState>(INITIAL_DEMAND_STATE);
  const appliedParamRef = useRef<string>("");

  useEffect(() => {
    const skuParam = searchParams.get("sku");
    const tabParam = searchParams.get("tab");
    const custParam = searchParams.get("customer");
    const key = `${skuParam ?? ""}|${tabParam ?? ""}|${custParam ?? ""}`;
    if (!key.replace(/\|/g, "") || appliedParamRef.current === key) return;
    appliedParamRef.current = key;
    if (tabParam === "churn") {
      patch({ mode: "churn", selectedCustomerId: custParam ?? null });
    } else if (tabParam === "inflation") {
      patch({ mode: "inflation" });
    } else if (skuParam) {
      patch({ mode: "stockout", selectedSkuId: skuParam });
    }
  }, [searchParams, patch]);

  const { mode, trendRegime, selectedCategory, selectedSkuId, selectedCustomerId, windowDays, filters } =
    state;

  const filterQs = useMemo(() => buildFilterQueryString(filters), [filters]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<CensoredResponse>(`/demand/censored${suffix}`),
      apiGet<InflationaryResponse>(`/demand/inflationary${suffix}`),
      apiGet<ChurnResponse>(`/network/silent-churn${suffix}`),
      apiGet<IngestionSummary>("/ingestion/health"),
    ])
      .then(([c, i, ch, ing]) => {
        setCensored(c);
        setInfl(i);
        setChurn(ch);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [filterQs]);

  const transparency =
    censored?.data_transparency ?? infl?.data_transparency ?? churn?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const scaleFactor = transparency?.filter_scale_factor ?? (totalRows > 0 ? filteredRows / totalRows : 1);
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";
  const historyDepthMonths = transparency?.history_depth_months ?? ingestion?.history_depth_months ?? 36;

  const categories = useMemo(() => {
    const cats = Array.from(new Set((censored?.sku_hotspots ?? []).map((h) => h.category)));
    return ["همه", ...cats];
  }, [censored]);

  const filteredHotspots = useMemo(() => {
    const all = censored?.sku_hotspots ?? [];
    if (selectedCategory === "همه") return all;
    return all.filter((h) => h.category === selectedCategory);
  }, [censored, selectedCategory]);

  const focusedSku = useMemo(
    () => (censored?.sku_hotspots ?? []).find((h) => h.sku_id === selectedSkuId) ?? null,
    [censored, selectedSkuId],
  );

  const scopedLostMetrics = useMemo(() => {
    if (!censored) return null;
    if (focusedSku) {
      return {
        value: focusedSku.lost_sales_value * scaleFactor,
        qty: focusedSku.lost_sales_qty * scaleFactor,
        label: `کانون منتخب: ${focusedSku.sku_name}`,
        shareRatio:
          censored.metrics.total_lost_sales_qty > 0
            ? focusedSku.lost_sales_qty / censored.metrics.total_lost_sales_qty
            : 1,
      };
    }
    if (selectedCategory !== "همه" && filteredHotspots.length > 0) {
      const val = filteredHotspots.reduce((acc, h) => acc + h.lost_sales_value, 0) * scaleFactor;
      const qty = filteredHotspots.reduce((acc, h) => acc + h.lost_sales_qty, 0) * scaleFactor;
      return {
        value: val,
        qty,
        label: `دسته ${selectedCategory} (${filteredHotspots.length} کالا)`,
        shareRatio:
          censored.metrics.total_lost_sales_qty > 0
            ? Math.min(1, qty / (censored.metrics.total_lost_sales_qty * scaleFactor))
            : 1,
      };
    }
    return {
      value: censored.metrics.total_lost_sales_value * scaleFactor,
      qty: censored.metrics.total_lost_sales_qty * scaleFactor,
      label: `${Math.round(censored.metrics.total_lost_sales_qty * scaleFactor).toLocaleString("en-US")} واحد کشف‌شده`,
      shareRatio: 1,
    };
  }, [censored, focusedSku, selectedCategory, filteredHotspots, scaleFactor]);

  const visibleDailySeries = useMemo(() => {
    const raw = censored?.daily_series ?? [];
    return windowDays >= 999 ? raw : raw.slice(-windowDays);
  }, [censored, windowDays]);

  const visibleInflSeries = useMemo(() => {
    const raw = infl?.series ?? [];
    return windowDays >= 999 ? raw : raw.slice(-windowDays);
  }, [infl, windowDays]);

  const stockoutTraces = useMemo(() => {
    if (!censored) return [];
    const s = visibleDailySeries;
    const scale =
      scopedLostMetrics && (focusedSku || selectedCategory !== "همه")
        ? Math.max(0.12, scopedLostMetrics.shareRatio)
        : scaleFactor;
    return [
      {
        type: "scatter",
        mode: "lines",
        name: "تقاضای واقعی بازسازی‌شده (M2)",
        x: s.map((d) => d.date),
        y: s.map((d) => Number((d.reconstructed_demand * scale).toFixed(1))),
        line: { color: colors.accent, width: 2.8, shape: "spline" },
        fill: "tozeroy",
        fillcolor: colors.accentSoft,
      },
      {
        type: "scatter",
        mode: "lines",
        name: "فروش ثبت‌شده در حضور کسری",
        x: s.map((d) => d.date),
        y: s.map((d) => Number((d.observed_qty * scale).toFixed(1))),
        line: { color: colors.ai, width: 2.2, shape: "spline" },
      },
    ];
  }, [censored, visibleDailySeries, scopedLostMetrics, focusedSku, selectedCategory, scaleFactor, colors]);

  const hourlyTraces = useMemo(() => {
    if (!censored) return [];
    return [
      {
        type: "bar",
        name: "سهم ساعتی تقاضا (%)",
        x: censored.stockout_hour_profile.map((h) => `${h.hour}:00`),
        y: censored.stockout_hour_profile.map((h) => h.demand_share_pct),
        marker: { color: colors.profit, cornerradius: 5 },
      },
    ];
  }, [censored, colors]);

  const inflationTraces = useMemo(() => {
    if (!infl) return [];
    const s = visibleInflSeries;
    return [
      {
        type: "scatter",
        mode: "lines",
        name: "فروش ثبت‌شده کل",
        x: s.map((d) => d.jalali_date),
        y: s.map((d) => Math.round(d.observed_demand * scaleFactor)),
        line: { color: colors.neutral, width: 2, dash: "dot" },
      },
      {
        type: "scatter",
        mode: "lines",
        name: trendRegime === "sustained" ? "روند پایدار تقاضای واقعی (Organic M3)" : "تقاضای پایه بدون شوک",
        x: s.map((d) => d.jalali_date),
        y: s.map((d) => Math.round(d.organic_demand * scaleFactor)),
        line: { color: colors.profit, width: 2.8, shape: "spline" },
      },
      {
        type: "bar",
        name: trendRegime === "fad" ? "موج زودگذر ۶–۸ هفته‌ای / انبارش تورمی" : "افت پس از جهش قیمت (Post-Hike Dip)",
        x: s.map((d) => d.jalali_date),
        y: s.map((d) =>
          Math.round((trendRegime === "fad" ? d.forward_buy_qty : d.post_hike_dip_qty) * scaleFactor),
        ),
        marker: { color: trendRegime === "fad" ? colors.warning : colors.ai, cornerradius: 4 },
      },
    ];
  }, [infl, visibleInflSeries, trendRegime, scaleFactor, colors]);

  const unfulfilledSummary = censored?.unfulfilled_demand_signals;
  const unfulfilledCategories = useMemo(
    () =>
      (unfulfilledSummary?.by_category ?? []).map((c) => ({
        ...c,
        rejectedScaled: Math.round(c.rejected_visitor_orders_qty * scaleFactor),
        abandonedScaled: Math.round(c.abandoned_cart_qty * scaleFactor),
        creditRejectedScaled: Math.round(c.credit_rejected_orders_qty * scaleFactor),
        recoveredScaled: Math.round(c.recovered_demand_qty * scaleFactor),
      })),
    [unfulfilledSummary, scaleFactor],
  );
  const totalUnfulfilledUnits = Math.round(
    ((unfulfilledSummary?.total_rejected_orders_qty ?? 0) +
      (unfulfilledSummary?.total_abandoned_cart_qty ?? 0) +
      (unfulfilledSummary?.total_credit_rejected_qty ?? 0)) *
      scaleFactor,
  );
  const totalUnfulfilledValue = (unfulfilledSummary?.total_rejected_orders_value_toman ?? 0) * scaleFactor;

  const fadBench = infl?.fad_vs_trend_analysis?.benchmark_iran_36m;
  const fadRecallPct =
    infl?.metrics.benchmark_fad_recall_pct ??
    (fadBench?.ground_truth_validation ? Number((fadBench.ground_truth_validation.fad_recall * 100).toFixed(2)) : 95.69);
  const fadPrecisionLift =
    infl?.metrics.benchmark_fad_precision_lift ??
    fadBench?.ground_truth_validation?.precision_lift_over_base ??
    5.71;

  const churnAlerts = churn?.alerts ?? [];
  const selectedChurnCustomer = useMemo(() => {
    if (!churnAlerts.length) return null;
    if (selectedCustomerId) {
      return churnAlerts.find((a) => a.node_id === selectedCustomerId) ?? churnAlerts[0];
    }
    return churnAlerts[0];
  }, [churnAlerts, selectedCustomerId]);

  const totalAtRiskClv = useMemo(
    () => churnAlerts.reduce((acc, a) => acc + (a.expected_clv_at_risk || 0), 0) * scaleFactor,
    [churnAlerts, scaleFactor],
  );

  const churnColumns: ExecutiveColumn<ChurnAlert>[] = [
    {
      key: "node_name",
      header: "مشتری / گره پخش",
      sortable: true,
      sortValue: (a) => a.node_name,
      render: (a) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{a.node_name}</div>
          <div className="text-[10px] text-[var(--text-muted)]">
            {a.region} · {a.territory_manager ?? "سرپرست منطقه"}
          </div>
        </div>
      ),
    },
    {
      key: "risk_score",
      header: "امتیاز ریزش",
      numeric: true,
      sortable: true,
      sortValue: (a) => a.risk_score,
      render: (a) => {
        const scorePct = a.risk_score > 1 ? a.risk_score : a.risk_score * 100;
        return (
          <StatusPill tone={scorePct >= 80 ? "leakage" : "warning"}>
            <Num>{scorePct.toFixed(1)}%</Num>
          </StatusPill>
        );
      },
    },
    {
      key: "recency_days",
      header: "وقفه سفارش",
      numeric: true,
      sortable: true,
      sortValue: (a) => a.recency_days,
      render: (a) => <Num>{a.recency_days} روز</Num>,
    },
    {
      key: "expected_clv_at_risk",
      header: "ارزش در خطر",
      numeric: true,
      sortable: true,
      sortValue: (a) => a.expected_clv_at_risk,
      render: (a) => (
        <span className="text-[var(--finance-leakage)] font-extrabold">
          <Num>{formatTomanM(a.expected_clv_at_risk)}</Num>
        </span>
      ),
    },
  ];

  const activeModuleId: ModuleId =
    mode === "stockout" ? "M2" : mode === "inflation" ? "M3" : "M4";

  return (
    <AppShell
      title="یکپارچگی تقاضا، تفکیک تورم و رادار ریزش (M2 / M3 / M4)"
      subtitle="بازیابی فروش ازدست‌رفته و سفارش‌های ردشده، تفکیک موج زودگذر از روند پایدار و کشف ریزش خاموش ۶۰روزه"
      activeModuleId={activeModuleId}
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
            value={mode}
            onChange={(nextMode) => patch({ mode: nextMode })}
            options={[
              { id: "stockout", label: "کسری و سفارش ردشده (M2)" },
              { id: "inflation", label: "تورم و موج Fad (M3)" },
              { id: "churn", label: "رادار ریزش ۶۰روزه (M4)" },
            ]}
          />
          <button
            type="button"
            onClick={() => setSheetOpen(true)}
            className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--text-primary)] cursor-pointer whitespace-nowrap"
          >
            کانون‌های کسری ({filteredHotspots.length})
          </button>
        </div>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {/* Local Category & Window Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {mode === "stockout" &&
              categories.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => patch({ selectedCategory: cat, selectedSkuId: null })}
                  className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold transition-colors duration-[var(--duration-fast)] cursor-pointer whitespace-nowrap ${
                    selectedCategory === cat
                      ? "bg-[var(--brand-accent)] text-white"
                      : "liquid-pill text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {cat}
                </button>
              ))}
            {mode === "inflation" && (
              <SegmentedControl
                value={trendRegime}
                onChange={(r) => patch({ trendRegime: r })}
                options={[
                  { id: "fad", label: "حالت موج زودگذر (Fad 6–8w)" },
                  { id: "sustained", label: "حالت روند پایدار تقاضا" },
                ]}
              />
            )}
            <SegmentedControl
              value={String(windowDays)}
              onChange={(w) => patch({ windowDays: w === "14" ? 14 : w === "30" ? 30 : 999 })}
              options={[
                { id: "14", label: "۱۴ روز" },
                { id: "30", label: "۳۰ روز" },
                { id: "999", label: "کل بازه" },
              ]}
            />
          </div>
          <UndoResetBar canUndo={canUndo} isDirty={isDirty} onUndo={undo} onReset={reset} />
        </div>

        {/* 4 KPI Tiles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="تقاضای سوخت‌شده قفسه خالی (M2)"
            value={scopedLostMetrics ? formatTomanM(scopedLostMetrics.value) : "—"}
            unit="تومان"
            sublabel={scopedLostMetrics?.label}
            tone="leakage"
            loading={!censored}
          />
          <KpiMetricTile
            label="سفارش‌های ردشده و سبد رهاشده"
            value={censored ? totalUnfulfilledUnits.toLocaleString("en-US") : "—"}
            unit="واحد"
            sublabel={
              unfulfilledSummary
                ? `کاهش خطای WAPE با M2: ${unfulfilledSummary.wape_improvement_pct.toFixed(1)}% · ${formatTomanM(totalUnfulfilledValue)}`
                : "تلفیق لاگ ویزیتور و آنلاین"
            }
            tone="warning"
            loading={!censored}
          />
          <KpiMetricTile
            label="سهم خرید هیجانی تورمی (M3)"
            value={infl ? `${infl.metrics.forward_buy_share_pct}%` : "—"}
            sublabel={`پلاسبو آرام: ${infl?.metrics.placebo_calm_lift_pct ?? 0}% · شوک ارزی: ${infl?.metrics.detected_fx_shocks ?? 0}`}
            tone="warning"
            loading={!infl}
          />
          <KpiMetricTile
            label="ارزش مشتریان در خطر ریزش (M4)"
            value={churn ? formatTomanM(totalAtRiskClv) : "—"}
            unit="تومان"
            sublabel={`${churnAlerts.length} مشتری نیازمند پیگیری ۶۰روزه`}
            tone="leakage"
            loading={!churn}
          />
        </div>

        {/* Mode 1: M2 Shelf Recovery + Unfulfilled/Rejected Orders */}
        {mode === "stockout" && (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-7 flex flex-col gap-2.5">
              <ChartCard
                title="تقاضای واقعی بازسازی‌شده در برابر فروش ثبت‌شده (M2)"
                subtitle="شکاف بین دو منحنی نشانگر تقاضای پنهان و قفسه خالی است"
              >
                <DynamicPlotlyChart
                  height={285}
                  data={stockoutTraces}
                  layout={{
                    legend: { orientation: "h", y: 1.08, x: 0.5, xanchor: "center" },
                    margin: { t: 28, r: 12, b: 36, l: 42 },
                  }}
                />
              </ChartCard>

              <ChartCard
                title="توزیع ساعتی کشش تقاضا در فروشگاه"
                subtitle="زمان‌بندی بهینه شارژ قفسه و توزیع مویرگی"
              >
                <DynamicPlotlyChart
                  height={210}
                  data={hourlyTraces}
                  layout={{ margin: { t: 14, r: 12, b: 34, l: 38 } }}
                />
              </ChartCard>
            </div>

            <div className="col-span-12 lg:col-span-5">
              <GlassCard
                title="سفارش‌های ردشده ویزیتور و تقاضای بازیابی‌شده (M2)"
                subtitle={
                  unfulfilledSummary
                    ? `بهبود خطا از ${(unfulfilledSummary.wape_baseline_sales_only * 100).toFixed(1)}% به ${(unfulfilledSummary.wape_with_unfulfilled_signals * 100).toFixed(1)}%`
                    : "تحلیل Unfulfilled Demand به تفکیک دسته"
                }
                badge="M2 Live Signals"
                tone="warning"
              >
                <div className="space-y-2 max-h-[455px] overflow-y-auto glass-scroll pe-1">
                  {unfulfilledCategories.map((cat) => (
                    <div
                      key={cat.category}
                      className="liquid-pill rounded-[var(--radius-md)] p-3 border border-[var(--border-hairline)] space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="min-w-0 flex items-center gap-2">
                          <PackageX className="h-4 w-4 text-[var(--finance-warning)] shrink-0" />
                          <div className="text-[12px] font-bold text-[var(--text-primary)] truncate">
                            {cat.category}
                          </div>
                        </div>
                        <StatusPill tone="profit">
                          بازیابی <Num>{cat.recoveredScaled.toLocaleString("en-US")}</Num> واحد
                        </StatusPill>
                      </div>
                      <div className="grid grid-cols-3 gap-2 pt-1.5 border-t border-[var(--border-hairline)] text-[10.5px]">
                        <div>
                          <div className="text-[var(--text-muted)]">ردشده ویزیتور</div>
                          <div className="font-bold text-[var(--text-primary)] tabular-num">
                            <Num>{cat.rejectedScaled.toLocaleString("en-US")} واحد</Num>
                          </div>
                        </div>
                        <div>
                          <div className="text-[var(--text-muted)]">سبد رهاشده</div>
                          <div className="font-bold text-[var(--text-primary)] tabular-num">
                            <Num>{cat.abandonedScaled.toLocaleString("en-US")} واحد</Num>
                          </div>
                        </div>
                        <div className="text-end">
                          <div className="text-[var(--text-muted)]">رد اعتباری</div>
                          <div className="font-extrabold text-[var(--finance-leakage)] tabular-num">
                            <Num>{cat.creditRejectedScaled.toLocaleString("en-US")} واحد</Num>
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </GlassCard>
            </div>
          </div>
        )}

        {/* Mode 2: M3 Inflation & Fad vs Sustained Trend */}
        {mode === "inflation" && (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-8">
              <ChartCard
                title={
                  trendRegime === "fad"
                    ? "تفکیک موج زودگذر ۶–۸ هفته‌ای (Fad) و انبارش تورمی از تقاضای واقعی"
                    : "مسیر روند پایدار تقاضا با تعدیل شوک ارزی"
                }
                subtitle="آزمون هم‌زمان کنترل پلاسبو و افت طبیعی پس از جهش قیمت"
              >
                <DynamicPlotlyChart
                  height={360}
                  data={inflationTraces}
                  layout={{
                    legend: { orientation: "h", y: 1.08, x: 0.5, xanchor: "center" },
                    margin: { t: 28, r: 12, b: 38, l: 44 },
                  }}
                />
              </ChartCard>
            </div>
            <div className="col-span-12 lg:col-span-4 flex flex-col gap-2.5">
              <GlassCard
                title="شاخص‌های تفکیک Fad و موج تورمی (M3)"
                tone={trendRegime === "fad" ? "warning" : "profit"}
              >
                <div className="space-y-2.5">
                  <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex items-center justify-between">
                    <span className="text-[11px] text-[var(--text-muted)]">بازخوانی موج زودگذر (Fad Recall)</span>
                    <span className="text-[16px] font-extrabold text-[var(--finance-profit)] tabular-num">
                      <Num>{fadRecallPct.toFixed(2)}%</Num>
                    </span>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex items-center justify-between">
                    <span className="text-[11px] text-[var(--text-muted)]">دقت تفکیک M3 (لیفت {fadPrecisionLift}x)</span>
                    <span className="text-[16px] font-extrabold text-[var(--finance-profit)] tabular-num">
                      <Num>{infl ? `${((1 - infl.metrics.test_wape) * 100).toFixed(2)}%` : "—"}</Num>
                    </span>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex items-center justify-between">
                    <span className="text-[11px] text-[var(--text-muted)]">افت فروش پس از جهش قیمت</span>
                    <span className="text-[16px] font-extrabold text-[var(--finance-warning)] tabular-num">
                      <Num>{infl?.metrics.post_hike_dip_ratio_pct ?? "—"}%</Num>
                    </span>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex items-center justify-between">
                    <span className="text-[11px] text-[var(--text-muted)]">آزمون پلاسبو (روزهای آرام)</span>
                    <span className="text-[16px] font-extrabold text-[var(--finance-ai)] tabular-num">
                      <Num>{infl?.metrics.placebo_calm_lift_pct ?? "—"}%</Num>
                    </span>
                  </div>
                  <div className="rounded-[var(--radius-md)] border border-[var(--finance-warning-border)] bg-[var(--finance-warning-soft)] p-3 text-[11px] text-[var(--finance-warning)] space-y-2">
                    <div className="flex items-center gap-1.5 font-bold">
                      <ShieldAlert className="h-4 w-4 shrink-0" />
                      <span>هشدار ریسک رسوب کالا پس از موج هیجانی</span>
                    </div>
                    <p className="opacity-90 leading-relaxed">
                      به‌جای تخفیف کور، کالاهای رسوبی را در قالب باندل سودآور با کالای پرفروش لنگر ترکیب کنید.
                    </p>
                    <Link
                      href="/optimizer?tab=bundling"
                      className="inline-flex items-center gap-1.5 rounded-full bg-[var(--brand-accent)] text-white px-3 py-1 text-[10.5px] font-bold"
                    >
                      <span>ساخت باندل رفع رسوب در M8</span>
                      <ArrowUpLeft className="h-3 w-3" />
                    </Link>
                  </div>
                </div>
              </GlassCard>
            </div>
          </div>
        )}

        {/* Mode 3: M4 60-Day Silent Churn Radar + Persian SHAP */}
        {mode === "churn" && (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-7">
              <GlassCard
                title="رادار ریزش خاموش مشتریان (افق ۶۰ روزه با گپ تحریم ۷روزه)"
                subtitle="برای مشاهده دلایل TreeSHAP و اقلام حذف‌شده از سبد، روی ردیف مشتری کلیک کنید"
                badge={`${churnAlerts.length} مشتری پرخطر`}
                tone="leakage"
              >
                <ExecutiveTable
                  columns={churnColumns}
                  rows={churnAlerts}
                  rowKey={(a) => a.node_id}
                  selectedRowKey={selectedChurnCustomer?.node_id ?? null}
                  onRowClick={(a) => patch({ selectedCustomerId: a.node_id })}
                  density="compact"
                  maxHeight={360}
                  ariaLabel="جدول رادار ریزش خاموش M4"
                />
              </GlassCard>
            </div>

            <div className="col-span-12 lg:col-span-5">
              <GlassCard
                title={selectedChurnCustomer ? `تشخیص TreeSHAP: ${selectedChurnCustomer.node_name}` : "پنل تشریح ریزش"}
                subtitle={selectedChurnCustomer ? `${selectedChurnCustomer.region} · کد ${selectedChurnCustomer.node_id}` : undefined}
                badge={selectedChurnCustomer?.risk_tier ?? "CRITICAL"}
                tone="leakage"
              >
                {selectedChurnCustomer ? (
                  <div className="space-y-3">
                    <div className="grid grid-cols-3 gap-2">
                      <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                        <div className="text-[10px] text-[var(--text-muted)]">احتمال بقا</div>
                        <div className="text-[14px] font-extrabold text-[var(--finance-profit)] tabular-num mt-0.5">
                          <Num>{((selectedChurnCustomer.p_alive ?? 0.8) * 100).toFixed(1)}%</Num>
                        </div>
                      </div>
                      <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                        <div className="text-[10px] text-[var(--text-muted)]">بقا (AFT روز)</div>
                        <div className="text-[14px] font-extrabold text-[var(--finance-ai)] tabular-num mt-0.5">
                          <Num>{Math.round(selectedChurnCustomer.aft_survival_days ?? 60)}</Num>
                        </div>
                      </div>
                      <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                        <div className="text-[10px] text-[var(--text-muted)]">افت عمق سبد</div>
                        <div className="text-[14px] font-extrabold text-[var(--finance-leakage)] tabular-num mt-0.5">
                          <Num>{(selectedChurnCustomer.basket_depth_delta_pct ?? -45).toFixed(0)}%</Num>
                        </div>
                      </div>
                    </div>

                    <div className="space-y-2">
                      <div className="text-[11px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
                        <UserX className="h-3.5 w-3.5 text-[var(--finance-leakage)]" />
                        <span>عوامل اصلی افت رفتار خرید (Persian TreeSHAP):</span>
                      </div>
                      {(selectedChurnCustomer.shap_drivers ?? []).map((drv, i) => {
                        const pct = Math.min(100, Math.max(12, Math.round(Math.abs(drv.impact) * 100)));
                        return (
                          <div key={`${drv.feature}-${i}`} className="space-y-1">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-semibold text-[var(--text-secondary)] truncate">
                                {drv.driver_fa}
                              </span>
                              <span dir="ltr" className="tabular-num font-bold text-[var(--finance-leakage)]">
                                +{drv.impact.toFixed(3)}
                              </span>
                            </div>
                            <div className="h-1.5 w-full rounded-full bg-[var(--bg-canvas)] overflow-hidden">
                              <div
                                style={{ width: `${pct}%` }}
                                className="h-full rounded-full bg-[var(--finance-leakage)]"
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {(selectedChurnCustomer.dropped_anchor_skus ?? []).length > 0 && (
                      <div className="pt-2 border-t border-[var(--border-hairline)] space-y-1.5">
                        <div className="text-[10.5px] font-bold text-[var(--text-muted)]">
                          اقلام لنگر حذف‌شده از سبد خرید:
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {(selectedChurnCustomer.dropped_anchor_skus ?? []).map((sk) => (
                            <Link
                              key={sk.sku_id}
                              href={`/optimizer?sku=${encodeURIComponent(sk.sku_id)}`}
                              className="liquid-pill rounded-full px-2.5 py-1 text-[10px] font-bold text-[var(--text-primary)] hover:border-[var(--brand-accent-border)] inline-flex items-center gap-1"
                            >
                              <AlertTriangle className="h-3 w-3 text-[var(--finance-warning)]" />
                              <span>{sk.sku_name}</span>
                            </Link>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="pt-2 border-t border-[var(--border-hairline)] flex items-center justify-between gap-2">
                      <Link
                        href={`/whisper?q=${encodeURIComponent(`برنامه بازگرداندن مشتری ${selectedChurnCustomer.node_name} چیست؟`)}`}
                        className="rounded-full bg-[var(--brand-accent)] text-white px-3.5 py-1.5 text-[11px] font-bold inline-flex items-center gap-1.5"
                      >
                        <TrendingUp className="h-3.5 w-3.5" />
                        <span>تدوین برنامه حفظ مشتری با ویسپر</span>
                      </Link>
                      <StatusPill tone="neutral">{selectedChurnCustomer.action_status ?? "OPEN"}</StatusPill>
                    </div>
                  </div>
                ) : (
                  <div className="h-48 rounded-[var(--radius-md)] glass-shimmer" />
                )}
              </GlassCard>
            </div>
          </div>
        )}
      </div>

      <BottomSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        title="کانون‌های بیشترین کسری موجودی و فرصت احیای فروش"
      >
        <div className="space-y-2">
          {filteredHotspots.map((h) => (
            <button
              key={h.sku_id}
              type="button"
              onClick={() => {
                patch({ mode: "stockout", selectedSkuId: h.sku_id });
                setSheetOpen(false);
              }}
              className="w-full text-start liquid-glass rounded-[var(--radius-md)] px-4 py-2.5 flex items-center justify-between gap-3 text-[12px] cursor-pointer hover:border-[var(--border-strong)]"
            >
              <div>
                <div className="font-bold text-[var(--text-primary)]">{h.sku_name}</div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  دسته: {h.category} · روزهای کسری: <Num>{h.stockout_days}</Num>
                </div>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <StatusPill tone="warning">
                  <Num>{Math.round(h.lost_sales_qty)} واحد</Num>
                </StatusPill>
                <span className="font-extrabold text-[var(--brand-accent)] tabular-num">
                  <Num>{formatTomanM(h.lost_sales_value)}</Num>
                </span>
              </div>
            </button>
          ))}
        </div>
      </BottomSheet>
    </AppShell>
  );
}

export default function DemandPage() {
  return (
    <Suspense fallback={null}>
      <DemandPageInner />
    </Suspense>
  );
}
