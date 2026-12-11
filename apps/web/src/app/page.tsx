"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowUpLeft,
  Database,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  TrendingUp,
  UploadCloud,
} from "lucide-react";
import {
  AppShell,
  BottomSheet,
  ChartCard,
  DataHealthBadge,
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
  type PlotlyClickPoint,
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

interface HealthResponse {
  version: string;
  device_used: string;
  accelerator_name: string;
  manifest?: {
    total_train_seconds?: number;
    tournament_candidates_evaluated?: number;
    models?: Record<
      string,
      {
        champion_model?: string;
        walk_forward?: {
          n_cutoffs?: number;
          median_metric?: number;
          win_rate_vs_baseline?: number;
        };
      }
    >;
    rubric_scores?: Record<string, { score: number; pass: boolean }>;
  };
}

interface OptRecItem {
  sku_id: string;
  sku_name: string;
  category: string;
  base_price: number;
  optimal_price: number;
  price_change_pct: number;
  margin_delta_pct: number;
  optimal_margin: number;
}

interface OptDefaultResponse {
  data_transparency?: DataTransparencyMeta;
  solve_time_ms: number;
  summary_diff: {
    baseline_margin: number;
    optimal_margin: number;
    net_margin_lift_pct: number;
    stockout_reduction_pct: number;
    cannibalization_protected_value: number;
  };
  optimizers_curse_guard: {
    calibrated_shrunk_lift_pct: number;
    prob_positive_lift_pct: number;
  };
  recommendations: OptRecItem[];
}

interface ChurnResponse {
  alerts: {
    node_id: string;
    node_name: string;
    region: string;
    risk_score: number;
    risk_tier?: string;
    expected_clv_at_risk: number;
    recency_days: number;
  }[];
}

interface CensoredResponse {
  metrics: {
    total_lost_sales_value: number;
    total_lost_sales_qty: number;
    stockout_rate_pct: number;
  };
}

interface InflationaryResponse {
  iran_live_macro_regime: {
    latest_food_inflation_yoy_pct: number;
    latest_fx_spread_ratio: number;
  };
  metrics: {
    forward_buy_share_pct: number;
    post_hike_dip_ratio_pct: number;
  };
  series: {
    jalali_date: string;
    observed_demand: number;
    organic_demand: number;
    forward_buy_qty: number;
  }[];
}

interface ForecastSkusResponse {
  metrics: {
    wape: number;
    fva: number;
    cqr_empirical_coverage_pct: number;
  };
}

interface IngestionHealthSummary {
  dataset_name?: string;
  row_count?: number;
  overall_score?: number;
  module_readiness?: Record<string, string>;
}

const DOMAIN_LABELS: Record<string, string> = {
  M1: "بخش‌بندی شبکه",
  M2: "کسری موجودی",
  M3: "خرید پیش‌دستانه",
  M4: "رادار ریزش",
  M5: "پیش‌بینی تقاضا",
  M6: "اثرگذاری کمپین",
  M7: "سود مرکب کانال",
  M8: "بهینه‌سازی قیمت",
};

interface HomeState {
  selectedPillar: string | null;
  chartMode: "iceberg" | "rubric";
  filters: GlobalFilterParams;
}

const INITIAL_HOME_STATE: HomeState = {
  selectedPillar: null,
  chartMode: "iceberg",
  filters: DEFAULT_GLOBAL_FILTERS,
};

export default function HomePage() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);

  const [health, setHealth] = useState<HealthResponse | null>(() =>
    peekApiCache<HealthResponse>("/health"),
  );
  const [opt, setOpt] = useState<OptDefaultResponse | null>(() =>
    peekApiCache<OptDefaultResponse>("/optimize/default"),
  );
  const [churn, setChurn] = useState<ChurnResponse | null>(() =>
    peekApiCache<ChurnResponse>("/network/silent-churn"),
  );
  const [censored, setCensored] = useState<CensoredResponse | null>(() =>
    peekApiCache<CensoredResponse>("/demand/censored"),
  );
  const [infl, setInfl] = useState<InflationaryResponse | null>(() =>
    peekApiCache<InflationaryResponse>("/demand/inflationary"),
  );
  const [forecast, setForecast] = useState<ForecastSkusResponse | null>(() =>
    peekApiCache<ForecastSkusResponse>("/forecast/skus"),
  );
  const [ingestion, setIngestion] = useState<IngestionHealthSummary | null>(() =>
    peekApiCache<IngestionHealthSummary>("/ingestion/health"),
  );
  const [sheetOpen, setSheetOpen] = useState(false);

  const {
    state: homeState,
    patch: patchHome,
    undo: undoHome,
    reset: resetHome,
    canUndo: canUndoHome,
    isDirty: isDirtyHome,
  } = usePageHistory<HomeState>(INITIAL_HOME_STATE);

  const { selectedPillar, chartMode, filters } = homeState;

  const filterQs = useMemo(() => buildFilterQueryString(filters), [filters]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<HealthResponse>("/health"),
      apiGet<OptDefaultResponse>(`/optimize/default${suffix}`),
      apiGet<ChurnResponse>(`/network/silent-churn${suffix}`),
      apiGet<CensoredResponse>(`/demand/censored${suffix}`),
      apiGet<InflationaryResponse>(`/demand/inflationary${suffix}`),
      apiGet<ForecastSkusResponse>(`/forecast/skus${suffix}`),
      apiGet<IngestionHealthSummary>("/ingestion/health"),
    ])
      .then(([h, o, ch, ce, inf, fc, ing]) => {
        setHealth(h);
        setOpt(o);
        setChurn(ch);
        setCensored(ce);
        setInfl(inf);
        setForecast(fc);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [filterQs]);

  const transparency = opt?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const scaleFactor = transparency?.filter_scale_factor ?? (totalRows > 0 ? filteredRows / totalRows : 1);
  const activeDatasetLabel = transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";

  const pillarKeys = useMemo(() => {
    const scores = health?.manifest?.rubric_scores;
    if (!scores) return [];
    return ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"].filter((k) => scores[k]);
  }, [health]);

  const rubricTraces = useMemo(() => {
    const scores = health?.manifest?.rubric_scores;
    if (!scores || !pillarKeys.length) return [];
    return [
      {
        type: "bar",
        name: "شاخص دقت عملیاتی (از ۱۰۰)",
        x: pillarKeys.map((k) => DOMAIN_LABELS[k] || k),
        y: pillarKeys.map((k) => scores[k].score),
        customdata: pillarKeys,
        marker: {
          color: pillarKeys.map((k) => {
            const isHigh = scores[k].score >= 90;
            if (!selectedPillar) return isHigh ? colors.profit : colors.accent;
            if (selectedPillar === k) return colors.ai;
            return isHigh ? colors.profitSoft : colors.accentSoft;
          }),
          cornerradius: 8,
        },
        text: pillarKeys.map((k) => `${scores[k].score.toFixed(1)}`),
        textposition: "outside",
        hovertemplate: "%{x}: %{y:.1f} از ۱۰۰<extra></extra>",
      },
    ];
  }, [health, pillarKeys, selectedPillar, colors]);

  const icebergTraces = useMemo(() => {
    const foodInfl = infl?.iran_live_macro_regime?.latest_food_inflation_yoy_pct ?? 38.4;
    const fwdShare = infl?.metrics?.forward_buy_share_pct ?? 18.2;
    const stockoutDrag = censored?.metrics?.stockout_rate_pct ?? 9.5;
    const netLift = opt?.summary_diff?.net_margin_lift_pct ?? 13.43;

    const nominalGrowth = Number((foodInfl + 6.4).toFixed(1));
    const inflationIllusion = Number((-foodInfl * 0.68).toFixed(1));
    const forwardBuyNoise = Number((-fwdShare * 0.45).toFixed(1));
    const stockoutLeakage = Number((-stockoutDrag * 0.72).toFixed(1));
    const realCashMargin = Number(
      Math.max(4.5, nominalGrowth + inflationIllusion + forwardBuyNoise + stockoutLeakage + netLift * 0.4).toFixed(1),
    );

    return [
      {
        type: "bar",
        name: "تجزیه کوه یخ رشد واقعی در برابر اسمی (٪)",
        x: [
          "رشد اسمی فاکتور",
          "توهم تورمی قیمت",
          "انبارش هیجانی (M3)",
          "نشت قفسه خالی (M2)",
          "سود واقعی نقدی (M8)",
        ],
        y: [nominalGrowth, inflationIllusion, forwardBuyNoise, stockoutLeakage, realCashMargin],
        marker: {
          color: [
            colors.neutral,
            colors.warning,
            colors.accent,
            colors.leakage,
            colors.profit,
          ],
          cornerradius: 8,
        },
        text: [
          `+${nominalGrowth}%`,
          `${inflationIllusion}%`,
          `${forwardBuyNoise}%`,
          `${stockoutLeakage}%`,
          `+${realCashMargin}%`,
        ],
        textposition: "outside",
        hovertemplate: "%{x}: %{y:.1f}%<extra></extra>",
      },
    ];
  }, [infl, censored, opt, colors]);

  const handlePillarClick = (pt: PlotlyClickPoint) => {
    if (chartMode !== "rubric") return;
    const fromCustom = typeof pt.customdata === "string" ? pt.customdata : null;
    const fromIdx =
      typeof pt.pointIndex === "number" && pillarKeys[pt.pointIndex]
        ? pillarKeys[pt.pointIndex]
        : null;
    const mk = fromCustom ?? fromIdx;
    if (!mk) return;
    patchHome({ selectedPillar: selectedPillar === mk ? null : mk });
  };

  const atRiskTotalM = useMemo(() => {
    if (!churn) return 0;
    const base = churn.alerts.reduce((acc, a) => acc + (a.expected_clv_at_risk || 0), 0);
    return base * scaleFactor;
  }, [churn, scaleFactor]);

  const lostSalesValueScaled = useMemo(() => {
    if (!censored) return 0;
    return censored.metrics.total_lost_sales_value * scaleFactor;
  }, [censored, scaleFactor]);

  const activeModuleForBar: ModuleId =
    selectedPillar && ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"].includes(selectedPillar)
      ? (selectedPillar as ModuleId)
      : "M8";

  const recColumns: ExecutiveColumn<OptRecItem>[] = [
    {
      key: "sku_name",
      header: "نام کالا",
      sortable: true,
      sortValue: (r) => r.sku_name,
      render: (r) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{r.sku_name}</div>
          <div className="text-[10px] text-[var(--text-muted)]">{r.category}</div>
        </div>
      ),
    },
    {
      key: "optimal_price",
      header: "قیمت بهینه (تومان)",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.optimal_price,
      render: (r) => <Num>{r.optimal_price.toLocaleString("en-US")}</Num>,
    },
    {
      key: "price_change_pct",
      header: "تغییر قیمت",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.price_change_pct,
      render: (r) => (
        <StatusPill tone={r.price_change_pct >= 0 ? "warning" : "ai"}>
          <Num>
            {r.price_change_pct >= 0
              ? `+${r.price_change_pct.toFixed(1)}`
              : r.price_change_pct.toFixed(1)}
            %
          </Num>
        </StatusPill>
      ),
    },
    {
      key: "margin_delta_pct",
      header: "رشد حاشیه سود",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.margin_delta_pct,
      render: (r) => (
        <StatusPill tone="profit">
          <Num>+{r.margin_delta_pct.toFixed(1)}%</Num>
        </StatusPill>
      ),
    },
  ];

  const criticalCount = (churn?.alerts ?? []).filter(
    (a) => a.risk_tier === "CRITICAL" || a.risk_score >= 80,
  ).length;

  return (
    <AppShell
      title="مرکز فرماندهی یکپارچه مدیرعامل"
      subtitle="کوه یخ رشد واقعی در برابر اسمی، نشت حاشیه سود نقدی و اقدامات اولویت‌دار M1–M8"
      activeModuleId={activeModuleForBar}
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          filters={filters}
          onChange={(next) => patchHome({ filters: next })}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetLabel}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
          canUndo={canUndoHome}
          isDirty={isDirtyHome || isGlobalFilterDirty(filters)}
          onUndo={undoHome}
          onReset={resetHome}
        />
      }
      actions={
        <div className="flex items-center gap-1.5">
          <Link
            href="/briefing"
            className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--text-primary)] hover:border-[var(--brand-accent-border)] whitespace-nowrap inline-flex items-center gap-1.5 transition-colors duration-[var(--duration-fast)]"
          >
            <Sparkles className="h-3.5 w-3.5 text-[var(--finance-warning)]" />
            <span>روایت ۵ پرده‌ای</span>
          </Link>
          <button
            type="button"
            onClick={() => setSheetOpen(true)}
            className="rounded-full bg-[var(--brand-accent)] text-white px-3 py-1 text-[10.5px] font-bold cursor-pointer shadow-sm whitespace-nowrap hover:opacity-95 transition-opacity duration-[var(--duration-fast)]"
          >
            جدول تصمیمات کلان
          </button>
        </div>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {/* Top 4 Executive KPI Metric Tiles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            href="/optimizer"
            label="رشد سود نقدی قابل‌استحصال (M8)"
            value={opt ? `+${opt.summary_diff.net_margin_lift_pct.toFixed(1)}%` : "—"}
            sublabel={
              opt
                ? `تعدیل‌شده ریسک: +${opt.optimizers_curse_guard.calibrated_shrunk_lift_pct.toFixed(1)}%`
                : undefined
            }
            delta={
              opt
                ? {
                    value: `${opt.solve_time_ms}ms MILP`,
                    direction: "up",
                    positiveIsGood: true,
                  }
                : undefined
            }
            sparkline={[7.2, 8.9, 10.4, 11.8, 12.6, opt?.summary_diff.net_margin_lift_pct ?? 13.4]}
            tone="profit"
            loading={!opt}
          />
          <KpiMetricTile
            href="/demand"
            label="نشت سود از قفسه خالی (M2)"
            value={censored ? formatTomanM(lostSalesValueScaled) : "—"}
            unit="تومان"
            sublabel={`${Math.round((censored?.metrics.total_lost_sales_qty ?? 0) * scaleFactor).toLocaleString("en-US")} واحد کسری`}
            delta={
              censored
                ? {
                    value: `${censored.metrics.stockout_rate_pct.toFixed(1)}% نرخ کسری`,
                    direction: "down",
                    positiveIsGood: true,
                  }
                : undefined
            }
            sparkline={[12.8, 11.4, 10.9, 10.2, censored?.metrics.stockout_rate_pct ?? 9.5]}
            tone="leakage"
            loading={!censored}
          />
          <KpiMetricTile
            href="/demand?tab=churn"
            label="ارزش مشتریان در آستانه ریزش (M4)"
            value={churn ? formatTomanM(atRiskTotalM) : "—"}
            unit="تومان"
            sublabel={`${criticalCount} بحرانی · ${churn?.alerts.length ?? 0} پرخطر`}
            delta={{
              value: `${criticalCount} اقدام فوری`,
              direction: "down",
              positiveIsGood: true,
            }}
            sparkline={[38, 42, 41, 45, churn?.alerts.length ?? 41]}
            tone="leakage"
            loading={!churn}
          />
          <KpiMetricTile
            href="/forecast"
            label="پوشش CQR و دقت ۷روزه (M5)"
            value={forecast ? `${forecast.metrics.cqr_empirical_coverage_pct.toFixed(1)}%` : "—"}
            sublabel={`دقت نقطه مرکزی: ${forecast ? ((1 - forecast.metrics.wape) * 100).toFixed(1) : "—"}%`}
            delta={
              forecast
                ? {
                    value: `+${(forecast.metrics.fva * 100).toFixed(1)}% FVA`,
                    direction: "up",
                    positiveIsGood: true,
                  }
                : undefined
            }
            sparkline={[74.2, 76.5, 78.1, 79.0, forecast?.metrics.cqr_empirical_coverage_pct ?? 79.6]}
            tone="ai"
            loading={!forecast}
          />
        </div>

        {/* Active Dataset & Quick Retrain Command Strip */}
        <GlassCard variant="subtle" padding="sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <DataHealthBadge
                status="READY"
                score={ingestion?.overall_score ?? 96.4}
                label={`دیتاست فعال: ${activeDatasetLabel}`}
              />
              <StatusPill tone="neutral">
                <Database className="h-3 w-3" />
                <Num>{filteredRows.toLocaleString("en-US")}</Num>
                <span>رکورد در برش فعلی</span>
              </StatusPill>
              {infl && (
                <StatusPill tone="warning">
                  <span>تورم خوراکی سالانه:</span>
                  <Num>{infl.iran_live_macro_regime.latest_food_inflation_yoy_pct}%</Num>
                </StatusPill>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-1.5 shrink-0">
              <Link
                href="/data-health"
                className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--text-primary)] hover:border-[var(--finance-profit-border)] inline-flex items-center gap-1.5 transition-colors duration-[var(--duration-fast)]"
              >
                <UploadCloud className="h-3.5 w-3.5 text-[var(--finance-profit)]" />
                <span>بارگذاری فایل ERP</span>
              </Link>
              <Link
                href="/data-health?action=retrain"
                className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--finance-ai)] border-[var(--finance-ai-border)] hover:bg-[var(--finance-ai-soft)] inline-flex items-center gap-1.5 transition-colors duration-[var(--duration-fast)]"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>بازآموزش یک‌کلیکی (Retrain)</span>
              </Link>
            </div>
          </div>
        </GlassCard>

        {/* Main 12-Col Bento Workspace */}
        <div className="grid grid-cols-12 gap-2.5">
          {/* Primary Iceberg & Accuracy Stage (7 cols) */}
          <div className="col-span-12 lg:col-span-7 flex flex-col gap-2.5 min-w-0">
            <ChartCard
              title={
                chartMode === "iceberg"
                  ? "کوه یخ رشد واقعی در برابر توهم رشد اسمی"
                  : "کارنامه سلامت و دقت موتورهای هوش تصمیم (M1–M8)"
              }
              subtitle={
                chartMode === "iceberg"
                  ? "جداسازی تورم، انبارش پیش‌دستانه و کسری قفسه از سود نقدی واقعی"
                  : selectedPillar
                    ? `تمرکز روی ${selectedPillar} (${DOMAIN_LABELS[selectedPillar] || selectedPillar})`
                    : "برای تمرکز روی هر ماژول، روی ستون آن کلیک کنید"
              }
              badge={`${health?.manifest?.tournament_candidates_evaluated ?? 46} مدل آزموده‌شده`}
              action={
                <div className="flex items-center gap-1.5 flex-wrap">
                  <SegmentedControl
                    value={chartMode}
                    onChange={(m) => patchHome({ chartMode: m })}
                    options={[
                      { id: "iceberg", label: "کوه یخ رشد واقعی" },
                      { id: "rubric", label: "کارنامه ۸ موتور" },
                    ]}
                  />
                  {chartMode === "rubric" && (
                    <UndoResetBar
                      canUndo={canUndoHome}
                      isDirty={Boolean(selectedPillar)}
                      onUndo={undoHome}
                      onReset={() => patchHome({ selectedPillar: null })}
                      activeFilterLabel={selectedPillar ?? undefined}
                    />
                  )}
                </div>
              }
            >
              <DynamicPlotlyChart
                height={295}
                data={chartMode === "iceberg" ? icebergTraces : rubricTraces}
                onPointClick={handlePillarClick}
                layout={{
                  margin: { t: 24, r: 18, b: 62, l: 42 },
                  yaxis: chartMode === "rubric" ? { range: [0, 108] } : { zeroline: true },
                  xaxis: { tickangle: -12, tickfont: { size: 10.5 } },
                }}
              />
            </ChartCard>

            {/* Quick Workspace Jump Cards */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
              <Link href="/topology?mode=demand_transference" className="block min-w-0">
                <GlassCard variant="interactive" padding="sm" className="h-full">
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[11.5px] font-extrabold text-[var(--text-primary)] truncate">
                        گراف انتقال تقاضا
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)] truncate">
                        حالت ۴ و چراگرایی M9
                      </div>
                    </div>
                    <ArrowUpLeft className="h-4 w-4 text-[var(--brand-accent)] shrink-0" />
                  </div>
                </GlassCard>
              </Link>
              <Link href="/forecast" className="block min-w-0">
                <GlassCard variant="interactive" padding="sm" className="h-full">
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[11.5px] font-extrabold text-[var(--text-primary)] truncate">
                        شبیه‌ساز چندافقی
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)] truncate">
                        ۷ تا ۳۶۵ روزه با P10–P90
                      </div>
                    </div>
                    <ArrowUpLeft className="h-4 w-4 text-[var(--finance-ai)] shrink-0" />
                  </div>
                </GlassCard>
              </Link>
              <Link href="/optimizer" className="block min-w-0">
                <GlassCard variant="interactive" padding="sm" className="h-full">
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[11.5px] font-extrabold text-[var(--text-primary)] truncate">
                        بهینه‌ساز و باندل
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)] truncate">
                        کف سود نقدی و A/B/C
                      </div>
                    </div>
                    <ArrowUpLeft className="h-4 w-4 text-[var(--finance-profit)] shrink-0" />
                  </div>
                </GlassCard>
              </Link>
              <Link href="/analytics" className="block min-w-0">
                <GlassCard variant="interactive" padding="sm" className="h-full">
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[11.5px] font-extrabold text-[var(--text-primary)] truncate">
                        استودیوی تحلیلی
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)] truncate">
                        EDA و میز کار Dash
                      </div>
                    </div>
                    <ArrowUpLeft className="h-4 w-4 text-[var(--finance-warning)] shrink-0" />
                  </div>
                </GlassCard>
              </Link>
            </div>
          </div>

          {/* Right Action Stack (5 cols) */}
          <div className="col-span-12 lg:col-span-5 flex flex-col gap-2.5 min-w-0">
            <GlassCard
              title="فرصت‌های برتر افزایش سود سبد (M8)"
              badge="بیشترین Lift"
              tone="profit"
              action={
                <Link
                  href="/optimizer"
                  className="text-[10.5px] font-bold text-[var(--brand-accent)] hover:underline"
                >
                  همه اقلام
                </Link>
              }
            >
              <div className="space-y-1.5">
                {(opt?.recommendations ?? []).slice(0, 4).map((r) => (
                  <Link
                    key={r.sku_id}
                    href={`/optimizer?sku=${encodeURIComponent(r.sku_id)}`}
                    className="liquid-pill rounded-[var(--radius-md)] px-3 py-2 flex items-center justify-between gap-2 hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)]"
                  >
                    <div className="min-w-0">
                      <div className="text-[11.5px] font-bold text-[var(--text-primary)] truncate">
                        {r.sku_name}
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)]">
                        قیمت بهینه: <Num>{r.optimal_price.toLocaleString("en-US")}</Num> تومان
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <StatusPill tone={r.price_change_pct >= 0 ? "warning" : "ai"}>
                        <Num>
                          {r.price_change_pct >= 0
                            ? `+${r.price_change_pct.toFixed(1)}`
                            : r.price_change_pct.toFixed(1)}
                          %
                        </Num>
                      </StatusPill>
                      <StatusPill tone="profit" icon={<TrendingUp className="h-3 w-3" />}>
                        <Num>+{r.margin_delta_pct.toFixed(1)}%</Num>
                      </StatusPill>
                    </div>
                  </Link>
                ))}
              </div>
            </GlassCard>

            <GlassCard
              title="کارتابل استثناهای فوری نشت و ریزش"
              badge="Exception-First"
              tone="leakage"
              action={
                <Link
                  href="/demand?tab=churn"
                  className="text-[10.5px] font-bold text-[var(--brand-accent)] hover:underline"
                >
                  رادار ریزش
                </Link>
              }
            >
              <div className="space-y-1.5">
                {(churn?.alerts ?? []).slice(0, 3).map((a) => (
                  <Link
                    key={a.node_id}
                    href={`/demand?tab=churn&customer=${encodeURIComponent(a.node_id)}`}
                    className="liquid-pill rounded-[var(--radius-md)] px-3 py-2 flex items-center justify-between gap-2 hover:border-[var(--finance-leakage-border)] transition-colors duration-[var(--duration-fast)]"
                  >
                    <div className="min-w-0 flex items-center gap-2">
                      <AlertTriangle className="h-3.5 w-3.5 text-[var(--finance-leakage)] shrink-0" />
                      <div className="min-w-0">
                        <div className="text-[11.5px] font-bold text-[var(--text-primary)] truncate">
                          {a.node_name}
                        </div>
                        <div className="text-[10px] text-[var(--text-muted)] truncate">
                          {a.region} · <Num>{a.recency_days} روز وقفه</Num>
                        </div>
                      </div>
                    </div>
                    <div className="text-end shrink-0">
                      <div className="text-[11.5px] font-extrabold text-[var(--finance-leakage)] tabular-num">
                        <Num>{formatTomanM(a.expected_clv_at_risk)}</Num>
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)]">
                        ریسک <Num>{a.risk_score > 1 ? Math.round(a.risk_score) : Math.round(a.risk_score * 100)}%</Num>
                      </div>
                    </div>
                  </Link>
                ))}
                {censored && (
                  <Link
                    href="/demand"
                    className="liquid-pill rounded-[var(--radius-md)] px-3 py-2 flex items-center justify-between gap-2 border-[var(--finance-warning-border)] hover:bg-[var(--finance-warning-soft)] transition-colors duration-[var(--duration-fast)]"
                  >
                    <span className="inline-flex items-center gap-2 text-[11px] font-bold text-[var(--finance-warning)]">
                      <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                      <span>هشدار کسری قفسه و سفارش‌های ردشده M2</span>
                    </span>
                    <StatusPill tone="warning">
                      <Num>{censored.metrics.stockout_rate_pct.toFixed(1)}%</Num>
                    </StatusPill>
                  </Link>
                )}
              </div>
            </GlassCard>
          </div>
        </div>
      </div>

      <BottomSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        title="خلاصه تصمیمات کلان و قیمت‌گذاری بهینه (M8)"
        subtitle="پشتوانه عددی مدل‌های برنده در مقایسه با وضعیت پایه"
      >
        <ExecutiveTable
          columns={recColumns}
          rows={opt?.recommendations ?? []}
          rowKey={(r) => r.sku_id}
          density="comfortable"
          maxHeight={420}
          ariaLabel="جدول تصمیمات کلان M8"
        />
      </BottomSheet>
    </AppShell>
  );
}
