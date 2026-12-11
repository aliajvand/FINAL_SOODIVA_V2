"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Send, Sparkles } from "lucide-react";
import {
  AppShell,
  ChartCard,
  DataHealthBadge,
  DynamicPlotlyChart,
  GlassCard,
  GlobalFilterBar,
  KpiMetricTile,
  Num,
  SegmentedControl,
  StatusPill,
  UndoResetBar,
  type DataTransparencyMeta,
  type GlobalFilterParams,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, apiPost, DASH_URL, peekApiCache } from "@/lib/api";
import {
  buildFilterQueryString,
  DEFAULT_GLOBAL_FILTERS,
  isGlobalFilterDirty,
} from "@/lib/globalFilter";
import { usePageHistory } from "@/lib/usePageHistory";

interface FigureItem {
  chart_id: string;
  title_fa: string;
  insight_fa: string;
  plotly_json: {
    data: Record<string, unknown>[];
    layout?: Record<string, unknown>;
  };
}

interface EdaResponse {
  data_transparency?: DataTransparencyMeta;
  dataset_summary: {
    source_label_fa: string;
    analyzed_rows: number;
    pareto_top4_share_pct: number;
    active_region?: string;
    active_category?: string;
    available_regions?: string[];
    available_categories?: string[];
  };
  figures: FigureItem[];
}

interface ChampionMeta {
  champion_model?: string;
  candidates_count?: number;
  evaluation_metadata?: {
    granularity?: string;
    forecast_horizon?: string;
    granular_metric_name?: string;
    granular_metric_value?: number | null;
    aggregate_metric_name?: string;
    aggregate_metric_value?: number | null;
    leakage_audit_status?: string;
  };
}

interface DiagnosticsResponse {
  dataset_summary: {
    m5_wape: number;
    m5_fva: number;
    m4_roc_auc: number;
    m8_margin_lift_pct: number;
    champions?: Record<string, ChampionMeta>;
  };
  figures: FigureItem[];
}

interface BlueprintResponse {
  total_blueprints: number;
  positive_ablation_count: number;
  all_gate_a_passed: boolean;
}

interface AgentChartResult {
  prompt: string;
  answer_fa: string;
  figure: { data: Record<string, unknown>[]; layout?: Record<string, unknown> } | null;
}

interface AnalyticsState {
  tab: "eda" | "diag" | "dash";
  region: string;
  category: string;
  selectedIdx: number;
  diagView: "charts" | "granularity";
  filters: GlobalFilterParams;
}

const INITIAL_ANALYTICS_STATE: AnalyticsState = {
  tab: "eda",
  region: "ALL",
  category: "ALL",
  selectedIdx: 0,
  diagView: "charts",
  filters: DEFAULT_GLOBAL_FILTERS,
};

const QUICK_AGENT_QUERIES = [
  "توزیع ریسک ریزش در مناطق را مقایسه کن",
  "بیشترین کسری موجودی مربوط به کدام اقلام است؟",
  "پیشنهاد رشد سود بهینه‌ساز قیمت را رسم کن",
];

export default function AnalyticsPage() {
  const { theme } = useTheme();
  const [eda, setEda] = useState<EdaResponse | null>(() =>
    peekApiCache<EdaResponse>("/analytics/customer-eda?region=ALL&category=ALL"),
  );
  const [diag, setDiag] = useState<DiagnosticsResponse | null>(() =>
    peekApiCache<DiagnosticsResponse>("/analytics/model-diagnostics"),
  );
  const [bps, setBps] = useState<BlueprintResponse | null>(() =>
    peekApiCache<BlueprintResponse>("/analytics/feature-blueprints"),
  );
  const [edaLoading, setEdaLoading] = useState(false);

  const [agentInput, setAgentInput] = useState("");
  const [agentBusy, setAgentBusy] = useState(false);
  const [agentResult, setAgentResult] = useState<AgentChartResult | null>(null);

  const { state, patch, undo, reset, canUndo, isDirty } =
    usePageHistory<AnalyticsState>(INITIAL_ANALYTICS_STATE);

  const { tab, region, category, selectedIdx, diagView, filters } = state;

  const filterQs = useMemo(() => buildFilterQueryString(filters), [filters]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<DiagnosticsResponse>(`/analytics/model-diagnostics${suffix}`),
      apiGet<BlueprintResponse>("/analytics/feature-blueprints"),
    ])
      .then(([d, b]) => {
        setDiag(d);
        setBps(b);
      })
      .catch(() => {});
  }, [filterQs]);

  useEffect(() => {
    setEdaLoading(true);
    const params = new URLSearchParams({ region, category });
    if (filters.jalali_from) params.set("start_date", filters.jalali_from);
    if (filters.jalali_to) params.set("end_date", filters.jalali_to);
    if (filters.cluster_id && filters.cluster_id !== "ALL") params.set("cluster", filters.cluster_id);
    if (filters.sku_id && filters.sku_id !== "ALL") params.set("sku", filters.sku_id);
    apiGet<EdaResponse>(`/analytics/customer-eda?${params.toString()}`)
      .then((res) => setEda(res))
      .catch(() => {})
      .finally(() => setEdaLoading(false));
  }, [region, category, filters]);

  const regionOptions = useMemo(() => {
    const raw = eda?.dataset_summary?.available_regions ?? [
      "تهران",
      "خراسان",
      "اصفهان",
      "فارس",
      "آذربایجان",
    ];
    return ["ALL", ...raw];
  }, [eda]);

  const categoryOptions = useMemo(() => {
    const raw = eda?.dataset_summary?.available_categories ?? [
      "نوشیدنی",
      "لبنیات",
      "روغن و برنج",
      "تنقلات",
      "شوینده",
    ];
    return ["ALL", ...raw];
  }, [eda]);

  const handleAskAgent = async (promptText?: string) => {
    const q = (promptText ?? agentInput).trim();
    if (!q || agentBusy) return;
    setAgentBusy(true);
    if (!promptText) setAgentInput("");
    try {
      const res = await apiPost<{
        response_text_fa: string;
        plotly_figure_json?: { data: Record<string, unknown>[]; layout?: Record<string, unknown> } | null;
      }>("/analytics/agent-query", { query: q, channel: "ANALYTICS_COPILOT" });
      setAgentResult({
        prompt: q,
        answer_fa: res.response_text_fa,
        figure: res.plotly_figure_json ?? null,
      });
    } catch {
      setAgentResult({
        prompt: q,
        answer_fa: "دریافت نمودار تحلیلی از دستیار با خطا مواجه شد.",
        figure: null,
      });
    } finally {
      setAgentBusy(false);
    }
  };

  const transparency = eda?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? eda?.dataset_summary.analyzed_rows ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const activeDatasetName =
    transparency?.active_dataset_name ?? eda?.dataset_summary.source_label_fa ?? "SANJEH Benchmark";

  const activeFigures = tab === "eda" ? eda?.figures ?? [] : diag?.figures ?? [];
  const activeFig = activeFigures[selectedIdx] ?? activeFigures[0] ?? null;

  return (
    <AppShell
      title="استودیوی تحلیلی دوگانه، تشخیص مدل‌ها و Dash"
      subtitle="کاوشگر داده مشتری (DuckDB/Polars)، نمودارساز قطعی AI، ممیزی TreeSHAP و میز کار تعاملی Plotly Dash"
      activeModuleId="M5"
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          filters={filters}
          onChange={(next) => patch({ filters: next })}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
          canUndo={canUndo}
          isDirty={isDirty || isGlobalFilterDirty(filters)}
          onUndo={undo}
          onReset={reset}
        />
      }
      actions={
        <SegmentedControl
          value={tab}
          onChange={(nextTab) => patch({ tab: nextTab, selectedIdx: 0 })}
          options={[
            { id: "eda", label: "اکتشاف داده و مشتریان" },
            { id: "diag", label: "تشخیص و دقت مدل‌ها" },
            { id: "dash", label: "میز کار Dash" },
          ]}
        />
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {/* Local EDA / Diag Filter Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {tab === "eda" && (
              <>
                {regionOptions.map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => {
                      setAgentResult(null);
                      patch({ region: r });
                    }}
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold transition-colors duration-[var(--duration-fast)] cursor-pointer whitespace-nowrap ${
                      region === r
                        ? "bg-[var(--brand-accent)] text-white"
                        : "liquid-pill text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {r === "ALL" ? "همه مناطق" : r}
                  </button>
                ))}
                <span className="h-4 w-px bg-[var(--border-hairline)] mx-0.5" aria-hidden="true" />
                {categoryOptions.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => {
                      setAgentResult(null);
                      patch({ category: c });
                    }}
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold transition-colors duration-[var(--duration-fast)] cursor-pointer whitespace-nowrap ${
                      category === c
                        ? "bg-[var(--finance-ai)] text-white"
                        : "liquid-pill text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {c === "ALL" ? "همه دسته‌ها" : c}
                  </button>
                ))}
              </>
            )}
            {tab === "diag" && (
              <SegmentedControl
                value={diagView}
                onChange={(v) => patch({ diagView: v })}
                options={[
                  { id: "charts", label: "نمودارهای تشخیصی مدل" },
                  { id: "granularity", label: "شفافیت دانه و ضدنشت" },
                ]}
              />
            )}
          </div>
          <UndoResetBar
            canUndo={canUndo}
            isDirty={isDirty || Boolean(agentResult)}
            onUndo={() => (agentResult ? setAgentResult(null) : undo())}
            onReset={() => {
              setAgentResult(null);
              reset();
            }}
          />
        </div>

        {/* 4 KPI Tiles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="رکوردهای فعال در کاوشگر"
            value={eda ? eda.dataset_summary.analyzed_rows.toLocaleString("en-US") : "—"}
            sublabel={eda?.dataset_summary.source_label_fa}
            badge={edaLoading ? "بروزرسانی" : region === "ALL" ? "کل شبکه" : region}
            tone="accent"
            loading={!eda}
          />
          <KpiMetricTile
            label="سهم تمرکز پارتو (۴ گروه اول)"
            value={eda ? `${eda.dataset_summary.pareto_top4_share_pct}%` : "—"}
            sublabel={category === "ALL" ? "در همه دسته‌های کالایی" : `دسته فعال: ${category}`}
            tone="warning"
            loading={!eda}
          />
          <KpiMetricTile
            label="دقت نقطه مرکزی پیش‌بینی (M5)"
            value={diag ? `${((1 - diag.dataset_summary.m5_wape) * 100).toFixed(1)}%` : "—"}
            sublabel={diag ? `ارزش افزوده FVA: +${(diag.dataset_summary.m5_fva * 100).toFixed(1)}%` : undefined}
            tone="profit"
            loading={!diag}
          />
          <KpiMetricTile
            label="آزمون ضدنشت و بلوپرینت ویژگی"
            value={bps ? `${bps.positive_ablation_count}/${bps.total_blueprints}` : "—"}
            sublabel={bps?.all_gate_a_passed ? "تایید کامل جداسازی زمانی Gate A" : "در حال بررسی"}
            tone="ai"
            loading={!bps}
          />
        </div>

        {/* Main Workspace */}
        {tab === "dash" ? (
          <GlassCard
            title="میز کار تعاملی Plotly Dash (هماهنگ با تم فعلی)"
            badge={theme === "dark" ? "تم تاریک ابسیدین" : "تم روشن"}
            padding="none"
            className="overflow-hidden"
          >
            <iframe
              src={`${DASH_URL}?theme=${theme}`}
              title="میز کار تعاملی تحلیلی سَنجه"
              className="w-full h-[540px] border-0"
            />
          </GlassCard>
        ) : tab === "diag" && diagView === "granularity" ? (
          <GlassCard
            title="شفافیت سطح دانه، افق پیش‌بینی (H) و ممیزی ضدنشت M1–M8"
            subtitle="مقایسه صادقانه معیار دانه ریز و معیار تجمیعی"
          >
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-2.5">
              {["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"].map((mk) => {
                const ch = diag?.dataset_summary?.champions?.[mk];
                const em = ch?.evaluation_metadata;
                return (
                  <div
                    key={mk}
                    className="liquid-pill rounded-[var(--radius-md)] p-3 flex flex-col justify-between gap-2 border border-[var(--border-hairline)]"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <StatusPill tone="accent">{mk}</StatusPill>
                      <DataHealthBadge
                        status={em?.leakage_audit_status === "VERIFIED_ZERO_LEAK" ? "VERIFIED_ZERO_LEAK" : "READY"}
                        label={em?.leakage_audit_status === "VERIFIED_ZERO_LEAK" ? "بدون نشت" : "بررسی‌شده"}
                      />
                    </div>
                    <div dir="ltr" className="text-[11.5px] font-extrabold text-[var(--text-primary)] truncate">
                      {ch?.champion_model || "—"}
                    </div>
                    <div className="space-y-1 text-[10px] text-[var(--text-muted)]">
                      <div className="truncate">
                        <span className="font-bold text-[var(--text-primary)]">دانه: </span>
                        <span dir="ltr">{em?.granularity || "—"}</span>
                      </div>
                      <div className="truncate">
                        <span className="font-bold text-[var(--text-primary)]">افق: </span>
                        <span dir="ltr">{em?.forecast_horizon || "—"}</span>
                      </div>
                    </div>
                    <div className="pt-1.5 border-t border-[var(--border-hairline)] flex items-center justify-between text-[10.5px]">
                      <span className="text-[var(--text-muted)] truncate">
                        {em?.granular_metric_name || "معیار دانه"}:
                      </span>
                      <Num className="font-extrabold text-[var(--text-primary)]">
                        {em?.granular_metric_value ?? "—"}
                      </Num>
                    </div>
                  </div>
                );
              })}
            </div>
          </GlassCard>
        ) : (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-4 flex flex-col gap-2.5">
              {tab === "eda" && (
                <GlassCard
                  title="دستیار تحلیلگر و نمودارساز AI"
                  action={<DataHealthBadge status="VERIFIED_ZERO_LEAK" label="Zero-LLM-Math" />}
                  tone="ai"
                >
                  <div className="space-y-2">
                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        handleAskAgent();
                      }}
                      className="flex items-center gap-1.5"
                    >
                      <input
                        type="text"
                        value={agentInput}
                        onChange={(e) => setAgentInput(e.target.value)}
                        placeholder="سؤال تحلیلی بپرسید تا نمودار قطعی بسازم..."
                        className="flex-1 min-w-0 liquid-pill rounded-full px-3 py-1.5 text-[11.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none bg-transparent"
                      />
                      <button
                        type="submit"
                        disabled={agentBusy || !agentInput.trim()}
                        aria-label="ارسال سؤال تحلیلی"
                        className="rounded-full bg-[var(--brand-accent)] text-white p-2 disabled:opacity-45 cursor-pointer shrink-0"
                      >
                        <Send className="h-3.5 w-3.5" />
                      </button>
                    </form>
                    <div className="flex flex-wrap gap-1">
                      {QUICK_AGENT_QUERIES.map((qq) => (
                        <button
                          key={qq}
                          type="button"
                          onClick={() => handleAskAgent(qq)}
                          className="liquid-pill rounded-full px-2.5 py-0.5 text-[10px] font-semibold text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer truncate max-w-full"
                        >
                          {qq}
                        </button>
                      ))}
                    </div>
                    {agentResult && (
                      <button
                        type="button"
                        onClick={() => setAgentResult(null)}
                        className="text-[10.5px] font-bold text-[var(--brand-accent)] cursor-pointer"
                      >
                        بازگشت به لیست نمودارهای کاوشگر
                      </button>
                    )}
                  </div>
                </GlassCard>
              )}

              <GlassCard
                title={tab === "eda" ? "گزارش‌های اکتشافی رفتار خرید" : "نمودارهای ممیزی مدل‌ها"}
              >
                <div className="space-y-2 max-h-[340px] overflow-y-auto glass-scroll pe-1">
                  {activeFigures.map((fig, idx) => {
                    const active = !agentResult && idx === selectedIdx;
                    return (
                      <button
                        key={fig.chart_id}
                        type="button"
                        onClick={() => {
                          setAgentResult(null);
                          patch({ selectedIdx: idx });
                        }}
                        className={`w-full text-start rounded-[var(--radius-md)] p-3 border transition-colors duration-[var(--duration-fast)] cursor-pointer ${
                          active
                            ? "liquid-glass-elevated border-[var(--brand-accent-border)]"
                            : "liquid-pill opacity-80 hover:opacity-100"
                        }`}
                      >
                        <div className="text-[12px] font-bold text-[var(--text-primary)]">
                          {fig.title_fa}
                        </div>
                        <p className="text-[10.5px] text-[var(--text-muted)] mt-1 line-clamp-2">
                          {fig.insight_fa}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </GlassCard>
            </div>

            <div className="col-span-12 lg:col-span-8">
              {agentResult ? (
                <ChartCard
                  title={`خروجی دستیار تحلیلگر: ${agentResult.prompt}`}
                  subtitle={agentResult.answer_fa}
                  badge="خروجی قطعی DuckDB / Polars"
                >
                  {agentResult.figure ? (
                    <DynamicPlotlyChart
                      height={410}
                      data={agentResult.figure.data || []}
                      layout={agentResult.figure.layout || {}}
                    />
                  ) : (
                    <div className="h-[340px] flex items-center justify-center p-6 text-[13px] font-semibold text-[var(--text-primary)] text-center leading-relaxed">
                      {agentResult.answer_fa}
                    </div>
                  )}
                </ChartCard>
              ) : (
                <ChartCard
                  title={activeFig?.title_fa || "نمایشگر تحلیلی"}
                  subtitle={activeFig?.insight_fa}
                  action={
                    <StatusPill tone="ai" icon={<Sparkles className="h-3 w-3" />}>
                      تحلیل زنده
                    </StatusPill>
                  }
                >
                  {activeFig ? (
                    <DynamicPlotlyChart
                      height={410}
                      data={activeFig.plotly_json.data || []}
                      layout={activeFig.plotly_json.layout || {}}
                    />
                  ) : (
                    <div className="h-[360px] rounded-[var(--radius-md)] glass-shimmer" />
                  )}
                </ChartCard>
              )}
            </div>
          </div>
        )}
      </div>
    </AppShell>
  );
}
