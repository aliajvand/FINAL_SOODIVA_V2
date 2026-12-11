"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowLeft, ArrowRight, ArrowUpLeft, Pause, Play, Sparkles } from "lucide-react";
import {
  AppShell,
  ChartCard,
  DynamicPlotlyChart,
  GlassCard,
  GlobalFilterBar,
  Num,
  StatusPill,
  type DataTransparencyMeta,
  type GlobalFilterParams,
  type ModuleId,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, peekApiCache } from "@/lib/api";
import { getChartColors } from "@/lib/chartColors";
import { buildFilterQueryString, DEFAULT_GLOBAL_FILTERS } from "@/lib/globalFilter";

interface ActKpi {
  label_fa: string;
  value: string;
  delta: string;
  tone: string;
}

interface BriefingAct {
  act_id: number;
  start_sec: number;
  end_sec: number;
  title_fa: string;
  headline_fa: string;
  visual_scene: string;
  interactive_hook: {
    cta_label_fa: string;
    deep_link: string;
  };
  kpis: ActKpi[];
  act_series?: { label: string; actual: number; baseline: number }[];
}

interface BriefingResponse {
  jalali_period: string;
  total_duration_sec: number;
  acts: BriefingAct[];
  data_transparency?: DataTransparencyMeta;
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

const ACT_MODULE_MAP: ModuleId[] = ["M1", "M2", "M4", "M5", "M8"];

export default function BriefingPage() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);

  const [data, setData] = useState<BriefingResponse | null>(() =>
    peekApiCache<BriefingResponse>("/briefing/cinematic"),
  );
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [activeIdx, setActiveIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [filters, setFilters] = useState<GlobalFilterParams>(DEFAULT_GLOBAL_FILTERS);

  const filterQs = useMemo(() => buildFilterQueryString(filters), [filters]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<BriefingResponse>(`/briefing/cinematic${suffix}`),
      apiGet<IngestionSummary>("/ingestion/health"),
    ])
      .then(([res, ing]) => {
        setData(res);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [filterQs]);

  useEffect(() => {
    if (!playing || !data?.acts?.length) return;
    const timer = window.setInterval(() => {
      setActiveIdx((prev) => (prev + 1) % data.acts.length);
    }, 8500);
    return () => window.clearInterval(timer);
  }, [playing, data]);

  const acts = data?.acts ?? [];
  const act = acts[activeIdx] ?? null;
  const transparency = data?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";

  const sceneTrace = useMemo(() => {
    if (!act?.act_series?.length) return [];
    const xLabels = act.act_series.map((pt) => pt.label);
    return [
      {
        type: "scatter",
        mode: "lines+markers",
        name: "خروجی مدل زنده سَنجه",
        x: xLabels,
        y: act.act_series.map((pt) => pt.actual),
        line: { color: colors.accent, width: 3.2, shape: "spline" },
        marker: { size: 9, color: colors.warning, line: { width: 2, color: colors.textPrimary } },
        fill: "tozeroy",
        fillcolor: colors.accentSoft,
      },
      {
        type: "scatter",
        mode: "lines",
        name: "شاخص پایه / مقایسه",
        x: xLabels,
        y: act.act_series.map((pt) => pt.baseline),
        line: { color: colors.neutral, width: 2, dash: "dot" },
      },
    ];
  }, [act, colors]);

  const activeModuleId: ModuleId = ACT_MODULE_MAP[activeIdx] ?? "M8";
  const actCount = acts.length || 5;

  const stepPrev = () => {
    setPlaying(false);
    setActiveIdx((prev) => (prev - 1 + actCount) % actCount);
  };

  const stepNext = () => {
    setPlaying(false);
    setActiveIdx((prev) => (prev + 1) % actCount);
  };

  return (
    <AppShell
      title="روایت اجرایی ۵ پرده‌ای مدیرعامل"
      subtitle={data?.jalali_period || "جمع‌بندی هوشمند وضعیت شبکه پخش، تقاضا و سودآوری"}
      activeModuleId={activeModuleId}
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          compact
          filters={filters}
          onChange={setFilters}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
        />
      }
      actions={
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={stepPrev}
            aria-label="پرده قبلی"
            className="liquid-pill h-8 w-8 rounded-full flex items-center justify-center text-[var(--text-primary)] cursor-pointer hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)]"
          >
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--text-primary)] inline-flex items-center gap-1.5 cursor-pointer hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)]"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            <span>{playing ? "توقف پخش" : "پخش خودکار"}</span>
          </button>
          <button
            type="button"
            onClick={stepNext}
            aria-label="پرده بعدی"
            className="liquid-pill h-8 w-8 rounded-full flex items-center justify-center text-[var(--text-primary)] cursor-pointer hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
          </button>
          <Link
            href="/whisper"
            className="rounded-full bg-[var(--brand-accent)] text-white px-3 py-1 text-[10.5px] font-bold inline-flex items-center gap-1.5 whitespace-nowrap"
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>گفتگو با ویسپر</span>
          </Link>
        </div>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {/* 5-Act Selector Timeline Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          {acts.map((a, idx) => {
            const active = idx === activeIdx;
            return (
              <button
                key={a.act_id}
                type="button"
                onClick={() => {
                  setActiveIdx(idx);
                  setPlaying(false);
                }}
                className={`text-start rounded-[var(--card-radius)] px-3 py-2.5 border transition-[background-color,border-color,opacity,transform] duration-[var(--duration-fast)] cursor-pointer ${
                  active
                    ? "liquid-glass-elevated border-[var(--brand-accent-border)]"
                    : "liquid-glass opacity-75 hover:opacity-100"
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <StatusPill tone={active ? "accent" : "neutral"}>
                    پرده <Num>{a.act_id}</Num>
                  </StatusPill>
                  <span className="text-[10px] text-[var(--text-muted)] tabular-num">
                    <Num>
                      {a.start_sec}-{a.end_sec}s
                    </Num>
                  </span>
                </div>
                <div className="mt-1.5 text-[11.5px] font-bold text-[var(--text-primary)] truncate">
                  {a.title_fa.replace(/^پرده\s*\d+\s*:\s*/, "")}
                </div>
              </button>
            );
          })}
        </div>

        {/* Active Narrative Hero Stage */}
        {act ? (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-5 flex flex-col">
              <GlassCard
                variant="elevated"
                padding="lg"
                className="flex-1 justify-between gap-4"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <StatusPill tone="warning">{act.title_fa}</StatusPill>
                    <StatusPill tone="ai">
                      ماژول <Num>{activeModuleId}</Num>
                    </StatusPill>
                  </div>
                  <h2 className="text-[19px] xl:text-[21px] font-black text-[var(--text-primary)] leading-relaxed">
                    {act.headline_fa}
                  </h2>
                </div>

                <div className="grid grid-cols-2 gap-2.5 my-2">
                  {act.kpis.map((k, idx) => (
                    <div
                      key={idx}
                      className="liquid-pill rounded-[var(--radius-md)] p-3 border border-[var(--border-hairline)]"
                    >
                      <div className="text-[10.5px] text-[var(--text-muted)]">{k.label_fa}</div>
                      <div className="mt-1 text-[18px] font-black text-[var(--text-primary)] tabular-num">
                        <Num>{k.value}</Num>
                      </div>
                      <div className="mt-0.5 text-[10.5px] font-bold text-[var(--finance-profit)] tabular-num">
                        <Num>{k.delta}</Num>
                      </div>
                    </div>
                  ))}
                </div>

                <div className="pt-3 border-t border-[var(--border-hairline)] flex items-center justify-between gap-2">
                  <Link
                    href={act.interactive_hook.deep_link || "/"}
                    className="rounded-full bg-[var(--brand-accent)] text-white px-4 py-2 text-[11.5px] font-bold inline-flex items-center gap-1.5 shadow-sm"
                  >
                    <span>{act.interactive_hook.cta_label_fa || "گشودن بخش مرتبط"}</span>
                    <ArrowUpLeft className="h-3.5 w-3.5" />
                  </Link>
                  <span className="text-[11px] text-[var(--text-muted)] tabular-num">
                    پرده <Num>{activeIdx + 1}</Num> از <Num>{acts.length}</Num>
                  </span>
                </div>
              </GlassCard>
            </div>

            <div className="col-span-12 lg:col-span-7">
              <ChartCard
                title="تصویر روند تحلیلی پرده جاری"
                subtitle="مقایسه مسیر پیشنهادی سَنجه در برابر ادامه روند فعلی"
              >
                <DynamicPlotlyChart
                  height={350}
                  data={sceneTrace}
                  layout={{
                    legend: { orientation: "h", y: 1.08, x: 0.5, xanchor: "center" },
                    margin: { t: 28, r: 16, b: 38, l: 42 },
                  }}
                />
              </ChartCard>
            </div>
          </div>
        ) : (
          <GlassCard padding="lg">
            <div className="h-64 rounded-[var(--radius-md)] glass-shimmer" />
          </GlassCard>
        )}
      </div>
    </AppShell>
  );
}
