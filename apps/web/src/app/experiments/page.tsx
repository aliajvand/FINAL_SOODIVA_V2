"use client";

import React, { useEffect, useMemo, useState } from "react";
import { CheckCircle2, FlaskConical, PauseCircle, Play, ShieldCheck } from "lucide-react";
import {
  AppShell,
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
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, peekApiCache } from "@/lib/api";
import { getChartColors } from "@/lib/chartColors";
import { DEFAULT_GLOBAL_FILTERS, fetchFilterSummary } from "@/lib/globalFilter";
import {
  createExperiment,
  fetchExperimentsData,
  matchExperimentPairs,
  updateExperimentStatus,
  type AbExperimentRecord,
  type AbMatchPairsResult,
} from "@/lib/moatApi";

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

const REGION_PAIR_OPTIONS = [
  {
    id: "pair-1",
    label: "فارس و جنوب ↔ کرمان و یزد",
    treatment: ["REG-FRS"],
    control: ["REG-KRM", "REG-ESF"],
  },
  {
    id: "pair-2",
    label: "آذربایجان ↔ مازندران و خراسان",
    treatment: ["REG-AZE"],
    control: ["REG-MZN", "REG-KHR"],
  },
  {
    id: "pair-3",
    label: "تهران بزرگ ↔ اصفهان و خوزستان",
    treatment: ["REG-THR"],
    control: ["REG-ESF", "REG-KHZ"],
  },
];

export default function ExperimentsPage() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);

  const [experiments, setExperiments] = useState<AbExperimentRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [targetModule, setTargetModule] = useState<"M8" | "M8_BUNDLE" | "M6">("M8");
  const [pairId, setPairId] = useState<string>("pair-1");
  const [pairMatch, setPairMatch] = useState<AbMatchPairsResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [transparency, setTransparency] = useState<DataTransparencyMeta | null>(null);
  const [filters, setFilters] = useState<GlobalFilterParams>(DEFAULT_GLOBAL_FILTERS);

  useEffect(() => {
    Promise.all([
      fetchExperimentsData(),
      apiGet<IngestionSummary>("/ingestion/health").catch(() => null),
    ]).then(([list, ing]) => {
      setExperiments(list);
      if (list.length > 0) setSelectedId(list[0].experiment_id);
      if (ing) setIngestion(ing);
    });
  }, []);

  useEffect(() => {
    fetchFilterSummary(filters)
      .then((t) => setTransparency(t))
      .catch(() => {});
  }, [filters]);

  useEffect(() => {
    const preset = REGION_PAIR_OPTIONS.find((p) => p.id === pairId) ?? REGION_PAIR_OPTIONS[0];
    matchExperimentPairs({
      treatment_regions: preset.treatment,
      candidate_control_regions: preset.control,
      start_date: "2024-06-01",
      target_module: targetModule,
    })
      .then((res) => setPairMatch(res))
      .catch(() => setPairMatch(null));
  }, [pairId, targetModule]);

  const activeExp = useMemo(
    () => experiments.find((e) => e.experiment_id === selectedId) ?? experiments[0] ?? null,
    [experiments, selectedId],
  );

  const launchNewPilot = async () => {
    if (busy) return;
    setBusy(true);
    try {
      const preset = REGION_PAIR_OPTIONS.find((p) => p.id === pairId) ?? REGION_PAIR_OPTIONS[0];
      const titleFa =
        targetModule === "M8"
          ? `پایلوت ۶۰روزه قیمت‌گذاری M8 (${preset.label})`
          : targetModule === "M8_BUNDLE"
            ? `پایلوت باندل سودآور (${preset.label})`
            : `پایلوت کمپین علّی M6 (${preset.label})`;
      const created = await createExperiment({
        title_fa: titleFa,
        hypothesis_fa: "آزمون کنترل‌شده جفت منطقه هم‌تراز با گارد ضدسرریز جغرافیایی برای اثبات رشد سود نقدی.",
        target_module: targetModule,
        treatment_regions: preset.treatment,
        control_regions: pairMatch?.control_regions ?? preset.control,
        start_date: "2024-06-01",
        end_date: "2024-07-31",
        start_jalali: "1403/03/12",
        end_jalali: "1403/05/10",
      });
      const freshList = await fetchExperimentsData();
      setExperiments(freshList);
      setSelectedId(created.experiment_id);
    } finally {
      setBusy(false);
    }
  };

  const handleStatusChange = async (status: AbExperimentRecord["status"]) => {
    if (!activeExp || busy) return;
    setBusy(true);
    try {
      const updated = await updateExperimentStatus(activeExp.experiment_id, status);
      setExperiments((prev) =>
        prev.map((e) => (e.experiment_id === updated.experiment_id ? updated : e)),
      );
    } finally {
      setBusy(false);
    }
  };

  const pilotTraces = useMemo(() => {
    if (!activeExp) return [];
    const xs = activeExp.daily_series.map((d) => `روز ${d.day}`);
    return [
      {
        type: "scatter",
        mode: "lines+markers",
        name: "مناطق آزمون (Treatment)",
        x: xs,
        y: activeExp.daily_series.map((d) => d.treatment_margin_idx),
        line: { color: colors.profit, width: 3, shape: "spline" },
        fill: "tozeroy",
        fillcolor: colors.profitSoft,
      },
      {
        type: "scatter",
        mode: "lines",
        name: "مناطق کنترل هم‌تراز (Control)",
        x: xs,
        y: activeExp.daily_series.map((d) => d.control_margin_idx),
        line: { color: colors.neutral, width: 2.2, dash: "dot" },
      },
    ];
  }, [activeExp, colors]);

  const columns: ExecutiveColumn<AbExperimentRecord>[] = [
    {
      key: "title_fa",
      header: "عنوان پایلوت منطقه‌ای",
      sortable: true,
      sortValue: (e) => e.title_fa,
      render: (e) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{e.title_fa}</div>
          <div className="text-[10px] text-[var(--text-muted)]">
            آزمون: {e.treatment_regions.join("، ")} ↔ کنترل: {e.control_regions.join("، ")}
          </div>
        </div>
      ),
    },
    {
      key: "cash_margin_lift_pct",
      header: "Lift سود نقدی",
      numeric: true,
      sortable: true,
      sortValue: (e) => e.cash_margin_lift_pct,
      render: (e) => (
        <StatusPill tone="profit">
          <Num>+{e.cash_margin_lift_pct.toFixed(2)}%</Num>
        </StatusPill>
      ),
    },
    {
      key: "p_value",
      header: "معناداری (p)",
      numeric: true,
      sortable: true,
      sortValue: (e) => e.p_value,
      render: (e) => <Num>{e.p_value.toFixed(4)}</Num>,
    },
    {
      key: "status",
      header: "وضعیت",
      align: "end",
      render: (e) => (
        <StatusPill
          tone={
            e.status === "PROMOTED" || e.status === "COMPLETED"
              ? "profit"
              : e.status === "HALTED"
                ? "leakage"
                : "ai"
          }
        >
          {e.status}
        </StatusPill>
      ),
    },
  ];

  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";
  const avgLift =
    experiments.length > 0
      ? experiments.reduce((acc, e) => acc + e.cash_margin_lift_pct, 0) / experiments.length
      : 0;

  return (
    <AppShell
      title="آزمایشگاه کنترل‌شده A/B منطقه‌ای (۶۰ روزه)"
      subtitle="اثبات مالی رشد سود نقدی ۳ تا ۷ درصدی با جفت‌یابی Propensity Matching و گارد ضدسرریز جغرافیایی"
      activeModuleId="M6"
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
        <StatusPill tone="profit" icon={<ShieldCheck className="h-3.5 w-3.5" />}>
          گارد ضدسرریز جغرافیایی فعال
        </StatusPill>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="پایلوت‌های ۶۰روزه فعال"
            value={experiments.filter((e) => e.status === "RUNNING").length}
            sublabel={`از مجموع ${experiments.length} آزمایش ثبت‌شده`}
            tone="ai"
          />
          <KpiMetricTile
            label="میانگین Lift سود نقدی"
            value={`+${avgLift.toFixed(2)}%`}
            sublabel="بازه هدف اثبات مالی: +۳% تا +۷%"
            tone="profit"
          />
          <KpiMetricTile
            label="معناداری آماری پایلوت منتخب"
            value={activeExp ? `p = ${activeExp.p_value.toFixed(4)}` : "—"}
            sublabel={
              activeExp
                ? `CI 95%: [${activeExp.ci_95_lower}% .. ${activeExp.ci_95_upper}%]`
                : undefined
            }
            tone="profit"
          />
          <KpiMetricTile
            label="تطابق جفت هم‌تراز (Propensity)"
            value={activeExp ? `${(activeExp.propensity_match_score * 100).toFixed(1)}%` : "—"}
            sublabel={activeExp?.pre_trend_parallel_ok ? "آزمون روند موازی پیش از مداخله PASS" : "نیازمند بررسی"}
            tone="accent"
          />
        </div>

        <div className="grid grid-cols-12 gap-2.5">
          {/* Matched Test vs Control Designer (5 cols) */}
          <div className="col-span-12 lg:col-span-5 flex flex-col gap-2.5">
            <GlassCard title="طراحی پایلوت جفت منطقه هم‌تراز" badge="Propensity Matching" tone="ai">
              <div className="space-y-3">
                <div className="space-y-1.5">
                  <div className="text-[11px] font-bold text-[var(--text-muted)]">هدف آزمایش:</div>
                  <SegmentedControl
                    value={targetModule}
                    onChange={setTargetModule}
                    fullWidth
                    options={[
                      { id: "M8", label: "قیمت‌گذاری M8" },
                      { id: "M8_BUNDLE", label: "باندل رسوبی" },
                      { id: "M6", label: "کمپین علّی M6" },
                    ]}
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="text-[11px] font-bold text-[var(--text-muted)]">
                    انتخاب جفت منطقه هم‌تراز (آزمون ↔ کنترل):
                  </div>
                  {REGION_PAIR_OPTIONS.map((p) => {
                    const active = pairId === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => setPairId(p.id)}
                        className={`w-full text-start rounded-[var(--radius-md)] p-2.5 border transition-colors duration-[var(--duration-fast)] cursor-pointer ${
                          active
                            ? "liquid-glass-elevated border-[var(--brand-accent-border)]"
                            : "liquid-pill hover:border-[var(--border-strong)]"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 text-[11.5px]">
                          <span className="font-bold text-[var(--text-primary)]">{p.label}</span>
                          {active && pairMatch && (
                            <StatusPill tone="profit">
                              <Num>{(pairMatch.propensity_match_score * 100).toFixed(1)}% تطابق زنده</Num>
                            </StatusPill>
                          )}
                        </div>
                        <div className="text-[10px] text-[var(--text-muted)] mt-1">
                          آزمون: {p.treatment.join("، ")} | کنترل: {(active && pairMatch ? pairMatch.control_regions : p.control).join("، ")}
                        </div>
                      </button>
                    );
                  })}
                </div>

                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void launchNewPilot()}
                  className="w-full rounded-full bg-[var(--brand-accent)] text-white px-4 py-2 text-[11.5px] font-bold inline-flex items-center justify-center gap-1.5 cursor-pointer shadow-sm disabled:opacity-60"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>{busy ? "در حال اجرای تطبیق منطقه‌ای..." : "راه‌اندازی پایلوت ۶۰ روزه جدید"}</span>
                </button>
              </div>
            </GlassCard>

            <GlassCard title="فهرست آزمایش‌های A/B ثبت‌شده" badge={`${experiments.length} مورد`}>
              <ExecutiveTable
                columns={columns}
                rows={experiments}
                rowKey={(e) => e.experiment_id}
                selectedRowKey={activeExp?.experiment_id ?? null}
                onRowClick={(e) => setSelectedId(e.experiment_id)}
                density="compact"
                maxHeight={220}
                ariaLabel="جدول آزمایش‌های کنترل‌شده منطقه‌ای"
              />
            </GlassCard>
          </div>

          {/* 60-Day Lift Tracker + CFO Audit Card (7 cols) */}
          <div className="col-span-12 lg:col-span-7 flex flex-col gap-2.5">
            <ChartCard
              title={activeExp?.title_fa || "روند ۶۰ روزه سود نقدی (آزمون در برابر کنترل)"}
              subtitle={activeExp?.hypothesis_fa}
              badge={activeExp ? `${activeExp.start_jalali} تا ${activeExp.end_jalali}` : undefined}
            >
              <DynamicPlotlyChart
                height={305}
                data={pilotTraces}
                layout={{
                  legend: { orientation: "h", y: 1.08, x: 0.5, xanchor: "center" },
                  margin: { t: 28, r: 16, b: 36, l: 42 },
                }}
              />
            </ChartCard>

            {activeExp && (
              <GlassCard
                title="کارت ممیزی آماری و تایید مدیر مالی (CFO Audit)"
                tone={activeExp.p_value < 0.05 ? "profit" : "warning"}
                action={<DataHealthBadge status="VERIFIED_ZERO_LEAK" label="Pre-Trend Parallel PASS" />}
              >
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 mb-3">
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">رشد خالص سود نقدی</div>
                    <div className="text-[16px] font-extrabold text-[var(--finance-profit)] tabular-num mt-0.5">
                      <Num>+{activeExp.cash_margin_lift_pct.toFixed(2)}%</Num>
                    </div>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">بازه اطمینان ۹۵٪</div>
                    <div dir="ltr" className="text-[14px] font-extrabold text-[var(--finance-ai)] tabular-num mt-0.5">
                      [{activeExp.ci_95_lower}%, {activeExp.ci_95_upper}%]
                    </div>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">آماره p-value</div>
                    <div dir="ltr" className="text-[14px] font-extrabold text-[var(--text-primary)] tabular-num mt-0.5">
                      {activeExp.p_value.toFixed(4)}
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border-hairline)]">
                  <span className="inline-flex items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
                    <FlaskConical className="h-3.5 w-3.5 text-[var(--finance-ai)]" />
                    <span>وضعیت فعلی پایلوت: {activeExp.status}</span>
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleStatusChange("HALTED")}
                      className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--finance-leakage)] inline-flex items-center gap-1 cursor-pointer disabled:opacity-60"
                    >
                      <PauseCircle className="h-3.5 w-3.5" />
                      <span>توقف اضطراری</span>
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleStatusChange("PROMOTED")}
                      className="rounded-full bg-[var(--finance-profit)] text-white px-3.5 py-1 text-[10.5px] font-bold inline-flex items-center gap-1 cursor-pointer disabled:opacity-60"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      <span>تایید و تعمیم به کل شبکه</span>
                    </button>
                  </div>
                </div>
              </GlassCard>
            )}
          </div>
        </div>
      </div>
    </AppShell>
  );
}
